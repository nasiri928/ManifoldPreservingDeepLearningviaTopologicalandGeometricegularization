"""
experiments_mnist.py  (FAST & SAFE + PCA reference + TopoAE/TopoReg)

End-to-end pipeline for MNIST:

    1) Train four variants of an autoencoder:
        - AE
        - AE+Laplacian
        - TopoAE
        - TopoReg (A-TopoReg + Laplacian)

    2) Evaluate each embedding with:
        - Silhouette
        - Trustworthiness
        - Continuity
        - kNN-Jaccard
        - TopoPres (fast, subsampled)
        - Global Spearman rho (sampled)

    3) Save:
        - CSV with metrics: results/mnist_metrics.csv
        - LaTeX table:      results/mnist_table.tex
        - 2D plots of latent spaces (via PCA of Z) into figs/

The implementation is designed to be robust (no crashes) and
reasonably fast on a single GPU or CPU.
"""

import os, json, time
import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")   # non-interactive backend (no Tkinter required)
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA

from utils import mnist_loaders, to_flat, ensure_dir
from models import AE
from topo_losses import TopologicalLossGiotto, LaplacianLoss, AdaptiveTopoRegLoss
from train import fit
from metrics import (
    trustworthiness, continuity, knn_jaccard, silhouette,
    topopres_pi
)
from scipy.stats import spearmanr

# ----------------------- Speed / stability parameters -----------------------
MAX_N_TOPO   = 800        # max samples for TopoPres (for VR/PI)
PCA_DIM_TOPO = 10         # PCA dimension before PH (for stability/speed)
N_PAIRS_RHO  = 200_000    # number of pairs for sampled global rho
K_LOCAL      = 10         # default k for neighborhood metrics
EPOCHS       = 5          # sufficient for MNIST
BOTTLENECK   = 32         # latent dimension


# ----------------------- Small helper utilities -----------------------

def _safe_k(n, k, offset=1):
    """
    Ensure that k + offset <= n to avoid invalid k-NN calls.
    """
    if n <= 2:
        return 1
    return max(1, min(k, n - offset))


def plot_embedding(Z, y, outpath, title="MNIST latent (PCA of Z)"):
    """
    Project latent codes Z to 2D using PCA and plot colored by labels y.
    """
    P = PCA(n_components=2).fit_transform(Z)
    plt.figure(figsize=(6, 5))
    plt.scatter(P[:, 0], P[:, 1], c=y, s=6, alpha=0.7)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()


def select_subset(X, y=None, max_n=1000, seed=0):
    """
    Randomly select up to max_n samples (and their labels if provided).
    """
    n = X.shape[0]
    if n <= max_n:
        idx = np.arange(n)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_n, replace=False)
    return (X[idx], (y[idx] if y is not None else None), idx)


def topopres_pi_fast(X, Z, max_n=MAX_N_TOPO, pca_dim=PCA_DIM_TOPO, sigma=0.1, n_bins=40):
    """
    Fast approximation of TopoPres:

        - subsample up to max_n points,
        - reduce dimension to pca_dim via PCA,
        - call standard topopres_pi on the reduced clouds.

    This is much more robust on large datasets than running PH
    directly on the full input space.
    """
    Xs, _, _ = select_subset(X, None, max_n=max_n, seed=123)
    Zs, _, _ = select_subset(Z, None, max_n=max_n, seed=123)
    # Dimension reduction for stability
    if Xs.shape[1] > pca_dim:
        Xs = PCA(n_components=pca_dim).fit_transform(Xs)
    if Zs.shape[1] > pca_dim:
        Zs = PCA(n_components=pca_dim).fit_transform(Zs)
    # Use the standard PI-based TopoPres
    return topopres_pi(Xs, Zs, n_bins=n_bins, sigma=sigma, homology_dimensions=(0, 1))


def spearman_rho_sampled(X, Z, n_pairs=N_PAIRS_RHO, seed=17):
    """
    Fast approximation of global Spearman rho between distance matrices
    by sampling a fixed number of pairs instead of building the full n×n.

    Args:
        X, Z   : arrays of shape (N, d)
        n_pairs: target number of random pairs
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    max_pairs = n * (n - 1) // 2
    m = min(n_pairs, max_pairs)

    i_idx = rng.integers(0, n, size=m)
    j_idx = rng.integers(0, n, size=m)
    mask = i_idx < j_idx
    i_idx, j_idx = i_idx[mask], j_idx[mask]
    if len(i_idx) == 0:
        # Fallback: use consecutive pairs for a small subset
        i_idx = np.arange(min(n, 2000) - 1)
        j_idx = i_idx + 1

    dX = np.linalg.norm(X[i_idx] - X[j_idx], axis=1)
    dZ = np.linalg.norm(Z[i_idx] - Z[j_idx], axis=1)
    r, _ = spearmanr(dX, dZ)
    return float(r)


def save_partial(results, csv_path, tex_path=None):
    """
    Save current results to CSV (and optionally LaTeX) after each config.
    """
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    if tex_path:
        with open(tex_path, "w", encoding="utf-8") as f:
            f.write(df.to_latex(index=False, float_format="%.3f"))
    print(">> Saved:", csv_path, ("and " + tex_path if tex_path else ""))


# ----------------------- Main experiment -----------------------

def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensure_dir("results")
    ensure_dir("figs")

    # MNIST data loaders
    train_loader, test_loader = mnist_loaders(batch_size=256)

    # --------- Build PCA reference over full train set ---------
    print("Fitting PCA(50) on MNIST train data as reference space ...")
    all_train = []
    for xb, _ in train_loader:
        all_train.append(to_flat(xb).numpy())
    X_train_all = np.vstack(all_train)
    pca_model = PCA(n_components=50).fit(X_train_all)
    print("PCA fitted. Shape:", X_train_all.shape, "-> 50")

    # --------- Configuration list ---------
    configs = [
        # Plain AE: no Laplacian, no topology
        {
            "name": "AE",
            "lambda_topo": 0.0,
            "lambda_lap": 0.0,
            "ref_mode": "raw",
        },

        # AE + mild Laplacian on PCA reference space
        {
            "name": "AE+Laplacian",
            "lambda_topo": 0.0,
            "lambda_lap": 1e-5,
            "ref_mode": "pca",
        },

        # TopoAE: only topological loss on PCA reference space
        {
            "name": "TopoAE",
            "lambda_topo": 1e-4,
            "lambda_lap": 0.0,
            "ref_mode": "pca",
            "topo_batch_size": 256,   # max samples per topo computation
            "topo_interval": 5,       # apply topo loss every 5 batches
        },

        # TopoReg: A-TopoReg + mild Laplacian
        {
            "name": "TopoReg",
            "lambda_topo": 1.0,
            "lambda_lap": 1e-5,
            "ref_mode": "pca",
            "topo_batch_size": 256,
            "topo_interval": 5,
        },
    ]

    results = []
    for cfg in configs:
        print(f"\n=== Training {cfg['name']} ===")
        model = AE(input_dim=28 * 28, bottleneck=BOTTLENECK).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        cfg["opt"] = opt

        if cfg["name"] == "TopoReg":
            core = TopologicalLossGiotto(n_bins=40, sigma=0.1)
            topo = AdaptiveTopoRegLoss(
                topo_core=core,
                k_local=K_LOCAL,
                lambda_local_max=0.5,
                lambda_topo_max=1.0,
                warmup_steps=50,
                ramp_length=100,
            )
        else:
            topo = TopologicalLossGiotto(n_bins=40, sigma=0.1) if cfg["lambda_topo"] > 0 else None

        lap = LaplacianLoss(n_neighbors=10) if cfg["lambda_lap"] > 0 else None

        # Train (with PCA reference if needed)
        fit(
            model,
            train_loader,
            device,
            cfg,
            topo=topo,
            lap=lap,
            epochs=EPOCHS,
            pca_model=pca_model,
        )

        # Collect latent codes on test set
        Zs, Xs, ys = [], [], []
        model.eval()
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device)
                xb_flat = to_flat(xb)
                _, z = model(xb_flat)
                Zs.append(z.cpu().numpy())
                Xs.append(xb_flat.cpu().numpy())
                ys.append(yb.numpy())
        Z = np.vstack(Zs)
        X = np.vstack(Xs)
        y = np.concatenate(ys)
        n = X.shape[0]

        # Safe neighborhood sizes
        k_local = _safe_k(n, K_LOCAL, offset=1)
        k_jacc  = _safe_k(n, K_LOCAL, offset=1)

        # Metrics (fast versions)
        print("  -> Computing metrics ...")
        T   = trustworthiness(X, Z, n_neighbors=k_local)
        C   = continuity(X, Z, n_neighbors=k_local)
        J   = knn_jaccard(X, Z, k=k_jacc)
        S   = silhouette(Z, y)
        rho = spearman_rho_sampled(X, Z, n_pairs=N_PAIRS_RHO)
        topo_pres = topopres_pi_fast(X, Z, max_n=MAX_N_TOPO, pca_dim=PCA_DIM_TOPO)

        row = {
            "Method": cfg["name"],
            "Silhouette": S,
            "Trust.": T,
            "Continuity": C,
            "kNN-Jacc.": J,
            "TopoPres": topo_pres,
            "Global_rho": rho,
        }
        results.append(row)
        print("  ->", row)

        # Figure
        plot_embedding(
            Z,
            y,
            f"figs/mnist_{cfg['name'].lower()}_latent.png",
            title=f"MNIST {cfg['name']} (PCA of latent)",
        )

        # Save partial results
        save_partial(results, "results/mnist_metrics.csv", "results/mnist_table.tex")

    dt = time.perf_counter() - t0
    print(f"\nDONE. Elapsed: {dt/60:.1f} min")
    save_partial(results, "results/mnist_metrics.csv", "results/mnist_table.tex")


if __name__ == "__main__":
    main()

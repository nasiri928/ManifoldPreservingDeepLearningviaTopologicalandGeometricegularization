"""
experiments_pbmc3k.py  (FINAL STABLE & FAST VERSION)

End-to-end pipeline for the PBMC3k single-cell RNA-seq dataset:

    1) Preprocess PBMC3k with Scanpy:
         - filtering, normalization, log1p,
           highly variable genes, scaling,
           PCA, neighbors, Leiden, Diffusion Maps, DPT.

    2) Train four AE variants on PCA space:
         - AE
         - AE+Laplacian
         - TopoAE
         - TopoReg (A-TopoReg + Laplacian)

    3) Evaluate embeddings using:
         - Silhouette (Leiden labels)
         - Trustworthiness
         - kNN-Jaccard
         - CPP  (inter-cluster structure)
         - TopoPres (fast, subsampled)
         - Global Spearman rho (sampled)
         - TAES (Trajectory-Aware Embedding Score using DPT pseudotime)

    4) Save:
         - results/pbmc3k_metrics.csv
         - results/pbmc3k_table.tex
         - figures with pseudotime / Leiden coloring into figs/
"""

import os, time
import numpy as np
import pandas as pd
import scanpy as sc
import torch

import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA

from models import AE
from topo_losses import TopologicalLossGiotto, LaplacianLoss, AdaptiveTopoRegLoss
from train import fit
from metrics import (
    trustworthiness, knn_jaccard, silhouette,
    cpp_intercluster_spearman, taes_score, topopres_pi
)
from scipy.stats import spearmanr

# ----------------------- Speed / stability parameters -----------------------
MAX_N_TOPO   = 600       # max samples for TopoPres
PCA_DIM_TOPO = 20        # PCA dimension before PH
N_PAIRS_RHO  = 200_000   # pair samples for global rho
K_LOCAL      = 10        # default neighborhood size
EPOCHS       = 10        # sufficient for PBMC3k
BOTTLENECK   = 32        # latent dimension (slightly larger to avoid collapse)


# ----------------------- Data helper functions -----------------------

def adata_preprocess(n_top_genes=2000, n_pcs=50):
    """
    Standard Scanpy preprocessing pipeline for PBMC3k.

    Returns:
        adata with:
            - adata.obsm["X_pca"]
            - adata.obs["leiden"]
            - adata.obs["dpt_pseudotime"] (if available)
    """
    adata = sc.datasets.pbmc3k()
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, subset=True)
    sc.pp.scale(adata, max_value=10)
    sc.tl.pca(adata, n_comps=n_pcs)
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=n_pcs)
    sc.tl.leiden(adata, resolution=1.0, key_added="leiden")
    sc.tl.diffmap(adata)
    sc.tl.dpt(adata)
    return adata


def get_pseudotime(adata):
    """
    Extract a 1D pseudotime signal from an AnnData object.

    Preference order:
        1) adata.obs["dpt_pseudotime"]
        2) first Diffusion Map component
        3) first PCA component
        4) zeros (fallback)
    """
    if "dpt_pseudotime" in adata.obs:
        return adata.obs["dpt_pseudotime"].values
    if "X_diffmap" in adata.obsm:
        return adata.obsm["X_diffmap"][:, 0]
    if "X_pca" in adata.obsm:
        return adata.obsm["X_pca"][:, 0]
    return np.zeros(adata.n_obs, dtype=float)


def make_loader(X, batch_size=256):
    """
    Create a simple DataLoader over a numpy array X.
    """
    import torch.utils.data as data
    tens = torch.tensor(X, dtype=torch.float32)
    ds = data.TensorDataset(tens, torch.zeros(len(tens), dtype=torch.long))
    return data.DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=0)


def get_latents(model, X, batch_size=256, device="cpu"):
    """
    Run the model in evaluation mode and collect latent codes for X.
    """
    import torch.utils.data as data
    tens = torch.tensor(X, dtype=torch.float32)
    ds = data.TensorDataset(tens, torch.zeros(len(tens)))
    dl = data.DataLoader(ds, batch_size=batch_size, shuffle=False)
    Zs = []
    model.eval()
    with torch.no_grad():
        for xb, _ in dl:
            xb = xb.to(device)
            xhat, z = model(xb)
            Zs.append(z.cpu().numpy())
    return np.vstack(Zs)


def plot_embedding(Z, color, outpath, title="PBMC3k latent (PCA of Z)"):
    """
    2D visualization of Z via PCA, colored by `color`.
    """
    P = PCA(n_components=2).fit_transform(Z)
    plt.figure(figsize=(6, 5))
    plt.scatter(P[:, 0], P[:, 1], c=color, s=6, alpha=0.8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=180)
    plt.close()


def select_subset(X, y=None, max_n=1000, seed=0):
    """
    Randomly select up to max_n rows (and labels if provided).
    """
    n = X.shape[0]
    if n <= max_n:
        idx = np.arange(n)
    else:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_n, replace=False)
    return (X[idx], (y[idx] if y is not None else None), idx)


def topopres_pi_fast(X, Z, max_n=MAX_N_TOPO, pca_dim=PCA_DIM_TOPO,
                     sigma=0.1, n_bins=40):
    """
    Fast approximation of TopoPres on PBMC3k:

        - subsample up to max_n points,
        - reduce to pca_dim via PCA,
        - call PI-based topopres_pi.
    """
    Xs, _, _ = select_subset(X, None, max_n=max_n, seed=123)
    Zs, _, _ = select_subset(Z, None, max_n=max_n, seed=123)
    if Xs.shape[1] > pca_dim:
        Xs = PCA(n_components=pca_dim).fit_transform(Xs)
    if Zs.shape[1] > pca_dim:
        Zs = PCA(n_components=pca_dim).fit_transform(Zs)
    return topopres_pi(Xs, Zs, n_bins=n_bins, sigma=sigma, homology_dimensions=(0, 1))


def spearman_rho_sampled(X, Z, n_pairs=N_PAIRS_RHO, seed=17):
    """
    Sample-based approximation of global Spearman rho for PBMC3k.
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
        i_idx = np.arange(min(n, 2000) - 1)
        j_idx = i_idx + 1

    dX = np.linalg.norm(X[i_idx] - X[j_idx], axis=1)
    dZ = np.linalg.norm(Z[i_idx] - Z[j_idx], axis=1)
    r, _ = spearmanr(dX, dZ)
    return float(r)


def _safe_k(n, k, offset=1):
    """
    Clamp neighborhood size so that k + offset <= n.
    """
    if n <= 2:
        return 1
    return max(1, min(k, n - offset))


# ----------------------- Main experiment -----------------------

def main():
    t0 = time.perf_counter()
    os.makedirs("results", exist_ok=True)
    os.makedirs("figs", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(">>> Preprocessing PBMC3k with Scanpy ...")
    adata = adata_preprocess(n_top_genes=2000, n_pcs=50)
    X_ref = adata.obsm["X_pca"]
    y_leiden = adata.obs["leiden"].astype("category").cat.codes.values
    dpt = get_pseudotime(adata)

    print("PBMC3k shape (cells x PCs):", X_ref.shape)

    # --------- Configuration list ---------
    configs = [
        # Plain AE
        {
            "name": "AE",
            "lambda_topo": 0.0,
            "lambda_lap": 0.0,
            "ref_mode": "raw",
        },

        # AE + very small Laplacian
        {
            "name": "AE+Laplacian",
            "lambda_topo": 0.0,
            "lambda_lap": 5e-6,
            "ref_mode": "raw",
        },

        # TopoAE: only topological loss
        {
            "name": "TopoAE",
            "lambda_topo": 5e-4,
            "lambda_lap": 0.0,
            "ref_mode": "raw",
            "topo_batch_size": 256,
            "topo_interval": 5,
        },

        # TopoReg: A-TopoReg + very small Laplacian
        {
            "name": "TopoReg",
            "lambda_topo": 1.0,
            "lambda_lap": 5e-6,
            "ref_mode": "raw",
            "topo_batch_size": 256,
            "topo_interval": 5,
        },
    ]

    results = []
    for cfg in configs:
        print(f"\n=== Training {cfg['name']} on PBMC3k ===")
        model = AE(input_dim=X_ref.shape[1], bottleneck=BOTTLENECK).to(device)
        cfg["opt"] = torch.optim.Adam(model.parameters(), lr=1e-3)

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

        train_loader = make_loader(X_ref, batch_size=256)
        fit(
            model,
            train_loader,
            device,
            cfg,
            topo=topo,
            lap=lap,
            epochs=EPOCHS,
            pca_model=None,
        )

        # Latent representations
        Z = get_latents(model, X_ref, device=device)

        n = X_ref.shape[0]
        k_local = _safe_k(n, K_LOCAL, offset=1)
        k_jacc  = _safe_k(n, K_LOCAL, offset=1)

        print("  -> Computing metrics ...")
        T   = trustworthiness(X_ref, Z, n_neighbors=k_local)
        J   = knn_jaccard(X_ref, Z, k=k_jacc)
        S   = silhouette(Z, y_leiden)
        CPP = cpp_intercluster_spearman(X_ref, Z, y_leiden)
        topo_pres = topopres_pi_fast(
            X_ref, Z, max_n=MAX_N_TOPO,
            pca_dim=PCA_DIM_TOPO, sigma=0.1, n_bins=40
        )
        rho = spearman_rho_sampled(X_ref, Z, n_pairs=N_PAIRS_RHO)
        TAES, S_sil, traj = taes_score(Z, dpt, y_leiden)

        row = {
            "Method": cfg["name"],
            "Silhouette": S,
            "Trust.": T,
            "kNN-Jacc.": J,
            "CPP": CPP,
            "Global_rho": rho,
            "TopoPres": topo_pres,
            "TAES": TAES,
            "TAES_Silhouette": S_sil,
            "TAES_Trajectory": traj,
        }
        results.append(row)
        print("  ->", row)

        # Figures: pseudotime and Leiden
        plot_embedding(
            Z,
            dpt,
            f"figs/pbmc3k_{cfg['name'].lower()}_pseudotime.png",
            title=f"PBMC3k {cfg['name']} (pseudotime)",
        )
        plot_embedding(
            Z,
            y_leiden,
            f"figs/pbmc3k_{cfg['name'].lower()}_leiden.png",
            title=f"PBMC3k {cfg['name']} (Leiden)",
        )

        # Save partial results
        df_tmp = pd.DataFrame(results)
        df_tmp.to_csv("results/pbmc3k_metrics.csv", index=False)
        with open("results/pbmc3k_table.tex", "w", encoding="utf-8") as f:
            f.write(
                df_tmp[
                    ["Method", "Silhouette", "Trust.", "kNN-Jacc.",
                     "CPP", "Global_rho", "TAES"]
                ].to_latex(index=False, float_format="%.3f")
            )

    dt = time.perf_counter() - t0
    print(f"\nDONE. Elapsed: {dt/60:.1f} min")
    df = pd.DataFrame(results)
    df.to_csv("results/pbmc3k_metrics.csv", index=False)
    with open("results/pbmc3k_table.tex", "w", encoding="utf-8") as f:
        f.write(
            df[
                ["Method", "Silhouette", "Trust.", "kNN-Jacc.",
                 "CPP", "Global_rho", "TAES"]
            ].to_latex(index=False, float_format="%.3f")
        )
    print(df)


if __name__ == "__main__":
    main()

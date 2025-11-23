"""
experiments_synthetic_pde.py

Experiments on:
    - Synthetic manifolds: Swiss roll, S-curve, concentric circles, torus
    - Toy 1D PDE solution manifold (logistic-type profiles)

Models:
    - AE           : plain autoencoder (reconstruction only)
    - AE+Laplacian : AE with Laplacian regularization
    - TopoAE       : AE with topological loss (persistence images)
    - TopoReg      : AE with joint topological + Laplacian regularization

This script:
    1) Trains the four variants on several synthetic datasets.
    2) Trains them on a toy PDE family u(x; a, b).
    3) Saves latent codes as .npy files.
    4) Computes embedding quality metrics and saves them as CSV.

Dependencies:
    - topo_losses.py  (TopologicalLossGiotto, LaplacianLoss)
    - scikit-learn    (datasets, metrics, neighbors)
    - scipy           (spearmanr)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import make_swiss_roll, make_s_curve, make_circles
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score, pairwise_distances
from sklearn.neighbors import NearestNeighbors
from scipy.stats import spearmanr

from topo_losses import TopologicalLossGiotto, LaplacianLoss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# 1. Autoencoder backbone
# =========================================================

class AE(nn.Module):
    def __init__(self, input_dim, latent_dim=2, hidden_dim=64):
        """
        Simple fully-connected autoencoder.

        Args:
            input_dim  : dimensionality of input features
            latent_dim : dimension of latent embedding
            hidden_dim : width of hidden layers
        """
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_rec = self.decoder(z)
        return x_rec, z


# =========================================================
# 2. Topological + Laplacian losses
# =========================================================

# Global criteria (shared across variants)
topo_criterion = TopologicalLossGiotto(
    n_bins=40,
    sigma=0.1,
    homology_dimensions=(0, 1),
)

lap_criterion = LaplacianLoss(
    n_neighbors=10,
    mode="distance",
)


def topo_loss_topoae(z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    TopoAE loss:
        L_topo = || PI(D_k(Z)) - PI(D_k(X)) ||_2^2  for k in {0, 1}

    Here:
        Z = latent codes,
        X = reference space (original samples).
    """
    return topo_criterion(z, x)


def topo_loss_toporeg(
    z: torch.Tensor,
    x: torch.Tensor,
    lap_weight: float = 1.0,
    topo_weight: float = 1.0,
    X_ref: torch.Tensor = None,
) -> torch.Tensor:
    """
    Combined TopoReg loss:
        L_reg = topo_weight * L_topo(Z, X)
              + lap_weight  * L_lap(Z, X_ref)

    where:
        - L_topo is the PH-based TopologicalLossGiotto between Z and X
        - L_lap  is the graph-Laplacian loss between Z and X_ref
                 (by default X_ref = X)
    """
    if X_ref is None:
        X_ref = x

    L_topo = topo_criterion(z, x)
    L_lap = lap_criterion(z, X_ref)
    return topo_weight * L_topo + lap_weight * L_lap


# =========================================================
# 3. Training a single variant
# =========================================================

def train_variant(
    X,
    variant="AE",
    latent_dim=2,
    hidden_dim=64,
    n_epochs=200,
    batch_size=256,
    lr=1e-3,
    lambda_lap=0.1,
    lambda_topo=0.1,
    out_dir="results_synthetic",
    dataset_name="swissroll",
):
    """
    Train one model variant on a given dataset.

    Args:
        X           : numpy array of shape (N, D)
        variant     : "AE", "AE+Laplacian", "TopoAE", or "TopoReg"
        latent_dim  : dimension of latent code
        hidden_dim  : width of AE hidden layers
        n_epochs    : training epochs
        batch_size  : batch size
        lr          : Adam learning rate
        lambda_lap  : weight for Laplacian loss
        lambda_topo : weight for topological loss
        out_dir     : directory to save latent embeddings
        dataset_name: used in filenames and logging

    Returns:
        Z (numpy array): learned latent embedding of shape (N, latent_dim)
    """
    os.makedirs(out_dir, exist_ok=True)

    X_torch = torch.from_numpy(X.astype(np.float32)).to(DEVICE)
    N, D = X.shape

    model = AE(input_dim=D, latent_dim=latent_dim, hidden_dim=hidden_dim).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()

    n_batches = int(np.ceil(N / batch_size))

    for epoch in range(n_epochs):
        perm = np.random.permutation(N)
        X_shuffled = X_torch[perm]

        for b in range(n_batches):
            x_batch = X_shuffled[b * batch_size : (b + 1) * batch_size]
            x_rec, z = model(x_batch)

            loss_rec = mse(x_rec, x_batch)
            loss = loss_rec

            if variant == "AE":
                # pure reconstruction loss
                pass

            elif variant == "AE+Laplacian":
                L_lap = lap_criterion(z, x_batch)
                loss = loss_rec + lambda_lap * L_lap

            elif variant == "TopoAE":
                L_topo = topo_loss_topoae(z, x_batch)
                loss = loss_rec + lambda_topo * L_topo

            elif variant == "TopoReg":
                L_reg = topo_loss_toporeg(
                    z,
                    x_batch,
                    lap_weight=lambda_lap,
                    topo_weight=lambda_topo,
                    X_ref=x_batch,
                )
                loss = loss_rec + L_reg

            else:
                raise ValueError(f"Unknown variant: {variant}")

            opt.zero_grad()
            loss.backward()
            opt.step()

        if (epoch + 1) % 50 == 0:
            print(f"[{dataset_name}][{variant}] Epoch {epoch+1}/{n_epochs} | Loss: {loss.item():.4f}")

    # Compute full embedding on all points
    with torch.no_grad():
        _, Z = model(X_torch)
    Z = Z.cpu().numpy()

    np.save(os.path.join(out_dir, f"{dataset_name}_{variant}_latent.npy"), Z)
    return Z


# =========================================================
# 4. Metrics
# =========================================================

def knn_jaccard(X_high, X_low, k=15):
    """
    kNN neighborhood overlap (Jaccard index) between
    high-dimensional space X_high and embedding X_low.
    """
    nn_high = NearestNeighbors(n_neighbors=k + 1).fit(X_high)
    nn_low = NearestNeighbors(n_neighbors=k + 1).fit(X_low)

    _, idx_high = nn_high.kneighbors(X_high)
    _, idx_low = nn_low.kneighbors(X_low)

    # drop self
    idx_high = idx_high[:, 1:]
    idx_low = idx_low[:, 1:]

    jaccs = []
    for i in range(X_high.shape[0]):
        a = set(idx_high[i])
        b = set(idx_low[i])
        inter = len(a & b)
        union = len(a | b) if len(a | b) > 0 else 1
        jaccs.append(inter / union)
    return float(np.mean(jaccs))


def topo_pres_score_placeholder(X, Z):
    """
    Placeholder for a TopoPres-like score on synthetic/PDE data.

    In this script we avoid calling persistent homology directly
    (to keep the experiment ultra-robust to potential library issues),
    and instead return NaN. The column is still saved for completeness.
    """
    return np.nan


def global_rho(X, Z):
    """
    Spearman correlation between pairwise distance matrices in
    high-dimensional space X and embedding Z.
    """
    Dx = pairwise_distances(X)
    Dz = pairwise_distances(Z)
    triu_idx = np.triu_indices_from(Dx, k=1)
    Dx_vec = Dx[triu_idx]
    Dz_vec = Dz[triu_idx]
    rho, _ = spearmanr(Dx_vec, Dz_vec)
    return float(rho)


def compute_metrics(X, Z, labels=None):
    """
    Compute a small set of embedding quality metrics.

    Metrics:
        - Silhouette (if labels available)
        - Trustworthiness (sklearn)
        - kNN-Jaccard
        - TopoPres (placeholder)
        - Global Spearman rho
    """
    m = {}

    if labels is not None:
        try:
            m["Silhouette"] = float(silhouette_score(Z, labels))
        except Exception:
            m["Silhouette"] = np.nan
    else:
        m["Silhouette"] = np.nan

    try:
        m["Trust."] = float(trustworthiness(X, Z, n_neighbors=15))
    except Exception:
        m["Trust."] = np.nan

    m["kNN-Jacc."] = knn_jaccard(X, Z, k=15)
    m["TopoPres"] = topo_pres_score_placeholder(X, Z)
    m["Global_rho"] = global_rho(X, Z)

    return m


# =========================================================
# 5. Synthetic datasets
# =========================================================

def run_synthetic_all(out_dir="results_synthetic"):
    """
    Run all four model variants on four canonical synthetic manifolds:
        - Swiss roll
        - S-curve
        - Concentric circles (2D)
        - Torus (3D)

    Saves:
        - latent embeddings as *.npy
        - metrics as synthetic_metrics.csv
    """
    import pandas as pd

    os.makedirs(out_dir, exist_ok=True)

    datasets = {}

    # Swiss roll
    X_swiss, _ = make_swiss_roll(n_samples=3000, noise=0.05)
    datasets["swissroll"] = (X_swiss.astype(np.float32), None)

    # S-curve
    X_s, _ = make_s_curve(n_samples=3000, noise=0.05)
    datasets["scurve"] = (X_s.astype(np.float32), None)

    # Concentric circles (2D)
    X_c, y_c = make_circles(n_samples=2000, factor=0.5, noise=0.03)
    datasets["circles"] = (X_c.astype(np.float32), y_c)

    # Torus (3D)
    n_torus = 3000
    u = np.random.rand(n_torus) * 2 * np.pi
    v = np.random.rand(n_torus) * 2 * np.pi
    R, r = 2.0, 1.0
    x = (R + r * np.cos(v)) * np.cos(u)
    y = (R + r * np.cos(v)) * np.sin(u)
    z = r * np.sin(v)
    X_torus = np.stack([x, y, z], axis=1).astype(np.float32)
    datasets["torus"] = (X_torus, None)

    variants = ["AE", "AE+Laplacian", "TopoAE", "TopoReg"]
    rows = []

    for name, (X, labels) in datasets.items():
        print(f"\n=== Synthetic dataset: {name} ===")
        for variant in variants:
            Z = train_variant(
                X,
                variant=variant,
                latent_dim=2,
                hidden_dim=64,
                n_epochs=200,
                batch_size=256,
                lambda_lap=0.1,
                lambda_topo=0.1,
                out_dir=out_dir,
                dataset_name=name,
            )
            metrics = compute_metrics(X, Z, labels=labels)
            row = {"Dataset": name, "Method": variant}
            row.update(metrics)
            rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "synthetic_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved synthetic metrics to {csv_path}")
    print(df)


# =========================================================
# 6. Toy PDE manifold
# =========================================================

def generate_toy_pde_dataset(
    n_params_a=20,
    n_params_b=20,
    n_grid=128,
    x_range=(-5.0, 5.0),
):
    """
    Generate a simple 1D "PDE solution manifold" by sampling
    logistic-like profiles:
        u(x; a, b) = 1 / (1 + exp(-a (x - b)))

    Args:
        n_params_a : number of grid values for parameter a
        n_params_b : number of grid values for parameter b
        n_grid     : number of spatial grid points
        x_range    : spatial domain (xmin, xmax)

    Returns:
        X      : (N, n_grid) array of solution profiles
        params : (N, 2) array of parameter pairs [a, b]
    """
    xs = np.linspace(x_range[0], x_range[1], n_grid)
    profiles = []
    params = []

    a_vals = np.linspace(0.5, 3.0, n_params_a)
    b_vals = np.linspace(-2.0, 2.0, n_params_b)
    for a in a_vals:
        for b in b_vals:
            u = 1.0 / (1.0 + np.exp(-a * (xs - b)))
            profiles.append(u)
            params.append([a, b])

    X = np.array(profiles, dtype=np.float32)      # (N, n_grid)
    params = np.array(params, dtype=np.float32)   # (N, 2)
    return X, params


def run_pde_all(out_dir="results_pde"):
    """
    Train all four variants on the toy PDE manifold and compute
    metrics, including correlations between embedding axes and
    ground-truth parameters (a, b).
    """
    import pandas as pd

    os.makedirs(out_dir, exist_ok=True)
    X, params = generate_toy_pde_dataset()
    variants = ["AE", "AE+Laplacian", "TopoAE", "TopoReg"]
    rows = []

    for variant in variants:
        print(f"\n=== PDE dataset: toyPDE | variant={variant} ===")
        Z = train_variant(
            X,
            variant=variant,
            latent_dim=2,
            hidden_dim=64,
            n_epochs=200,
            batch_size=256,
            lambda_lap=0.1,
            lambda_topo=0.1,
            out_dir=out_dir,
            dataset_name="toyPDE",
        )

        metrics = compute_metrics(X, Z, labels=None)

        # Correlation between true parameters (a, b)
        # and the corresponding latent dimensions
        rho_a = spearmanr(params[:, 0], Z[:, 0])[0]
        rho_b = spearmanr(params[:, 1], Z[:, 1])[0]
        metrics["rho_param_a"] = float(rho_a)
        metrics["rho_param_b"] = float(rho_b)

        row = {"Dataset": "toyPDE", "Method": variant}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "pde_metrics.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved PDE metrics to {csv_path}")
    print(df)


# =========================================================
# 7. Main
# =========================================================

if __name__ == "__main__":
    run_synthetic_all(out_dir="results_synthetic")
    run_pde_all(out_dir="results_pde")

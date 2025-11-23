"""
topo_losses.py

Topological and geometric regularizers:
    - TopologicalLossGiotto : PH + persistence images
    - LaplacianLoss         : graph Laplacian energy
    - local_geom_loss       : local distance distortion penalty
    - AdaptiveTopoRegLoss   : time-scheduled combination of
                              topological and local geometric losses.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.neighbors import kneighbors_graph, NearestNeighbors
from gtda.homology import VietorisRipsPersistence
from gtda.diagrams import PersistenceImage


# -----------------------------------------------------------
# 1) Topological loss via giotto-tda (Persistence Images)
# -----------------------------------------------------------

class TopologicalLossGiotto(nn.Module):
    """
    Topological loss based on persistence images.

    We define:
        L_topo = || PI(D_k(Z)) - PI(D_k(X_ref)) ||_2^2
    for k in homology_dimensions (typically {0, 1}).

    Args:
        n_bins              : number of bins per axis in PI
        sigma               : Gaussian smoothing for PI
        homology_dimensions : homology degrees to include
    """
    def __init__(self, n_bins=40, sigma=0.1, homology_dimensions=(0, 1)):
        super().__init__()
        self.vr = VietorisRipsPersistence(
            homology_dimensions=list(homology_dimensions),
            metric="euclidean",
            collapse_edges=True,
            n_jobs=-1,
        )
        self.pi = PersistenceImage(sigma=sigma, n_bins=n_bins)

    @torch.no_grad()
    def _pi_vec(self, X_np: np.ndarray) -> np.ndarray:
        """
        Compute a flattened persistence image vector for a point cloud.

        Args:
            X_np : array of shape (B, d)

        Returns:
            1D numpy array representing the persistence image.
        """
        pcs = X_np[None, ...]  # shape: (1, B, d)
        dgms = self.vr.fit_transform(pcs)  # list of diagrams for each k
        self.pi.fit(dgms)
        vec = self.pi.transform(dgms)[0]  # (n_bins, n_bins) or (n_bins^2,)
        return vec.ravel()

    def forward(self, Z: torch.Tensor, X_ref: torch.Tensor) -> torch.Tensor:
        """
        Compute L2 distance between persistence images of Z and X_ref.

        Args:
            Z      : latent representation (B, d_z)
            X_ref  : reference space (B, d_ref), e.g., raw or PCA

        Returns:
            scalar topological loss
        """
        Z_np = Z.detach().cpu().numpy()
        X_np = X_ref.detach().cpu().numpy()

        pi_Z = self._pi_vec(Z_np)
        pi_X = self._pi_vec(X_np)

        pi_Z_t = torch.tensor(pi_Z, device=Z.device, dtype=Z.dtype)
        pi_X_t = torch.tensor(pi_X, device=Z.device, dtype=Z.dtype)

        return torch.mean((pi_Z_t - pi_X_t) ** 2)


# -----------------------------------------------------------
# 2) Laplacian loss (graph Laplacian on reference space)
# -----------------------------------------------------------

class LaplacianLoss(nn.Module):
    """
    Graph Laplacian energy on the latent space:

        L_lap(Z, X_ref) = trace( Z^T L(X_ref) Z ),

    where L(X_ref) is the (unnormalized) graph Laplacian of a
    k-NN graph built on X_ref.

    Args:
        n_neighbors : number of neighbors in the k-NN graph
        mode        : 'distance' or 'connectivity' for kneighbors_graph
    """
    def __init__(self, n_neighbors=15, mode="distance"):
        super().__init__()
        self.k = n_neighbors
        self.mode = mode

    @torch.no_grad()
    def _lap(self, X_np):
        W = kneighbors_graph(
            X_np,
            n_neighbors=self.k,
            mode=self.mode,
            include_self=False,
        )
        W = 0.5 * (W + W.T)
        d = np.asarray(W.sum(axis=1)).ravel()
        L = np.diag(d) - W.toarray()
        return L

    def forward(self, Z: torch.Tensor, X_ref: torch.Tensor) -> torch.Tensor:
        """
        Args:
            Z     : latent codes (B, d_z)
            X_ref : reference space for building the graph (B, d_ref)

        Returns:
            scalar Laplacian regularization term
        """
        X_np = X_ref.detach().cpu().numpy()
        L = torch.tensor(self._lap(X_np), device=Z.device, dtype=Z.dtype)
        # trace(Z^T L Z)
        return torch.trace(Z.T @ L @ Z)


# -----------------------------------------------------------
# 3) Local geometric loss between X and Z
# -----------------------------------------------------------

def local_geom_loss(X: torch.Tensor,
                    Z: torch.Tensor,
                    k: int = 10,
                    eps: float = 1e-6) -> torch.Tensor:
    """
    Local distance distortion penalty.

    We aim to preserve local metric structure by comparing
    distances in X and Z for k-NN pairs in X:

        L_local = mean_{i,j in N_k^X(i)}
                  | ||z_i - z_j|| - ||x_i - x_j|| | / (||x_i - x_j|| + eps)

    Args:
        X   : reference space (N, D)
        Z   : latent space    (N, d)
        k   : number of neighbors to use
        eps : small constant to avoid division by zero

    Returns:
        scalar loss
    """
    device = X.device
    X_np = X.detach().cpu().numpy()

    # We build a k+1 list because the first neighbor is the point itself.
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(X_np)
    _, idx = nn.kneighbors(X_np)  # (N, k+1)

    # Drop self (neighbor 0)
    idx = idx[:, 1:]   # (N, k)
    idx_t = torch.tensor(idx, device=device, dtype=torch.long)
    i_idx = torch.arange(X.shape[0], device=device).unsqueeze(1).expand_as(idx_t)

    X_i = X[i_idx]        # (N, k, D)
    X_j = X[idx_t]        # (N, k, D)
    Z_i = Z[i_idx]        # (N, k, d)
    Z_j = Z[idx_t]        # (N, k, d)

    dx = torch.norm(X_i - X_j, dim=-1)  # (N, k)
    dz = torch.norm(Z_i - Z_j, dim=-1)  # (N, k)

    rel = torch.abs(dz - dx) / (dx + eps)
    return rel.mean()


# -----------------------------------------------------------
# 4) Adaptive TopoReg loss (A-TopoReg)
# -----------------------------------------------------------

class AdaptiveTopoRegLoss(nn.Module):
    """
    Adaptive Topology-Preserving Regularization (A-TopoReg).

    Combines:
        - global topological loss (TopologicalLossGiotto)
        - local geometric loss (local_geom_loss)

    with an internal schedule that gradually increases the
    contribution of both components after an initial warm-up.

    Typical usage:
        topo = AdaptiveTopoRegLoss(...)
        # pass as `topo` into train.fit or train_epoch
    """
    def __init__(
        self,
        topo_core: TopologicalLossGiotto = None,
        k_local: int = 10,
        lambda_local_max: float = 0.5,
        lambda_topo_max: float = 1.0,
        warmup_steps: int = 50,
        ramp_length: int = 100,
    ):
        super().__init__()
        self.topo_core = topo_core if topo_core is not None else TopologicalLossGiotto()
        self.k_local = k_local
        self.lambda_local_max = float(lambda_local_max)
        self.lambda_topo_max = float(lambda_topo_max)
        self.warmup_steps = int(warmup_steps)
        self.ramp_length = max(1, int(ramp_length))
        self.register_buffer("_step", torch.zeros(1, dtype=torch.long))

    def _sched(self):
        """
        Simple smooth ramp schedule:

        - For step <= warmup_steps, both weights are ~ 0.
        - After warm-up, a sigmoid ramp brings them to:
              lambda_topo_max, lambda_local_max.
        """
        step = int(self._step.item())
        if step <= self.warmup_steps:
            s = 0.0
        else:
            x = (step - self.warmup_steps) / float(self.ramp_length)
            s = 1.0 / (1.0 + np.exp(-x))  # sigmoid
        w_topo = self.lambda_topo_max * s
        w_local = self.lambda_local_max * s
        return w_topo, w_local

    def forward(self, Z: torch.Tensor, X_ref: torch.Tensor) -> torch.Tensor:
        """
        Args:
            Z     : latent codes (B, d_z)
            X_ref : reference space (B, d_ref)

        Returns:
            scalar combined loss:
                w_topo * L_topo(Z, X_ref) + w_local * L_local(X_ref, Z)
        """
        # Update internal step counter
        self._step += 1

        # Global topological loss (PH-based)
        loss_topo = self.topo_core(Z, X_ref)

        # Local geometric loss
        loss_local = local_geom_loss(X_ref, Z, k=self.k_local)

        w_topo, w_local = self._sched()

        total = w_topo * loss_topo + w_local * loss_local
        return total

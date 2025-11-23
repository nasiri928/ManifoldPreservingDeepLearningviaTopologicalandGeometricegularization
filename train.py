"""
train.py

Generic training loop for the autoencoder with four configurations:
    - plain AE
    - AE + Laplacian
    - TopoAE
    - TopoReg (A-TopoReg)

Supports:
    - using a reference space (raw input or PCA)
    - sub-sampling + interval control for topological loss
"""

import torch
import torch.nn as nn
from sklearn.decomposition import PCA


@torch.no_grad()
def get_ref(xb, ref_mode="raw", pca_model=None):
    """
    Map a batch to the chosen reference space.

    Args:
        xb        : batch of flattened inputs (B, D)
        ref_mode  : "raw" or "pca"
        pca_model : trained PCA object (if ref_mode="pca")

    Returns:
        X_ref : tensor on the same device as xb
    """
    if ref_mode == "pca" and pca_model is not None:
        X_ref = pca_model.transform(xb.cpu().numpy())
        return torch.tensor(X_ref, dtype=xb.dtype, device=xb.device)
    return xb


def train_epoch(model, loader, device, cfg, topo=None, lap=None, pca_model=None):
    """
    Train the model for a single epoch.

    Important config keys in `cfg`:
        - "opt"             : optimizer
        - "lambda_topo"     : weight for topological loss
        - "lambda_lap"      : weight for Laplacian loss
        - "ref_mode"        : "raw" or "pca"
        - "topo_batch_size" : max batch size used for topo loss
        - "topo_interval"   : apply topo loss every N batches

    Args:
        model     : autoencoder (nn.Module)
        loader    : DataLoader yielding (xb, yb)
        device    : torch.device
        cfg       : dict of hyperparameters
        topo      : callable (Z, X_ref) -> scalar topological loss
        lap       : callable (Z, X_ref) -> scalar Laplacian loss
        pca_model : optional PCA reference model

    Returns:
        mean training loss over the dataset
    """
    model.train()
    opt = cfg["opt"]
    recon = nn.MSELoss(reduction="mean")

    lam_topo = cfg.get("lambda_topo", 0.0)
    lam_lap  = cfg.get("lambda_lap", 0.0)
    ref_mode = cfg.get("ref_mode", "raw")  # "raw" | "pca"

    topo_batch_size = cfg.get("topo_batch_size", None)
    topo_interval   = max(1, int(cfg.get("topo_interval", 1)))

    total = 0.0

    for batch_idx, (xb, _) in enumerate(loader):
        xb = xb.to(device)
        xb_flat = xb.view(xb.size(0), -1)

        xhat, z = model(xb_flat)
        L_task = recon(xhat, xb_flat)

        # Reference space (raw or PCA)
        X_ref_full = get_ref(xb_flat, ref_mode=ref_mode, pca_model=pca_model)

        L = L_task

        # ---------- Topological loss (with subsampling and interval) ----------
        if lam_topo > 0 and topo is not None and (batch_idx % topo_interval == 0):
            if (topo_batch_size is not None) and (topo_batch_size < xb_flat.size(0)):
                idx = torch.randperm(xb_flat.size(0), device=xb.device)[:topo_batch_size]
                z_sub     = z[idx]
                X_ref_sub = X_ref_full[idx]
            else:
                z_sub     = z
                X_ref_sub = X_ref_full

            L_topo = topo(z_sub, X_ref_sub)
            L = L + lam_topo * L_topo

        # ---------- Laplacian loss (on full batch) ----------
        if lam_lap > 0 and lap is not None:
            L_lap = lap(z, X_ref_full)
            L = L + lam_lap * L_lap

        opt.zero_grad()
        L.backward()
        opt.step()

        total += L.item() * xb.size(0)

    return total / len(loader.dataset)


def fit(model, train_loader, device, cfg, topo=None, lap=None, epochs=10, pca_model=None):
    """
    High-level training loop over multiple epochs.

    Args:
        model       : autoencoder
        train_loader: DataLoader
        device      : torch.device
        cfg         : configuration dict (see train_epoch)
        topo        : topological loss (optional)
        lap         : Laplacian loss (optional)
        epochs      : number of epochs
        pca_model   : optional PCA reference

    Returns:
        hist : list of per-epoch losses
    """
    hist = []
    for ep in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, device, cfg, topo, lap, pca_model)
        hist.append(loss)
        print(f"[{cfg['name']}] Epoch {ep:02d} | loss={loss:.6f}")
    return hist

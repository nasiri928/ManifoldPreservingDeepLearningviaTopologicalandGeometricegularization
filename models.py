"""
models.py

Simple fully-connected autoencoder used in all experiments.
"""

import torch
import torch.nn as nn


class AE(nn.Module):
    """
    Fully-connected autoencoder with a bottleneck layer.

    Args:
        input_dim : dimensionality of flattened input
        bottleneck: size of the latent code
    """
    def __init__(self, input_dim=28*28, bottleneck=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(),
            nn.Linear(512, 128), nn.ReLU(),
            nn.Linear(128, bottleneck)
        )
        self.dec = nn.Sequential(
            nn.Linear(bottleneck, 128), nn.ReLU(),
            nn.Linear(128, 512), nn.ReLU(),
            nn.Linear(512, input_dim), nn.Sigmoid()
        )

    def forward(self, x):
        """
        x: (B, input_dim)

        Returns:
            xhat : reconstruction
            z    : latent code
        """
        z = self.enc(x)
        xhat = self.dec(z)
        return xhat, z

"""
utils.py

Data loading and small utilities for MNIST experiments.
"""

import os
import numpy as np
import torch
from torchvision import datasets, transforms


def mnist_loaders(batch_size=256, root="./data"):
    """
    Build train/test DataLoaders for MNIST.

    Args:
        batch_size : batch size for both loaders
        root       : directory to download/store MNIST

    Returns:
        train_loader, test_loader
    """
    tfm = transforms.Compose([transforms.ToTensor()])
    train = datasets.MNIST(root=root, train=True, download=True, transform=tfm)
    test  = datasets.MNIST(root=root, train=False, download=True, transform=tfm)
    train_loader = torch.utils.data.DataLoader(
        train, batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True
    )
    test_loader  = torch.utils.data.DataLoader(
        test, batch_size=batch_size, shuffle=False,
        num_workers=2, pin_memory=True
    )
    return train_loader, test_loader


def to_flat(xb):
    """
    Flatten MNIST batches:
        (B, 1, 28, 28) -> (B, 784)
    """
    return xb.view(xb.size(0), -1)


def ensure_dir(p):
    """
    Create a directory if it does not exist.
    """
    os.makedirs(p, exist_ok=True)

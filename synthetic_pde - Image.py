"""
plot_synthetic_latents.py

Utility script to visualize 2D latent spaces for synthetic/PDE experiments.

It expects latent codes saved by `experiments_synthetic_pde.py` in:
    results_synthetic/{dataset}_{method}_latent.npy

For each combination of:
    DATASETS = ["swissroll", "scurve", "circles", "torus"]
    METHODS  = ["AE", "AE+Laplacian", "TopoAE", "TopoReg"]

the script:
    - loads the corresponding latent embedding,
    - creates a scatter plot,
    - saves the figure into the `figs/` folder.
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# Datasets and methods must be consistent with experiments_synthetic_pde.py
DATASETS = ["swissroll", "scurve", "circles", "torus"]
METHODS = ["AE", "AE+Laplacian", "TopoAE", "TopoReg"]

# Output folder: this is the folder used by the paper to read the figures
OUTPUT_FOLDER = "figs"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def plot_latent(Z, title, filename):
    plt.figure(figsize=(5, 5))
    plt.scatter(Z[:, 0], Z[:, 1], s=3, alpha=0.7)
    plt.title(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()


for dataset in DATASETS:
    for method in METHODS:
        latent_path = f"results_synthetic/{dataset}_{method}_latent.npy"

        if not os.path.exists(latent_path):
            print("NOT FOUND:", latent_path)
            continue

        Z = np.load(latent_path)
        filename = f"{OUTPUT_FOLDER}/{dataset}_{method}_latent.png"
        title = f"{dataset} – {method}"

        plot_latent(Z, title, filename)
        print("Saved:", filename)

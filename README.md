# Manifold-Preserving Deep Learning via Topological and Geometric Regularization

Code accompanying the manuscript:

> **Manifold-Preserving Deep Learning via Topological and Geometric Regularization**  
> Mohammad Nasiri, Mehdi Nadjafikhah, 2025.

This repository implements and evaluates several **topology-aware autoencoder** variants on:

- **MNIST** handwritten digits  
- **PBMC3k** single-cell RNA-seq data  
- **Canonical synthetic manifolds** (Swiss roll, S-curve, circles, torus)  
- **A toy PDE solution manifold** (1D logistic-type profiles)

The core idea is to regularize deep embeddings using:

- **Topological constraints** via persistent homology & persistence images  
- **Graph Laplacian regularization** on a reference space  
- **Local geometric constraints** that preserve neighborhood distances  

to encourage embeddings that preserve both **global manifold topology** and **local geometry**.

---

## Methods

All experiments compare the following autoencoder-based models:

- **AE** – Baseline autoencoder (reconstruction only).  
- **AE+Lap** – AE with **graph Laplacian regularization** on a reference space.  
- **TopoAE** – AE with **topology-only regularization** using persistence images.  
- **TopoReg** – AE with **joint topological + geometric regularization**, via the  
  *Adaptive Topology-Preserving Regularization (A-TopoReg)* loss.

---

## Repository Structure

Core modules:

- `models.py`  
  Simple fully-connected **autoencoder** used in all experiments.

- `topo_losses.py`  
  Topological and geometric regularizers:
  - `TopologicalLossGiotto` – PH + persistence images (giotto-tda).  
  - `LaplacianLoss` – graph Laplacian energy on latent space.  
  - `local_geom_loss` – local distance distortion penalty.  
  - `AdaptiveTopoRegLoss` – time-scheduled combination of topological + local losses.

- `train.py`  
  Generic **training loop** for AE / AE+Lap / TopoAE / TopoReg with:
  - optional PCA reference space,
  - sub-sampling & interval control for topological loss.

- `metrics.py`  
  Embedding quality metrics (robust, “safe” implementations):
  - Trustworthiness / Continuity  
  - kNN-Jaccard overlap  
  - Silhouette score  
  - CPP (inter-cluster structure preservation)  
  - Global Spearman ? (sampled)  
  - TopoPres (persistence-image-based)  
  - TAES (Trajectory-Aware Embedding Score)

- `utils.py`  
  MNIST data loaders & small helper utilities.

- `make_tables.py`  
  Collects metrics and generates **LaTeX tables** for MNIST & PBMC3k with bolded best values.

Experiment scripts:

- `1-experiments_mnist.py`  
  - Trains the four AE variants on **MNIST**.  
  - Computes metrics (Silhouette, Trust., Continuity, kNN-Jacc., TopoPres, Global ?).  
  - Saves:
    - `results/mnist_metrics.csv`  
    - `results/mnist_table.tex`  
    - figures: `figs/mnist_<method>_latent.png`.

- `2-experiments_pbmc3k.py`  
  - Preprocesses **PBMC3k** with Scanpy (filtering, HVGs, PCA, neighbors, Leiden, Diffusion Maps, DPT).  
  - Trains the four AE variants on PCA space.  
  - Computes metrics (Silhouette, Trust., kNN-Jacc., CPP, TopoPres, Global ?, TAES).  
  - Saves:
    - `results/pbmc3k_metrics.csv`  
    - `results/pbmc3k_table.tex`  
    - figures:
      - `figs/pbmc3k_<method>_pseudotime.png`  
      - `figs/pbmc3k_<method>_leiden.png`.

- `3-experiments_synthetic_pde.py`  
  - Synthetic manifolds: **Swiss roll, S-curve, circles, torus**.  
  - Toy PDE manifold: logistic-type solution profiles \( u(x; a, b) \).  
  - Trains the four variants and computes metrics.  
  - Saves:
    - synthetic latent codes to `results_synthetic/`  
    - toy PDE latent codes to `results_pde/`  
    - metrics CSVs for both.

- `4-synthetic_pde - Image.py` (recommended name: `plot_synthetic_latents.py`)  
  - Loads latent codes from `results_synthetic/`  
  - Produces 2D scatter plots of latent spaces into `figs/`.

> **Note:** File names in the repository should match these script names or be adjusted consistently.

---

## Installation

Tested with **Python ? 3.10**.

Install the main dependencies (conda example):

```bash
conda create -n topoae python=3.10
conda activate topoae

pip install numpy scipy pandas scikit-learn matplotlib
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # or cpu version
pip install scanpy anndata
pip install gtda-homology gtda-diagrams


## Usage

All scripts are standard Python programs. From the repository root:

1. MNIST Experiments
python 1-experiments_mnist.py


This will:

Download MNIST (via torchvision)

Train AE, AE+Laplacian, TopoAE, TopoReg

Save metrics and LaTeX table in results/

Save 2D latent plots in figs/

2. PBMC3k Experiments
python 2-experiments_pbmc3k.py


This will:

Download PBMC3k (via scanpy.datasets.pbmc3k())

Run the full Scanpy preprocessing pipeline

Train the four AE variants

Compute all metrics including TAES

Save metrics/table in results/ and figures in figs/

3. Synthetic Manifolds & Toy PDE
python 3-experiments_synthetic_pde.py


This will:

Generate Swiss roll, S-curve, circles, torus, and toy PDE data

Train AE, AE+Laplacian, TopoAE, TopoReg on each dataset

Save latent embeddings to results_synthetic/ and results_pde/

Save metrics CSV files in those folders

To visualize latent spaces:

python "4-synthetic_pde - Image.py"
# or after renaming:
# python plot_synthetic_latents.py


Figures will be saved in figs/.

4. Generate Final LaTeX Tables

After MNIST and PBMC3k experiments have been run:

python make_tables.py


This will read the CSVs in results/ and generate:

results/mnist_table_final.tex

results/pbmc3k_table_final.tex

with best values in each column marked in bold.

Citation

If you use this code in your work, please cite:

@article{Nasiri2025TopoReg,
  title   = {Manifold-Preserving Deep Learning via Topological and Geometric Regularization},
  author  = {Nasiri, Mohammad and Nadjafikhah, Mehdi},
  journal = {...},
  year    = {2025}
}


(The full bibliographic information will be updated when the paper is formally published.)

License

TBD — please add the appropriate license (e.g. MIT, BSD, GPL) according to your preference.
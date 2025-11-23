"""
metrics.py  (ULTRA-SAFE VERSION)

Collection of embedding quality metrics:

  - Trustworthiness / Continuity  (rank-based, robust implementation)
  - kNN-Jaccard overlap
  - Silhouette score
  - Global Spearman rho between pairwise distances
  - CPP  (inter-cluster structure preservation)
  - TopoPres via persistence images (giotto-tda)
  - TAES (Trajectory-Aware Embedding Score)

All implementations are written to be numerically safe and
avoid corner cases that would crash on small or degenerate datasets.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
from scipy.stats import spearmanr
from gtda.homology import VietorisRipsPersistence
from gtda.diagrams import PersistenceImage


def _clamp_k_for_nn(n, k, plus_one=True):
    """
    Clamp k to a safe value for k-NN queries.

    Args:
        n        : number of samples
        k        : requested number of neighbors
        plus_one : if True, we intend to ask for (k+1) neighbors
                  and thus must ensure k+1 <= n

    Returns:
        k_safe   : safe integer in [1, n - margin]
    """
    if n <= 2:
        return 1
    margin = 1 if plus_one else 0
    return max(1, min(k, n - margin))


def _nn_indices(X, k, drop_self=True):
    """
    Return k-NN indices with safety checks for small n.

    Args:
        X         : array-like of shape (n_samples, n_features)
        k         : desired k (will be clamped to safe range)
        drop_self : if True, the first neighbor (self) is dropped

    Returns:
        (indices, k_safe)
    """
    n = X.shape[0]
    k_safe = _clamp_k_for_nn(n, k, plus_one=True)  # we will ask for k+1
    nn = NearestNeighbors(n_neighbors=k_safe + 1).fit(X)
    ind = nn.kneighbors(return_distance=False)
    return (ind[:, 1:], k_safe) if drop_self else (ind, k_safe)


def trustworthiness(X_high, X_low, n_neighbors=10):
    """
    Safe implementation of Trustworthiness.

    We explicitly build a full ranking of all points in the
    input space (n_neighbors = n), which avoids internal
    "n+1" neighbor issues from scikit-learn.

    Args:
        X_high      : high-dimensional data (reference)
        X_low       : low-dimensional embedding
        n_neighbors : local neighborhood size k

    Returns:
        trustworthiness score in [0, 1]
    """
    import numpy as np
    from sklearn.neighbors import NearestNeighbors

    n = X_high.shape[0]

    # Ensure k is safely below n
    k = max(1, min(n_neighbors, n - 2))

    # k-nearest neighbors in each space (excluding self)
    nn_high_k = NearestNeighbors(n_neighbors=k + 1).fit(X_high)
    nn_low_k  = NearestNeighbors(n_neighbors=k + 1).fit(X_low)
    ind_high = nn_high_k.kneighbors(X_high, n_neighbors=k + 1, return_distance=False)[:, 1:]
    ind_low  = nn_low_k .kneighbors(X_low,  n_neighbors=k + 1, return_distance=False)[:, 1:]

    # Full ranking in the input space (exactly n neighbors, not n+1)
    nn_all_high = NearestNeighbors(
        n_neighbors=n,
        algorithm="brute",
        metric="euclidean"
    ).fit(X_high)
    ind_high_all = nn_all_high.kneighbors(
        X_high, n_neighbors=n, return_distance=False
    )

    # Build rank matrix
    ranks = np.zeros((n, n), dtype=int)
    arange_n = np.arange(n, dtype=int)
    for i in range(n):
        ranks[i, ind_high_all[i]] = arange_n

    # Compute trustworthiness
    t = 0.0
    for i in range(n):
        u_i = set(ind_low[i]) - set(ind_high[i])   # intrusions
        if u_i:
            t += np.sum(ranks[i, list(u_i)] - k)

    denom = n * k * (2 * n - 3 * k - 1)
    return float(1 - (2 * t) / denom) if denom > 0 else 1.0


def continuity(X_high, X_low, n_neighbors=10):
    """
    Safe implementation of Continuity.

    Similar structure to Trustworthiness but with roles of
    high / low dimensional spaces swapped in the ranking stage.

    Args:
        X_high      : high-dimensional data (reference)
        X_low       : low-dimensional embedding
        n_neighbors : local neighborhood size k

    Returns:
        continuity score in [0, 1]
    """
    import numpy as np
    from sklearn.neighbors import NearestNeighbors

    n = X_high.shape[0]

    # Safe local k
    k = max(1, min(n_neighbors, n - 2))

    # k-nearest neighbors in each space (excluding self)
    nn_high_k = NearestNeighbors(n_neighbors=k + 1).fit(X_high)
    nn_low_k  = NearestNeighbors(n_neighbors=k + 1).fit(X_low)
    ind_high = nn_high_k.kneighbors(X_high, n_neighbors=k + 1, return_distance=False)[:, 1:]
    ind_low  = nn_low_k .kneighbors(X_low,  n_neighbors=k + 1, return_distance=False)[:, 1:]

    # Full ranking in the latent space (exactly n neighbors)
    nn_all_low = NearestNeighbors(
        n_neighbors=n,
        algorithm="brute",
        metric="euclidean"
    ).fit(X_low)
    ind_low_all = nn_all_low.kneighbors(
        X_low, n_neighbors=n, return_distance=False
    )

    # Build rank matrix in latent space
    ranks = np.zeros((n, n), dtype=int)
    arange_n = np.arange(n, dtype=int)
    for i in range(n):
        ranks[i, ind_low_all[i]] = arange_n

    # Compute continuity
    c = 0.0
    for i in range(n):
        v_i = set(ind_high[i]) - set(ind_low[i])   # missing neighbors
        if v_i:
            c += np.sum(ranks[i, list(v_i)] - k)

    denom = n * k * (2 * n - 3 * k - 1)
    return float(1 - (2 * c) / denom) if denom > 0 else 1.0


def knn_jaccard(X_high, X_low, k=10):
    """
    Average Jaccard index between k-NN neighborhoods in the
    high-dimensional space and the embedding.

    Args:
        X_high : high-dimensional data (reference)
        X_low  : low-dimensional embedding
        k      : number of neighbors

    Returns:
        mean Jaccard index over all points
    """
    n = X_high.shape[0]
    k_safe = _clamp_k_for_nn(n, k, plus_one=True)
    nn_h = NearestNeighbors(n_neighbors=k_safe + 1).fit(X_high)
    nn_l = NearestNeighbors(n_neighbors=k_safe + 1).fit(X_low)
    ind_h = nn_h.kneighbors(return_distance=False)[:, 1:]
    ind_l = nn_l.kneighbors(return_distance=False)[:, 1:]
    jaccs = []
    for i in range(n):
        a, b = set(ind_h[i]), set(ind_l[i])
        inter = len(a & b)
        union = len(a | b)
        jaccs.append(inter / union if union else 1.0)
    return float(np.mean(jaccs)) if len(jaccs) else 0.0


def silhouette(Z, labels):
    """
    Wrapper around sklearn's silhouette_score.

    Returns NaN if there is only one cluster.
    """
    return float(silhouette_score(Z, labels)) if len(np.unique(labels)) > 1 else np.nan


def pairwise_dist(X):
    """
    Efficient pairwise Euclidean distance matrix.

    Uses the identity:
        ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x·y
    """
    G = np.sum(X ** 2, axis=1, keepdims=True)
    D2 = G + G.T - 2 * X.dot(X.T)
    D2[D2 < 0] = 0
    return np.sqrt(D2 + 1e-12)


def global_spearman_rho(D_high, D_low):
    """
    Spearman correlation between the upper-triangular entries
    of two distance matrices D_high and D_low.
    """
    iu = np.triu_indices_from(D_high, k=1)
    r, _ = spearmanr(D_high[iu], D_low[iu])
    return float(r)


def cpp_intercluster_spearman(X_high, X_low, labels):
    """
    Cluster-wise structure preservation (CPP):
    Spearman correlation between pairwise distances of cluster centroids
    in the high-dimensional space and in the embedding.

    Args:
        X_high : high-dimensional data (reference)
        X_low  : low-dimensional embedding
        labels : cluster labels (e.g., Leiden communities)

    Returns:
        scalar correlation coefficient (or NaN if < 2 clusters)
    """
    labs = np.asarray(labels)
    u = np.unique(labs)
    if len(u) < 2:
        return np.nan

    def centroids(X):
        return np.stack([X[labs == c].mean(axis=0) for c in u], axis=0)

    C_h = centroids(X_high)
    C_l = centroids(X_low)

    Dh = pairwise_dist(C_h)
    Dl = pairwise_dist(C_l)
    iu = np.triu_indices_from(Dh, k=1)
    r, _ = spearmanr(Dh[iu], Dl[iu])
    return float(r)


def topopres_pi(X, Z, n_bins=40, sigma=0.1, homology_dimensions=(0, 1)):
    """
    TopoPres-style score based on persistence images.

    Steps:
        1) Compute Vietoris-Rips persistence diagrams for X and Z.
        2) Map diagrams to persistence images (same encoder).
        3) Measure L2 distance between the resulting vectors.
        4) Convert distance to a similarity score in (0, 1]:
               score = 1 / (1 + ||v_X - v_Z||_2)

    Args:
        X, Z               : point clouds (N, d_x), (N, d_z)
        n_bins, sigma      : persistence image parameters
        homology_dimensions: list/tuple of homological dimensions to use
    """
    vr = VietorisRipsPersistence(
        homology_dimensions=list(homology_dimensions),
        metric="euclidean",
        collapse_edges=True,
        n_jobs=-1
    )
    pi = PersistenceImage(sigma=sigma, n_bins=n_bins)
    pcs_X = X[None, ...]
    pcs_Z = Z[None, ...]
    dgm_X = vr.fit_transform(pcs_X)
    dgm_Z = vr.fit_transform(pcs_Z)
    pi.fit(dgm_X)
    vX = pi.transform(dgm_X)[0].ravel()
    vZ = pi.transform(dgm_Z)[0].ravel()
    dist = np.linalg.norm(vX - vZ)
    return float(1.0 / (1.0 + dist))


def taes_score(Z, pseudotime, clusters):
    """
    TAES: Trajectory-Aware Embedding Score.

    Defined as:
        TAES = (Silhouette + Trajectory) / 2

    where:
        - Silhouette: silhouette score of Z with respect to clusters
        - Trajectory: mean absolute Spearman correlation between
                      embedding coordinates and pseudotime.

    Args:
        Z          : embedding of shape (N, d)
        pseudotime : 1D array of length N
        clusters   : cluster labels (N,)

    Returns:
        (taes, sil, traj)
    """
    s = silhouette(Z, clusters)
    traj_corrs = []
    for j in range(Z.shape[1]):
        r, _ = spearmanr(pseudotime, Z[:, j])
        traj_corrs.append(r)
    traj = np.nanmean(np.abs(traj_corrs))
    return float((s + traj) / 2.0), float(s), float(traj)

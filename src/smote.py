"""Custom SMOTE implementation using NumPy and scikit-learn NearestNeighbors."""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from src.config import RANDOM_SEED, SMOTE_K


def smote(
    X: np.ndarray,
    y: np.ndarray,
    k: int = SMOTE_K,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesise minority-class (label 1) samples along k-NN line segments.

    Parameters
    ----------
    X : np.ndarray
        Training feature matrix (scaled).
    y : np.ndarray
        Training binary target array (0/1).
    k : int
        Number of nearest minority neighbours (default 5).
    seed : int
        Random seed for reproducibility (default 42).
    """
    rng = np.random.default_rng(seed)
    X_min = X[y == 1]
    n_maj = int((y == 0).sum())
    n_min = int((y == 1).sum())
    n_new = n_maj - n_min

    if n_new <= 0:
        return X.copy(), y.copy()
    if len(X_min) <= 1:
        raise ValueError("SMOTE requires at least 2 minority-class samples.")

    effective_k = min(k, len(X_min) - 1)
    nn = NearestNeighbors(n_neighbors=effective_k + 1).fit(X_min)
    neighbour_indices = nn.kneighbors(X_min, return_distance=False)[:, 1:]

    base_idx = rng.integers(0, len(X_min), size=n_new)
    chosen_nb = neighbour_indices[base_idx, rng.integers(0, effective_k, size=n_new)]
    lam = rng.random((n_new, 1))

    synthetic = X_min[base_idx] + lam * (X_min[chosen_nb] - X_min[base_idx])
    X_balanced = np.vstack([X, synthetic])
    y_balanced = np.concatenate([y, np.ones(n_new, dtype=int)])
    return X_balanced, y_balanced


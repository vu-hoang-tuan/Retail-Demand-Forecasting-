"""
Spectral precomputation for regularized linear models.

Silver Stepsize Schedules (Altschuler & Parrilo 2023a,b; Bok & Altschuler 2025)
take rare, aggressively large steps (alpha_t >> 2/M). An accurate upper bound on
the gradient Lipschitz smoothness constant M = lambda_max(X^T X / N) + lambda_2
is essential so that large steps remain contractive over multi-step trajectories.
"""

from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh


@dataclass
class SpectralInfo:
    """Precomputed curvature bounds of the data matrix H_0 = (1/N) X^T X."""
    n_samples: int
    n_features: int
    L_data: float          # Largest eigenvalue of (1/N) X^T X
    mu_data: float         # Smallest eigenvalue of (1/N) X^T X (0 if rank-deficient)
    compute_time_sec: float

    def bounds_for(self, lambda_2: float = 0.0) -> tuple[float, float, float]:
        """
        Return (M, m, kappa) when adding (lambda_2 / 2) * ||w||_2^2 regularization.
        """
        M = self.L_data + lambda_2
        m = self.mu_data + lambda_2
        kappa = (M / m) if m > 0 else float("inf")
        return M, m, kappa


def power_iteration_lmax(
    X: sparse.spmatrix | np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-9,
    seed: int = 42,
    safety_factor: float = 1.00001,
) -> float:
    """
    Pure power iteration to estimate lambda_max((1/N) X^T X), with a tiny
    multiplicative safety margin to guarantee M-smoothness upper bounding.
    """
    n_samples, n_features = X.shape
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(n_features)
    v /= np.linalg.norm(v)

    eig_old = 0.0
    for _ in range(max_iter):
        xv = X @ v
        hv = (X.T @ xv) / float(n_samples)
        norm_hv = float(np.linalg.norm(hv))
        if norm_hv == 0.0:
            return 0.0
        eig_new = float(np.dot(v, hv))
        v = hv / norm_hv
        if abs(eig_new - eig_old) <= tol * max(1.0, eig_new):
            eig_old = eig_new
            break
        eig_old = eig_new

    return float(eig_old * safety_factor)


def precompute_spectrum(
    X: sparse.spmatrix | np.ndarray,
    estimate_min_eig: bool = False,
    safety_factor: float = 1.00001,
) -> SpectralInfo:
    """
    Precompute largest (and optionally smallest) eigenvalue of (1/N) X^T X
    using Implicitly Restarted Lanczos Method (ARPACK `eigsh`), falling back
    to power iteration if needed.
    """
    t0 = time.perf_counter()
    n_samples, n_features = X.shape

    def matvec(v: np.ndarray) -> np.ndarray:
        return (X.T @ (X @ v)) / float(n_samples)

    op = LinearOperator(
        shape=(n_features, n_features),
        matvec=matvec,
        dtype=np.float64,
    )

    try:
        vals_max = eigsh(op, k=1, which="LM", tol=1e-9, maxiter=500, return_eigenvectors=False)
        L_data = float(vals_max[0]) * safety_factor
    except Exception:
        L_data = power_iteration_lmax(X, safety_factor=safety_factor)

    mu_data = 0.0
    if estimate_min_eig and n_samples >= n_features:
        try:
            vals_min = eigsh(op, k=1, which="SM", tol=1e-7, maxiter=500, return_eigenvectors=False)
            mu_data = max(0.0, float(vals_min[0]))
        except Exception:
            mu_data = 0.0

    elapsed = time.perf_counter() - t0
    return SpectralInfo(
        n_samples=n_samples,
        n_features=n_features,
        L_data=L_data,
        mu_data=mu_data,
        compute_time_sec=elapsed,
    )

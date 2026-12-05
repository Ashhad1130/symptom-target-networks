"""Personalized VAR(1) estimation:  x_t = c + A x_{t-1} + e_t.

Convention (as in the assignment): ``A[i, j]`` is the effect of item ``j`` at
t-1 (the *predictor*, a column) on item ``i`` at t. Henry et al. (2022) write
x_t^T = x_{t-1}^T B, i.e. B = A^T; transpose before comparing with that paper.

Two estimators are provided:

- ``fit_ols``:   ordinary least squares, equation by equation.
- ``fit_lasso``: L1-penalized least squares per equation (the regression part of
  graphicalVAR), with the penalty chosen by the extended BIC (Chen & Chen, 2008).
  The intercept is not penalized; autoregressive effects are penalized like all
  others (graphicalVAR default).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln
from sklearn.linear_model import lasso_path


@dataclass
class VARFit:
    A: np.ndarray  # (p, p) lag-1 coefficients, A[i, j]: item j -> item i
    c: np.ndarray  # (p,) intercepts
    n: int  # number of lag-1 pairs used
    method: str
    alpha: np.ndarray | None = None  # selected lasso penalty per equation


def _check(X: np.ndarray, Y: np.ndarray) -> None:
    if X.shape != Y.shape or X.ndim != 2:
        raise ValueError(f"X and Y must be (n, p) arrays of equal shape, got {X.shape} and {Y.shape}")
    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError("X and Y must not contain missing values")


def fit_ols(X: np.ndarray, Y: np.ndarray) -> VARFit:
    """Equation-wise OLS. Requires n > p + 1."""
    _check(X, Y)
    n, p = X.shape
    if n <= p + 1:
        raise ValueError(f"OLS needs more pairs ({n}) than parameters per equation ({p + 1})")
    Z = np.column_stack([np.ones(n), X])
    B, *_ = np.linalg.lstsq(Z, Y, rcond=None)  # (p+1, p): column i = equation for item i
    return VARFit(A=B[1:].T.copy(), c=B[0].copy(), n=n, method="ols")


def _log_binom(p: int, k: np.ndarray) -> np.ndarray:
    return gammaln(p + 1) - gammaln(k + 1) - gammaln(p - k + 1)


def ebic(rss: np.ndarray, df: np.ndarray, n: int, p: int, gamma: float) -> np.ndarray:
    """Extended BIC of a Gaussian regression with ``df`` of ``p`` candidate predictors.

    EBIC = n log(RSS/n) + df log(n) + 2 gamma log C(p, df);  gamma = 0 gives the BIC.
    """
    return n * np.log(np.maximum(rss, 1e-12) / n) + df * np.log(n) + 2 * gamma * _log_binom(p, df)


def fit_lasso(X: np.ndarray, Y: np.ndarray, gamma: float = 0.5, n_alphas: int = 100) -> VARFit:
    """Equation-wise lasso; the penalty of each equation minimizes the EBIC."""
    _check(X, Y)
    n, p = X.shape
    x_mean, y_mean = X.mean(0), Y.mean(0)
    Xc, Yc = X - x_mean, Y - y_mean
    A = np.zeros((p, p))
    alphas = np.zeros(p)
    for i in range(p):
        alpha_grid, coefs, _ = lasso_path(Xc, Yc[:, i], n_alphas=n_alphas, eps=1e-3)
        rss = ((Yc[:, i, None] - Xc @ coefs) ** 2).sum(0)
        df = (np.abs(coefs) > 0).sum(0)
        best = int(np.argmin(ebic(rss, df, n, p, gamma)))
        A[i] = coefs[:, best]
        alphas[i] = alpha_grid[best]
    c = y_mean - A @ x_mean
    return VARFit(A=A, c=c, n=n, method=f"lasso-ebic({gamma})", alpha=alphas)


def fit_var(X: np.ndarray, Y: np.ndarray, estimator: str = "lasso", gamma: float = 0.5) -> VARFit:
    if estimator == "ols":
        return fit_ols(X, Y)
    if estimator == "lasso":
        return fit_lasso(X, Y, gamma=gamma)
    raise ValueError(f"unknown estimator {estimator!r}")


def simulate_var(A: np.ndarray, n: int, c: np.ndarray | None = None, noise_sd: float = 1.0,
                 burn_in: int = 200, rng: np.random.Generator | None = None) -> np.ndarray:
    """Simulate a stationary VAR(1) series of length n (used in tests and checks)."""
    rng = np.random.default_rng() if rng is None else rng
    p = A.shape[0]
    c = np.zeros(p) if c is None else c
    x = np.zeros(p)
    out = np.empty((n, p))
    for t in range(burn_in + n):
        x = c + A @ x + rng.normal(scale=noise_sd, size=p)
        if t >= burn_in:
            out[t - burn_in] = x
    return out

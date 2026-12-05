r"""Target-selection measures for a VAR(1) coefficient matrix A (column j = predictor j).

Graph theory
    EI_j  = \sum_{i != j} A_ij                       outgoing expected influence

Control theory (with A~ = A, or A~ = A / (1 + rho(A)))
    AC_j  = \sum_{k=0}^{K-1} || A~^k e_j ||^2          average controllability
    CIR_j = \sum_{k=1}^{K}   1^T A~^k e_j             cumulative impulse response

A~^k e_j is the state k steps after a unit impulse to item j, so AC sums the squared
size of the response (any change, also a worsening) and CIR sums its signed effect on
the total symptom level. The k = 1 term of CIR is 1^T A e_j = sum_i A_ij = A_jj + EI_j,
so for A~ = A:  EI_j = (first term of CIR_j) - A_jj.

For K = infinity (requires rho(A~) < 1):
    AC_j  = W_jj  with  W = A~^T W A~ + I   (controllability Gramian, discrete Lyapunov eq.)
    CIR_j = 1^T [ (I - A~)^{-1} - I ] e_j
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_lyapunov


def spectral_radius(A: np.ndarray) -> float:
    """Largest absolute eigenvalue rho(A); the VAR is stable (stationary) iff rho(A) < 1."""
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def normalize(A: np.ndarray, kind: str = "none") -> np.ndarray:
    """A~ = A ("none") or A / (1 + rho(A)) ("rho"), as in brain-network control studies."""
    if kind == "none":
        return A
    if kind == "rho":
        return A / (1.0 + spectral_radius(A))
    raise ValueError(f"unknown normalization {kind!r}")


def expected_influence(A: np.ndarray) -> np.ndarray:
    """EI_j = sum over rows i != j of A_ij (outgoing, excludes the self-loop)."""
    return A.sum(axis=0) - np.diag(A)


def average_controllability(A: np.ndarray, K: float = 10) -> np.ndarray:
    """AC_j = sum_{k=0}^{K-1} ||A^k e_j||^2; K may be np.inf (Gramian)."""
    p = A.shape[0]
    if np.isinf(K):
        if spectral_radius(A) >= 1:
            return np.full(p, np.nan)
        W = solve_discrete_lyapunov(A.T, np.eye(p))  # W = A^T W A + I
        return np.diag(W).copy()
    K = _as_int(K)
    out, M = np.zeros(p), np.eye(p)
    for _ in range(K):
        out += (M**2).sum(axis=0)  # squared norm of each column of A^k
        M = A @ M
    return out


def cumulative_impulse_response(A: np.ndarray, K: float = 10) -> np.ndarray:
    """CIR_j = sum_{k=1}^{K} 1^T A^k e_j; K may be np.inf (requires rho(A) < 1)."""
    p = A.shape[0]
    if np.isinf(K):
        if spectral_radius(A) >= 1:
            return np.full(p, np.nan)
        return (np.linalg.inv(np.eye(p) - A) - np.eye(p)).sum(axis=0)
    K = _as_int(K)
    out, M = np.zeros(p), A.copy()
    for _ in range(K):
        out += M.sum(axis=0)
        M = A @ M
    return out


def compute_measures(A: np.ndarray, K: float = 10, normalization: str = "none") -> dict[str, np.ndarray]:
    """EI on the raw A (it is only used for ranking, which scaling does not change);
    AC and CIR on A~ = normalize(A)."""
    At = normalize(A, normalization)
    return {
        "EI": expected_influence(A),
        "AC": average_controllability(At, K),
        "CIR": cumulative_impulse_response(At, K),
    }


def _as_int(K: float) -> int:
    if K < 1 or int(K) != K:
        raise ValueError(f"K must be a positive integer or np.inf, got {K}")
    return int(K)

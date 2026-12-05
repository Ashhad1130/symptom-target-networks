"""Target-selection measures for a VAR(1) coefficient matrix A.

- EI_j  = sum_{i != j} A_ij                      (expected influence, outgoing)
- AC_j  = sum_{k=0}^{K-1} ||A~^k e_j||^2         (average controllability)
- CIR_j = sum_{k=1}^{K} 1^T A~^k e_j             (cumulative impulse response)
with A~ = A or A / (1 + rho(A)), where rho(A) is the spectral radius.
"""

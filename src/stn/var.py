"""Personalized VAR(1) estimation: x_t = c + A x_{t-1} + e_t.

Convention: A[i, j] is the effect of item j (predictor, column) on item i at the
next assessment. Henry et al. (2022) use the transpose, so transpose when comparing.
"""

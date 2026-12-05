"""Reliability ceiling: how reliable can the rankings be, given only estimation noise?

For each included person, a VAR(1) is fitted to all lag-1 pairs (both halves), giving
A_full and the residual covariance S. Two independent halves with the person's numbers
of pairs are simulated from this *stable, identical* network, re-estimated with the
main estimator, and compared with the same metrics as in the empirical analysis.
Like the real halves, each simulated half is z-scored with its own mean and SD before
estimation (if the analysis standardizes), so the ceiling includes that noise too:

- split-half reliability (tau between the simulated halves) -> what reliability to
  expect if the person's network did not change at all (ceiling under stability)
- recovery (tau between a half's estimate and the generating A_full) -> how well a
  measure's ranking can be recovered from one half

The simulated series are continuous (no night breaks); with lag-1 pairs and a stable
VAR this only changes how the first prompt of a day is distributed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis import kendall_tau, top_match
from .config import MEASURES, AnalysisSpec
from .data import design_matrices
from .measures import compute_measures, spectral_radius
from .var import fit_var


def _simulate(A: np.ndarray, c: np.ndarray, L: np.ndarray, n_pairs: int, rng: np.random.Generator,
              standardize: bool, burn_in: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """n_pairs lag-1 pairs (X = x_{t-1}, Y = x_t) from x_t = c + A x_{t-1} + L z_t."""
    p = A.shape[0]
    noise = rng.standard_normal((burn_in + n_pairs + 1, p)) @ L.T
    x = np.zeros(p)
    out = np.empty((n_pairs + 1, p))
    for t, e in enumerate(noise):
        x = c + A @ x + e
        if t >= burn_in:
            out[t - burn_in] = x
    if standardize:  # as in data.build_pairs: z-score the half's observations
        out = (out - out.mean(axis=0)) / out.std(axis=0, ddof=1)
    return out[:-1], out[1:]


def reliability_ceiling(pairs: pd.DataFrame, persons: pd.DataFrame, items: dict[str, list[str]],
                        spec: AnalysisSpec, n_rep: int = 100) -> pd.DataFrame:
    """Mean simulated reliability / recovery / agreement per person (tidy long format)."""
    rng = np.random.default_rng(spec.seed)
    by_person = dict(tuple(pairs.groupby("person", sort=False)))
    rows = []
    for _, p in persons[persons["included"]].iterrows():
        g = by_person[p["person"]]
        its = items[p["dataset"]]
        X, Y = design_matrices(g, its)
        full = fit_var(X, Y, spec.estimator, spec.ebic_gamma)
        if spectral_radius(full.A) >= 1:
            continue
        resid = Y - (full.c + X @ full.A.T)
        L = np.linalg.cholesky(np.cov(resid.T) + 1e-9 * np.eye(len(its)))
        truth = compute_measures(full.A, spec.K, spec.normalization)
        n1, n2 = int(p["n_pairs_h1"]), int(p["n_pairs_h2"])
        acc: dict[tuple[str, str], list[float]] = {}
        for _ in range(n_rep):
            m = []
            for n in (n1, n2):
                Xs, Ys = _simulate(full.A, full.c, L, n, rng, spec.standardize)
                m.append(compute_measures(fit_var(Xs, Ys, spec.estimator, spec.ebic_gamma).A, spec.K, spec.normalization))
            for k in MEASURES:
                acc.setdefault(("reliability", k), []).append(kendall_tau(m[0][k], m[1][k]))
                acc.setdefault(("top_stable", k), []).append(top_match(m[0][k], m[1][k]))
                acc.setdefault(("recovery", k), []).append(np.nanmean([kendall_tau(mi[k], truth[k]) for mi in m]))
        for (metric, k), v in acc.items():
            rows.append(dict(dataset=p["dataset"], person=p["person"], n_items=len(its),
                             n_pairs=int(p["n_pairs"]), metric=metric, a=k, b=k, value=float(np.nanmean(v))))
        for k_a, k_b in [("EI", "AC"), ("EI", "CIR"), ("AC", "CIR")]:
            rows.append(dict(dataset=p["dataset"], person=p["person"], n_items=len(its), n_pairs=int(p["n_pairs"]),
                             metric="agreement_true", a=k_a, b=k_b, value=kendall_tau(truth[k_a], truth[k_b])))
    return pd.DataFrame(rows)

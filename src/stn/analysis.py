"""Per-person comparison of the measures between and within the two halves.

All rankings are descending: rank 1 = the item with the largest value = the
candidate treatment target. Ties (frequent with sparse lasso networks) are handled
explicitly, with one definition throughout: two values are tied if they differ by at
most ``RTOL * max(1, max |x|)`` (removes floating-point noise, scale-aware).

- Kendall's tau-b corrects for ties; it is undefined (NaN) if a ranking is constant.
- "Same top item" is scored as the probability that the two measures pick the same
  item when ties for the top are broken at random:  |T1 & T2| / (|T1| |T2|),
  with T = set of items tied for the maximum. Chance level for random rankings is 1/n.
- The rank of an item in another ranking is its average rank among ties, reported
  as a normalized rank (rank - 1) / (n - 1): 0 = top, 1 = bottom, 0.5 = chance.

tau-b is computed directly from the pairwise signs (no p-value), which is exact and
about 5x faster than ``scipy.stats.kendalltau`` for 5-6 items (checked in the tests).
"""

from __future__ import annotations

import itertools
from functools import cache

import numpy as np

from .config import MEASURES

RTOL = 1e-10  # relative tolerance for ties


def _tol(x: np.ndarray) -> float:
    return RTOL * max(1.0, float(np.abs(x).max()))


@cache
def _pair_index(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(n, 1)


def _pair_signs(x: np.ndarray) -> np.ndarray:
    """sign(x_i - x_j) over all pairs i < j, with differences within tolerance set to 0."""
    i, j = _pair_index(len(x))
    d = x[i] - x[j]
    return np.where(np.abs(d) <= _tol(x), 0.0, np.sign(d))


def _finite(*xs: np.ndarray) -> bool:
    return all(np.isfinite(x).all() for x in xs)


def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    """Kendall's tau-b; NaN if either ranking is constant or contains non-finite values."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not _finite(x, y):
        return np.nan
    sx, sy = _pair_signs(x), _pair_signs(y)
    den = np.sqrt((sx * sx).sum() * (sy * sy).sum())
    return float((sx * sy).sum() / den) if den > 0 else np.nan


def top_set(x: np.ndarray) -> np.ndarray:
    """Indices of the items tied for the maximum."""
    x = np.asarray(x, float)
    return np.flatnonzero(x >= x.max() - _tol(x))


def descending_ranks(x: np.ndarray) -> np.ndarray:
    """Rank 1 = largest; tied items get their average rank."""
    x = np.asarray(x, float)
    d = x[None, :] - x[:, None]  # d[i, j] = x_j - x_i
    tol = _tol(x)
    higher = (d > tol).sum(axis=1)
    tied_others = (np.abs(d) <= tol).sum(axis=1) - 1
    return 1 + higher + tied_others / 2


def top_match(x: np.ndarray, y: np.ndarray) -> float:
    """Probability that x and y select the same top item under random tie-breaking."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not _finite(x, y):
        return np.nan
    tx, ty = top_set(x), top_set(y)
    return len(np.intersect1d(tx, ty)) / (len(tx) * len(ty))


def normalized_rank_of_top(selector: np.ndarray, criterion: np.ndarray) -> float:
    """Normalized rank, under ``criterion``, of the item chosen by ``selector``.

    With ties for the top of ``selector``, the result is averaged over the tied items
    (= expectation under random tie-breaking).
    """
    selector, criterion = np.asarray(selector, float), np.asarray(criterion, float)
    if not _finite(selector, criterion):
        return np.nan
    n = len(criterion)
    ranks = descending_ranks(criterion)
    return float(np.mean((ranks[top_set(selector)] - 1) / (n - 1)))


def person_metrics(m1: dict[str, np.ndarray], m2: dict[str, np.ndarray]) -> list[dict]:
    """All comparison metrics for one person.

    Args:
        m1, m2: measures (EI, AC, CIR -> array over items) in half 1 and half 2.

    Returns tidy rows with keys: metric, a, b, direction, value.
      - agreement:   within a half, tau(a, b);           direction = "h1" / "h2"
      - top_match:   within a half, same top item;       direction = "h1" / "h2"
      - reliability: tau(a in h1, a in h2);              direction = "h1-h2"
      - top_stable:  same top item of a in h1 and h2;    direction = "h1-h2"
      - cv_rank:     normalized rank under b in the other half of the item chosen by a;
                     direction = "h1->h2" / "h2->h1"
    """
    rows: list[dict] = []
    halves = {"h1": m1, "h2": m2}
    for a, b in itertools.combinations(MEASURES, 2):
        for h, m in halves.items():
            rows.append(dict(metric="agreement", a=a, b=b, direction=h, value=kendall_tau(m[a], m[b])))
            rows.append(dict(metric="top_match", a=a, b=b, direction=h, value=top_match(m[a], m[b])))
    for a in MEASURES:
        rows.append(dict(metric="reliability", a=a, b=a, direction="h1-h2", value=kendall_tau(m1[a], m2[a])))
        rows.append(dict(metric="top_stable", a=a, b=a, direction="h1-h2", value=top_match(m1[a], m2[a])))
    for (d, train, test), a, b in itertools.product(
        [("h1->h2", m1, m2), ("h2->h1", m2, m1)], MEASURES, MEASURES
    ):
        rows.append(dict(metric="cv_rank", a=a, b=b, direction=d, value=normalized_rank_of_top(train[a], test[b])))
    return rows


def chance_level(metric: str, n_items: int) -> float:
    """Expected value of a metric for two independent random rankings of n items."""
    return {"agreement": 0.0, "reliability": 0.0, "recovery": 0.0, "agreement_true": 0.0,
            "top_match": 1 / n_items, "top_stable": 1 / n_items, "cv_rank": 0.5}[metric]

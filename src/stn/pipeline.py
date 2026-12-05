"""End-to-end analysis for one AnalysisSpec: data -> networks -> measures -> metrics.

Network estimation is separated from the computation of measures so that the
robustness analysis can reuse fitted networks for several horizons K and
normalizations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import analysis, measures
from .config import DATASETS, AnalysisSpec
from .data import build_pairs, design_matrices, item_labels, load_raw, resolve_items
from .var import VARFit, fit_var

log = logging.getLogger(__name__)


@dataclass
class Networks:
    spec: AnalysisSpec
    persons: pd.DataFrame  # bookkeeping, one row per person (all persons, incl. excluded)
    items: dict[str, list[str]]  # dataset -> item labels
    pairs: pd.DataFrame  # lag-1 pairs of all persons that passed the data checks
    fits: dict[tuple[str, int], VARFit] = field(default_factory=dict)  # (person, half) -> fit


@dataclass
class Results:
    spec: AnalysisSpec
    persons: pd.DataFrame
    networks: pd.DataFrame  # long: dataset, person, half, to, from, weight
    measures: pd.DataFrame  # long: dataset, person, half, item, measure, value
    metrics: pd.DataFrame  # long: dataset, person, n_items, n_pairs, metric, a, b, direction, value


def fit_networks(spec: AnalysisSpec, raw: dict[str, pd.DataFrame] | None = None) -> Networks:
    persons_all, pairs_all, items, fits = [], [], {}, {}
    for did in spec.datasets:
        ds = resolve_items(DATASETS[did], spec)
        items[did] = item_labels(ds)
        pairs, persons = build_pairs(ds, spec, raw=None if raw is None else raw.get(did))
        persons_all.append(persons)
        pairs_all.append(pairs)
        if pairs.empty:
            continue
        for (pid, half), g in pairs.groupby(["person", "half"], sort=False):
            X, Y = design_matrices(g, items[did])
            fits[(pid, half)] = fit_var(X, Y, spec.estimator, spec.ebic_gamma)
    persons = pd.concat(persons_all, ignore_index=True)
    for h in (1, 2):
        persons[f"rho_h{h}"] = [measures.spectral_radius(fits[(p, h)].A) if (p, h) in fits else np.nan
                                for p in persons["person"]]
    pairs = pd.concat([p for p in pairs_all if not p.empty], ignore_index=True)
    return Networks(spec=spec, persons=persons, items=items, pairs=pairs, fits=fits)


def evaluate(nets: Networks, K: float | None = None, normalization: str | None = None,
             exclude_nonstationary: bool | None = None) -> Results:
    spec = nets.spec
    K = spec.K if K is None else K
    normalization = spec.normalization if normalization is None else normalization
    exclude_nonstationary = spec.exclude_nonstationary if exclude_nonstationary is None else exclude_nonstationary

    persons = nets.persons.copy()
    nonstat = (persons[["rho_h1", "rho_h2"]] >= 1).any(axis=1)
    if exclude_nonstationary:
        persons.loc[(persons["reason"] == "") & nonstat, "reason"] = "non-stationary estimate (rho >= 1)"
    persons["included"] = persons["reason"] == ""

    net_rows, meas_rows, metric_rows = [], [], []
    for _, p in persons[persons["included"]].iterrows():
        did, pid, its = p["dataset"], p["person"], nets.items[p["dataset"]]
        m = {}
        for h in (1, 2):
            A = nets.fits[(pid, h)].A
            m[h] = measures.compute_measures(A, K=K, normalization=normalization)
            for i, to in enumerate(its):
                for j, frm in enumerate(its):
                    net_rows.append((did, pid, h, to, frm, A[i, j]))
            for name, vals in m[h].items():
                meas_rows.extend((did, pid, h, it, name, v) for it, v in zip(its, vals, strict=True))
        n_pairs = int(p["n_pairs_h1"] + p["n_pairs_h2"])
        for r in analysis.person_metrics(m[1], m[2]):
            metric_rows.append(dict(dataset=did, person=pid, n_items=len(its), n_pairs=n_pairs, **r))

    return Results(
        spec=spec,
        persons=persons,
        networks=pd.DataFrame(net_rows, columns=["dataset", "person", "half", "to", "from", "weight"]),
        measures=pd.DataFrame(meas_rows, columns=["dataset", "person", "half", "item", "measure", "value"]),
        metrics=pd.DataFrame(metric_rows),
    )


def run(spec: AnalysisSpec, raw: dict[str, pd.DataFrame] | None = None) -> Results:
    return evaluate(fit_networks(spec, raw))


def load_all_raw(spec: AnalysisSpec) -> dict[str, pd.DataFrame]:
    """Load raw tables once (they are reused by every robustness variant)."""
    return {did: load_raw(DATASETS[did]) for did in spec.datasets}

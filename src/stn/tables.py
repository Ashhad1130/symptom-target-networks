"""Descriptive tables: dataset description and exclusion flow."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATASETS, AnalysisSpec
from .data import resolve_items


def _med_iqr(x: pd.Series) -> str:
    q = x.quantile([0.25, 0.5, 0.75]).to_numpy()
    return f"{q[1]:.0f} [{q[0]:.0f}-{q[2]:.0f}]"


def dataset_description(persons: pd.DataFrame, spec: AnalysisSpec) -> pd.DataFrame:
    rows = []
    for did in spec.datasets:
        ds = resolve_items(DATASETS[did], spec)
        p = persons[persons["dataset"] == did]
        inc = p[p["included"]]
        items = ", ".join(f"{i} (r)" if i in ds.reverse else i for i in ds.items)
        rows.append({
            "dataset": did,
            "label": ds.label,
            "sample": ds.sample,
            "sampling scheme": ds.sampling,
            "items": items,
            "scale": f"{ds.scale[0]:g}-{ds.scale[1]:g}",
            "consecutive rule": ds.consecutive,
            "persons in file": len(p),
            "persons analysed": len(inc),
            "observations analysed": int(inc["n_complete"].sum()),
            "lag-1 pairs analysed": int(inc["n_pairs"].sum()),
            "complete assessments per person, median [IQR]": _med_iqr(inc["n_complete"]),
            "days per person, median [IQR]": _med_iqr(inc["n_days"]),
            "pairs per person, median [IQR]": _med_iqr(inc["n_pairs"]),
            "pairs per half, median [IQR]": _med_iqr(pd.concat([inc["n_pairs_h1"], inc["n_pairs_h2"]])),
        })
    return pd.DataFrame(rows)


def exclusion_flow(persons: pd.DataFrame) -> pd.DataFrame:
    """Number of persons remaining after each exclusion step, per dataset."""
    reason = persons["reason"].fillna("")
    step = np.select(
        [reason.eq("too few pairs"), reason.str.startswith("near-constant"), reason.str.startswith("non-stationary")],
        ["1 too few consecutive pairs", "2 near-constant item", "3 non-stationary estimate"],
        default="included",
    )
    t = pd.crosstab(persons["dataset"], step)
    for c in ["1 too few consecutive pairs", "2 near-constant item", "3 non-stationary estimate", "included"]:
        if c not in t:
            t[c] = 0
    t.insert(0, "persons in file", t.sum(axis=1))
    return t.reset_index()

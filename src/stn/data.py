"""Load openESM datasets and turn them into within-day lag-1 pairs per person and half.

Pipeline for one dataset:

1. ``load_raw``           download (pinned version) via the ``openesm`` package
2. ``tidy``               select + reverse-code items, order rows in time
3. ``mark_consecutive``   flag rows whose previous row is the directly preceding prompt
4. ``build_pairs``        split each person's series at a day boundary into two halves
                          with (nearly) equal numbers of pairs, standardize within half,
                          apply exclusion rules, and return lag-1 pairs
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import METADATA_VERSION, PROCESSED_DIR, AnalysisSpec, DatasetSpec

log = logging.getLogger(__name__)

ID, DAY, ORDER = "person", "day", "order"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_raw(spec: DatasetSpec, cache: bool = True) -> pd.DataFrame:
    """Return the raw time-series table of a dataset as a pandas DataFrame.

    A parquet copy is kept in ``data/processed`` so later runs work offline.
    """
    path = PROCESSED_DIR / f"raw_{spec.id}_v{spec.version}_meta{METADATA_VERSION}.parquet"
    if cache and path.exists():
        return pd.read_parquet(path)
    import openesm  # imported lazily: only needed for the first download

    ds = openesm.get_dataset(spec.id, version=spec.version, metadata_version=METADATA_VERSION, quiet=True)
    raw = ds.data.to_pandas()
    path.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(path, index=False)
    return raw


# ---------------------------------------------------------------------------
# Tidying and consecutive assessments
# ---------------------------------------------------------------------------
def item_labels(spec: DatasetSpec) -> list[str]:
    """Item names as used in the analysis; reverse-coded items get the suffix '_r'."""
    return [f"{it}_r" if it in spec.reverse else it for it in spec.items]


def tidy(raw: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    """Select items, reverse-code positive items and sort each person's rows in time.

    Returns one row per recorded prompt with columns
    ``person, day, order, complete, <items>`` (+ ``time`` / ``counter`` if available).
    Rows whose selected items are all missing are kept for the "timestamp" and
    "counter" rules (they are recorded but missed prompts and break consecutiveness)
    and dropped for "row_order" (in 0071 they are the evening survey, which has no
    affect items). Rows without a counter value cannot be placed in time and are
    dropped under the "counter" rule.
    """
    lo, hi = spec.scale
    out = pd.DataFrame({ID: spec.id + "_" + raw["id"].astype(str), DAY: raw["day"].astype(int)})
    for it, lab in zip(spec.items, item_labels(spec), strict=True):
        x = pd.to_numeric(raw[it], errors="coerce").astype(float)
        out[lab] = (lo + hi - x) if it in spec.reverse else x

    items = item_labels(spec)
    if spec.consecutive == "timestamp":
        out["time"] = pd.to_datetime(raw[spec.time_col], utc=True)
        out = out.sort_values([ID, "time"], kind="mergesort")
    elif spec.consecutive == "counter":
        counter = pd.to_numeric(raw[spec.counter_col], errors="coerce")
        if counter.isna().any():
            log.warning("%s: %d rows without a counter value dropped", spec.id, int(counter.isna().sum()))
        out = out[counter.notna()].assign(counter=counter[counter.notna()].astype(int))
        out = out.sort_values([ID, "counter"], kind="mergesort")
    else:  # row_order: the file is ordered in time within person and day
        out["_row"] = np.arange(len(out))
        out = out[out[items].notna().any(axis=1)]
        out = out.sort_values([ID, DAY, "_row"], kind="mergesort").drop(columns="_row")

    out["complete"] = out[items].notna().all(axis=1)
    out[ORDER] = out.groupby(ID).cumcount()
    return out.reset_index(drop=True)


def mark_consecutive(df: pd.DataFrame, spec: DatasetSpec, complete_days_only: bool = False) -> pd.Series:
    """Boolean Series: True if a row and the row before it form a valid lag-1 pair.

    A valid pair requires the same person, the same day, both rows complete, and
    that no prompt was missed in between:

    - "timestamp": the previous *recorded* prompt (missed prompts are recorded as
      empty rows) and a time gap <= ``max_gap_hours`` (guards against unrecorded misses).
    - "counter":   the prompt counter increases by exactly 1.
    - "row_order": the previous recorded row; missed prompts are not recorded, so a
      pair can span a missed prompt. ``complete_days_only`` removes this ambiguity.
    """
    prev = df.groupby(ID).shift(1)
    ok = (prev[DAY] == df[DAY]) & df["complete"] & prev["complete"].eq(True)
    if spec.consecutive == "timestamp":
        gap_h = (df["time"] - prev["time"]).dt.total_seconds() / 3600
        ok &= gap_h <= spec.max_gap_hours
    elif spec.consecutive == "counter":
        ok &= (df["counter"] - prev["counter"]) == 1
    if complete_days_only:
        n_complete = df.groupby([ID, DAY])["complete"].transform("sum")
        ok &= n_complete >= spec.beeps_per_day
    return ok.fillna(False).astype(bool)


# ---------------------------------------------------------------------------
# Halves, standardization, exclusions
# ---------------------------------------------------------------------------
def split_day(pairs_per_day: pd.Series) -> int:
    """Last day of the first half: the day boundary that best balances the pair counts."""
    cum = pairs_per_day.sort_index().cumsum()
    total = cum.iloc[-1]
    return int(cum.index[np.argmin(np.abs(cum.to_numpy() - total / 2))])


def _near_constant(x: pd.DataFrame, max_mode_share: float) -> list[str]:
    bad = []
    for c in x.columns:
        s = x[c].dropna()
        if s.std(ddof=1) == 0 or s.value_counts(normalize=True).iloc[0] > max_mode_share:
            bad.append(c)
    return bad


def build_pairs(spec: DatasetSpec, analysis: AnalysisSpec, raw: pd.DataFrame | None = None
                ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lag-1 pairs for all included persons plus a per-person bookkeeping table.

    Returns:
        pairs: columns ``dataset, person, half, day, <item>_lag..., <item>...``
        persons: one row per person with counts, split day and the exclusion reason
            (empty string if included).
    """
    spec = resolve_items(spec, analysis)
    items = item_labels(spec)
    raw = load_raw(spec) if raw is None else raw
    df = tidy(raw, spec)
    df["lag1"] = mark_consecutive(df, spec, analysis.complete_days_only)

    pair_rows, person_rows = [], []
    for pid, g in df.groupby(ID, sort=False):
        info = dict(dataset=spec.id, person=pid, n_prompts=len(g), n_complete=int(g["complete"].sum()),
                    n_days=g.loc[g["complete"], DAY].nunique(), n_pairs=int(g["lag1"].sum()),
                    n_pairs_h1=0, n_pairs_h2=0, split_day=np.nan, reason="")
        if info["n_pairs"] < 2 * analysis.min_pairs_per_half:
            info["reason"] = "too few pairs"
            person_rows.append(info)
            continue

        last_day_h1 = split_day(g.groupby(DAY)["lag1"].sum())
        info["split_day"] = last_day_h1
        halves = {1: g[g[DAY] <= last_day_h1].copy(), 2: g[g[DAY] > last_day_h1].copy()}
        info["n_pairs_h1"] = int(halves[1]["lag1"].sum())
        info["n_pairs_h2"] = int(halves[2]["lag1"].sum())
        if min(info["n_pairs_h1"], info["n_pairs_h2"]) < analysis.min_pairs_per_half:
            info["reason"] = "too few pairs"
            person_rows.append(info)
            continue

        bad = [b for h in halves.values() for b in _near_constant(h.loc[h["complete"], items], analysis.max_mode_share)]
        if bad:
            info["reason"] = "near-constant item: " + ",".join(sorted(set(bad)))
            person_rows.append(info)
            continue

        for half, h in halves.items():
            if analysis.standardize:
                comp = h.loc[h["complete"], items]
                h[items] = (h[items] - comp.mean()) / comp.std(ddof=1)
            lagged = h.groupby(ID)[items].shift(1)  # previous row within this half
            sel = h["lag1"].to_numpy()
            block = pd.DataFrame({"dataset": spec.id, "person": pid, "half": half, "day": h.loc[sel, DAY].to_numpy()})
            for it in items:
                block[f"{it}_lag"] = lagged.loc[sel, it].to_numpy()
            for it in items:
                block[it] = h.loc[sel, it].to_numpy()
            pair_rows.append(block)
        person_rows.append(info)

    pairs = pd.concat(pair_rows, ignore_index=True) if pair_rows else pd.DataFrame()
    persons = pd.DataFrame(person_rows)
    persons["n_items"] = len(items)
    log.info("%s: %d/%d persons included", spec.id, (persons["reason"] == "").sum(), len(persons))
    return pairs, persons


def resolve_items(spec: DatasetSpec, analysis: AnalysisSpec) -> DatasetSpec:
    """Apply the item-set choices of an analysis (alternative set, leave-one-item-out)."""
    if analysis.item_set == "alt" and spec.alt_items is not None:
        reverse = spec.alt_reverse if spec.alt_reverse else tuple(r for r in spec.reverse if r in spec.alt_items)
        spec = spec.with_items(spec.alt_items, reverse)
    if analysis.drop_item is not None and analysis.drop_item in spec.items:
        spec = spec.with_items(tuple(i for i in spec.items if i != analysis.drop_item), spec.reverse)
    return spec


def design_matrices(pairs: pd.DataFrame, items: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(X_lag, Y) arrays of shape (n_pairs, n_items) for one person-half."""
    return pairs[[f"{it}_lag" for it in items]].to_numpy(float), pairs[items].to_numpy(float)

"""End-to-end test of the whole pipeline on a synthetic dataset (no download).

Persons are simulated from a known, stable VAR(1) in which item "a" drives the others
strongly, so EI, AC and CIR should all pick "a" in both halves of long series.
"""

import numpy as np
import pandas as pd
import pytest

from stn import pipeline
from stn.config import AnalysisSpec, DatasetSpec
from stn.simulation import reliability_ceiling
from stn.stats import add_contrasts, person_level, pooled_models, summarize_by_dataset, summarize_by_direction

ITEMS = ("a", "b", "c", "d", "pos")
A_TRUE = np.array([[0.3, 0.0, 0.0, 0.0, 0.0],
                   [0.4, 0.2, 0.0, 0.0, 0.0],
                   [0.4, 0.0, 0.2, 0.0, 0.0],
                   [0.4, 0.0, 0.0, 0.2, 0.0],
                   [0.4, 0.0, 0.0, 0.0, 0.2]])  # column 0 ("a") predicts everything


def _raw(n_persons: int, n_days: int, beeps: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_persons):
        x = np.zeros(len(ITEMS))
        counter = 0
        for day in range(1, n_days + 1):
            for _ in range(beeps):
                x = A_TRUE @ x + rng.normal(size=len(ITEMS))
                counter += 1
                if rng.random() < 0.1:  # missed prompt: not recorded, the counter still advances
                    continue
                vals = 50 + 10 * x
                vals[-1] = 100 - vals[-1]  # "pos" is a positive item, reverse-coded in the analysis
                rows.append(dict(id=f"p{p}", day=day, counter=counter, **dict(zip(ITEMS, vals, strict=True))))
    return pd.DataFrame(rows)


@pytest.fixture
def synthetic(monkeypatch):
    spec = DatasetSpec(id="9999", version="0", label="synthetic", sample="", sampling="", items=ITEMS,
                       reverse=("pos",), scale=(0, 100), consecutive="counter", counter_col="counter",
                       beeps_per_day=8)
    monkeypatch.setitem(pipeline.DATASETS, "9999", spec)
    raw = pd.concat([_raw(6, 40, 8, seed=1), _raw(1, 3, 8, seed=2).assign(id="short")], ignore_index=True)
    analysis = AnalysisSpec(name="test", datasets=("9999",), n_boot=200)
    return analysis, {"9999": raw}


def test_pipeline_end_to_end(synthetic):
    analysis, raw = synthetic
    nets = pipeline.fit_networks(analysis, raw)
    res = pipeline.evaluate(nets)

    persons = res.persons.set_index("person")
    assert persons.loc["9999_short", "reason"] == "too few pairs"
    assert persons["included"].sum() == 6
    assert set(nets.items["9999"]) == {"a", "b", "c", "d", "pos_r"}

    # the known driver "a" is the top item for every measure, person and half
    top = (res.measures.sort_values("value").groupby(["person", "half", "measure"])["item"].last())
    assert (top == "a").mean() > 0.9

    pl = add_contrasts(person_level(res.metrics))
    assert pl.groupby(["metric", "a", "b"])["person"].nunique().eq(6).all()
    rel = pl[pl.metric == "reliability"]["value"]
    assert rel.mean() > 0.3  # long series from one fixed network: rankings are reliable

    summary = summarize_by_dataset(pl, n_boot=analysis.n_boot, seed=0)
    assert (summary["ci_low"] <= summary["median"] + 1e-12).all()
    assert (summary["median"] <= summary["ci_high"] + 1e-12).all()

    by_dir = summarize_by_direction(res.metrics)
    assert set(by_dir.loc[by_dir.metric == "cv_rank", "direction"]) == {"h1->h2", "h2->h1"}

    pooled = pooled_models(pl)  # one dataset: intercept df floored at 1, no crash
    assert pooled["intercept"].notna().all()

    sim = reliability_ceiling(nets.pairs, res.persons, nets.items, analysis, n_rep=3)
    assert set(sim["metric"]) == {"reliability", "top_stable", "recovery", "agreement_true"}
    assert sim["person"].nunique() == 6

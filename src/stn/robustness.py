"""Robustness analyses: vary one analysis choice at a time relative to the main analysis.

Families of variants
    horizon        K in {2, 3, 5, 10 (main), 20, inf}
    normalization  A~ = A / (1 + rho(A)) (persons with rho >= 1 are then kept)
    estimator      lasso with EBIC (gamma = 0.5, graphicalVAR default) and BIC (gamma = 0)
    items          alternative item sets (0033, 0034, 0071 incl. 'angry')
    min pairs      25 and 35 lag-1 pairs per half (main: 30)
    consecutive    only days on which every prompt was answered
    scaling        raw item scores instead of within-person z-scores

The number of items is studied separately with leave-one-item-out subsets
(``item_count_effect``): each person's metrics with all six items are compared with
the average over the six five-item subsets (paired, within person).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .analysis import chance_level
from .config import DATASETS, K_GRID, MAIN, AnalysisSpec
from .data import item_labels, resolve_items
from .pipeline import Results, evaluate, fit_networks
from .stats import add_contrasts, mixed_model, person_level, summarize_by_dataset

log = logging.getLogger(__name__)


def _summ(res: Results, family: str, variant: str, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    pl = add_contrasts(person_level(res.metrics))
    s = summarize_by_dataset(pl, n_boot=n_boot, seed=seed).assign(family=family, variant=variant)
    pooled = []
    for (metric, a, b), g in pl.groupby(["metric", "a", "b"]):
        r = mixed_model(g.assign(y=g["value"] - g["chance"]), predictors=False)
        pooled.append(dict(family=family, variant=variant, metric=metric, a=a, b=b, n=r["n"],
                           estimate=r["intercept"], ci_low=r["intercept_low"], ci_high=r["intercept_high"]))
    return s, pd.DataFrame(pooled)


def run_variants(raw: dict[str, pd.DataFrame], base: AnalysisSpec = MAIN, n_boot: int | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (per-dataset summaries, pooled estimates, persons included per variant)."""
    n_boot = base.n_boot if n_boot is None else n_boot
    summaries, pooled, counts = [], [], []

    def add(res: Results, family: str, variant: str) -> None:
        s, p = _summ(res, family, variant, n_boot, base.seed)
        summaries.append(s)
        pooled.append(p)
        c = res.persons.groupby("dataset")["included"].sum().rename("n_included").reset_index()
        counts.append(c.assign(family=family, variant=variant))
        log.info("%-14s %-28s included: %s", family, variant, dict(zip(c["dataset"], c["n_included"], strict=True)))

    main_nets = fit_networks(base, raw)
    for K in K_GRID:
        add(evaluate(main_nets, K=K), "horizon", f"K={'inf' if np.isinf(K) else int(K)}" + (" (main)" if K == base.K else ""))
    add(evaluate(main_nets, normalization="rho", exclude_nonstationary=False), "normalization", "A/(1+rho), K=10")
    add(evaluate(main_nets, K=np.inf, normalization="rho", exclude_nonstationary=False), "normalization", "A/(1+rho), K=inf")

    for name, spec in [
        ("estimator", base.variant("lasso EBIC (gamma=0.5)", estimator="lasso", ebic_gamma=0.5)),
        ("estimator", base.variant("lasso BIC (gamma=0)", estimator="lasso", ebic_gamma=0.0)),
        ("items", base.variant("alternative item set", item_set="alt")),
        ("min pairs", base.variant("min 25 pairs/half", min_pairs_per_half=25)),
        ("min pairs", base.variant("min 35 pairs/half", min_pairs_per_half=35)),
        ("consecutive", base.variant("complete days only", complete_days_only=True)),
        ("scaling", base.variant("raw scores (no z-scoring)", standardize=False)),
    ]:
        add(evaluate(fit_networks(spec, raw)), name, spec.name)

    return pd.concat(summaries, ignore_index=True), pd.concat(pooled, ignore_index=True), pd.concat(counts, ignore_index=True)


def item_count_effect(raw: dict[str, pd.DataFrame], base: AnalysisSpec = MAIN, n_boot: int | None = None
                      ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Within-person effect of using 6 instead of 5 items (leave-one-item-out).

    A person enters only if included with all 6 items *and* in every one of the 6
    five-item subsets, so the 5-item value is always the mean over the same 6 subsets.
    For 0071 the six-item set is the alternative set (main set + 'angry').
    Returns (person-level paired differences, per-dataset summary, pooled estimates).
    """
    n_boot = base.n_boot if n_boot is None else n_boot
    diffs = []
    for did in base.datasets:
        six = base.variant(f"{did} 6 items", datasets=(did,), item_set="alt" if did == "0071" else "main")
        ds6 = resolve_items(DATASETS[did], six)
        if len(ds6.items) != 6:
            continue
        pl6 = person_level(evaluate(fit_networks(six, raw)).metrics)
        loo = []
        for it in ds6.items:
            spec5 = six.variant(f"{did} without {it}", drop_item=it)
            loo.append(person_level(evaluate(fit_networks(spec5, raw)).metrics).assign(dropped=it))
        loo = pd.concat(loo)
        n_subsets = loo.groupby("person")["dropped"].nunique()
        complete = n_subsets.index[n_subsets == len(ds6.items)]
        loo = loo[loo["person"].isin(complete)]
        pl5 = loo.groupby(["dataset", "person", "metric", "a", "b"], as_index=False)["value"].mean()
        m = pl6.merge(pl5, on=["dataset", "person", "metric", "a", "b"], suffixes=("_6", "_5"))
        # compare excess over chance, because chance levels differ between 5 and 6 items
        m["value"] = (m["value_6"] - m["chance"]) - (m["value_5"] - [chance_level(x, 5) for x in m["metric"]])
        diffs.append(m.assign(chance=0.0))
        log.info("item count: %s done (%d persons; %d dropped: not included in all 5-item subsets)",
                 did, m["person"].nunique(), int((n_subsets < len(ds6.items)).sum()))
    d = pd.concat(diffs, ignore_index=True)
    summary = summarize_by_dataset(d, n_boot=n_boot, seed=base.seed)
    pooled = []
    for (metric, a, b), g in d.groupby(["metric", "a", "b"]):
        r = mixed_model(g.assign(y=g["value"]), predictors=False)
        pooled.append(dict(metric=metric, a=a, b=b, n=r["n"], estimate=r["intercept"],
                           ci_low=r["intercept_low"], ci_high=r["intercept_high"]))
    return d, summary, pd.DataFrame(pooled)


def describe_item_sets(base: AnalysisSpec = MAIN) -> pd.DataFrame:
    rows = []
    for did in base.datasets:
        for set_name in ("main", "alt"):
            ds = resolve_items(DATASETS[did], base.variant(set_name, item_set=set_name))
            rows.append(dict(dataset=did, item_set=set_name, items=", ".join(item_labels(ds))))
    return pd.DataFrame(rows)

"""All figures from the saved tables (run 01-03 first). Outputs to results/figures/."""

from __future__ import annotations

import logging

import pandas as pd

from stn import plots
from stn.config import DATASETS, MAIN, TABLES_DIR
from stn.data import item_labels, resolve_items


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    plots.setup_style()
    T = TABLES_DIR
    persons = pd.read_csv(T / "main" / "persons.csv")
    networks = pd.read_csv(T / "main" / "networks.csv")
    measures = pd.read_csv(T / "main" / "measures.csv")
    summary = pd.read_csv(T / "main" / "summary_by_dataset.csv", dtype={"dataset": str})
    pooled = pd.read_csv(T / "main" / "pooled_models.csv")
    ceiling = pd.read_csv(T / "simulation" / "ceiling_by_dataset.csv", dtype={"dataset": str})
    var_pooled = pd.read_csv(T / "robustness" / "variants_pooled.csv")
    items_pooled = pd.read_csv(T / "robustness" / "item_count_pooled.csv")
    items = {d: item_labels(resolve_items(DATASETS[d], MAIN)) for d in MAIN.datasets}
    for df in (persons, networks, measures):
        df["dataset"] = df["dataset"].astype(str).str.zfill(4)

    # Example persons: the included person with the most lag-1 pairs in each clinical dataset
    inc = persons[persons["included"]]
    examples = [inc[inc.dataset == d].sort_values("n_pairs").iloc[-1]["person"] for d in ("0033", "0034")]

    figs = {
        "fig1_data_overview": plots.fig_data_overview(persons, MAIN.min_pairs_per_half),
        "fig2_example_networks": plots.fig_example_networks(networks, measures, examples, items),
        "fig3_impulse_response": plots.fig_impulse_response(networks, examples[0], 1, items["0033"], K=int(MAIN.K)),
        "fig4_agreement": plots.fig_agreement(summary, pooled),
        "fig5_reliability": plots.fig_reliability(summary, pooled, ceiling),
        "fig6_cross_validation": plots.fig_cross_validation(summary, pooled),
        "fig7_forest_hypotheses": plots.fig_forest(summary, pooled),
        "fig8_robustness": plots.fig_robustness(var_pooled),
        "fig9_horizon": plots.fig_horizon(var_pooled),
        "fig10_predictors": plots.fig_predictors(pooled, items_pooled),
    }
    for name, fig in figs.items():
        plots.save(fig, name)
        logging.info("saved %s", name)


if __name__ == "__main__":
    main()

"""Simulation: split-half reliability expected from estimation noise alone (stable networks).
Outputs to results/tables/simulation/."""

from __future__ import annotations

import logging

from stn.analysis import chance_level
from stn.config import MAIN, TABLES_DIR
from stn.pipeline import evaluate, fit_networks, load_all_raw
from stn.simulation import reliability_ceiling
from stn.stats import summarize_by_dataset


def main(n_rep: int = 100) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = TABLES_DIR / "simulation"
    out.mkdir(parents=True, exist_ok=True)
    nets = fit_networks(MAIN, load_all_raw(MAIN))
    res = evaluate(nets)
    sim = reliability_ceiling(nets.pairs, res.persons, nets.items, MAIN, n_rep=n_rep)
    sim["chance"] = [chance_level(m, n) for m, n in zip(sim["metric"], sim["n_items"], strict=True)]
    sim.to_csv(out / "ceiling_person_level.csv", index=False)
    summarize_by_dataset(sim, n_boot=MAIN.n_boot, seed=MAIN.seed).to_csv(out / "ceiling_by_dataset.csv", index=False)
    logging.info("wrote tables to %s", out)


if __name__ == "__main__":
    main()

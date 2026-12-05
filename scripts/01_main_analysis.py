"""Main analysis: data -> personalized VAR(1) networks -> EI/AC/CIR -> agreement,
reliability, cross-validation -> per-dataset summaries and pooled mixed models.

Outputs (results/tables/):
    dataset_description.csv, exclusion_flow.csv
    main/{persons, networks, measures, metrics, person_level, summary_by_dataset,
          summary_by_direction, pooled_models}.csv
"""

from __future__ import annotations

import logging

from stn.config import MAIN, TABLES_DIR
from stn.pipeline import load_all_raw, run
from stn.stats import add_contrasts, person_level, pooled_models, summarize_by_dataset, summarize_by_direction
from stn.tables import dataset_description, exclusion_flow


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    spec = MAIN
    res = run(spec, load_all_raw(spec))

    out = TABLES_DIR / spec.name
    out.mkdir(parents=True, exist_ok=True)
    dataset_description(res.persons, spec).to_csv(TABLES_DIR / "dataset_description.csv", index=False)
    exclusion_flow(res.persons).to_csv(TABLES_DIR / "exclusion_flow.csv", index=False)

    pl = add_contrasts(person_level(res.metrics))
    summary = summarize_by_dataset(pl, n_boot=spec.n_boot, seed=spec.seed)
    pooled = pooled_models(pl)
    for name, df in dict(persons=res.persons, networks=res.networks, measures=res.measures,
                         metrics=res.metrics, person_level=pl, summary_by_dataset=summary,
                         summary_by_direction=summarize_by_direction(res.metrics), pooled_models=pooled).items():
        df.to_csv(out / f"{name}.csv", index=False)
    logging.info("wrote tables to %s", out)


if __name__ == "__main__":
    main()

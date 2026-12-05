"""Robustness analyses (one choice varied at a time) and the within-person effect of
the number of items. Outputs to results/tables/robustness/."""

from __future__ import annotations

import logging

from stn.config import MAIN, TABLES_DIR
from stn.pipeline import load_all_raw
from stn.robustness import describe_item_sets, item_count_effect, run_variants


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    out = TABLES_DIR / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    raw = load_all_raw(MAIN)

    summary, pooled, counts = run_variants(raw)
    summary.to_csv(out / "variants_by_dataset.csv", index=False)
    pooled.to_csv(out / "variants_pooled.csv", index=False)
    counts.to_csv(out / "variants_n_included.csv", index=False)

    diffs, s_items, p_items = item_count_effect(raw)
    diffs.to_csv(out / "item_count_person_diffs.csv", index=False)
    s_items.to_csv(out / "item_count_by_dataset.csv", index=False)
    p_items.to_csv(out / "item_count_pooled.csv", index=False)
    describe_item_sets().to_csv(out / "item_sets.csv", index=False)
    logging.info("wrote tables to %s", out)


if __name__ == "__main__":
    main()

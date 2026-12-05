"""Central configuration: dataset specifications and analysis settings.

Every analysis decision lives here so that the path from data to results is
traceable. The reasoning behind each choice is documented in docs/DECISIONS.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

# openESM catalogue version used for all downloads (pinned for reproducibility)
METADATA_VERSION = "2.0.1"

ConsecutiveRule = Literal["timestamp", "counter", "row_order"]


# ---------------------------------------------------------------------------
# Dataset specifications
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetSpec:
    """How one openESM dataset is read and turned into lag-1 pairs.

    Attributes:
        id: openESM dataset id.
        version: pinned dataset version on Zenodo.
        label: short label used in tables and figures.
        sample: one-line sample description.
        sampling: sampling scheme as reported in the openESM catalogue.
        items: selected items (all pointing towards symptoms after reverse-coding).
        reverse: subset of ``items`` that are positive and are reverse-coded.
        scale: (min, max) of the response scale, used for reverse-coding.
        alt_items / alt_reverse: alternative item set for the robustness analysis.
        consecutive: how consecutive assessments are identified (see data.py).
        time_col: time stamp column (rule "timestamp").
        counter_col: prompt counter column (rule "counter").
        max_gap_hours: maximum gap between two consecutive prompts (rule "timestamp").
        beeps_per_day: number of prompts per day that contain the selected items.
    """

    id: str
    version: str
    label: str
    sample: str
    sampling: str
    items: tuple[str, ...]
    reverse: tuple[str, ...]
    scale: tuple[float, float]
    consecutive: ConsecutiveRule
    beeps_per_day: int
    alt_items: tuple[str, ...] | None = None
    alt_reverse: tuple[str, ...] = ()
    time_col: str | None = None
    counter_col: str | None = None
    max_gap_hours: float | None = None

    def with_items(self, items: tuple[str, ...], reverse: tuple[str, ...]) -> DatasetSpec:
        return replace(self, items=tuple(items), reverse=tuple(r for r in reverse if r in items))


DATASETS: dict[str, DatasetSpec] = {
    "0033": DatasetSpec(
        id="0033",
        version="1.0.0",
        label="0033 MDD/GAD",
        sample="Outpatients with MDD and/or GAD (Fisher et al., 2017)",
        sampling="4x/day fixed schedule",
        # DSM-5 core symptoms of MDD (down, anhedonia, hopeless) and GAD (worried, restless, irritable)
        items=("down", "anhedonia", "hopeless", "worried", "restless", "irritable"),
        reverse=(),
        alt_items=("guilty", "fatigue", "difficulty_concentrating", "afraid", "muscle_tension", "rumination"),
        scale=(0, 100),
        consecutive="timestamp",
        time_col="start",
        max_gap_hours=6.0,
        beeps_per_day=4,
    ),
    "0034": DatasetSpec(
        id="0034",
        version="1.0.0",
        label="0034 PTSD",
        sample="Adults with PTSD (Reeves & Fisher, 2020)",
        sampling="4x/day fixed schedule",
        # one or two symptoms from each DSM-5 PTSD cluster: B intrusion, C avoidance,
        # D negative cognitions/mood, E arousal
        items=("intrusions", "upset", "avoidance", "neg_thoughts_self", "distant", "hypervigilant"),
        reverse=(),
        alt_items=("physical_reactions", "avoid_places", "anhedonia", "guilty", "startled",
                   "difficulty_concentrating"),
        scale=(0, 100),
        consecutive="timestamp",
        time_col="creation_date",
        max_gap_hours=6.0,
        beeps_per_day=4,
    ),
    "0032": DatasetSpec(
        id="0032",
        version="2.0.0",
        label="0032 Adults (emotion reg.)",
        sample="Community adults, emotion-regulation study (Grommisch et al., 2020)",
        sampling="9x/day semi-fixed intervals, 21 days",
        items=("sad", "stressed", "angry", "happy", "relaxed", "confident"),
        reverse=("happy", "relaxed", "confident"),
        scale=(0, 100),
        consecutive="counter",
        counter_col="counter",
        beeps_per_day=9,
    ),
    "0071": DatasetSpec(
        id="0071",
        version="2.0.0",
        label="0071 Adults (CoCo)",
        sample="Adults from the general population, CoCo project (Scharbert et al.)",
        sampling="4 random affect surveys/day (9am-6pm) + evening survey, 28 days",
        # 'angry' is left out of the main set: 52.4% of its non-missing ratings sit at the
        # scale minimum, and it is near-constant (> 90% identical) for 70 of the 185 persons
        # with enough pairs (37.8%), who would be excluded (see docs/DECISIONS.md 1.4)
        items=("anxious", "sad", "happy", "excited", "relaxed"),
        reverse=("happy", "excited", "relaxed"),
        alt_items=("angry", "anxious", "sad", "happy", "excited", "relaxed"),
        alt_reverse=("happy", "excited", "relaxed"),
        scale=(1, 6),
        consecutive="row_order",
        beeps_per_day=4,
    ),
}

DEFAULT_DATASETS: tuple[str, ...] = ("0033", "0034", "0032", "0071")


# ---------------------------------------------------------------------------
# Analysis specification
# ---------------------------------------------------------------------------
Estimator = Literal["lasso", "ols"]
Normalization = Literal["none", "rho"]


@dataclass(frozen=True)
class AnalysisSpec:
    """All tunable analysis choices. The default instance is the main analysis."""

    name: str = "main"
    # --- data preparation
    min_pairs_per_half: int = 30
    standardize: bool = True  # z-score each item within person and half
    max_mode_share: float = 0.90  # item counts as near-constant if one value covers > 90%
    complete_days_only: bool = False  # only use days on which every prompt was answered
    item_set: Literal["main", "alt"] = "main"
    drop_item: str | None = None  # leave-one-item-out robustness
    # --- VAR estimation (OLS: every person-half gets a complete ranking; see docs/DECISIONS.md)
    estimator: Estimator = "ols"
    ebic_gamma: float = 0.5  # only used when estimator == "lasso" (graphicalVAR default)
    # --- control-theoretic measures
    normalization: Normalization = "none"
    K: float = 10  # horizon; np.inf for the closed-form infinite horizon
    exclude_nonstationary: bool = True  # drop persons with rho(A) >= 1 in either half
    # --- summaries
    n_boot: int = 5000
    seed: int = 20270124
    datasets: tuple[str, ...] = field(default=DEFAULT_DATASETS)

    def variant(self, name: str, **changes) -> AnalysisSpec:
        return replace(self, name=name, **changes)


MAIN = AnalysisSpec()

# Horizons used in the robustness analysis (K=1 makes AC constant, so it starts at 2)
K_GRID: tuple[float, ...] = (2, 3, 5, 10, 20, np.inf)
MEASURES: tuple[str, ...] = ("EI", "AC", "CIR")

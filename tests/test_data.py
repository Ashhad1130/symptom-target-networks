import numpy as np
import pandas as pd

from stn.config import AnalysisSpec, DatasetSpec
from stn.data import build_pairs, mark_consecutive, split_day, tidy

ITEMS = ("a", "b", "pos")


def _spec(rule: str, **kw) -> DatasetSpec:
    return DatasetSpec(id="9999", version="0", label="test", sample="", sampling="", items=ITEMS,
                       reverse=("pos",), scale=(0, 100), consecutive=rule, beeps_per_day=4, **kw)


def _raw_timestamp() -> pd.DataFrame:
    # day 1: 4 prompts, the third one missed (recorded empty); day 2: 4 prompts but a 9 h gap
    t = ["2020-01-01 08:00", "2020-01-01 12:00", "2020-01-01 16:00", "2020-01-01 20:00",
         "2020-01-02 08:00", "2020-01-02 17:00", "2020-01-02 20:00", "2020-01-02 22:00"]
    vals = [[10, 20, 90], [11, 21, 80], [np.nan] * 3, [13, 23, 70],
            [14, 24, 60], [15, 25, 50], [16, 26, 40], [17, 27, 30]]
    df = pd.DataFrame(vals, columns=list(ITEMS))
    df.insert(0, "start", t)
    df.insert(0, "day", [1, 1, 1, 1, 2, 2, 2, 2])
    df.insert(0, "id", "p1")
    return df


def test_reverse_coding():
    df = tidy(_raw_timestamp(), _spec("timestamp", time_col="start", max_gap_hours=6))
    assert "pos_r" in df and df["pos_r"].iloc[0] == 10  # 100 - 90


def test_timestamp_rule_breaks_at_missed_prompts_and_long_gaps():
    spec = _spec("timestamp", time_col="start", max_gap_hours=6)
    df = tidy(_raw_timestamp(), spec)
    ok = mark_consecutive(df, spec).tolist()
    # row 1 pairs with row 0; row 3 follows a missed prompt; row 4 starts a day;
    # row 5 follows a 9 h gap; rows 6 and 7 are fine
    assert ok == [False, True, False, False, False, False, True, True]


def test_counter_rule_and_day_boundaries():
    raw = pd.DataFrame({"id": 1, "day": [1, 1, 1, 2, 2], "counter": [1, 2, 4, 5, 6],
                        "a": 1.0, "b": 2.0, "pos": 3.0})
    spec = _spec("counter", counter_col="counter")
    ok = mark_consecutive(tidy(raw, spec), spec).tolist()
    assert ok == [False, True, False, False, True]


def test_complete_days_only():
    raw = pd.DataFrame({"id": 1, "day": [1, 1, 1, 1, 2, 2, 2], "a": 1.0, "b": 2.0, "pos": 3.0})
    spec = _spec("row_order")
    df = tidy(raw, spec)
    assert mark_consecutive(df, spec).sum() == 5
    assert mark_consecutive(df, spec, complete_days_only=True).sum() == 3  # day 2 has only 3 of 4 prompts


def test_split_day_balances_pairs():
    assert split_day(pd.Series({1: 3, 2: 3, 3: 3, 4: 3})) == 2
    assert split_day(pd.Series({1: 10, 2: 1, 3: 1, 4: 1})) == 1


def test_build_pairs_standardizes_within_half_and_keeps_pairs_within_day():
    rng = np.random.default_rng(0)
    days = np.repeat(np.arange(1, 21), 4)
    raw = pd.DataFrame({"id": 7, "day": days, "a": rng.normal(50, 10, 80), "b": rng.normal(50, 10, 80),
                        "pos": rng.normal(50, 10, 80)})
    spec = _spec("row_order")
    pairs, persons = build_pairs(spec, AnalysisSpec(min_pairs_per_half=20), raw=raw)
    assert persons["reason"].iloc[0] == ""
    assert persons["n_pairs"].iloc[0] == 20 * 3
    assert set(pairs["half"]) == {1, 2}
    assert pairs.groupby("half").size().tolist() == [30, 30]
    # lagged values are the previous prompt of the same day
    h1 = pairs[pairs["half"] == 1]
    np.testing.assert_allclose(h1["a_lag"].iloc[1:3].to_numpy(), h1["a"].iloc[0:2].to_numpy())


def test_build_pairs_excludes_short_and_constant_series():
    days = np.repeat(np.arange(1, 21), 4)
    raw = pd.DataFrame({"id": [1] * 80, "day": days, "a": 5.0, "b": np.arange(80.0), "pos": np.arange(80.0) % 7})
    _, persons = build_pairs(_spec("row_order"), AnalysisSpec(min_pairs_per_half=20), raw=raw)
    assert persons["reason"].iloc[0].startswith("near-constant item: a")
    _, persons = build_pairs(_spec("row_order"), AnalysisSpec(min_pairs_per_half=40), raw=raw)
    assert persons["reason"].iloc[0] == "too few pairs"


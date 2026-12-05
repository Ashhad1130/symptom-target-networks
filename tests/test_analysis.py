import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata

from stn.analysis import descending_ranks, kendall_tau, normalized_rank_of_top, person_metrics, top_match


def test_kendall_tau_basic_and_constant():
    assert kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert np.isnan(kendall_tau([0, 0, 0, 0], [1, 2, 3, 4]))


def test_top_match_with_ties_is_probability_under_random_tie_breaking():
    assert top_match([3, 1, 2], [5, 0, 1]) == 1.0
    assert top_match([3, 1, 2], [0, 5, 1]) == 0.0
    assert top_match([1, 1, 0], [1, 0, 0]) == 0.5  # x ties items 0 and 1, y picks 0
    assert top_match([0, 0, 0, 0], [0, 0, 0, 0]) == 0.25  # all tied = chance 1/n


def test_kendall_tau_b_equals_scipy_with_and_without_ties():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        n = int(rng.integers(3, 9))
        x = rng.integers(0, 3, n).astype(float) if rng.random() < 0.5 else rng.normal(size=n)
        y = rng.integers(0, 3, n).astype(float) if rng.random() < 0.5 else rng.normal(size=n)
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            continue
        assert abs(kendall_tau(x, y) - kendalltau(x, y, variant="b").statistic) < 1e-12


def test_descending_ranks_equal_scipy_average_ranks():
    rng = np.random.default_rng(1)
    for _ in range(500):
        x = rng.integers(0, 4, int(rng.integers(2, 8))).astype(float)
        np.testing.assert_array_equal(descending_ranks(x), rankdata(-x, method="average"))


def test_tiny_numerical_differences_count_as_ties():
    assert top_match([1.0, 1.0 + 1e-14, 0.0], [1.0, 0.0, 0.0]) == 0.5
    # values straddling a rounding boundary are still tied (absolute grids fail here)
    a = 3.5e-10
    assert np.isnan(kendall_tau([a - 1e-17, a + 1e-17], [1.0, 2.0]))
    # the tolerance is relative: large values tie when they agree to ~1e-10
    assert top_match([1e8, 1e8 * (1 + 1e-13), 0.0], [1.0, 0.0, 0.0]) == 0.5
    assert top_match([1e8, 1e8 + 1.0, 0.0], [1.0, 0.0, 0.0]) == 0.0


def test_normalized_rank_of_top():
    crit = np.array([0.9, 0.5, 0.1, 0.3])
    assert normalized_rank_of_top(np.array([1, 0, 0, 0]), crit) == 0.0  # picks crit's top
    assert normalized_rank_of_top(np.array([0, 0, 1, 0]), crit) == 1.0  # picks crit's bottom
    assert normalized_rank_of_top(np.array([1, 1, 0, 0]), crit) == 1 / 6  # tie: mean of ranks 1 and 2


def test_person_metrics_identical_halves():
    m = {"EI": np.array([3.0, 1, 2]), "AC": np.array([3.0, 1, 2]), "CIR": np.array([1.0, 3, 2])}
    df = pd.DataFrame(person_metrics(m, m))
    rel = df[df.metric == "reliability"].set_index("a")["value"]
    assert (rel == 1.0).all()
    cv = df[(df.metric == "cv_rank") & (df.a == "EI") & (df.b == "AC")]["value"]
    assert (cv == 0.0).all()
    assert set(df["metric"]) == {"agreement", "top_match", "reliability", "top_stable", "cv_rank"}
    assert len(df[df.metric == "cv_rank"]) == 2 * 9  # two directions x 3 selectors x 3 criteria

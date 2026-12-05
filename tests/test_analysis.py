import numpy as np
import pandas as pd

from stn.analysis import kendall_tau, normalized_rank_of_top, person_metrics, top_match


def test_kendall_tau_basic_and_constant():
    assert kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert np.isnan(kendall_tau([0, 0, 0, 0], [1, 2, 3, 4]))


def test_top_match_with_ties_is_probability_under_random_tie_breaking():
    assert top_match([3, 1, 2], [5, 0, 1]) == 1.0
    assert top_match([3, 1, 2], [0, 5, 1]) == 0.0
    assert top_match([1, 1, 0], [1, 0, 0]) == 0.5  # x ties items 0 and 1, y picks 0
    assert top_match([0, 0, 0, 0], [0, 0, 0, 0]) == 0.25  # all tied = chance 1/n


def test_tiny_numerical_differences_count_as_ties():
    assert top_match([1.0, 1.0 + 1e-14, 0.0], [1.0, 0.0, 0.0]) == 0.5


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

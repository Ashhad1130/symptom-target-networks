import numpy as np
import pytest

from stn.measures import (
    average_controllability,
    compute_measures,
    cumulative_impulse_response,
    expected_influence,
    normalize,
    spectral_radius,
)


@pytest.fixture
def A():
    rng = np.random.default_rng(0)
    M = rng.normal(scale=0.2, size=(6, 6))
    return M / (1.2 * spectral_radius(M)) * 0.8  # stable, rho = 0.8 / 1.2


def test_column_is_predictor():
    A = np.zeros((3, 3))
    A[1, 0] = 0.5  # item 0 predicts item 1
    assert expected_influence(A).tolist() == [0.5, 0.0, 0.0]


def test_ei_is_first_cir_term_without_self_loop(A):
    # CIR with K = 1 is 1^T A e_j = A_jj + EI_j
    np.testing.assert_allclose(cumulative_impulse_response(A, K=1) - np.diag(A), expected_influence(A))


def test_ac_k1_is_constant_and_k2_adds_squared_column_norms(A):
    np.testing.assert_allclose(average_controllability(A, K=1), np.ones(6))
    np.testing.assert_allclose(average_controllability(A, K=2), 1 + (A**2).sum(axis=0))


def test_infinite_horizon_matches_long_sums(A):
    np.testing.assert_allclose(average_controllability(A, np.inf), average_controllability(A, 400), rtol=1e-8)
    np.testing.assert_allclose(cumulative_impulse_response(A, np.inf), cumulative_impulse_response(A, 400), rtol=1e-8)


def test_definitions_against_explicit_matrix_powers(A):
    K = 5
    e = np.eye(6)
    ac = [sum(np.linalg.norm(np.linalg.matrix_power(A, k) @ e[:, j]) ** 2 for k in range(K)) for j in range(6)]
    cir = [sum(np.ones(6) @ np.linalg.matrix_power(A, k) @ e[:, j] for k in range(1, K + 1)) for j in range(6)]
    np.testing.assert_allclose(average_controllability(A, K), ac)
    np.testing.assert_allclose(cumulative_impulse_response(A, K), cir)


def test_normalization_makes_any_matrix_stable():
    A = np.array([[1.2, 0.3], [0.1, 0.9]])
    assert spectral_radius(A) >= 1
    assert spectral_radius(normalize(A, "rho")) < 1
    assert np.isnan(average_controllability(A, np.inf)).all()


def test_ei_ranking_unaffected_by_normalization(A):
    m0, m1 = compute_measures(A, normalization="none"), compute_measures(A, normalization="rho")
    np.testing.assert_allclose(m0["EI"], m1["EI"])


def test_invalid_horizon(A):
    with pytest.raises(ValueError):
        average_controllability(A, K=0)
    with pytest.raises(ValueError):
        cumulative_impulse_response(A, K=2.5)

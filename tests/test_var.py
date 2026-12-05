import numpy as np
import pytest

from stn.var import fit_lasso, fit_ols, fit_var, simulate_var


@pytest.fixture
def true_A():
    A = np.diag([0.4, 0.3, 0.2, 0.3])
    A[1, 0] = 0.3  # item 0 -> item 1
    A[3, 2] = -0.25  # item 2 -> item 3
    return A


def test_ols_recovers_coefficients_and_orientation(true_A):
    x = simulate_var(true_A, n=20000, c=np.array([1.0, 0, 0, -1]), rng=np.random.default_rng(1))
    fit = fit_ols(x[:-1], x[1:])
    np.testing.assert_allclose(fit.A, true_A, atol=0.03)
    assert fit.A[1, 0] > 0.25 and abs(fit.A[0, 1]) < 0.05  # rows = outcomes, columns = predictors


def test_lasso_recovers_support_on_long_series(true_A):
    x = simulate_var(true_A, n=5000, rng=np.random.default_rng(2))
    fit = fit_lasso(x[:-1], x[1:], gamma=0.5)
    assert ((np.abs(fit.A) > 0) == (true_A != 0)).mean() > 0.9


def test_lasso_is_sparse_without_dynamics():
    rng = np.random.default_rng(3)
    X, Y = rng.normal(size=(40, 5)), rng.normal(size=(40, 5))  # no dynamics at all
    fit = fit_lasso(X, Y, gamma=0.5)
    assert (np.abs(fit.A) > 0).mean() < 0.3


def test_ols_needs_enough_pairs():
    with pytest.raises(ValueError):
        fit_ols(np.zeros((5, 5)), np.zeros((5, 5)))


def test_unknown_estimator():
    with pytest.raises(ValueError):
        fit_var(np.zeros((10, 2)), np.zeros((10, 2)), estimator="ridge")

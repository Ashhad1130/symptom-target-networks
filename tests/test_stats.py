import numpy as np
import pandas as pd
import pytest

from stn.stats import RandomInterceptREML, bootstrap, bootstrap_median, hd_median, mixed_model, tau_to_z, z_to_tau


def test_reml_balanced_one_way_anova_closed_form():
    rng = np.random.default_rng(0)
    G, m = 6, 50
    g = np.repeat(np.arange(G), m)
    y = 1.0 + rng.normal(scale=0.7, size=G)[g] + rng.normal(size=G * m)
    fit = RandomInterceptREML(y, np.ones((G * m, 1)), g).fit()
    means = np.array([y[g == k].mean() for k in range(G)])
    msw = sum(((y[g == k] - means[k]) ** 2).sum() for k in range(G)) / (G * (m - 1))
    msb = m * means.var(ddof=1)
    tau2 = max(0.0, (msb - msw) / m)
    np.testing.assert_allclose(fit["beta"][0], y.mean(), rtol=1e-8)
    np.testing.assert_allclose(fit["tau2"], tau2, rtol=1e-3)
    np.testing.assert_allclose(fit["se"][0], np.sqrt(msb / (G * m)), rtol=1e-3)


def test_reml_equals_ols_without_group_differences():
    rng = np.random.default_rng(1)
    n = 400
    g = rng.integers(0, 4, n)
    x = rng.normal(size=n)
    y = 0.5 * x + rng.normal(size=n)
    X = np.column_stack([np.ones(n), x])
    fit = RandomInterceptREML(y, X, g).fit()
    beta_ols = np.linalg.lstsq(X, y, rcond=None)[0]
    if fit["tau2"] == 0:
        np.testing.assert_allclose(fit["beta"], beta_ols, rtol=1e-10)
    else:
        np.testing.assert_allclose(fit["beta"], beta_ols, atol=0.02)


def test_mixed_model_output_keys():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"dataset": np.repeat(list("abcd"), 30), "n_pairs": rng.integers(60, 160, 120),
                       "n_items": 6, "y": rng.normal(0.2, 0.3, 120)})
    r = mixed_model(df, predictors=True)
    assert {"intercept", "intercept_low", "intercept_high", "log_pairs_c", "tau2_dataset"} <= set(r)
    assert "items_c" not in r  # number of items is never a between-dataset predictor
    assert r["intercept_df"] == 3


def test_log_pairs_slope_is_within_dataset():
    rng = np.random.default_rng(3)
    centers = np.array([40, 60, 80, 100])
    df = pd.DataFrame({"dataset": np.repeat(list("abcd"), 50), "n_items": 6,
                       "n_pairs": (np.repeat(centers, 50) * rng.uniform(0.7, 1.3, 200)).round()})
    log_n = np.log(df["n_pairs"])
    within = log_n - log_n.groupby(df["dataset"]).transform("mean")
    # within-dataset slope 0.5; dataset means run the other way (-2 per unit log n)
    df["y"] = 0.5 * within - 2 * log_n.groupby(df["dataset"]).transform("mean") + rng.normal(0, 0.05, 200)
    r = mixed_model(df, predictors=True)
    assert abs(r["log_pairs_c"] - 0.5) < 0.05
    # no within-dataset variation -> the predictor is dropped, not a singular fit
    r2 = mixed_model(df.assign(n_pairs=np.repeat(centers, 50)), predictors=True)
    assert "log_pairs_c" not in r2


def test_bootstrap_median_reproducible_and_covering():
    v = np.arange(101.0)
    m1 = bootstrap_median(v, 2000, np.random.default_rng(5))
    m2 = bootstrap_median(v, 2000, np.random.default_rng(5))
    assert m1 == m2 and m1[1] <= 50 <= m1[2]


def test_greiner_round_trip():
    t = np.linspace(-0.9, 0.9, 7)
    np.testing.assert_allclose(z_to_tau(tau_to_z(t)), t, atol=1e-10)


def test_hd_median_is_smooth_on_lattice_data():
    rng = np.random.default_rng(4)
    assert hd_median(np.array([1.0, 2.0, 3.0])) == 2.0  # symmetric -> centre
    big = rng.normal(size=20000)
    assert abs(hd_median(big) - np.median(big)) < 0.02
    # tau-like lattice data: the sample-median CI collapses, the Harrell-Davis CI does not
    x = rng.choice([-0.2, 0.0, 0.0, 0.0, 0.2], size=120)
    _, lo_s, hi_s = bootstrap(x, np.median, 2000, np.random.default_rng(0))
    _, lo_h, hi_h = bootstrap(x, hd_median, 2000, np.random.default_rng(0))
    assert hi_s - lo_s == 0 and hi_h - lo_h > 0
    np.testing.assert_allclose(hd_median(np.vstack([x, x]), axis=1), [hd_median(x)] * 2)


def test_reml_constant_outcome_does_not_fail():
    import warnings
    y, X, g = np.full(40, 0.3), np.ones((40, 1)), np.repeat(list("abcd"), 10)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = RandomInterceptREML(y, X, g).fit()
    assert fit["beta"][0] == pytest.approx(0.3) and fit["se"][0] == 0 and fit["tau2"] == 0

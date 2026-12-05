"""Summaries across persons and datasets.

Unit of analysis = person. Metrics that exist twice per person (two halves, or two
cross-validation directions) are averaged within person first, so every person
contributes one value per metric.

Per dataset:  Harrell-Davis median (and mean) with a percentile bootstrap CI (persons
              resampled).
Pooled:       linear mixed model  y = X beta + u_dataset + e  (random intercept for
              dataset; persons are the residual level, i.e. persons nested in datasets),
              fitted by REML. ``y`` is the metric minus its chance level.

Kendall's tau is analysed on its own scale. tau is the difference between the
proportions of concordant and discordant item pairs, so the mean of taus is directly
interpretable; Fisher's z is variance-stabilizing for Pearson's r under bivariate
normality and has no such justification for tau over 5-6 ranked items. As a
sensitivity check, ``tau_to_z`` applies Greiner's relation r = sin(pi tau / 2) and
then Fisher's z.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import stats as st

from .analysis import chance_level

KEYS = ["dataset", "metric", "a", "b"]


# ---------------------------------------------------------------------------
# Person level
# ---------------------------------------------------------------------------
def person_level(metrics: pd.DataFrame) -> pd.DataFrame:
    """Average halves / directions within person -> one value per person and metric."""
    cols = ["dataset", "person", "n_items", "n_pairs", "metric", "a", "b"]
    out = metrics.groupby(cols, as_index=False, dropna=False)["value"].mean()
    out["chance"] = [chance_level(m, n) for m, n in zip(out["metric"], out["n_items"], strict=True)]
    return out


def add_contrasts(pl: pd.DataFrame) -> pd.DataFrame:
    """Paired person-level differences that address the hypotheses directly.

    - reliability_diff (a vs EI): tau_rel(a) - tau_rel(EI), a in {AC, CIR}
    - cv_diff (a, b): normalized rank under b in the held-out half of the item chosen
      by a, minus that of the item chosen by b itself (0 = a's pick is as good as b's
      own pick; > 0 = worse).
    """
    wide = pl.pivot_table(index=["dataset", "person", "n_items", "n_pairs"],
                          columns=["metric", "a", "b"], values="value")
    rows = []
    for a in ("AC", "CIR"):
        d = wide[("reliability", a, a)] - wide[("reliability", "EI", "EI")]
        rows.append(d.rename("value").reset_index().assign(metric="reliability_diff", a=a, b="EI"))
    for a, b in [("EI", "AC"), ("AC", "EI"), ("EI", "CIR"), ("CIR", "EI")]:
        d = wide[("cv_rank", a, b)] - wide[("cv_rank", b, b)]
        rows.append(d.rename("value").reset_index().assign(metric="cv_diff", a=a, b=b))
    extra = pd.concat(rows, ignore_index=True)
    extra["chance"] = 0.0
    return pd.concat([pl, extra], ignore_index=True)


def summarize_by_direction(metrics: pd.DataFrame) -> pd.DataFrame:
    """Each metric separately per half / direction (before within-person averaging).

    Shows that averaging the two halves (agreement, top_match) and the two
    cross-validation directions (h1->h2, h2->h1) does not hide a difference between them.
    ``dataset == "all"`` pools all persons.
    """
    keys = ["metric", "a", "b", "direction"]
    m = metrics[np.isfinite(metrics["value"])]
    per = m.groupby(["dataset", *keys])["value"].agg(n="count", mean="mean", median="median", sd="std").reset_index()
    pooled = m.groupby(keys)["value"].agg(n="count", mean="mean", median="median", sd="std").reset_index()
    return pd.concat([per, pooled.assign(dataset="all")], ignore_index=True)


# ---------------------------------------------------------------------------
# Per dataset: median + bootstrap CI
# ---------------------------------------------------------------------------
def hd_median(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Harrell-Davis (1982) estimator of the median.

    A weighted average of all order statistics with Beta((n+1)/2, (n+1)/2) weights.
    Kendall's tau over 5-6 items takes only 11-16 distinct values, so the sample median
    sticks to those values and its bootstrap CI often collapses onto one of them; the
    Harrell-Davis median varies smoothly and estimates the same population median.
    """
    x = np.moveaxis(np.sort(np.asarray(x, float), axis=axis), axis, -1)
    n = x.shape[-1]
    a = (n + 1) / 2
    w = np.diff(st.beta.cdf(np.arange(n + 1) / n, a, a))
    return x @ w


def bootstrap(values: np.ndarray, stat=np.median, n_boot: int = 5000, rng: np.random.Generator | None = None,
              level: float = 0.95) -> tuple[float, float, float]:
    """Statistic (median by default) and percentile bootstrap CI, resampling persons."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng() if rng is None else rng
    boots = stat(v[rng.integers(0, len(v), size=(n_boot, len(v)))], axis=1)
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(stat(v)), float(lo), float(hi)


def bootstrap_median(values: np.ndarray, n_boot: int = 5000, rng: np.random.Generator | None = None,
                     level: float = 0.95) -> tuple[float, float, float]:
    return bootstrap(values, np.median, n_boot, rng, level)


def summarize_by_dataset(pl: pd.DataFrame, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Median (Harrell-Davis) and mean per dataset, each with a 95% percentile bootstrap CI.

    Medians are the primary summary for Kendall taus. For metrics that take only a few
    values per person (top-item match: 0 / 0.5 / 1; normalized ranks), the median is
    too coarse to be informative and the mean (a proportion / average rank) is used.
    ``median_sample`` is the ordinary sample median, for reference.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in pl.groupby(KEYS, sort=True):
        v = g["value"].to_numpy(float)
        ok = np.isfinite(v)
        med, lo, hi = bootstrap(v, hd_median, n_boot, rng)
        mean, mlo, mhi = bootstrap(v, np.mean, n_boot, rng)
        rows.append(dict(zip(KEYS, key, strict=True), n=int(ok.sum()), n_nan=int((~ok).sum()),
                         median=med, ci_low=lo, ci_high=hi, median_sample=float(np.median(v[ok])) if ok.any() else np.nan,
                         mean=mean, mean_ci_low=mlo, mean_ci_high=mhi, chance=float(g["chance"].mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Pooled: random-intercept model fitted by REML
# ---------------------------------------------------------------------------
def tau_to_z(tau: np.ndarray) -> np.ndarray:
    """Greiner's relation r = sin(pi tau / 2), then Fisher's z (sensitivity analysis only)."""
    r = np.clip(np.sin(np.pi * np.asarray(tau, float) / 2), -0.999, 0.999)
    return np.arctanh(r)


def z_to_tau(z: np.ndarray) -> np.ndarray:
    return 2 / np.pi * np.arcsin(np.tanh(np.asarray(z, float)))


class RandomInterceptREML:
    """y = X beta + u_g + e,  u_g ~ N(0, tau2),  e ~ N(0, sigma2), fitted by REML.

    With lambda = tau2 / sigma2 the covariance is sigma2 * H, H = I + lambda Z Z^T,
    which is block-diagonal with blocks I + lambda 11^T, so
        H^{-1} v = v - lambda / (1 + lambda n_g) * (group sum of v)
        log|H|   = sum_g log(1 + lambda n_g).
    sigma2 and beta are profiled out; lambda >= 0 is found by bounded 1-D search, and
    the boundary lambda = 0 (no between-dataset variance; the model is then OLS) is
    always considered. Implemented here because statsmodels' MixedLM is numerically
    unstable with only four groups and a variance close to 0.
    """

    def __init__(self, y: np.ndarray, X: np.ndarray, groups: np.ndarray):
        self.y, self.X = np.asarray(y, float), np.asarray(X, float)
        self.codes, self.levels = pd.factorize(groups)
        self.G = len(self.levels)
        self.n_g = np.bincount(self.codes, minlength=self.G).astype(float)
        self.n, self.p = self.X.shape

    def _hinv(self, M: np.ndarray, lam: float) -> np.ndarray:
        M2 = M.reshape(self.n, -1)
        sums = np.zeros((self.G, M2.shape[1]))
        np.add.at(sums, self.codes, M2)
        c = lam / (1 + lam * self.n_g)
        return (M2 - (c[:, None] * sums)[self.codes]).reshape(M.shape)

    def _profile(self, lam: float) -> tuple[float, np.ndarray, np.ndarray, float]:
        HX, Hy = self._hinv(self.X, lam), self._hinv(self.y, lam)
        XtHX = self.X.T @ HX
        beta = np.linalg.solve(XtHX, self.X.T @ Hy)
        r = self.y - self.X @ beta
        q = float(r @ self._hinv(r, lam))
        sigma2 = q / (self.n - self.p)
        if q <= 1e-24 * max(1.0, float(self.y @ self.y)):  # exact fit (e.g. same value for everyone)
            return -np.inf, beta, np.linalg.inv(XtHX), 0.0
        logdet_h = float(np.sum(np.log1p(lam * self.n_g)))
        nll = 0.5 * ((self.n - self.p) * np.log(q) + logdet_h + np.linalg.slogdet(XtHX)[1])
        return nll, beta, np.linalg.inv(XtHX), sigma2

    def fit(self) -> dict:
        best_lam = 0.0
        best = self._profile(0.0)
        if self.G > 1 and np.isfinite(best[0]):
            opt = optimize.minimize_scalar(lambda t: self._profile(np.exp(t))[0], bounds=(-15, 8), method="bounded")
            cand = self._profile(float(np.exp(opt.x)))
            if cand[0] < best[0] - 1e-9:
                best_lam, best = float(np.exp(opt.x)), cand
        _, beta, xthx_inv, sigma2 = best
        cov = sigma2 * xthx_inv
        # Approximate "containment" degrees of freedom. The pooled intercept is a
        # between-dataset quantity: with G = 4 datasets the variance between them cannot be
        # estimated reliably (a REML estimate of 0 does not show that it is 0), so the
        # intercept always gets G - 1 df (conservative). Person-level slopes get n - p - (G - 1).
        df = np.full(self.p, self.n - self.p - (self.G - 1), float)
        df[0] = self.G - 1
        df = np.maximum(df, 1)
        return dict(beta=beta, se=np.sqrt(np.diag(cov)), df=df, tau2=best_lam * sigma2, sigma2=sigma2)


def mixed_model(df: pd.DataFrame, predictors: bool = True, outcome: str = "y") -> dict:
    """Pooled estimate: random intercept for dataset, optional person-level predictor.

    Predictor: log(number of lag-1 pairs), centered *within dataset*. Its slope is then a
    purely within-dataset effect of series length (not confounded with the datasets'
    other differences), for which person-level df are appropriate; the intercept stays
    the pooled value. The number of items is not a predictor here: it varies only between
    datasets (4 values cannot support a slope); its effect is estimated within person in
    ``robustness.item_count_effect``.
    """
    d = df[np.isfinite(df[outcome])]
    exog = pd.DataFrame({"intercept": 1.0}, index=d.index)
    if predictors:
        log_n = np.log(d["n_pairs"].astype(float))
        centered = log_n - log_n.groupby(d["dataset"]).transform("mean")
        if centered.abs().max() > 1e-12:  # not estimable without within-dataset variation
            exog["log_pairs_c"] = centered
    fit = RandomInterceptREML(d[outcome].to_numpy(float), exog.to_numpy(float), d["dataset"].to_numpy()).fit()
    res: dict = dict(terms=" + ".join(exog.columns), n=len(d), n_datasets=d["dataset"].nunique(),
                     tau2_dataset=fit["tau2"], sigma2_residual=fit["sigma2"])
    for k, name in enumerate(exog.columns):
        b, se, dfk = fit["beta"][k], fit["se"][k], fit["df"][k]
        q = st.t.ppf(0.975, dfk)
        res.update({name: b, f"{name}_se": se, f"{name}_df": dfk, f"{name}_low": b - q * se,
                    f"{name}_high": b + q * se, f"{name}_p": float(2 * st.t.sf(abs(b / se), dfk)) if se > 0 else np.nan})
    return res


def pooled_models(pl: pd.DataFrame) -> pd.DataFrame:
    """Per metric: intercept-only and with-predictors models of the excess over chance,
    plus the Greiner/Fisher-z sensitivity model for Kendall taus. In that model only the
    estimate and CI are back-transformed to tau; the p-value tests tau = 0 (same as z = 0);
    se and variance components, which only exist on the z scale, are left empty."""
    rows = []
    for (metric, a, b), g in pl.groupby(["metric", "a", "b"], sort=True):
        g = g.assign(y=g["value"] - g["chance"])
        for pred in (False, True):
            r = mixed_model(g, predictors=pred)
            rows.append(dict(metric=metric, a=a, b=b, model="with predictors" if pred else "intercept only", **r))
        if metric in ("agreement", "reliability"):
            r = mixed_model(g.assign(y=tau_to_z(g["value"])), predictors=False)
            for k in ("intercept", "intercept_low", "intercept_high"):
                r[k] = float(z_to_tau(r[k]))
            r.update(intercept_se=np.nan, tau2_dataset=np.nan, sigma2_residual=np.nan)
            rows.append(dict(metric=metric, a=a, b=b, model="Greiner-Fisher z (back-transformed)", **r))
    return pd.DataFrame(rows)

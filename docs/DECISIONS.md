# Analysis decisions (technical log)

Technical documentation of what the code does and why. Each entry: the choice, the
alternatives, the reason, the evidence from the data, and where a robustness variant
covers it. Numbers come from the files in `results/tables/` (main analysis unless noted).

> This file documents the code. It is **not** report text. Course rule: the report and
> slides must be written without LLMs, and submissions are checked for this.

Notation: `x_t = c + A x_{t-1} + e_t`; `A[i, j]` = effect of item *j* (predictor,
column) on item *i* (outcome, row). `Ã` = matrix used for AC/CIR (= `A`, or
`A / (1 + ρ(A))` in the normalization variant). Code: `src/stn/`.

---

## 1. Data

| # | Decision | Alternatives | Reason / evidence | Robustness |
|---|----------|--------------|-------------------|------------|
| 1.1 | Datasets **0033** (MDD/GAD), **0034** (PTSD), **0032** (community adults), **0071** (CoCo adults) from openESM | other openESM sets | Two clinical and two community samples. All have ≥ 5 negative/positive affect or symptom items, ≥ 4 prompts/day, ≥ 3 weeks. Versions are pinned in `config.py` (`version`, `METADATA_VERSION = "2.0.1"`) | — |
| 1.2 | 5–6 items per dataset (`DatasetSpec.items`) | all items | The assignment asks for few items. With p items the VAR has p² + p parameters per half, so with ~35 pairs per half more items are not estimable | alternative item set (`alt_items`); leave-one-item-out (§6.3) |
| 1.3 | Positive affect items reverse-coded as `lo + hi − x` (suffix `_r`) | keep raw | All items point in the "worse" direction, so a positive EI/CIR means "increases overall symptom level" for every item | — |
| 1.4 | 0071: *angry* left out of the main set | keep | 52.4 % of the 94,356 non-missing *angry* ratings are at the scale minimum (1). With *angry* included, 70 of the 185 persons with enough pairs (37.8 %) are excluded as near-constant (rule 2.5) | alternative item set adds *angry* |

## 2. Preprocessing (`data.py`)

| # | Decision | Alternatives | Reason / evidence | Robustness |
|---|----------|--------------|-------------------|------------|
| 2.1 | **Lag-1 pairs only within a day**: never across nights | include overnight | A VAR(1) assumes equal spacing. In 0033/0034 the median overnight gap is 12.2 h vs 4.0 h during the day | — |
| 2.2 | Consecutiveness rule per dataset (metadata field `raw_time_stamp`) | one rule for all | **0033/0034** (timestamps): the previous *recorded* prompt on the same day, gap ≤ 6 h. Median gap 4.00 h, 99th percentile 4.85 h, only 0.6–0.7 % of gaps > 6 h. A missed prompt (14.7 % / 14.4 % of recorded prompts empty) breaks the pair. **0032** (no timestamps, beep counter): counter difference = 1 on the same day. The counter numbers *scheduled* prompts: it spans a median of 9 values per person-day (= prompts per day) against a median of 8 recorded rows, so gaps reveal missed prompts (90.0 % of within-day steps are exactly 1). Contrary to the assignment's general caveat, consecutiveness is therefore observable in 0032. **0071** (no timestamps, no counter; the `beep` column is empty in all 127,890 rows and `date` is only the calendar day): adjacent rows within the day. Missed prompts are invisible here | 0071 etc.: complete days only (only 59.3 % of 0071 person-days have all 4 affect prompts) |
| 2.3 | Split each series into **two halves at a day boundary**, the one that best balances the number of pairs | split at the observation midpoint | A day split never cuts a within-day pair, and balanced halves give equally precise networks | — |
| 2.4 | z-score each item **within person and half** | raw scale | AC depends on the scale of `A`. z-scoring makes the entries of `A` comparable across items and persons. Within half: no information leaks between halves | raw scores |
| 2.5 | Exclusions, in order: (1) < 30 pairs in either half; (2) near-constant item (> 90 % identical answers or SD = 0) in either half; (3) non-stationary estimate (ρ(A) ≥ 1) | other thresholds | (1) ≥ 30 pairs for 7 parameters per equation (6 lags + intercept). (2) OLS is singular or unstable. (3) AC/CIR with K = ∞ diverge. Flow per dataset: `results/tables/exclusion_flow.csv`. Step 3 removes one person (0071_3030, ρ = 1.09 in half 2). Of the 2783 persons in the 0071 file, 2598 have < 30 pairs in a half | min 25 / 35 pairs per half |

Final sample: 314 persons (0032: 146, 0033: 34, 0034: 16, 0071: 118). Description:
`results/tables/dataset_description.csv`.

## 3. Network estimation (`var.py`)

| # | Decision | Alternatives | Reason / evidence | Robustness |
|---|----------|--------------|-------------------|------------|
| 3.1 | **OLS** VAR(1) with intercept, per person and half | lasso + EBIC (graphicalVAR style) | Lasso with EBIC (γ = 0.5) set *all* cross-lagged edges to 0 in 29.0 % of the 630 included person-halves (fully empty `A`: 21.7 %). Then EI = 0 for every item, the ranking is constant and τ is undefined. That is not a defensible "no target" result for a ranking comparison. OLS is unbiased, and its noise is exactly what the reliability analysis should capture | lasso EBIC γ = 0.5; lasso BIC (γ = 0) |
| 3.2 | Lasso path per equation on centered data, 100 penalties; EBIC with the exact log-binomial term (Chen & Chen, 2008) | `LassoCV` | EBIC is the standard in graphicalVAR. CV is unstable with ~35 observations | — |
| 3.3 | Stationarity check ρ(A) < 1 | none | Included persons: median ρ = 0.54, 95th percentile 0.85, max 0.99 | — |

## 4. Centrality / controllability measures (`measures.py`)

| # | Decision | Alternatives | Reason / evidence | Robustness |
|---|----------|--------------|-------------------|------------|
| 4.1 | `EI_j = Σ_{i≠j} A_ij` (column sum without the autoregression) | one-step EI with self-loop | The usual definition (Robinaugh et al., 2016). Identity checked in tests: `CIR_j(K=1) = EI_j + A_jj` | — |
| 4.2 | `AC_j = Σ_{k=0}^{K-1} ‖Ã^k e_j‖²`; K = ∞ via the discrete Lyapunov equation `W = ÃᵀWÃ + I` | trace of the full Gramian | Energy that a unit input at item j injects into the system (Henry et al., 2022). `AC(K=1) = 1` for every item, so K ≥ 2 is required (tested) | K ∈ {2, 3, 5, 10, 20, ∞} |
| 4.3 | `CIR_j = Σ_{k=1}^{K} 1ᵀÃ^k e_j`; K = ∞ via `1ᵀ[(I − Ã)^{-1} − I]` | — | Signed total effect on the sum score. Closed forms checked against explicit matrix powers (tests) | same K grid |
| 4.4 | **K = 10** main | ∞ | About 2.5 days at 4 prompts/day. Responses decay to ≈ 0 within ~6 steps (Fig. 3), so the ranking hardly changes for K ≥ 5 (Fig. 9) | K grid |
| 4.5 | No normalization in the main analysis | `Ã = A/(1 + ρ(A))` | All included networks are stable (3.3). Normalization changes AC/CIR only through the decay rate. EI is never normalized: a positive scalar does not change its ranking (tested) | A/(1+ρ), K = 10 and K = ∞ |

## 5. Comparison metrics (`analysis.py`)

Rank 1 = largest value = candidate target. Two values count as tied if they differ by at most
1e-10 × max(1, largest absolute value of that measure). The same rule is used for τ_b, the top set
and the ranks.

| Metric | Definition | Chance level | Used for |
|--------|------------|--------------|----------|
| `agreement` | Kendall τ_b between two measures within a half | 0 | do EI and AC/CIR rank items alike? |
| `top_match` | `|T₁ ∩ T₂| / (|T₁||T₂|)`, T = items tied for the top (= P(same target) under random tie-breaking) | 1/n | do they pick the same target? |
| `reliability` | τ_b of one measure between half 1 and half 2 | 0 | is the ranking stable? |
| `top_stable` | `top_match` of one measure between halves | 1/n | is the target stable? |
| `cv_rank` | normalized rank `(r−1)/(n−1)` in the *other* half, under measure b, of the item chosen by measure a | 0.5 | does a target chosen by a hold up under b? |
| `reliability_diff` | τ_rel(AC or CIR) − τ_rel(EI), within person | 0 | is AC/CIR more reliable than EI? |
| `cv_diff` | cv_rank(a → b) − cv_rank(b → b), within person | 0 | is a's target as good as b's own target under b? |

- τ_b rather than Spearman: with 5–6 items there are many ties (especially with lasso), and τ_b
  corrects for them. τ is undefined (NaN) if a ranking is constant. Those persons drop out of
  that metric (`n_nan` in the summary tables).
- Both directions (h1 → h2 and h2 → h1) are computed and averaged within person. Each half / direction
  separately: `results/tables/main/summary_by_direction.csv`.

## 6. Inference (`stats.py`, `robustness.py`, `simulation.py`)

| # | Decision | Alternatives | Reason / evidence |
|---|----------|--------------|-------------------|
| 6.1 | Unit of analysis = **person**. Halves/directions are averaged first | person-half as unit | They are not independent within a person |
| 6.2 | Per dataset: **median** (τ; Harrell–Davis estimator) or **mean** (proportions, normalized ranks), with a 95 % percentile bootstrap CI (persons resampled, 5000 resamples, seed 20270124; same for the robustness and simulation tables). The sample median is kept as `median_sample` | sample median; t-interval | τ distributions are skewed and bounded. τ over 5–6 items takes only 11–16 distinct values, so the sample median sticks to them: with it, 2 of the 24 per-dataset agreement/reliability CIs had zero width (e.g. 0071 CIR reliability [0.00, 0.00]) and 8 more had the estimate on a CI edge. The Harrell–Davis median (Harrell & Davis, 1982), a Beta-weighted average of all order statistics, estimates the same population median but varies smoothly. Top-match takes only the values 0 / ½ / 1, so its median is uninformative and the mean is used. In forest plots the pooled row is labelled "pooled mean" because the mixed model estimates a mean |
| 6.3 | Pooled: **random-intercept model** (dataset intercept; persons are the residual level), REML; outcome = metric − chance | fixed effect for dataset; meta-analysis of dataset estimates | Persons are nested in datasets. The intercept is the pooled excess over chance |
| 6.4 | Own REML implementation (`RandomInterceptREML`) | statsmodels MixedLM | With only 4 groups MixedLM gave singular matrices, NaN or ±1e6 CIs. The implementation profiles λ = τ²/σ², always compares with the boundary λ = 0, and matches MixedLM where MixedLM converges (tests also check the closed-form balanced ANOVA) |
| 6.5 | **df = G − 1 = 3** for the pooled intercept (t-based CI); df = n − p − (G − 1) for person-level slopes | z / residual df | A between-dataset quantity with 4 datasets: a REML estimate of τ² = 0 does not show that τ² = 0. Conservative "containment" df |
| 6.6 | τ analysed on its own scale | Fisher z | τ = P(concordant) − P(discordant), so its mean is interpretable. Fisher z assumes bivariate normal r. Sensitivity check: Greiner `r = sin(πτ/2)` → Fisher z → back-transformed (`pooled_models.csv`, model "Greiner-Fisher z": estimate and CI on the τ scale; se and variance components left empty because they exist only on the z scale) |
| 6.7 | Predictor in the "with predictors" model: log(number of pairs), **centered within dataset** | overall centering; raw count | Within-dataset centering makes the slope a purely within-dataset effect, so it is not confounded with everything else that differs between datasets (0032 has about twice as many pairs per half), and person-level df are justified. Log: each extra pair adds less precision. The number of items is *not* a predictor here (see 6.8) |
| 6.8 | Effect of the **number of items** estimated *within person*: the 6-item network vs the mean of its six 5-item leave-one-out subsets (0071 uses its 6-item alternative set). Only persons included in all six subsets enter | `n_items` as a predictor in the pooled model | `n_items` only varies between datasets (4 data points), so as a predictor it is confounded with dataset and cannot support a slope |
| 6.9 | **Reliability ceiling** simulation: per person, 100 pairs of halves simulated from that person's full-series VAR (same half lengths, Gaussian residuals with the estimated covariance), each half z-scored like the real halves, re-estimated and re-ranked | none | Shows the reliability that estimation noise alone allows if the network did not change. Ceiling medians τ ≈ 0.12–0.23 (`ceiling_by_dataset.csv`). Also reports `recovery` (τ between estimated and true ranking) |
| 6.10 | No multiplicity correction; CIs are reported, not decisions | Bonferroni | Descriptive comparison over a fixed, pre-listed set of metrics |

## 7. Robustness (`scripts/02_robustness.py`)

One choice changed at a time relative to the main analysis (`config.variant`):
K ∈ {2, 3, 5, 20, ∞}; normalization A/(1+ρ) with K = 10 and K = ∞; lasso EBIC γ = 0.5 and
γ = 0; alternative item set; min 25 / 35 pairs per half; complete days only; raw scores.
Outputs: `results/tables/robustness/variants_*.csv`, Fig. 8. The number of included persons
per variant is in `variants_n_included.csv`.

## 8. Reproducibility

- Data are downloaded by `openesm` and cached as `data/processed/raw_<id>_v<version>.parquet`.
- Fixed seed (`AnalysisSpec.seed = 20270124`) for bootstrap and simulation.
- `requirements-lock.txt` = the exact environment that produced `results/`.
- `pytest` checks the measure identities, the estimators (recovery from simulated VARs),
  tie handling, the pairing rules, the REML model and the whole pipeline end to end on a
  synthetic dataset with a known network.

## References for the methods used in the code

- Robinaugh, Millner & McNally (2016). Identifying highly influential nodes in the complicated grief network. *J. Abnorm. Psychol.*, 125(6). doi:10.1037/abn0000181
- Henry, Robinaugh & Fried (2022). On the control of psychological networks. *Psychometrika*, 87(1). doi:10.1007/s11336-021-09796-9
- Harrell & Davis (1982). A new distribution-free quantile estimator. *Biometrika*, 69(3). doi:10.1093/biomet/69.3.635
- Chen & Chen (2008). Extended Bayesian information criteria for model selection with large model spaces. *Biometrika*, 95(3). doi:10.1093/biomet/asn034
- Greiner (1909) relation `r = sin(πτ/2)` for bivariate normal data.

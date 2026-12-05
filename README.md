# Which symptom should treatment target?

Seminar project (Topic 8). We compare two ways of picking the "most influential"
symptom in personalized (idiographic) VAR(1) networks estimated from
experience-sampling data:

- **Hypothesis A (Robinaugh et al., 2016):** graph-theoretic *expected influence* (EI) is enough.
- **Hypothesis B (Henry et al., 2022):** control-theoretic measures, *average controllability*
  (AC) and *cumulative impulse response* (CIR), pick different targets and are at least as reliable.

Key dates: report due **Fri 16 Jan 2027, 23:59**; presentation **Sat 24 Jan 2027** (morning).

> The code is for our analysis only. It is not handed in or graded.
> Slides and report must be written by us. Course rules forbid using LLMs for them.

## Pipeline

| Step | Module | What it does |
|------|--------|--------------|
| 1. Data | `stn.data` | Load ≥3 openESM datasets (candidates: 0033, 0034, 0032/0071), select 5–6 symptom items, reverse-code positive items, standardize within person, build within-day lag-1 pairs, exclude persons with too few pairs, split each series into first/second half |
| 2. Networks | `stn.var` | Estimate a VAR(1) `x_t = c + A x_{t-1} + e_t` per person and half (column `j` of `A` = predicting item `j`) |
| 3. Measures | `stn.measures` | `EI_j = Σ_{i≠j} A_ij`; `AC_j = Σ_{k=0}^{K-1} ‖Ã^k e_j‖²`; `CIR_j = Σ_{k=1}^{K} 1ᵀ Ã^k e_j`; spectral radius check, optional `Ã = A/(1+ρ(A))` |
| 4. Comparison | `stn.analysis` | Agreement (Kendall τ, top-item match vs. 1/n), split-half reliability, cross-validation of top items, in both directions |
| 5. Summary | `stn.stats` | Per-dataset medians with bootstrap CIs; pooled mixed models (persons nested in datasets) with series length and number of items as predictors |
| 6. Robustness | `scripts/04_robustness.py` | Vary K, normalization, item selection, estimator, minimum-pairs threshold |
| 7. Figures | `stn.plots` | Example networks, agreement/reliability plots, cross-validation plots, forest plot per dataset |

## Layout

```
src/stn/        reusable package (data, var, measures, analysis, stats, plots)
scripts/        numbered pipeline scripts (01_explore … 04_robustness)
notebooks/      exploration only
tests/          unit tests (e.g. EI = first CIR term minus A_jj)
data/           downloaded openESM data (git-ignored)
results/        figures/ and tables/ (git-ignored)
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Division of work

Fill in who is primarily responsible for each part. The report must state this.

| Part | Responsible |
|------|-------------|
| Data selection, preprocessing, dataset description | |
| VAR estimation + estimator justification | |
| EI / AC / CIR + derivations | |
| Agreement, reliability, cross-validation | |
| Pooling (bootstrap, mixed models) + robustness | |
| Figures | |

## Readings

- Robinaugh, Millner & McNally (2016), *J. Abnormal Psychology*, 125(6). doi:10.1037/abn0000181
- Henry, Robinaugh & Fried (2022), *Psychometrika*, 87(1). doi:10.1007/s11336-021-09796-9
- Fechtelpeter et al. (2024), *IJMPR*, 33(4). doi:10.1002/mpr.70001
- Siepe et al. (2026), *Behavior Research Methods*, 58(8). doi:10.3758/s13428-026-03112-y

# Which symptom should treatment target?

[![CI](https://github.com/Ashhad1130/symptom-target-networks/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashhad1130/symptom-target-networks/actions/workflows/ci.yml)

Seminar project, Topic 8. Analysis code comparing three ways of choosing a treatment target
in personalized (idiographic) VAR(1) networks estimated from experience-sampling data:

| Measure | Definition (column *j* of `A` = item *j* as predictor) | Source |
|---------|-------------------------------------------------------|--------|
| Expected influence (EI) | `EI_j = Σ_{i≠j} A_ij` | Robinaugh et al. (2016) |
| Average controllability (AC) | `AC_j = Σ_{k=0}^{K-1} ‖A^k e_j‖²` | Henry et al. (2022) |
| Cumulative impulse response (CIR) | `CIR_j = Σ_{k=1}^{K} 1ᵀ A^k e_j` | Henry et al. (2022) |

The measures are compared on **agreement** (same ranking / same target), **split-half
reliability**, and **cross-validation** (does a target chosen in one half hold up in the
other?). Four openESM datasets, 314 persons.

> **Course rules.** LLMs may be used for code. They must **not** be used for the report or
> the slides, and submissions are checked for this. Nothing in this repository is report
> text. The code is not handed in or graded.
> Report due **Fri 16 Jan 2027, 23:59**; presentation **Sat 24 Jan 2027** (topics 5–8, morning).

## Quick start

```bash
git clone https://github.com/Ashhad1130/symptom-target-networks.git
cd symptom-target-networks
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest                       # 36 tests, synthetic data only (no download)
python scripts/run_all.py    # full pipeline, ~4 min; downloads the data on first run
```

Python ≥ 3.10. `requirements-lock.txt` pins the exact versions that produced `results/`.

## Pipeline

| Step | Script | Output | Runtime |
|------|--------|--------|---------|
| 1 | `scripts/01_main_analysis.py` | `results/tables/{dataset_description,exclusion_flow}.csv`, `results/tables/main/*.csv` | ~10 s (+ download) |
| 2 | `scripts/02_robustness.py` | `results/tables/robustness/*.csv` | ~2.5 min |
| 3 | `scripts/03_reliability_ceiling.py` | `results/tables/simulation/*.csv` | ~40 s |
| 4 | `scripts/04_figures.py` | `results/figures/fig*.{png,pdf}` (reads only the CSVs) | ~10 s |

`scripts/run_all.py` runs all four in order. Every analysis choice is set in
`src/stn/config.py` (`AnalysisSpec`, `DatasetSpec`). Robustness variants are created with
`MAIN.variant(name, **changes)`.

### Package (`src/stn/`)

| Module | Responsibility |
|--------|----------------|
| `config.py` | Datasets (versions, items, reverse-coded items, consecutiveness rule) and analysis defaults |
| `data.py` | Download/cache, reverse-coding, within-day lag-1 pairs, split into halves, within-half z-scoring, exclusions |
| `var.py` | VAR(1) by OLS (main) or lasso + EBIC (robustness), simulation |
| `measures.py` | EI, AC, CIR (finite K and K = ∞ in closed form), spectral radius, normalization |
| `analysis.py` | Kendall τ_b, tie-aware top-item match, normalized ranks, all per-person metrics |
| `stats.py` | Person-level aggregation, bootstrap CIs, random-intercept REML model |
| `pipeline.py` | Fit networks → measures → metrics for one `AnalysisSpec` |
| `robustness.py` | One-choice-at-a-time variants, within-person number-of-items effect |
| `simulation.py` | Reliability ceiling: split-half reliability under estimation noise alone |
| `tables.py`, `plots.py` | Descriptive tables and all figures |

### Figures (`results/figures/`)

| File | Content | Source (`results/tables/`) |
|------|---------|--------|
| `fig1_data_overview` | Lag-1 pairs per half and spectral radius of every person-half network, per dataset | `main/persons.csv` |
| `fig2_example_networks` | Two example persons: networks in both halves and item ranks under EI/AC/CIR | `main/networks.csv`, `main/measures.csv` |
| `fig3_impulse_response` | How CIR and AC arise from the impulse response (one example person) | `main/networks.csv` |
| `fig4_agreement` | Agreement between measures within a half (τ_b and same top item) | `main/summary_by_dataset.csv`, `main/pooled_models.csv` |
| `fig5_reliability` | Split-half reliability and target stability, observed vs. simulated ceiling | same + `simulation/ceiling_by_dataset.csv` |
| `fig6_cross_validation` | Held-out rank of the target chosen by each measure | `main/summary_by_dataset.csv`, `main/pooled_models.csv` |
| `fig7_forest_hypotheses` | The contrasts that address the two hypotheses, per dataset and pooled | `main/summary_by_dataset.csv`, `main/pooled_models.csv` |
| `fig8_robustness` | Pooled estimates under each robustness variant | `robustness/variants_pooled.csv` |
| `fig9_horizon` | Dependence on the horizon K | `robustness/variants_pooled.csv` |
| `fig10_predictors` | Effect of series length and number of items | `main/pooled_models.csv`, `robustness/item_count_pooled.csv` |

### Committed vs. regenerated results

Figures and summary tables are committed. Large per-person intermediates (`networks.csv`,
`measures.csv`, `metrics.csv`, `person_level.csv`, `item_count_person_diffs.csv`,
`ceiling_person_level.csv`) are git-ignored and recreated by steps 1–3.

## Analysis decisions

All choices, with the alternatives considered, the evidence from the data and the
robustness variant that covers each one, are in **[`docs/DECISIONS.md`](docs/DECISIONS.md)**.
Short version:

- Within-day lag-1 pairs. The consecutiveness rule depends on what each dataset records:
  timestamps (0033, 0034), beep counter (0032), row order (0071).
- Two halves split at a day boundary; items z-scored within person and half.
- OLS VAR(1) per person and half. Lasso + EBIC as robustness (too sparse for ranking:
  29 % of person-halves have no cross-lagged edge).
- K = 10 for AC/CIR, with K ∈ {2, 3, 5, 20, ∞} and A/(1+ρ) normalization as robustness.
- Person = unit of analysis. Per-dataset Harrell–Davis medians (τ) or means with bootstrap
  CIs; pooled random-intercept model with conservative 3 df for the intercept.

## Data

Data are downloaded with the [`openesm`](https://pypi.org/project/openesm/) package and are
**not** redistributed here. Cite the original studies and the openESM releases:

| ID | Study | Licence | Zenodo |
|----|-------|---------|--------|
| 0032 | Grommisch et al. (2020), *Emotion*, doi:10.1037/emo0000669 | CC BY-NC 4.0 | 10.5281/zenodo.17347621 |
| 0033 | Fisher et al. (2017), *J. Abnorm. Psychol.*, doi:10.1037/abn0000311 | CC BY-NC 4.0 | 10.5281/zenodo.17348038 |
| 0034 | Reeves & Fisher (2020), *J. Trauma. Stress*, doi:10.1002/jts.22491 | CC BY-NC 4.0 | 10.5281/zenodo.17348019 |
| 0071 | Scharbert et al. (2024), *Nat. Commun.*, doi:10.1038/s41467-024-44693-6 | CC BY 4.0 | 10.5281/zenodo.17348583 |

## Development

- `pytest`: measure identities (e.g. `CIR_j(K=1) = EI_j + A_jj`, closed forms vs. matrix
  powers), estimator recovery, tie handling (τ_b and ranks vs. scipy), pairing rules, REML vs.
  closed-form ANOVA, and an end-to-end run of the whole pipeline on synthetic data with a known
  network. Numerical warnings fail the tests.
- `ruff check src tests scripts`: linting (config in `pyproject.toml`).
- CI (`.github/workflows/ci.yml`) runs both on Python 3.10 and 3.12 for every push and PR.

## Division of work

The report must state who did what. Fill this in.

| Part | Responsible |
|------|-------------|
| Data selection, preprocessing, dataset description | |
| VAR estimation and estimator choice | |
| EI / AC / CIR and their derivation | |
| Agreement, reliability, cross-validation | |
| Pooling (bootstrap, mixed model), robustness, simulation | |
| Figures | |
| Report sections / slides | |

## Readings

- Robinaugh, Millner & McNally (2016). *J. Abnorm. Psychol.*, 125(6). doi:10.1037/abn0000181
- Henry, Robinaugh & Fried (2022). *Psychometrika*, 87(1). doi:10.1007/s11336-021-09796-9
- Fechtelpeter et al. (2024). *IJMPR*, 33(4). doi:10.1002/mpr.70001
- Siepe et al. (2026). *Behavior Research Methods*, 58(8). doi:10.3758/s13428-026-03112-y

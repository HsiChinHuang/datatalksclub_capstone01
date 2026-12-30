# Capstone Project Plan: Household Power Forecast (household-power-forecast)

> **Document role**: this file is the project's **master plan** - it integrates the Capstone grading requirements from `machine-learning-zoomcamp\projects\` with all discussion material in the repository root (P0.md, P1.md, P1-1.md, P2.md, P2-1.md, P2-2.md) and the current workspace state (code/data/notebook). The goal is to **score full marks on every dimension of the 16-point rubric**, covering deliverables, boundaries, process and self-check requirements.
> **This round is planning only, no implementation**: every "action item" in this document is a to-do for a later phase; no code was changed when this file was produced.
> **Compiled**: 2026-12-28.
>
> **STATUS UPDATE (2026-12-30)**: this file is a HISTORICAL PLANNING SNAPSHOT captured before implementation. Every action item below has since been implemented and verified (issues cap-1 through cap-11, all closed). The inventory rows, cell and line counts, and any "does not exist / not done" statements describe the pre-implementation state and are superseded by the delivered artifacts. The authoritative current state lives in README.md, the code (train.py, predict.py, src/features.py, phase0_check.py) and docs/DEPLOYMENT.md. The P*.md discussion files referenced below were archived under .archive/ (gitignored) and are no longer at the repository root.

---

## 1. Project Overview

| Item | Content |
|---|---|
| Problem | Predict the **total active power of a single household for the next hour** (`Global_active_power`, kWh) |
| Data | UCI "Individual household electric power consumption" (2006-12 -> 2010-11, about 47 months; originally about 2.07 million minute-level records, aggregated to hourly) |
| Value | Power scheduling, demand management, anomaly early warning; households and property managers can plan appliance usage windows and backups accordingly |
| Method | Feature engineering (lag/rolling/calendar/interaction/physical decomposition) + multi-model comparison and tuning (LightGBM as the main model) + FastAPI inference service + Docker + Render cloud deployment |
| Course fit | End-to-end application of all skills from modules 1-10 (regression, evaluation, tree models, deployment, containerization, serverless/cloud concepts), fitting the scope of **Capstone** (after module 10); the dataset is not on the course forbidden list (car prices/telecom churn/credit risk/clothing classification) |
| Current status | Phase 0 (data feasibility) done, Phase 1 (EDA sections 1-6) done, Phase 2 (feature engineering + modeling/tuning) done with results; notebook integration, script finalization, deployment and documentation **not done** |

**Existing core results** (P2-2.md, measured on the validation/test sets):

| Model | val RMSE | val MAE | val R2 |
|---|---:|---:|---:|
| **LightGBM (final choice)** | **0.508** | **0.345** | **0.676** |
| RandomForest | 0.513 | 0.350 | 0.669 |
| Ridge | 0.593 | 0.428 | 0.558 |
| Lasso | 0.594 | 0.427 | 0.558 |
| Ridge(log1p) | 0.628 | 0.441 | 0.505 |

Final test set (LightGBM): **RMSE 0.4476 / MAE 0.3071 / R2 0.6060** (test is evaluated exactly once).

---

## 2. Rubric Strategy by Item (16-point scale, target 16/16)

The rubric comes from `projects\README.md` (peer review scores by dimension, Total max 16 points; note that `project-tips.md` section 14 carries a separate simplified summary table with a different point scale, **the actual grading follows the README 16-point scale**). Item by item: full-mark requirement -> current state -> gap -> action items -> evidence to keep.

### 2.1 Problem description (0-2 points)

- **Full-mark requirement**: the README provides enough context and clearly explains what the problem is and how the model is used.
- **Current state**: the problem definition has been discussed clearly (P0.md: predict next-hour active power, for power scheduling/anomaly early warning), but **README.md does not exist yet**.
- **Action items**: write README section 1 "Problem description" - 3-5 sentences: what is predicted (kWh), who uses it (households/property managers/demand management), how the model is used (API service), why it is worth doing.
- **Evidence**: the README text itself.

### 2.2 EDA (0-2 points)

- **Full-mark requirement**: deep EDA - value ranges, missingness, target variable analysis, feature importance analysis.
- **Current state**: **all material is present but scattered across discussion files and draft notebook cells**:
  - Target variable: right-skewed (skew 1.30), still bimodal after log1p (0.55, seasonal mixture); winter/summer mean difference about 2.5x (P1-1);
  - Periodicity: daily cycle (early-morning trough ~0.45, weekday 7am spike ~1.5-1.7, evening 19-21h peak ~1.85-2.05 (weekday ~1.85, weekend ~2.05, hourly plot ~1.9)), weekday/weekend curve **crossover phenomenon**, monthly seasonality (P1-1);
  - Correlation: `Global_intensity` and GAP r=1.00 (collinearity trap, decided to drop), Sub3 0.70 / Sub1 0.50 / Sub2 0.44, Voltage -0.38, unit trap (kW vs Wh -> `unmetered_kwh` feature) (P1-1);
  - Missingness: 8 segments totaling 421h (119/87/61/54/52/33/14/1), dropna + 72h warm-up strategy, total loss ~2.88% (P1);
  - Feature importance: preliminary LightGBM top15 (gap_now 694, unmetered_kwh 635, sub3_now_kwh 614, hour_sin 445, hour_cos 400; is_weekend/dow_cos at the bottom -> decision to add interaction features) (P2).
- **Gap**: the notebook is currently a working draft of 15 cells, not organized by section, missing the per-section markdown analysis text.
- **Action items**: reorganize according to the notebook plan in section 6; write up the P1-1/P2 findings as analysis text (that text is already written and can be moved over directly).
- **Evidence**: plots + text per notebook section; the EDA summary in the README.

### 2.3 Model training (0-3 points)

- **Full-mark requirement**: train multiple models (linear + tree) **and do parameter tuning**; the 3-point level requires showing the tuning process.
- **Current state**: done in substance - 5 candidates (Ridge/Lasso/Ridge_log1p/RF/LightGBM), all tuned with `TimeSeriesSplit(n_splits=4)` + GridSearchCV/RandomizedSearchCV; the validation-set comparison table and the one-shot test evaluation both exist (P2-1 code skeleton, P2-2 results).
- **Gaps and bonus items**:
  1. **Missing persistence baseline**: the comparison table has no "naive baseline" (y_hat = gap_now). project-tips explicitly recommends "Start with a baseline"; adding a baseline row makes the argument "the models really learned something" complete (extremely low cost: one line of code). **Action item: add a baseline row to the comparison in the notebook and train.py** (expected val RMSE clearly higher than 0.508; the actual run decides).
  2. The "val RMSE comparison table before/after tuning" planned in P0: currently only the post-tuning cross comparison exists; suggest adding a "best params table" (each model's best hyperparameters) to show the tuning process.
- **Evidence**: the summary table in notebook Section 8 (including baseline), the test evaluation output and the prediction plot.

### 2.4 Exporting notebook to script (0-1 point)

- **Full-mark requirement**: the training logic is extracted into a standalone script.
- **Current state**: `train.py` (128 lines) has landed (P2-1 official version): standalone runnable, payload stores model + feature_names + model_name + target_transform + metrics -> `models/model.joblib`.
- **Gap**: the `models/` directory does not exist yet (train.py has not been run or the artifacts were not kept); train.py's LGBM search space has not been narrowed as P2-2 suggested (reviewer re-run cost).
- **Action items**: (1) actually run train.py to generate `models/model.joblib` and verify; (2) (optional) narrow the LGBM search space to near the found best point to shorten reviewer re-run time; (3) the README states how to run it and the expected duration (about 10-20 minutes, depending on CPU).
- **Evidence**: train.py + run output screenshot/log.

### 2.5 Reproducibility (0-1 point)

- **Full-mark requirement**: the notebook and training script re-run without errors; the dataset is committed or has clear download instructions.
- **Current state**: good foundation - `phase0_check.py` can download from the UCI raw URL and rebuild `data/hourly.parquet`; `.gitignore` only excludes the raw txt (133MB), hourly.parquet (1.06MB) can be committed; all random seeds = 42; the feature logic is fixed in `src/features.py` (shared by train/predict).
- **Gaps**:
  1. `requirements.txt` does not exist -> the environment cannot be rebuilt in one step;
  2. `data/hourly.csv` coexists with the parquet (redundant; suggest deleting the csv or gitignoring it);
  3. `src/__pycache__/` exists and .gitignore does not exclude it;
  4. fresh clone verification has not been done yet.
- **Action items**: (1) generate a version-pinned requirements.txt (recording the actual versions in the current .venv); (2) clean up the redundant csv and __pycache__, complete .gitignore; (3) the README writes "data acquisition" (two paths: download script + parquet already committed); (4) fresh clone live test before submission (see section 10).
- **Evidence**: the README data section; a fresh clone run-through record.

### 2.6 Model deployment (0-1 point)

- **Full-mark requirement**: a deployed service (Flask, FastAPI or similar).
- **Current state**: not done - `predict.py` has not landed (P2-2 already has a complete skeleton: FastAPI + `last_timestamp` + 4x72-hour series + internal `build_features` + `/health` + `/predict`).
- **Action items**: (1) land predict.py following the P2-2 skeleton; (2) start the service locally with `uvicorn predict:app`, cut a real 72h segment from hourly.parquet to build a request, test through Swagger UI (`/docs`); (3) save screenshots to `docs/` and put them in the README.
- **Evidence**: /docs screenshot, request/response JSON examples (curl example attached in the README).

### 2.7 Dependency and environment management (0-2 points)

- **Full-mark requirement**: 2-point level = dependency file + virtual environment, and the README explains how to install and activate.
- **Current state**: `.venv` exists locally; the dependency file is missing.
- **Action items**: (1) requirements.txt (pinned versions: pandas/numpy/scikit-learn/lightgbm/matplotlib/seaborn/joblib/pyarrow/fastapi/uvicorn/pydantic); (2) the README writes venv creation, `pip install -r requirements.txt` and the startup command; (3) note the Python version (3.12; adjudication 2026-12-28: the measured cap-1 venv is Python 3.12, so the source's 3.11 / cpython-311 note is stale and superseded).
- **Evidence**: requirements.txt + the README environment section.

### 2.8 Containerization (0-2 points)

- **Full-mark requirement**: 2-point level = containerized and the README explains how to build and run.
- **Current state**: not done - Dockerfile/.dockerignore have not landed (P0 already has a skeleton: python:3.12-slim - the skeleton recorded python:3.11-slim, updated per the 2026-12-28 version adjudication; COPY requirements -> install, COPY src/models/predict.py, EXPOSE 8000, uvicorn CMD; explicitly does **not** copy data/ or notebook.ipynb).
- **Action items**: (1) write Dockerfile + .dockerignore (exclude data/, notebook.ipynb, *.csv, __pycache__, .venv, P*.md); (2) local `docker build` + `docker run -p 8000:8000` to verify /docs and /predict; (3) the README writes build/run instructions.
- **Evidence**: Dockerfile; build/run output; /docs screenshot inside the container.

### 2.9 Cloud deployment (0-2 points, bonus)

- **Full-mark requirement**: 2-point level = deployment code + a testable URL or test video/screenshot.
- **Current state**: not deployed; the plan is decided (P0 section 6): **Render free tier** (Docker environment, 512MB RAM). The dependency stack (lightgbm + sklearn + pandas + fastapi + uvicorn) is memory-safe; it sleeps after 15 minutes without traffic, cold start about 1 minute - **does not affect grading**, but the README must warn reviewers.
- **Action items**: (1) push the repo to GitHub; (2) Render -> New Web Service -> connect repo -> Docker environment -> Free instance; (3) after getting `https://xxx.onrender.com`, test through /docs with a real 72h sample; (4) screenshots (including URL, /docs, prediction response) go to the README and docs/; (5) the README states the cloud service teardown and fee-avoidance notes (required by project-tips, to avoid ongoing charges).
- **Evidence**: live URL; screenshots; the README deployment section.

### 2.10 Bonus tracks (conditional)

- **Peer review (+3 each, 3 total; not reviewing = fail)**: only if formally joining the 2026 cohort. On the formal track: capstone1 submission deadline **2027-01-04**, peer review deadline **01-11**; requires submitting the GitHub repo URL + commit ID.
- **Learning in public (tips: at most 14 links)**: the cohort track requires posting (#mlzoomcamp); the self-study track is optional. Suggest posting at least 1-2 items (EDA findings, deployment completion) - it is both a requirement and a job-search showcase.
- **This workspace's project currently proceeds on the self-study/portfolio track**; if a formal cohort submission is decided later, the submission preparation in section 10 applies directly.

### 2.11 Score overview

| Dimension | Max | Current estimate | Remaining work |
|---|---:|---|---|
| Problem description | 2 | Material ready, README missing | Write the README problem section |
| EDA | 2 | Material ready, notebook scattered | Reorganize notebook + analysis text |
| Model training | 3 | done in substance | + baseline row, + best params table |
| Export to script | 1 | train.py exists | Live-run verification + models/ artifact |
| Reproducibility | 1 | Good foundation | requirements + cleanup + fresh clone |
| Model deployment | 1 | not done | Land predict.py + test screenshots |
| Dependency management | 2 | not done | requirements.txt + README |
| Containerization | 2 | not done | Dockerfile + build/run verification |
| Cloud deployment | 2 | not done | Render deployment + screenshots |
| **Total** | **16** | About 4-5 points of material already in place | See the section 8 action list |

---

## 3. Project Scope and Boundaries

### 3.1 In scope (do)

- Single household, **next-hour** `Global_active_power` point prediction (deterministic prediction, not probabilistic intervals).
- Hourly resolution; inference interface with a 72-hour history window.
- Features: lags 1/2/3/6/12/24/48h, rolling 24/72h (mean/std/max/min), calendar sin/cos, is_weekend, hour x weekend interaction, Sub3 current/lag, `unmetered_kwh` (34 features total, see section 5).
- Models: LightGBM (main) + Ridge/Lasso (linear comparison) + RandomForest (tree comparison) + log1p transform experiment + **persistence baseline (new)**.
- Service: FastAPI (`/health` + `/predict`) + Pydantic validation (72-length hard constraint).
- Deployment: local Docker -> Render free tier.
- Documentation: README (7 elements) + notebook (8 sections) + screenshots.

### 3.2 Out of scope (explicitly not done; written into the README "limitations and future work")

- Deep learning (LSTM/TCN/Transformer) - the data volume (~33k valid rows) and the grading goal do not require it.
- Multi-household/aggregated prediction, real-time streaming ingestion (the interface is request/response, not streaming).
- Probabilistic prediction/interval estimation, anomaly detection.
- 168h (weekly) lag extension: P1-1 once asked "is 48 enough, should we add 168"; the final feature list (P2 finalized) has max lag 48h + rolling 72h, which already covers daily/bi-daily cycles; 168h is listed as future work.
- Weather/price external data fusion.
- Gradio/Streamlit UI (project-tips states plainly: they are bonus items, they **cannot replace** Flask/FastAPI + Docker).
- Automatic retraining pipeline/scheduling (advanced MLOps, beyond capstone scope).

### 3.3 Data boundaries

- Dataset: UCI Household Power Consumption (a single French household, 2006-12 -> 2010-11); **not on the course forbidden list**.
- Missingness: 8 segments totaling 421h; after feature construction a unified `dropna()` (including 72h warm-up after each segment + 72h cold start at the series head), total loss ~997h (**~2.88%**), valid samples ~33,000 hours - this strategy and these numbers must be written into the notebook/README (finalized in P1).
- Units: `Global_active_power` is kW (hourly mean); `Sub_metering_*` is Wh cumulative - the `unmetered_kwh` conversion needs /1000 (P1-1's "unit trap").
- Timezone/DST: training timestamps are used as-is; the interface assumes a **contiguous hourly series** (72 points); DST jumps are out of bounds (written into the limitations section).

### 3.4 Resource and time boundaries

- Training: CPU-only, RandomizedSearchCV (LGBM n_iter=15 / RF 8 / Ridge 5) + TimeSeriesSplit (4); train.py is estimated at **10-20 minutes** (P2-1); the README states the duration; narrow the LGBM search space if necessary.
- Memory: Render free tier 512MB - the stack is safe (assessed in P0); the model payload is small (LightGBM).
- Image: excludes data/ and notebook -> fast build; the raw txt (133MB) never enters the repo.
- Schedule: remaining work is about **4-5.5 days** (sum of the section 8 action items; P0's Phase 3-6 rough estimate is 3-6 days), see section 8.

---

## 4. Data Inventory (workspace state)

| File/directory | Size | Status and purpose |
|---|---|---|
| `data/household_power_consumption.zip` | 20.6 MB | UCI raw archive (not excluded by gitignore but suggested to exclude; phase0_check.py downloads it automatically) |
| `data/household_power_consumption.txt` | 133 MB | Extracted raw minute-level data; **already excluded by .gitignore** (done) |
| `data/hourly.parquet` | 1.06 MB | Hourly aggregated product (**suggested to commit**, so reviewers can reproduce without downloading) |
| `data/hourly.csv` | 3.4 MB | Same-content csv (redundant; **suggested to delete or gitignore**, parquet is authoritative) |
| `phase0_check.py` | 4.7 KB | Data download + cleaning + aggregation + missing statistics + parquet storage (reproducibility entry point) (done) |
| `src/features.py` | 2.4 KB | `build_features()` + `feature_columns()` (34 features + y); the consistency anchor shared by train/predict (done) |
| `train.py` | 4.1 KB | Official training script (P2-1): three-candidate tuning + 70/15/15 + payload archive (done; awaiting live run) |
| `notebook.ipynb` | 733 KB / 15 cells | Working draft: cells 1-6 (Phase 0/EDA), cell 7 (EDA conclusion markdown), cells 8-15 (Phase 2 skeleton draft); **to be reorganized into the 8-section finished product** |
| `models/` | - | **Does not exist**; train.py not run or artifacts not kept -> awaiting generation of `models/model.joblib` |
| `README.md` / `predict.py` / `requirements.txt` / `Dockerfile` / `.dockerignore` | - | **None exist**; all to be landed (skeletons ready in P0/P2-2) |
| `.gitignore` | 38 B | Only excludes the raw txt; needs `__pycache__/`, `.venv` and (optional) csv added |
| `.venv/`, `__pycache__` | - | Local environment; needs gitignore |

---

## 5. Technical Design Highlights (finalized summary)

### 5.1 Feature list (34 features, fixed in `src/features.py`)

- **Current state**: `gap_now`, `sub3_now_kwh` (Sub3/1000)
- **Lags**: gap and sub3 each lag 1/2/3/6/12/24/48 (14 features)
- **Rolling**: gap rolling 24/72 x mean/std/max/min (8 features)
- **Calendar**: hour_sin/cos, dow_sin/cos, month_sin/cos, is_weekend (7 features)
- **Interaction**: hour_sin_x_weekend, hour_cos_x_weekend (2 features; targeting the weekend crossover curves found in P1-1)
- **Physical decomposition**: `unmetered_kwh = GAP - (Sub1+Sub2+Sub3)/1000` (1 feature; ranked 2nd in preliminary importance)
- **Target**: `y = gap.shift(-1)` (not in the feature list)

**Leakage boundary** (write into the notebook Section 5 markdown): at prediction time t only data <= t may be used; y is at t+1; the rolling window at row t covers [t-w+1, t], all available - no leakage. `Global_intensity` is **excluded entirely** due to r=1.00 collinearity (P1-1 decision); `Voltage` did not enter the final list (P2 finalized).

**Collinearity warning** (P2): `unmetered_kwh` is highly correlated with `gap_now` and `sub3_now_kwh` -> harmless for tree models; **Ridge/Lasso must use StandardScaler + regularization** (the Pipeline is implemented accordingly).

### 5.2 Splitting and validation

- Split train/val/test **70/15/15 by time**, **random shuffling forbidden** (the notebook must explain why in markdown - P0 Section 5 plan).
- Tuning uses `TimeSeriesSplit(n_splits=4)` (only within train); val selects the model; **test is evaluated exactly once**.
- Known phenomena must be discussed honestly (P2-2 observation 4): test RMSE (0.4476) < val RMSE (0.508) is **seasonal drift** (val ends in late winter, test is low-load spring/summer/autumn), not leakage.

### 5.3 Interface design (finalized: P2-2 version, replacing the early P0 sketch)

`POST /predict` request: `last_timestamp` + `gap_history[72]` + `sub1_history[72]` + `sub2_history[72]` + `sub3_history[72]` (all `min_length=72, max_length=72`, oldest -> newest). The service internally assembles a 72-row DataFrame -> **calls `build_features()` directly** -> takes the last row's features -> model prediction -> returns `predicted_global_active_power_kwh` / `prediction_for_timestamp` (= last_timestamp + 1h) / `model_name`. Also `GET /health` (returns status + model_name).

Design rationale (P0/P2-2): zero rewrite of feature logic (the anchor of train/serve consistency is `src/features.py`); the 72-length constraint auto-renders in /docs, so reviewers can copy-paste the example to test.

**Acceptance points** (must test when implementing predict.py): (1) 71-length request -> 422; (2) 73-length -> 422; (3) 72-length real data segment -> returns a reasonable kWh value; (4) `build_features` produces **no NaN** in the 34 features of the last row (the 72 window exactly covers the minimum needs of lag48 and rolling72); (5) /health always responds.

### 5.4 Model artifact (payload contract)

`models/model.joblib` = `{model, feature_names, model_name, target_transform, val_RMSE, test_RMSE/MAE/R2}` (implemented in train.py). predict.py depends only on this file. Note: currently `target_transform=None` (the log1p experiment lost); if log1p is chosen in the future, the inverse-transform logic in train.py and predict.py must stay in sync (the skeleton keeps an `if TARGET_TRANSFORM == "log1p"` branch).

---

## 6. Notebook Content Plan (8 sections, mapped to the rubric)

The finished structure planned in P0; **current-state mapping**: cells 1-6 -> Section 1-6 material; cell 7 -> Section 7 conclusions; cells 8-15 -> Section 7-8 material. When reorganizing, move in the analysis text already written in P1-1/P2/P2-2.

| Section | Content | Material source | Rubric item |
|---|---|---|---|
| 1. Problem description and data loading | Problem in 3-4 sentences; UCI source, aggregation strategy (Global_* mean, Sub sum with min_count=1), about 2.07 million minute-level -> 34,589 hourly rows (2006-12-16 -> 2010-11-26, per phase0_check.py output) | P0 section 2, P1 Section 1 skeleton, phase0_check.py | Problem description, reproducibility |
| 2. Target variable analysis | Time-series overview plot (47 months), distribution skew 1.30 -> log1p 0.55 still bimodal (seasonal mixture), winter/summer 2.5x; "whether log1p is adopted is decided by the Phase 2 validation set" | P1-1 finding 1 | EDA |
| 3. Temporal periodicity | Hour/day-of-week/month mean plots, weekday vs weekend crossover (7am spike, higher early morning, longer evening peak) -> supports sin/cos + interaction features | P1-1 finding 2 | EDA |
| 4. Correlation analysis | Heatmap; Global_intensity r=1.00 trap and the drop decision; Sub channel incremental information; unit trap -> unmetered_kwh | P1-1 finding 3 | EDA |
| 5. Missingness and cleaning strategy | List of 8 segments (421h), dropna + warm-up natural loss (2.88%), why ffill/segmented modeling was not chosen, cold-start explanation | P1 strategy table, P1-1 Section 5 skeleton | EDA (methodological depth) |
| 6. Preliminary feature importance | LightGBM quick probe (explicitly labeled EDA use), top15 plot, decisions (interaction features, collinearity warning, who was excluded) | P1-1 Section 6 skeleton, P2 interpretation | EDA (feature importance) |
| 7. Feature engineering and splitting | The 34-feature list and leakage boundary explanation; 70/15/15 time-series split (why random split is forbidden); TimeSeriesSplit CV | P2 finalized, P2-1 Section 7 | Model training (methodology) |
| 8. Model comparison, tuning and final evaluation | **New persistence baseline row**; 5-model tuning (best params table + val summary table); log1p experiment conclusion; one-shot test evaluation; prediction plot (**use the P2-2 reindex-corrected version**, missing segments show breaks); seasonal drift discussion; one sentence on the "shrinkage to the mean" phenomenon | P2-1 Section 8, P2-2 results and observations | Model training (3 points) |
| (tail) Export note | Points to train.py/predict.py; the notebook is positioned as an "exploration record" | P0 section 2 Section 8 | Export script |

**Plot correction** (P2-2 observation 5): the test-set prediction plot must first `reindex` back to the full hourly index before plotting, so missing segments show breaks rather than diagonal straight lines; the README also carries this plot.

---

## 7. README Content Plan (7 elements + deployment section)

Per the project-tips "documentation" requirements, the README outline:

1. **Problem statement**: what is predicted, who benefits, how the model is used (section 2.1 content).
2. **Dataset**: UCI source link, scale (2.07 million minute-level -> hourly), field brief, two acquisition paths (phase0_check.py auto-download / `data/hourly.parquet` already committed), cleaning and missingness strategy summary (~2.88% loss).
3. **EDA summary**: 4 core findings (seasonal bimodality, daily/weekly crossover, collinearity trap, missing segments) + 1-2 representative plots.
4. **Modeling method and metrics**: feature list summary, 70/15/15 time-series split, 5-model + baseline comparison table (val/test), best model LightGBM and its best params.
5. **How to run**: venv creation, `pip install -r requirements.txt`, `python train.py` (expected duration), `uvicorn predict:app` startup, Python version 3.12.
6. **API usage examples**: curl request/response JSON examples (72-length constraint explanation) + /docs and /health notes + screenshots.
7. **Containerization and deployment**: `docker build` / `docker run` instructions, Render deployment steps and the **live URL**, cold-start reminder (15-minute sleep, ~1-minute cold start), cloud service teardown/fee-avoidance notes.
8. **Known limitations and future work**: the section 3.2 out-of-scope list + DST boundary + future directions such as 168h lags/weather data/probabilistic prediction.
9. (optional) **Architecture diagram**: data -> features.py -> models -> FastAPI -> Docker -> Render, one simple diagram (suggested by tips).

---

## 8. Execution Flow Plan (remaining work list)

Phase status: P0 done -> P1 done -> P2 modeling done -> **items below pending** (the order is the suggested execution order; total estimate 4-5.5 days):

| # | Action item | Output/acceptance criteria | Estimate |
|---|---|---|---|
| 1 | **Reorganize the notebook into 8 sections**: move in P1-1/P2/P2-2 analysis text; Section 8 adds the baseline row and best params table; prediction plot switched to the reindex version; seasonal drift discussion | The notebook re-runs end to end without errors; every section has markdown conclusions | 0.5-1 day |
| 2 | **Enhance train.py**: add a persistence baseline to the comparison logic (y_hat = gap_now); optionally narrow the LGBM search space | `python train.py` runs standalone, generates `models/model.joblib`, prints val (including baseline) and test metrics | 0.5 day |
| 3 | **Land predict.py** (P2-2 skeleton) + local testing of the 5 acceptance points (section 5.3) | /docs testable; 71/73 lengths -> 422; a real 72h segment returns a reasonable value; screenshots saved to docs/ | 0.5 day |
| 4 | **requirements.txt + cleanup**: pin versions; delete hourly.csv or gitignore it; complete .gitignore (__pycache__/.venv) | After a fresh clone, pip install is enough to run train.py | 0.5 day |
| 5 | **Dockerfile + .dockerignore** (P0 skeleton) + local build/run verification | /docs and /predict testable inside the container; the image excludes data/notebook | 0.5 day |
| 6 | **Render deployment** (P0 section 6 steps) + live verification + screenshots | Get `https://xxx.onrender.com`; /docs passes live testing; screenshots into the README | 0.5 day |
| 7 | **Full README.md** (the 7+2 elements of section 7) | A reviewer can complete the "clone -> run -> API test" flow within 10 minutes | 0.5-1 day |
| 8 | **Pre-submission fresh clone test + self-check list** (section 10) + (conditional) learning in public posts, cohort submission | Self-check list fully ticked; the repo has a meaningful name (e.g. `household-power-forecast`) | 0.5 day |

Dependencies: 1 -> 2 can run in parallel; 3 depends on the models/ artifact from 2; 4 runs in parallel with 3; 5 depends on 3+4; 6 depends on 5; 7 runs throughout (finalized last); 8 last.

---

## 9. Reproducibility and Risk Control

| Risk | Mitigation |
|---|---|
| Reviewer re-running train.py is too slow | The README states the expected duration (10-20 minutes); optionally narrow the LGBM search space; models/model.joblib is committed so reviewers can skip training and start the service directly |
| joblib/library version drift makes the payload unloadable | requirements.txt pins versions; the README records Python 3.12 + key library versions; the payload carries model_name/feature_names for self-checks |
| Render free-tier cold start (~1 minute) scares reviewers | The README deployment section prominently reminds that "the first request being slow is normal"; screenshots prove usability |
| 512MB memory insufficient | The stack is assessed safe (P0); the model is small; data/ does not enter the image |
| The diagonal line in the prediction plot misread as a bug | P2-2 correction: reindex back to the full index, missing segments show breaks; the caption explains |
| test RMSE < val RMSE suspected as leakage | The notebook writes the seasonal drift explanation (val ends in late winter, test is the low-load season) + the leakage boundary argument (section 5.1) |
| The raw 133MB data accidentally committed | .gitignore already excludes the txt; suggested to exclude the zip too; the parquet (1MB) is committed |
| DST/timezone boundary | The interface assumes a contiguous hourly series; written into the README limitations section |
| train/serve feature drift | `src/features.py` is the single anchor; predict acceptance item (4) (last-row features have no NaN) + feature_names alignment check |

---

## 10. Submission and Peer Review Preparation

**Self-study/portfolio track** (current default):

1. GitHub repo: meaningful naming (e.g. `household-power-forecast`, the FAQ explicitly suggests; avoid a blank/brief README), public, containing all deliverables.
2. Record the final **commit hash** (needed if a cohort submission is pursued later).
3. Fresh clone live test: clone -> create venv -> pip install -> (optional train.py) -> docker build/run -> /docs test -> the whole path verifiable within 10 minutes (the tips' reviewer-friendly standard).
4. Screenshots and URLs archived to docs/ and into the README.

**Cohort formal track (conditional, if joining the 2026 cohort)**:

- Capstone 1 submission deadline **2027-01-04 23:00 UTC**, peer review deadline **01-11** (cohorts/2026/README); the submission form needs the repo URL + commit ID + (optional) learning in public links (<=14) + certificate name verification.
- **Must review 3 peer projects** (+3 each; not reviewing = fail); reviews score by the 16-point dimensions, focusing on effort/completeness/documentation rather than accuracy; obviously fake -> 0 points.
- Certificate condition: two passing projects (midterm + capstone1, or two capstones).

---

## 11. Pre-submission Self-check List (item by item against the rubric)

- [ ] README: problem description clear (who uses it, how), dataset source and acquisition instructions, EDA summary, model method and results table, how to run, API curl examples, Docker build/run instructions, **live URL**, limitations and future work
- [ ] notebook: 8 sections complete, every section has markdown analysis, re-runnable end to end, prediction plot is the reindex-corrected version, includes the baseline comparison and best params table, seasonal drift discussion
- [ ] train.py: runs standalone, generates models/model.joblib, prints metrics (including baseline), README notes the duration
- [ ] predict.py: /health + /predict, 72-length hard constraint (71/73 -> 422 tested), real sample tested through, screenshots into docs/
- [ ] src/features.py: shared by train/predict, feature_names aligned, last-row features have no NaN
- [ ] requirements.txt: versions pinned, installable after fresh clone
- [ ] Dockerfile + .dockerignore: the image excludes data/notebook, build/run verified
- [ ] Render: live /docs tested, URL in the README, cold-start reminder
- [ ] .gitignore: raw txt/zip, __pycache__, .venv, (redundant csv); hourly.parquet committed
- [ ] repo: meaningful name, commit hash recorded, fresh clone 10-minute verification path
- [ ] (conditional) learning in public post links; (conditional) 3 peer review assignments completed
- [ ] Section 8 model comparison completeness: persistence baseline row, per-model best params table, val comparison table (RMSE/MAE/R2), test evaluated once and noted
- [ ] No plagiarism: no reuse of others' projects, my own other course/bootcamp projects, this course's midterm or past-batch projects (violation = 0 points for that project)
- [ ] Numerical honesty: every metric in the report matches the actual output of the notebook/train.py (no hand-copied old numbers)

---

## Appendix: Source Material Index

- Grading and process requirements: `machine-learning-zoomcamp\projects\README.md`, `how-to.md`, `project-tips.md`; `cohorts\2026\README.md`, `cohorts\2026\projects.md` (the detail compilation is in `course-notes\99-projects-homework.md`).
- Project discussions: P0.md (architecture/interface/deployment/schedule), P1.md (Phase 0 conclusions/cleaning strategy/EDA plan), P1-1.md (EDA four big findings/Section 5-6 skeletons), P2.md (feature importance interpretation/feature finalization), P2-1.md (Section 7-8 code/train.py official version), P2-2.md (results interpretation/predict.py skeleton/execution checklist).
- Code state: `train.py`, `phase0_check.py`, `src/features.py`, `notebook.ipynb` (15 cells), `data\`, `.gitignore`.
- Course reference files: `course-notes\` (the "project reference points" sections of the module MDs for 02-regression/03-classification/04-evaluation/05-deployment/06-trees/09-serverless/10-kubernetes etc. can serve as methodology cross-checks during implementation).
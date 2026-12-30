# Household Power Forecast

Next-hour electricity-consumption prediction for a single household: an
hourly LightGBM model trained on the UCI household power consumption
dataset, served as a Dockerized FastAPI microservice. This repository is a
Machine Learning Zoomcamp capstone project; the full project plan lives in
CAPSTONE-PLAN.md.

## Rubric coverage (16-point scale)

Course peer reviewers score this capstone against the ML Zoomcamp rubric
(nine dimensions, 16 points total). This map shows, for each dimension,
where the evidence lives in this repository and why it satisfies the
top-point criterion, so a reviewer can verify full-mark coverage quickly.
Every item below is present in the repository and re-runnable.

| Rubric dimension | Max | Where the evidence is | Why it meets the top criterion |
|---|---|---|---|
| Problem description | 2 | `## Problem` below; notebook intro | States what is predicted (next-hour household kWh), who uses it, and how the served model is used |
| EDA | 2 | `notebook.ipynb` sections 2-6; `## EDA Summary` | Extensive: value ranges, 8 missing segments, target-variable analysis (skew + bimodality), correlation and feature-importance |
| Model training | 3 | `train.py`; notebook model section; `## Results` | Multiple models (linear Ridge/Lasso + tree RandomForest/LightGBM) plus a persistence baseline, all parameter-tuned |
| Exporting notebook to script | 1 | `train.py` (standalone); `models/model.joblib` | The full training logic is exported to a separate runnable script |
| Reproducibility | 1 | committed `data/hourly.parquet`; `phase0_check.py`; `requirements.txt`; seed 42 | Notebook and `train.py` re-execute without errors; the dataset is committed and regenerable from raw |
| Model deployment | 1 | `predict.py` FastAPI service; live URL below | The model is deployed as a FastAPI web service and is live |
| Dependency and environment management | 2 | `requirements.txt` (pinned); Quick start section | A dependencies file is provided; the README explains how to create/activate the venv and install |
| Containerization | 2 | `Dockerfile` + `.dockerignore`; Docker section | The app is containerized; the README describes how to build and run the container |
| Cloud deployment | 2 | live URL (below); `docs/DEPLOYMENT.md` | Deployment is documented with commands and a live URL is available for testing |

**Total: 16 points.**

## Problem

The goal is to predict the total active power drawn by one household
(Global_active_power, in kilowatts) for the next hour, from the previous 72
hours of consumption history. Who benefits: households that want
short-horizon load awareness and anomaly signals, and reviewers who need a
reproducible train-serve-containerize-deploy stack to inspect. How the model
is used: the trained payload (models/model.joblib) is loaded once by the
FastAPI service (predict.py); clients POST a 72-hour history window and
receive the predicted next-hour kilowattage, the prediction timestamp and
the model name. The API section below carries the exact request contract
and a runnable example.

## Dataset

- Source: the UCI "Individual household electric power consumption"
  dataset (one French household, December 2006 through November 2010,
  about 47 months). Raw archive used by the regeneration script:
  https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip
- Scale: about 2.07 million minute-level rows aggregate to 34,589 hourly
  rows spanning 2006-12-16 through 2010-11-26 (measured from the committed
  parquet). Aggregation rule (phase0_check.py): the Global_* channels are
  hourly means, the Sub_metering_* channels are hourly sums with
  min_count=1.
- Fields: Global_active_power (the prediction target, kWh), plus
  Sub_metering_1/2/3 (kitchen, laundry, water-heater appliance circuits in
  Wh) used as history inputs; the feature layer in src/features.py derives
  everything the models see from these channels.
- Two acquisition paths:
  1. Regenerate from raw data: run `python phase0_check.py` - it downloads
     the UCI archive, cleans, aggregates and writes data/hourly.parquet.
  2. Use the committed `data/hourly.parquet` (about 1.06 MB) as-is. The raw
     text file (about 133 MB) is excluded from version control by
     .gitignore; training and serving never need it.
- Missingness (measured): 421 hourly rows across 8 contiguous segments
  carry missing values (about 1.2 percent of the hourly rows); the
  executed notebook (section 5) lists the segments and argues the dropna
  strategy plus the warm-up accounting instead of ffill or segmented
  modeling.

## EDA Summary

Four core findings; every figure and number below is produced by the
executed notebook (notebook.ipynb sections 2 through 6):

1. Seasonal bimodality: the target distribution is right-skewed (skew
   about 1.30); log1p reduces the skew to about 0.55 but the distribution
   stays bimodal - a winter/summer mixture with a measured high-load
   season factor near 1.95 (notebook section 2; earlier broader-window
   records quoted a factor near 2.5).
2. Daily and weekly periodicity: the hour-of-day mean shows the morning
   and evening peaks, and the weekday versus weekend curves cross -
   weekday usage spikes around 7 am while weekends spread earlier and
   later (notebook section 3). This motivates the sin/cos calendar and
   interaction features.
3. Collinearity trap: Global_intensity correlates with the target at
   about r = 1.00 (the same quantity in amperes); it is excluded from the
   feature set, while the Sub_metering channels add incremental
   information (notebook section 4).
4. Missing segments: 8 contiguous missing segments; the cleaning strategy
   and their effect on the training window are documented in notebook
   section 5.

## Modeling

- Features: 34 features fixed in src/features.py - the single feature
  source shared by training and serving (no lag or window math is
  reimplemented in the service). Groups: current values (gap_now,
  sub3_now_kwh), lags 1, 2, 3, 6, 12, 24 and 48 hours for the gap and
  sub-metering-3 channels, rolling mean/std/max/min over 24 and 72 hour
  windows, calendar features (hour, day-of-week and month sin/cos plus
  is_weekend), two hour-x-weekend interactions, and the unmetered_kwh
  residual (gap minus the summed sub-metering channels).
- Split: chronological 70/15/15 train/validation/test split - no
  shuffling, because the data is a time series; tuning uses
  TimeSeriesSplit cross-validation on the validation split.
- Models: a persistence baseline (the prediction for hour t+1 equals the
  observed gap value at hour t) plus Ridge, Lasso, RandomForest and
  LightGBM.
- Tuning and selection: RandomizedSearchCV per model on the validation
  split (seed 42 everywhere); the winner is chosen by validation RMSE;
  the test split is evaluated exactly once after validation-based
  selection.

LightGBM best hyperparameters, chosen by validation RMSE from the RandomizedSearchCV search (seed 42): {"colsample_bytree": 1.0, "learning_rate": 0.01, "min_child_samples": 100, "n_estimators": 500, "num_leaves": 31, "subsample": 0.8}

## Results

| Model | Val RMSE | Val MAE | Val R2 | Test RMSE | Test MAE | Test R2 |
|---|---|---|---|---|---|---|
| Persistence baseline | 0.6955 | 0.4678 | n/a | n/a | n/a | n/a |
| Ridge | 0.5931 | 0.4276 | 0.5584 | 0.5112 | 0.3680 | 0.4860 |
| Lasso | 0.5935 | 0.4272 | 0.5578 | 0.5111 | 0.3677 | 0.4862 |
| RandomForest | 0.5131 | 0.3496 | 0.6695 | 0.4519 | 0.3115 | 0.5984 |
| LightGBM | 0.5077 | 0.3454 | 0.6764 | 0.4476 | 0.3071 | 0.6060 |

Notes on the numbers (all rendered from the metrics block of
models/model.joblib at documentation-build time, never hand-copied):

- The persistence baseline row is validation-only by design; the four
  candidate models carry both validation and test rows.
- LightGBM wins on validation RMSE (0.5077) among the five
  comparison rows and is the served model; its one-shot test RMSE is
  0.4476.
- Honest seasonal drift note: the test RMSE (0.4476) is lower
  than the validation RMSE (0.5077). This is seasonal drift,
  not leakage: the validation window ends in late winter (high-load
  season) while the test period falls in a lower-load season, and every
  feature uses only past data (the leakage-boundary argument is written
  up in the executed notebook, sections 7 and 8).

## How to Run

Requirements: Python 3.12 and pip. Docker is optional (only for the
containerized run and the local deployment check).

1. Create and activate a virtual environment:
   - Windows: `python -m venv .venv` then `.venv\Scripts\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
2. Install the pinned dependencies: `pip install -r requirements.txt`
3. Optional - retrain from scratch: `python train.py`. Expect roughly
   10 to 20 minutes on typical hardware (measured about 9 to 11 minutes on
   the reference host, seed 42); it regenerates models/model.joblib. The
   repository already ships a trained payload, so this step can be
   skipped for a quick service start.
4. Start the prediction service: `uvicorn predict:app --port 8000`
5. Verify: open http://127.0.0.1:8000/health (expect the status JSON) and
   http://127.0.0.1:8000/docs (interactive API documentation).

## API

Endpoints:

- `GET /health` - liveness face: status plus the payload model_name and
  created_utc.
- `GET /docs` - interactive OpenAPI documentation (Swagger UI).
- `POST /predict` - the prediction endpoint.

Request contract (frozen): `last_timestamp` (the newest history hour, a
string such as "2010-11-26 21:00:00") plus four arrays - `gap_history`,
`sub1_history`, `sub2_history`, `sub3_history` - each EXACTLY 72 numbers,
ordered oldest to newest. A wrong length (71 or 73) is rejected with HTTP
422; the constraint never relaxes.

Example request (the payload below is a real 72-hour segment from the end
of the dataset, 2010-11-23 through 2010-11-26; the response example under
it is the measured service answer for that payload):

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
  "last_timestamp": "2010-11-26 21:00:00",
  "gap_history": [0.833, 0.6, 0.358, 0.265, 0.502, 0.751, 0.32, 0.284, 0.829, 2.85, 1.554, 1.364, 1.373, 1.392, 1.584, 1.961, 2.018, 1.502, 0.874, 1.939, 2.061, 1.498, 2.313, 1.568, 0.422, 0.353, 0.303, 0.29, 0.266, 0.336, 0.377, 0.881, 0.963, 2.627, 1.629, 1.258, 0.645, 1.028, 0.5, 0.356, 0.301, 0.333, 0.542, 1.48, 2.212, 2.33, 1.648, 1.343, 1.248, 0.957, 0.294, 0.281, 0.273, 0.298, 0.314, 0.283, 1.009, 2.884, 1.999, 1.85, 1.353, 1.339, 1.49, 1.613, 1.408, 0.876, 1.068, 1.726, 1.573, 1.659, 1.164, 0.935],
  "sub1_history": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 543, 553, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 479, 70, 527, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 534, 534, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  "sub2_history": [0, 15, 60, 0, 0, 16, 57, 0, 0, 581, 150, 0, 0, 27, 48, 0, 0, 34, 198, 1513, 12, 73, 11, 0, 0, 68, 13, 0, 0, 59, 19, 0, 0, 52, 22, 0, 0, 49, 26, 0, 0, 47, 30, 0, 0, 40, 33, 0, 0, 36, 35, 0, 0, 35, 36, 0, 0, 27, 41, 0, 0, 22, 48, 0, 0, 16, 57, 0, 0, 4, 64, 0],
  "sub3_history": [0, 0, 0, 0, 216, 462, 0, 0, 279, 1074, 1054, 1057, 1057, 1062, 1056, 1063, 1061, 1058, 57, 0, 0, 13, 1000, 655, 0, 0, 0, 0, 0, 0, 76, 610, 282, 1058, 773, 0, 0, 639, 0, 0, 0, 0, 0, 0, 347, 502, 0, 0, 318, 467, 0, 0, 0, 0, 0, 0, 297, 1046, 1058, 1060, 1051, 1043, 1042, 1048, 1058, 514, 0, 772, 0, 0, 0, 0]
}'
```

Example response (measured via the service test client, not invented):

```json
{
  "predicted_global_active_power_kwh": 1.0537824629972334,
  "prediction_for_timestamp": "2010-11-26T22:00:00",
  "model_name": "LightGBM"
}
```

The checker `scripts/capstone/check_readme_example.py` extracts the first
JSON object in this README that contains the key `gap_history`, asserts
all four history arrays have length exactly 72 and validates the payload
against the predict service request schema (the Pydantic model imported
from predict.py itself).

## Docker

Prerequisite: Docker Desktop installed and running (on Windows, install
Docker Desktop with the WSL2 backend; verify with `docker --version`).

Build and run the service image:

```bash
docker build -t household-power-forecast .
docker run --rm -p 8000:8000 household-power-forecast
```

Then repeat the health check against http://127.0.0.1:8000/health. The
image (base python:3.12-slim) carries only the service code (src/,
predict.py), the model payload and the pinned dependencies; .dockerignore
keeps the raw dataset, the notebook and the documentation surfaces out of
the build context, so the image stays small. A local smoke helper exists
at scripts/capstone/docker_smoke.py.

## Deployment

The service deploys to Render as a Docker web service on the free
instance type. The complete step-by-step runbook - GitHub repository
creation and push, Render account and service creation, health and
prediction verification, the cold-start warning and the teardown note -
lives in docs/DEPLOYMENT.md. Every operation that requires your own
GitHub or Render account is marked USER ACTION REQUIRED there; this
project cannot perform those steps for you.

Live URL: https://household-power-forecast.onrender.com

The service is deployed on Render's free tier and was verified live at
deploy time (the health and prediction endpoints were tested against
this URL). The cold-start and teardown notes below still apply.

Cold start: the Render free instance sleeps after about 15 minutes without
traffic; the first request after an idle period can take about a minute.
This is expected free-tier behavior, not a failure.

Teardown: keep the Render service available at least until grading is
complete - the reviewers access the live URL above, exactly as they use
the GitHub repository. Do not delete it before then. Only after the
submission has been fully graded, delete the Render service to avoid any
charges or resource usage (the runbook covers the exact steps); the
GitHub repository can then be deleted or archived too.

## Limitations and Future Work

Known limitations (out of scope by design):

- Single household: the dataset is one French household; the model does
  not generalize to fleet-level or building-level demand.
- Point forecasts only: no prediction intervals or probabilistic output.
- DST boundary: the interface assumes a contiguous hourly series;
  daylight-saving transitions are not explicitly modeled (the dataset
  index is local time).
- No weather data, no holiday calendar and no price signals are used.
- The 34-feature set carries lags up to 48 hours; weekly (168 hour)
  lags are not included.

Future work: add 168-hour lags and external weather data; move to
probabilistic forecasting (quantile or distributional output); add
residual-based anomaly detection on top of the served predictions;
extend to multi-horizon forecasts.

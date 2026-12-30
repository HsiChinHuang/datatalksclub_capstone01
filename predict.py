# predict.py
"""FastAPI prediction service for the capstone hourly power model.

Request contract (frozen, CAPSTONE-PLAN.md section 5.3): last_timestamp plus
four 72-length hourly series (gap_history, sub1_history, sub2_history,
sub3_history), ordered oldest to newest. The service rebuilds a 72-row
hourly DataFrame, calls src.features.build_features (the single feature
source shared with training - no lag or window math is reimplemented here),
selects the final feature row, predicts the next-hour Global_active_power
and answers with the predicted kWh, the prediction timestamp
(last_timestamp plus one hour) and the model name.

Default run: uvicorn predict:app --host 0.0.0.0 --port 8000
"""
import joblib
import json
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.features import build_features, feature_columns

MODEL_PATH = Path(__file__).resolve().parent / "models" / "model.joblib"
WINDOW = 72

# Load the payload once at module import and fail fast on feature drift
# (ac6): the payload feature_names list must equal feature_columns exactly
# in order and length, otherwise this module raises instead of importing.
payload = joblib.load(MODEL_PATH)
if payload["feature_names"] != feature_columns():
    raise RuntimeError(
        "FEATURE_DRIFT: payload feature_names do not equal "
        "src.features.feature_columns in exact order and length"
    )

MODEL = payload["model"]
MODEL_NAME = payload["model_name"]
CREATED_UTC = payload["created_utc"]
FEATURE_NAMES = payload["feature_names"]

# --- Interactive landing-page playground ---------------------------------
# PLAYGROUND_SAMPLE is the last valid 72-hour window of the committed
# dataset (identical to the README API example). It is embedded so the
# landing page is self-contained: the container image deliberately does
# not ship the raw parquet (.dockerignore excludes data/).
PLAYGROUND_SAMPLE = {
    "last_timestamp": '2010-11-26 21:00:00',
    "gap_history": [
        0.833, 0.6, 0.358, 0.265, 0.502, 0.751, 0.32, 0.284, 0.829, 2.85, 1.554, 1.364,
        1.373, 1.392, 1.584, 1.961, 2.018, 1.502, 0.874, 1.939, 2.061, 1.498, 2.313, 1.568,
        0.422, 0.353, 0.303, 0.29, 0.266, 0.336, 0.377, 0.881, 0.963, 2.627, 1.629, 1.258,
        0.645, 1.028, 0.5, 0.356, 0.301, 0.333, 0.542, 1.48, 2.212, 2.33, 1.648, 1.343,
        1.248, 0.957, 0.294, 0.281, 0.273, 0.298, 0.314, 0.283, 1.009, 2.884, 1.999, 1.85,
        1.353, 1.339, 1.49, 1.613, 1.408, 0.876, 1.068, 1.726, 1.573, 1.659, 1.164, 0.935
    ],
    "sub1_history": [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 543, 553, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 479, 70, 527,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 534, 534,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    ],
    "sub2_history": [
        0, 15, 60, 0, 0, 16, 57, 0, 0, 581, 150, 0,
        0, 27, 48, 0, 0, 34, 198, 1513, 12, 73, 11, 0,
        0, 68, 13, 0, 0, 59, 19, 0, 0, 52, 22, 0,
        0, 49, 26, 0, 0, 47, 30, 0, 0, 40, 33, 0,
        0, 36, 35, 0, 0, 35, 36, 0, 0, 27, 41, 0,
        0, 22, 48, 0, 0, 16, 57, 0, 0, 4, 64, 0
    ],
    "sub3_history": [
        0, 0, 0, 0, 216, 462, 0, 0, 279, 1074, 1054, 1057,
        1057, 1062, 1056, 1063, 1061, 1058, 57, 0, 0, 13, 1000, 655,
        0, 0, 0, 0, 0, 0, 76, 610, 282, 1058, 773, 0,
        0, 639, 0, 0, 0, 0, 0, 0, 347, 502, 0, 0,
        318, 467, 0, 0, 0, 0, 0, 0, 297, 1046, 1058, 1060,
        1051, 1043, 1042, 1048, 1058, 514, 0, 772, 0, 0, 0, 0
    ],
}

# PAGE_TEMPLATE renders the two-tier landing page (a simple one-click demo
# plus a collapsed advanced JSON editor). The __SAMPLE_JSON__ placeholder is
# replaced at request time with the sample payload as a JavaScript literal.
PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Household Power Forecast</title>
<style>
body { font-family: sans-serif; max-width: 780px; margin: 32px auto; padding: 0 16px; line-height: 1.5; color: #1a1a1a; }
h1 { font-size: 1.5em; margin-bottom: 0.2em; }
h2 { font-size: 1.15em; }
.card { border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin: 16px 0; }
label { display: block; margin: 10px 0 4px; }
input[type=number] { padding: 6px; width: 130px; }
button { padding: 8px 16px; cursor: pointer; margin-right: 8px; }
.result { margin-top: 12px; font-weight: bold; min-height: 1.2em; }
details { margin: 16px 0; }
summary { cursor: pointer; font-weight: bold; }
textarea { width: 100%; height: 180px; font-family: monospace; font-size: 12px; box-sizing: border-box; }
.muted { color: #555; font-size: 0.92em; }
a { color: #0a7; }
</style>
</head>
<body>
<h1>Household Power Forecast</h1>
<p>Next-hour household active power prediction (LightGBM), served as a Dockerized FastAPI microservice.</p>

<div class="card">
<h2>Try it: predict the next hour</h2>
<p class="muted">Pre-filled with the last 72 hours of the dataset (2010-11-23 to 2010-11-26). Change the latest hour's power value, then click Predict to see how the next-hour forecast responds.</p>
<label>Latest hour power (kWh):
<input type="number" id="latest" step="0.001"></label>
<button onclick="predictSimple()">Predict</button>
<div class="result" id="result"></div>
</div>

<details>
<summary>Advanced: edit the full 72-hour input</summary>
<p class="muted">Edit any value in the JSON below (the four 72-length history arrays and the timestamp), then click Predict. Reset restores the sample.</p>
<label>Request JSON:</label>
<textarea id="adv" spellcheck="false"></textarea>
<div>
<button onclick="predictAdvanced()">Predict</button>
<button onclick="resetAdvanced()">Reset to sample</button>
</div>
<div class="result" id="result2"></div>
</details>

<p>Links: <a href="/docs">/docs</a> (interactive API) | <a href="/health">/health</a> | <a href="https://github.com/HsiChinHuang/datatalksclub_capstone01">source on GitHub</a></p>

<script>
var SAMPLE = __SAMPLE_JSON__;

function latestValue() { return SAMPLE.gap_history[SAMPLE.gap_history.length - 1]; }
function resetAdvanced() { document.getElementById('adv').value = JSON.stringify(SAMPLE, null, 2); }
function showResult(id, d) {
  document.getElementById(id).innerHTML = 'Predicted next-hour power: <b>' +
    d.predicted_global_active_power_kwh.toFixed(3) + ' kWh</b> for ' +
    d.prediction_for_timestamp + ' (model: ' + d.model_name + ')';
}
function showError(id, msg) { document.getElementById(id).innerText = 'Error: ' + msg; }
function post(body, id) {
  fetch('/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
    .then(function (r) { return r.json().then(function (j) { return { ok: r.ok, body: j }; }); })
    .then(function (x) { if (x.ok) { showResult(id, x.body); } else { showError(id, JSON.stringify(x.body)); } })
    .catch(function (e) { showError(id, String(e)); });
}
function predictSimple() {
  var v = parseFloat(document.getElementById('latest').value);
  if (isNaN(v)) { showError('result', 'please enter a number'); return; }
  var gap = SAMPLE.gap_history.slice();
  gap[gap.length - 1] = v;
  post({ last_timestamp: SAMPLE.last_timestamp, gap_history: gap,
         sub1_history: SAMPLE.sub1_history, sub2_history: SAMPLE.sub2_history,
         sub3_history: SAMPLE.sub3_history }, 'result');
}
function predictAdvanced() {
  var body;
  try { body = JSON.parse(document.getElementById('adv').value); }
  catch (e) { showError('result2', 'invalid JSON: ' + e); return; }
  post(body, 'result2');
}
document.getElementById('latest').value = latestValue();
resetAdvanced();
</script>
</body>
</html>
"""

app = FastAPI(
    title="capstone predict service",
    description=(
        "Next-hour Global_active_power prediction from a 72-hour history "
        "window (oldest to newest)."
    ),
)


@app.get("/", include_in_schema=False)
def root() -> HTMLResponse:
    """Friendly landing page: a one-click prediction demo plus a collapsed
    advanced editor, so a reviewer can experience the service immediately
    instead of seeing a bare 404 or a technical schema."""
    sample_json = json.dumps(PLAYGROUND_SAMPLE, separators=(",", ":"))
    return HTMLResponse(PAGE_TEMPLATE.replace("__SAMPLE_JSON__", sample_json))


class PredictRequest(BaseModel):
    """Frozen 72-hour request contract; min_length and max_length never relax."""

    last_timestamp: str
    gap_history: list[float] = Field(..., min_length=WINDOW, max_length=WINDOW)
    sub1_history: list[float] = Field(..., min_length=WINDOW, max_length=WINDOW)
    sub2_history: list[float] = Field(..., min_length=WINDOW, max_length=WINDOW)
    sub3_history: list[float] = Field(..., min_length=WINDOW, max_length=WINDOW)


class PredictResponse(BaseModel):
    """The three frozen response keys."""

    predicted_global_active_power_kwh: float
    prediction_for_timestamp: str
    model_name: str


@app.get("/health")
def health() -> dict:
    """Always-on health face: status plus payload model_name and created_utc."""
    return {"status": "ok", "model_name": MODEL_NAME, "created_utc": CREATED_UTC}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """Rebuild the 72-row window, reuse src.features, predict the next hour."""
    try:
        last_ts = pd.Timestamp(req.last_timestamp)
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail="last_timestamp is not a parseable timestamp",
        ) from exc
    if pd.isna(last_ts):
        # pd.Timestamp("NaT") and pd.Timestamp("") parse to NaT without
        # raising; date_range(end=NaT) would otherwise raise outside the
        # guard above and surface as HTTP 500 instead of the contractual 422.
        raise HTTPException(
            status_code=422,
            detail="last_timestamp is not a parseable timestamp",
        )
    index = pd.date_range(end=last_ts, periods=WINDOW, freq="h")
    window = pd.DataFrame(
        {
            "Global_active_power": req.gap_history,
            "Sub_metering_1": req.sub1_history,
            "Sub_metering_2": req.sub2_history,
            "Sub_metering_3": req.sub3_history,
        },
        index=index,
    )
    features = build_features(window)
    final_row = features.iloc[-1][FEATURE_NAMES]
    frame = pd.DataFrame([final_row.to_numpy()], columns=FEATURE_NAMES)
    prediction = MODEL.predict(frame)[0]
    return PredictResponse(
        predicted_global_active_power_kwh=float(prediction),
        prediction_for_timestamp=(last_ts + pd.Timedelta(hours=1)).isoformat(),
        model_name=MODEL_NAME,
    )

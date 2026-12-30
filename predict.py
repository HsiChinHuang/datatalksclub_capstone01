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

app = FastAPI(
    title="capstone predict service",
    description=(
        "Next-hour Global_active_power prediction from a 72-hour history "
        "window (oldest to newest)."
    ),
)


@app.get("/", include_in_schema=False)
def root() -> HTMLResponse:
    """Friendly landing page: a reviewer who opens the bare service URL
    sees what this is and where to click, instead of a bare 404."""
    html = (
        "<html><body style=\"font-family: sans-serif; max-width: 760px; "
        "margin: 40px auto; line-height: 1.5;\">"
        "<h2>Household Power Forecast</h2>"
        "<p>Next-hour household active power prediction (LightGBM), served "
        "as a Dockerized FastAPI microservice.</p>"
        "<p><b>Start here:</b></p>"
        "<ul>"
        "<li><a href=\"/docs\">/docs</a> - interactive API documentation "
        "(Swagger UI)</li>"
        "<li><a href=\"/health\">/health</a> - liveness check</li>"
        "<li><code>POST /predict</code> - send a 72-hour history window, "
        "get the next-hour kWh back (runnable example in the repo README)"
        "</li>"
        "</ul>"
        "<p>Source, trained model and deployment runbook: see the GitHub "
        "repository README and docs/DEPLOYMENT.md.</p>"
        "</body></html>"
    )
    return HTMLResponse(html)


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

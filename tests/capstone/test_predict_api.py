# tests/capstone/test_predict_api.py
"""Acceptance suite for the cap-6 predict service.

PEP 420 namespace packages: no __init__.py files anywhere under tests/;
dotted unittest selection (tests.capstone.test_predict_api.<Class>) works
from the repo root. fastapi.testclient.TestClient is in-process (no live
network). The real-sample fixture locates the LAST CONTIGUOUS VALID
72-hour segment of data/hourly.parquet at runtime - no hardcoded
timestamps. starlette.testclient may emit a StarletteDeprecationWarning
about httpx at import - warning only, TestClient functions.
"""
import importlib
import sys
import unittest
from pathlib import Path
from unittest import mock

import joblib
import pandas as pd
from fastapi.testclient import TestClient

import predict
from src.features import build_features, feature_columns

ROOT = Path(__file__).resolve().parents[2]
PARQUET_PATH = ROOT / "data" / "hourly.parquet"
MODEL_PATH = ROOT / "models" / "model.joblib"
REQUIRED_COLUMNS = [
    "Global_active_power",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
WINDOW = 72
RESPONSE_KEYS = {
    "predicted_global_active_power_kwh",
    "prediction_for_timestamp",
    "model_name",
}


def locate_last_valid_window() -> pd.DataFrame:
    """Locate the last contiguous valid 72-hour segment at runtime.

    Read data/hourly.parquet (the index is already datetime), drop rows
    with NaN in the four required columns, split the surviving index into
    contiguous hourly runs (consecutive diff exactly 1h), take the last
    run spanning at least 71 hours, and use its final 72 rows. Raises
    RuntimeError (arm WINDOW_SHORT) when no such run exists.
    """
    df = pd.read_parquet(PARQUET_PATH)
    df = df.dropna(subset=REQUIRED_COLUMNS).sort_index()
    index_series = df.index.to_series()
    diffs = index_series.diff()
    run_id = diffs.ne(pd.Timedelta(hours=1)).cumsum()
    last_run = None
    for _, group in index_series.groupby(run_id):
        if len(group) >= WINDOW:
            last_run = group
    if last_run is None:
        raise RuntimeError("WINDOW_SHORT: no contiguous valid 72-hour run found")
    return df.loc[last_run[-WINDOW:]]


_WINDOW_DF = locate_last_valid_window()


def _base_payload() -> dict:
    """A length-72 request body built from the runtime window fixture."""
    window = _WINDOW_DF
    return {
        "last_timestamp": window.index[-1].isoformat(),
        "gap_history": window["Global_active_power"].tolist(),
        "sub1_history": window["Sub_metering_1"].tolist(),
        "sub2_history": window["Sub_metering_2"].tolist(),
        "sub3_history": window["Sub_metering_3"].tolist(),
    }


def _payload_model_name() -> str:
    return joblib.load(MODEL_PATH)["model_name"]


class TestHealth(unittest.TestCase):
    """ac1: GET /health returns 200, status ok, payload model_name."""

    def test_health_returns_200_ok_status_and_payload_model_name(self):
        client = TestClient(predict.app)
        response = client.get("/health")
        self.assertEqual(response.status_code, 200, "HEALTH_STATUS_CODE")
        body = response.json()
        self.assertEqual(body.get("status"), "ok", "HEALTH_STATUS")
        expected_name = _payload_model_name()
        self.assertTrue(expected_name, "HEALTH_MODEL_NAME payload model_name empty")
        self.assertEqual(body.get("model_name"), expected_name, "HEALTH_MODEL_NAME")


class TestLengthValidation(unittest.TestCase):
    """ac2: 71 and 73 lengths answer 422; the 72-length fixture answers 200."""

    def test_length_71_rejected_with_422(self):
        payload = _base_payload()
        payload["gap_history"] = payload["gap_history"][:71]
        response = TestClient(predict.app).post("/predict", json=payload)
        self.assertEqual(response.status_code, 422, "LEN_71_NOT_422")

    def test_length_73_rejected_with_422(self):
        payload = _base_payload()
        payload["gap_history"] = payload["gap_history"] + [payload["gap_history"][-1]]
        response = TestClient(predict.app).post("/predict", json=payload)
        self.assertEqual(response.status_code, 422, "LEN_73_NOT_422")

    def test_length_72_fixture_accepted_with_200(self):
        response = TestClient(predict.app).post("/predict", json=_base_payload())
        self.assertEqual(response.status_code, 200, "LEN_72_NOT_200")


class TestRealSamplePrediction(unittest.TestCase):
    """ac3: the runtime-located real window predicts with the frozen shape."""

    def test_real_window_predicts_with_exact_keys_and_range(self):
        window = _WINDOW_DF
        response = TestClient(predict.app).post("/predict", json=_base_payload())
        self.assertEqual(response.status_code, 200, "PRED_STATUS")
        body = response.json()
        self.assertEqual(set(body.keys()), RESPONSE_KEYS, "PRED_KEYS")
        value = body["predicted_global_active_power_kwh"]
        self.assertGreater(value, 0, "PRED_RANGE")
        self.assertLess(value, 12, "PRED_RANGE")
        expected_ts = (window.index[-1] + pd.Timedelta(hours=1)).isoformat()
        self.assertEqual(body["prediction_for_timestamp"], expected_ts, "PRED_TS")
        self.assertEqual(body["model_name"], _payload_model_name(), "PRED_MODEL_NAME")


class TestFeatureCompleteness(unittest.TestCase):
    """ac4: build_features on the runtime window has no NaN in the final row."""

    def test_final_row_has_no_nan_across_all_feature_columns(self):
        columns = feature_columns()
        self.assertEqual(len(columns), 34, "FEATURE_LEN")
        features = build_features(_WINDOW_DF)
        final_row = features.iloc[-1]
        nan_columns = [name for name in columns if pd.isna(final_row[name])]
        self.assertEqual(nan_columns, [], "NAN_FINAL_ROW " + str(nan_columns))


class TestPayloadAlignment(unittest.TestCase):
    """ac6: payload feature_names equal feature_columns; drift fails fast."""

    def test_payload_feature_names_equal_feature_columns(self):
        payload = joblib.load(MODEL_PATH)
        self.assertEqual(
            len(payload["feature_names"]), len(feature_columns()), "FEATURE_LEN"
        )
        self.assertEqual(payload["feature_names"], feature_columns(), "FEATURE_DRIFT")

    def test_startup_failfast_on_drift(self):
        real = joblib.load(MODEL_PATH)
        drifted = dict(real)
        drifted["feature_names"] = list(reversed(real["feature_names"]))
        sys.modules.pop("predict", None)
        try:
            with mock.patch("joblib.load", return_value=drifted):
                with self.assertRaises(RuntimeError):
                    importlib.import_module("predict")
        finally:
            sys.modules.pop("predict", None)
            importlib.import_module("predict")


if __name__ == "__main__":
    unittest.main()

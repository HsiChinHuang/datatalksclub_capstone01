# src/features.py
import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 6, 12, 24, 48]
ROLL_WINDOWS = [24, 72]

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    df: hourly DataFrame, index is datetime,
        containing Global_active_power and Sub_metering_1/2/3.
    Returns the feature table (index aligned with df), with target column y = gap.shift(-1).
    """
    feat = pd.DataFrame(index=df.index)
    gap = df["Global_active_power"]

    feat["gap_now"] = gap
    feat["sub3_now_kwh"] = df["Sub_metering_3"] / 1000.0

    for lag in LAGS:
        feat[f"gap_lag_{lag}"] = gap.shift(lag)
        feat[f"sub3_lag_{lag}"] = df["Sub_metering_3"].shift(lag) / 1000.0

    for w in ROLL_WINDOWS:
        feat[f"gap_roll_mean_{w}"] = gap.rolling(w).mean()
        feat[f"gap_roll_std_{w}"] = gap.rolling(w).std()
        feat[f"gap_roll_max_{w}"] = gap.rolling(w).max()
        feat[f"gap_roll_min_{w}"] = gap.rolling(w).min()

    h = df.index.hour
    dow = df.index.day_of_week
    month = df.index.month
    weekend = (dow >= 5).astype(int)

    feat["hour_sin"] = np.sin(2 * np.pi * h / 24)
    feat["hour_cos"] = np.cos(2 * np.pi * h / 24)
    feat["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    feat["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    feat["month_sin"] = np.sin(2 * np.pi * month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * month / 12)
    feat["is_weekend"] = weekend

    feat["hour_sin_x_weekend"] = feat["hour_sin"] * weekend
    feat["hour_cos_x_weekend"] = feat["hour_cos"] * weekend

    sub_sum_kwh = (
        df["Sub_metering_1"] + df["Sub_metering_2"] + df["Sub_metering_3"]
    ) / 1000.0
    feat["unmetered_kwh"] = gap - sub_sum_kwh

    feat["y"] = gap.shift(-1)
    return feat

def feature_columns() -> list[str]:
    """Return the formal model input column name order, shared by train and predict."""
    cols = [
        "gap_now", "sub3_now_kwh",
        *[f"gap_lag_{l}" for l in LAGS],
        *[f"sub3_lag_{l}" for l in LAGS],
        *[f"gap_roll_{stat}_{w}"
          for w in ROLL_WINDOWS
          for stat in ("mean", "std", "max", "min")],
        "hour_sin", "hour_cos",
        "dow_sin", "dow_cos",
        "month_sin", "month_cos",
        "is_weekend",
        "hour_sin_x_weekend", "hour_cos_x_weekend",
        "unmetered_kwh",
    ]
    return cols

"""
train.py - final model training and saving
Run: python train.py
Output: models/model.joblib
"""
import warnings
from pathlib import Path
import datetime
import platform

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import build_features, feature_columns

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "hourly.parquet"
MODEL_PATH = ROOT / "models" / "model.joblib"

SEED = 42


def rmse(yt, yp):
    return float(np.sqrt(mean_squared_error(yt, yp)))


def main():
    MODEL_PATH.parent.mkdir(exist_ok=True)
    hourly = pd.read_parquet(DATA_PATH)
    feat = build_features(hourly).dropna()
    feature_names = feature_columns()

    n = len(feat)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    train = feat.iloc[:train_end]
    val = feat.iloc[train_end:val_end]
    test = feat.iloc[val_end:]

    X_train, y_train = train[feature_names], train["y"]
    X_val, y_val = val[feature_names], val["y"]
    X_test, y_test = test[feature_names], test["y"]

    tscv = TimeSeriesSplit(n_splits=4)

    # Persistence baseline: the prediction for hour t+1 equals the observed
    # gap_now value at hour t (carried forward), evaluated on the same
    # validation split with the same RMSE and MAE helpers.
    baseline_pred = val["gap_now"].to_numpy()
    baseline_val_rmse = rmse(y_val, baseline_pred)
    baseline_val_mae = mean_absolute_error(y_val, baseline_pred)

    # Ridge
    ridge_search = RandomizedSearchCV(
        Pipeline([("scaler", StandardScaler()), ("ridge", Ridge())]),
        {"ridge__alpha": [0.1, 1, 10, 100, 1000]},
        n_iter=5, cv=tscv, scoring="neg_root_mean_squared_error",
        random_state=SEED, n_jobs=-1,
    ).fit(X_train, y_train)
    ridge_best = ridge_search.best_estimator_

    # Lasso: StandardScaler plus regularization (collinearity decision)
    lasso_search = RandomizedSearchCV(
        Pipeline([("scaler", StandardScaler()), ("lasso", Lasso(random_state=SEED))]),
        {"lasso__alpha": [0.0001, 0.001, 0.01, 0.1, 1, 10]},
        n_iter=6, cv=tscv, scoring="neg_root_mean_squared_error",
        random_state=SEED, n_jobs=-1,
    ).fit(X_train, y_train)
    lasso_best = lasso_search.best_estimator_

    # LightGBM
    lgb_search = RandomizedSearchCV(
        lgb.LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1),
        {
            "n_estimators": [300, 500, 800],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "num_leaves": [15, 31, 63, 127],
            "min_child_samples": [20, 50, 100],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
        },
        n_iter=15, cv=tscv, scoring="neg_root_mean_squared_error",
        random_state=SEED, n_jobs=1,
    ).fit(X_train, y_train)
    lgb_best = lgb_search.best_estimator_

    # RandomForest
    rf_search = RandomizedSearchCV(
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        {
            "n_estimators": [200, 400],
            "max_depth": [10, 20, None],
            "min_samples_leaf": [1, 5, 10],
            "max_features": ["sqrt", 1.0],
        },
        n_iter=8, cv=tscv, scoring="neg_root_mean_squared_error",
        random_state=SEED, n_jobs=1,
    ).fit(X_train, y_train)
    rf_best = rf_search.best_estimator_

    candidates = {
        "Ridge": ridge_best,
        "Lasso": lasso_best,
        "LightGBM": lgb_best,
        "RandomForest": rf_best,
    }

    # Validation metrics for every candidate; selection uses validation only.
    val_metrics = {}
    for name, model in candidates.items():
        pred = model.predict(X_val)
        val_metrics[name] = {
            "RMSE": rmse(y_val, pred),
            "MAE": mean_absolute_error(y_val, pred),
            "R2": r2_score(y_val, pred),
        }

    print("Validation RMSE:")
    print(f"  {'Baseline':14s} {baseline_val_rmse:.4f}")
    for name in ("Ridge", "Lasso", "RandomForest", "LightGBM"):
        score = val_metrics[name]["RMSE"]
        print(f"  {name:14s} {score:.4f}")

    best_name = min(val_metrics, key=lambda k: val_metrics[k]["RMSE"])
    best_model = candidates[best_name]
    print(f"Selected: {best_name}")

    # Test evaluation: selection is frozen on validation first; each
    # candidate is then scored on the test split exactly once after
    # selection, for reporting in the payload only (no test-driven
    # selection).
    test_metrics = {}
    for name, model in candidates.items():
        pred = model.predict(X_test)
        test_metrics[name] = {
            "RMSE": rmse(y_test, pred),
            "MAE": mean_absolute_error(y_test, pred),
            "R2": r2_score(y_test, pred),
        }
    print("Selected model test metrics:",
          {k: round(v, 4) for k, v in test_metrics[best_name].items()})

    payload = {
        "model": best_model,
        "feature_names": feature_names,
        "model_name": best_name,
        "target_transform": None,  # raw GAP target; "log1p" only if a log transform is applied
        "metrics": {
            "baseline_val": {
                "RMSE": baseline_val_rmse,
                "MAE": baseline_val_mae,
            },
            "models": {
                name: {"val": val_metrics[name], "test": test_metrics[name]}
                for name in ("Ridge", "Lasso", "RandomForest", "LightGBM")
            },
        },
        "best_params": {
            "Ridge": ridge_search.best_params_,
            "Lasso": lasso_search.best_params_,
            "RandomForest": rf_search.best_params_,
            "LightGBM": lgb_search.best_params_,
        },
        "library_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "joblib": joblib.__version__,
        },
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    joblib.dump(payload, MODEL_PATH)
    print(f"Saved -> {MODEL_PATH}")


if __name__ == "__main__":
    main()

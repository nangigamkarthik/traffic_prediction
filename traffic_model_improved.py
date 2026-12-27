from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "processed" / "traffic_training_rebuilt.csv"
MODEL_PATH = ROOT / "models" / "traffic_model.pkl"
METRICS_PATH = ROOT / "reports" / "metrics.json"
CONTRACT_PATH = ROOT / "reports" / "model_contract.json"
SCATTER_PLOT_PATH = ROOT / "reports" / "prediction_scatter.png"

TARGET_COLUMN = "traffic_volume"
TIME_COLUMN = "ts"

RAW_FEATURE_COLUMNS = [
    "lat",
    "lon",
    "road_condition",
    "event_flag",
    "holiday",
    "weekday",
    "hour",
    "avg_speed_kmh",
    "occupancy",
    "weather_temp_c",
    "weather_rain_mm",
]

DERIVED_FEATURE_COLUMNS = [
    "is_peak",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
]

CATEGORICAL_FEATURES = ["road_condition"]
NUMERIC_FEATURES = [
    "lat",
    "lon",
    "event_flag",
    "holiday",
    "weekday",
    "hour",
    "avg_speed_kmh",
    "occupancy",
    "weather_temp_c",
    "weather_rain_mm",
    "is_peak",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
]


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{DATA_PATH}'. Run rebuild_dataset.py first."
        )

    df = pd.read_csv(DATA_PATH, low_memory=False)
    df[TIME_COLUMN] = pd.to_datetime(df[TIME_COLUMN], errors="coerce")
    df = df.dropna(subset=[TIME_COLUMN, TARGET_COLUMN]).copy()
    df = df.sort_values([TIME_COLUMN, "segment_id"]).reset_index(drop=True)
    return add_derived_features(df)


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    enriched_df = df.copy()
    enriched_df["hour"] = pd.to_numeric(enriched_df["hour"], errors="coerce").fillna(0).astype(int)
    enriched_df["weekday"] = (
        pd.to_numeric(enriched_df["weekday"], errors="coerce").fillna(0).astype(int)
    )
    enriched_df["is_peak"] = enriched_df["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    enriched_df["hour_sin"] = np.sin(2 * np.pi * enriched_df["hour"] / 24.0)
    enriched_df["hour_cos"] = np.cos(2 * np.pi * enriched_df["hour"] / 24.0)
    enriched_df["weekday_sin"] = np.sin(2 * np.pi * enriched_df["weekday"] / 7.0)
    enriched_df["weekday_cos"] = np.cos(2 * np.pi * enriched_df["weekday"] / 7.0)
    return enriched_df


def split_by_time(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    unique_timestamps = np.sort(df[TIME_COLUMN].unique())
    split_index = int(len(unique_timestamps) * (1 - test_fraction))
    split_index = min(max(split_index, 1), len(unique_timestamps) - 1)
    split_timestamp = pd.Timestamp(unique_timestamps[split_index])

    train_df = df[df[TIME_COLUMN] < split_timestamp].copy()
    test_df = df[df[TIME_COLUMN] >= split_timestamp].copy()

    if train_df.empty or test_df.empty:
        raise ValueError("Time split produced an empty train or test set.")

    return train_df, test_df, split_timestamp


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    regressor = HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_iter=250,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=0.1,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def evaluate_model(model: Pipeline, test_df: pd.DataFrame) -> tuple[dict, np.ndarray]:
    X_test = test_df[RAW_FEATURE_COLUMNS + DERIVED_FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]
    predictions = model.predict(X_test)

    metrics = {
        "r2": float(r2_score(y_test, predictions)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions, squared=False)),
        "mape": float(np.mean(np.abs((y_test - predictions) / np.clip(y_test, 1, None))) * 100),
    }
    return metrics, predictions


def save_prediction_scatter(y_true: pd.Series, y_pred: np.ndarray) -> None:
    if plt is None:
        print("Skipping prediction scatter plot because matplotlib is not installed.")
        return

    sample_size = min(5000, len(y_true))
    sample_indices = np.linspace(0, len(y_true) - 1, sample_size, dtype=int)

    plt.figure(figsize=(8, 6))
    plt.scatter(y_true.iloc[sample_indices], y_pred[sample_indices], alpha=0.2, s=10)
    min_val = float(min(y_true.min(), y_pred.min()))
    max_val = float(max(y_true.max(), y_pred.max()))
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", linewidth=2)
    plt.xlabel("Actual Traffic Volume")
    plt.ylabel("Predicted Traffic Volume")
    plt.title("Actual vs Predicted Traffic Volume")
    plt.tight_layout()
    plt.savefig(SCATTER_PLOT_PATH)
    plt.close()


def save_contract(train_df: pd.DataFrame, split_timestamp: pd.Timestamp, metrics: dict) -> None:
    numeric_defaults = {
        column: float(train_df[column].median())
        for column in [
            "avg_speed_kmh",
            "occupancy",
            "weather_temp_c",
            "weather_rain_mm",
            "lat",
            "lon",
        ]
    }

    contract = {
        "dataset_path": str(DATA_PATH.relative_to(ROOT)),
        "model_path": str(MODEL_PATH.relative_to(ROOT)),
        "target_column": TARGET_COLUMN,
        "raw_feature_columns": RAW_FEATURE_COLUMNS,
        "derived_feature_columns": DERIVED_FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "time_split": {
            "strategy": "chronological",
            "split_timestamp": split_timestamp.isoformat(),
        },
        "supported_categories": {
            "road_condition": sorted(train_df["road_condition"].astype(str).unique().tolist()),
        },
        "default_inputs": {
            **numeric_defaults,
            "road_condition": str(train_df["road_condition"].mode().iloc[0]),
            "event_flag": int(train_df["event_flag"].median()),
            "holiday": int(train_df["holiday"].median()),
            "weekday": int(train_df["weekday"].median()),
            "hour": int(train_df["hour"].median()),
        },
        "training_metrics": metrics,
        "notes": [
            "This model is trained only on the rebuilt real sensor dataset.",
            "Synthetic scenario data is intentionally excluded from supervised training.",
            "count_total and vehicle subtype counts are excluded to avoid leakage into the target.",
        ],
    }

    CONTRACT_PATH.write_text(json.dumps(contract, indent=2), encoding="utf-8")


def main() -> None:
    print(f"Loading rebuilt training dataset from '{DATA_PATH}'...")
    df = load_dataset()
    print(f"Loaded {len(df):,} rows.")

    train_df, test_df, split_timestamp = split_by_time(df, test_fraction=0.2)
    print(
        f"Chronological split complete. Train rows: {len(train_df):,}, "
        f"test rows: {len(test_df):,}, split timestamp: {split_timestamp}."
    )

    pipeline = build_pipeline()
    X_train = train_df[RAW_FEATURE_COLUMNS + DERIVED_FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    print("Training HistGradientBoostingRegressor on the rebuilt dataset...")
    pipeline.fit(X_train, y_train)

    metrics, predictions = evaluate_model(pipeline, test_df)
    print("Evaluation complete.")
    print(json.dumps(metrics, indent=2))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    METRICS_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    save_prediction_scatter(test_df[TARGET_COLUMN], predictions)
    save_contract(train_df, split_timestamp, metrics)
    METRICS_PATH.write_text(
        json.dumps(
            {
                "model_name": "HistGradientBoostingRegressor",
                "dataset": str(DATA_PATH.relative_to(ROOT)),
                "train_rows": int(len(train_df)),
                "test_rows": int(len(test_df)),
                "split_timestamp": split_timestamp.isoformat(),
                **metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Model saved to '{MODEL_PATH}'.")
    print(f"Metrics saved to '{METRICS_PATH}'.")
    print(f"Model contract saved to '{CONTRACT_PATH}'.")
    if plt is not None:
        print(f"Prediction scatter saved to '{SCATTER_PLOT_PATH}'.")


if __name__ == "__main__":
    main()

"""Compare the saved traffic model with simple historical baselines.

Run after training with ``python model_evaluation.py``. The report evaluates the
same chronological holdout used by ``traffic_model_improved.py`` and writes
JSON and Markdown summaries under ``reports/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from traffic_model_improved import (
    DATA_PATH,
    MODEL_PATH,
    RAW_FEATURE_COLUMNS,
    DERIVED_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_COLUMN,
    load_dataset,
    split_by_time,
)


ROOT = Path(__file__).resolve().parent
REPORTS_DIR = ROOT / "reports"
JSON_PATH = REPORTS_DIR / "evaluation_summary.json"
MARKDOWN_PATH = REPORTS_DIR / "evaluation_summary.md"
SOURCE_PATH = ROOT / "traffic_volume.csv"


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    denominator = float(np.abs(actual).sum())
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2": float(r2_score(actual, predicted)),
        "wape_pct": float(np.abs(actual - predicted).sum() / denominator * 100)
        if denominator
        else 0.0,
    }


def historical_mean_predictions(
    train_df: pd.DataFrame, test_df: pd.DataFrame, keys: list[str]
) -> np.ndarray:
    """Predict from training-only group means, with a global-mean fallback."""
    group_means = train_df.groupby(keys, observed=True)[TARGET_COLUMN].mean()
    test_keys = pd.MultiIndex.from_frame(test_df[keys])
    predictions = test_keys.map(group_means).to_numpy(dtype=float)
    return np.where(np.isfinite(predictions), predictions, train_df[TARGET_COLUMN].mean())


def grouped_metrics(
    evaluation_df: pd.DataFrame, group_column: str
) -> list[dict[str, int | str | float]]:
    results = []
    for group_value, group_df in evaluation_df.groupby(group_column, sort=True):
        item: dict[str, int | str | float] = {group_column: group_value}
        item["rows"] = int(len(group_df))
        for model_name in ("model", "segment_hour", "segment_hour_weekday"):
            metrics = calculate_metrics(
                group_df["actual"].to_numpy(), group_df[model_name].to_numpy()
            )
            item[f"{model_name}_mae"] = metrics["mae"]
            item[f"{model_name}_wape_pct"] = metrics["wape_pct"]
        results.append(item)
    return results


def data_audit(df: pd.DataFrame) -> dict:
    rows_per_timestamp = df.groupby(TIME_COLUMN).size()
    audit = {
        "processed_dataset": str(DATA_PATH.relative_to(ROOT)),
        "rows": int(len(df)),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "unique_segments": int(df["segment_id"].nunique()),
        "unique_timestamps": int(df[TIME_COLUMN].nunique()),
        "rows_per_timestamp_min": int(rows_per_timestamp.min()),
        "rows_per_timestamp_max": int(rows_per_timestamp.max()),
        "unique_coordinate_pairs": int(df[["lat", "lon"]].drop_duplicates().shape[0]),
        "start_timestamp": df[TIME_COLUMN].min().isoformat(),
        "end_timestamp": df[TIME_COLUMN].max().isoformat(),
        "source_file_exists": SOURCE_PATH.exists(),
        "provenance_note": (
            "The rebuild code labels traffic_volume.csv as real sensor data and derives "
            "traffic_volume from count_total. The repository does not document the "
            "upstream provider, collection method, or sensor validation, so that claim "
            "cannot be independently verified from these files."
        ),
    }
    if SOURCE_PATH.exists():
        audit["source_columns"] = list(pd.read_csv(SOURCE_PATH, nrows=0).columns)
    return audit


def markdown_report(report: dict) -> str:
    lines = [
        "# Model Evaluation Summary",
        "",
        f"- Dataset: `{report['data_audit']['processed_dataset']}`",
        f"- Rows: {report['data_audit']['rows']:,}; segments: {report['data_audit']['unique_segments']}",
        f"- Data range: {report['data_audit']['start_timestamp']} to {report['data_audit']['end_timestamp']}",
        f"- Chronological holdout starts: {report['holdout']['start_timestamp']}",
        f"- Holdout rows: {report['holdout']['rows']:,}",
        "",
        "## Overall Holdout Metrics",
        "",
        "| Predictor | MAE | RMSE | R² | WAPE |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = {
        "model": "Saved model",
        "segment_hour": "Segment + hour mean",
        "segment_hour_weekday": "Segment + hour + weekday mean",
    }
    for key, label in labels.items():
        metrics = report["overall_metrics"][key]
        lines.append(
            f"| {label} | {metrics['mae']:.2f} | {metrics['rmse']:.2f} | "
            f"{metrics['r2']:.4f} | {metrics['wape_pct']:.2f}% |"
        )

    lines.extend(["", "## Error by Segment", "", "| Segment | Rows | Model MAE | Segment/hour MAE | Segment/hour/weekday MAE |", "|---|---:|---:|---:|---:|"])
    worst_segments = sorted(
        report["by_segment"], key=lambda item: item["model_mae"], reverse=True
    )[:10]
    for row in worst_segments:
        lines.append(
            f"| {row['segment_id']} | {row['rows']:,} | {row['model_mae']:.2f} | "
            f"{row['segment_hour_mae']:.2f} | {row['segment_hour_weekday_mae']:.2f} |"
        )

    lines.extend(["", "## Error by Hour", "", "| Hour | Rows | Model MAE | Segment/hour MAE | Segment/hour/weekday MAE |", "|---:|---:|---:|---:|---:|"])
    for row in report["by_hour"]:
        lines.append(
            f"| {int(row['hour']):02d}:00 | {row['rows']:,} | {row['model_mae']:.2f} | "
            f"{row['segment_hour_mae']:.2f} | {row['segment_hour_weekday_mae']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Data Provenance",
            "",
            report["data_audit"]["provenance_note"],
            "",
            "The historical means use training-period rows only. The model and baselines use the same chronological holdout.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}. Train it first.")

    df = load_dataset()
    train_df, test_df, split_timestamp = split_by_time(df, test_fraction=0.2)
    model = joblib.load(MODEL_PATH)
    model_columns = RAW_FEATURE_COLUMNS + DERIVED_FEATURE_COLUMNS

    evaluation_df = test_df[[TIME_COLUMN, "segment_id", "hour", "weekday", TARGET_COLUMN]].copy()
    evaluation_df["actual"] = test_df[TARGET_COLUMN].to_numpy(dtype=float)
    evaluation_df["model"] = model.predict(test_df[model_columns])
    evaluation_df["segment_hour"] = historical_mean_predictions(
        train_df, test_df, ["segment_id", "hour"]
    )
    evaluation_df["segment_hour_weekday"] = historical_mean_predictions(
        train_df, test_df, ["segment_id", "hour", "weekday"]
    )

    report = {
        "data_audit": data_audit(df),
        "holdout": {
            "strategy": "chronological 80/20 split by unique timestamp",
            "split_timestamp": split_timestamp.isoformat(),
            "start_timestamp": test_df[TIME_COLUMN].min().isoformat(),
            "end_timestamp": test_df[TIME_COLUMN].max().isoformat(),
            "rows": int(len(test_df)),
        },
        "overall_metrics": {
            name: calculate_metrics(
                evaluation_df["actual"].to_numpy(), evaluation_df[name].to_numpy()
            )
            for name in ("model", "segment_hour", "segment_hour_weekday")
        },
        "by_segment": grouped_metrics(evaluation_df, "segment_id"),
        "by_hour": grouped_metrics(evaluation_df, "hour"),
    }

    REPORTS_DIR.mkdir(exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    MARKDOWN_PATH.write_text(markdown_report(report), encoding="utf-8")
    print(f"Evaluation report saved to {MARKDOWN_PATH}")
    print(f"Structured metrics saved to {JSON_PATH}")
    print(json.dumps(report["overall_metrics"], indent=2))


if __name__ == "__main__":
    main()

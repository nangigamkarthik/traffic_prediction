from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "processed"
SUMMARY_PATH = ROOT / "DATASET_REBUILD_SUMMARY.md"
SUMMARY_JSON_PATH = ROOT / "dataset_rebuild_summary.json"

REAL_DATA_PATH = ROOT / "traffic_volume.csv"
SYNTHETIC_DATA_PATH = ROOT / "synthetic_traffic_data.csv"


REAL_TRAINING_COLUMNS = [
    "ts",
    "segment_id",
    "lat",
    "lon",
    "road_condition",
    "event_flag",
    "holiday",
    "weekday",
    "day_type",
    "hour",
    "is_peak",
    "avg_speed_kmh",
    "occupancy",
    "weather_temp_c",
    "weather_rain_mm",
    "traffic_volume",
]

SCENARIO_COLUMNS = [
    "road_name",
    "area",
    "event_name",
    "road_condition",
    "event_flag",
    "hour",
    "avg_speed_kmh",
    "scenario_traffic_volume",
]


def normalize_road_condition(value: object) -> str:
    mapping = {
        "normal": "normal",
        "rainy": "rain_affected",
        "construction": "under_construction",
        "under_construction": "under_construction",
        "accident": "accident",
        "flooded": "flooded",
    }
    cleaned = str(value).strip().lower().replace(" ", "_")
    return mapping.get(cleaned, cleaned)


def normalize_event_name(value: object) -> str:
    return str(value).strip().lower().replace(" ", "_")


def build_real_training_dataset(real_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    original_rows = len(real_df)

    real_df = real_df.copy()
    real_df["ts"] = pd.to_datetime(real_df["ts"], errors="coerce")
    real_df = real_df.dropna(subset=["ts"]).sort_values(["segment_id", "ts"]).reset_index(drop=True)

    real_df["road_condition"] = real_df["road_condition"].map(normalize_road_condition)
    real_df["weekday"] = pd.to_numeric(real_df["weekday"], errors="coerce").astype("Int64")
    real_df["hour"] = pd.to_numeric(real_df["hour"], errors="coerce").astype("Int64")
    real_df["is_peak"] = real_df["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    real_df["day_type"] = real_df["weekday"].map(lambda x: "weekend" if x in (5, 6) else "weekday")

    # The real sensor dataset uses count_total as the observed target.
    real_df["traffic_volume"] = pd.to_numeric(real_df["count_total"], errors="coerce")
    real_df = real_df.dropna(subset=["traffic_volume"]).copy()
    real_df["traffic_volume"] = real_df["traffic_volume"].astype(int)

    # Remove any exact duplicate sensor records before training exports.
    deduped_df = real_df.drop_duplicates().reset_index(drop=True)

    training_df = deduped_df[REAL_TRAINING_COLUMNS].copy()
    training_df["ts"] = training_df["ts"].dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    training_df["source_dataset"] = "real_sensor"

    segment_catalog = (
        deduped_df.groupby("segment_id", as_index=False)
        .agg(lat=("lat", "first"), lon=("lon", "first"))
        .sort_values("segment_id")
        .reset_index(drop=True)
    )

    summary = {
        "input_rows": int(original_rows),
        "rows_after_timestamp_cleaning": int(len(real_df)),
        "rows_after_deduplication": int(len(deduped_df)),
        "duplicates_removed": int(len(real_df) - len(deduped_df)),
        "target_column": "traffic_volume",
        "target_source": "count_total",
        "feature_columns": [col for col in REAL_TRAINING_COLUMNS if col != "traffic_volume"],
        "leakage_columns_excluded_from_training": [
            "count_total",
            "count_car",
            "count_two_wheeler",
            "count_bus",
        ],
        "segment_count": int(segment_catalog["segment_id"].nunique()),
        "date_range": {
            "start": deduped_df["ts"].min().isoformat(),
            "end": deduped_df["ts"].max().isoformat(),
        },
    }
    return training_df, segment_catalog, summary


def build_scenario_dataset(synthetic_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    original_rows = len(synthetic_df)

    scenario_df = synthetic_df.copy()
    scenario_df["road_condition"] = scenario_df["road_condition"].map(normalize_road_condition)
    scenario_df["event_name"] = scenario_df["day_type"].map(normalize_event_name)
    scenario_df["scenario_traffic_volume"] = pd.to_numeric(
        scenario_df["traffic_volume"], errors="coerce"
    )
    scenario_df = scenario_df.dropna(subset=["scenario_traffic_volume"]).copy()
    scenario_df["scenario_traffic_volume"] = scenario_df["scenario_traffic_volume"].astype(int)

    scenario_df = scenario_df[SCENARIO_COLUMNS].drop_duplicates().reset_index(drop=True)
    scenario_df["source_dataset"] = "synthetic_scenarios"

    summary = {
        "input_rows": int(original_rows),
        "rows_after_cleaning": int(len(scenario_df)),
        "duplicates_removed": int(original_rows - len(scenario_df)),
        "renamed_columns": {
            "day_type": "event_name",
            "traffic_volume": "scenario_traffic_volume",
        },
        "notes": [
            "This dataset is kept separate from the training dataset.",
            "The original synthetic schema represents scenario/event combinations, not sensor observations.",
        ],
    }
    return scenario_df, summary


def write_summary(summary: dict) -> None:
    real_summary = summary["real_training_dataset"]
    scenario_summary = summary["scenario_dataset"]
    legacy_summary = summary["legacy_audit"]

    lines = [
        "# Dataset Rebuild Summary",
        "",
        "## What I rebuilt",
        "",
        "- Rebuilt the model training dataset from `traffic_volume.csv` only.",
        "- Kept `synthetic_traffic_data.csv` as a separate scenario dataset instead of merging it into training.",
        "- Created clean processed outputs under `processed/` and an audit JSON at `dataset_rebuild_summary.json`.",
        "",
        "## Why the old merged dataset was unsafe",
        "",
        f"- `traffic_volume_extended.csv` mixed two different schemas into one table.",
        f"- `traffic_volume_optimized.csv` had {legacy_summary['optimized_duplicate_rows']:,} duplicate rows.",
        f"- `traffic_volume_optimized.csv` had only {legacy_summary['optimized_non_null_target_rows']:,} non-null `traffic_volume` rows out of {legacy_summary['optimized_total_rows']:,}.",
        "- That meant the training script could end up learning from filled-in target values instead of real observations.",
        "",
        "## New outputs",
        "",
        "- `processed/traffic_training_rebuilt.csv`: clean training dataset from real sensor data.",
        "- `processed/segment_catalog.csv`: one row per road segment with stable coordinates.",
        "- `processed/traffic_event_scenarios_clean.csv`: cleaned synthetic event/scenario dataset for future simulations.",
        "",
        "## Real training dataset",
        "",
        f"- Input rows: {real_summary['input_rows']:,}",
        f"- Rows after timestamp cleaning: {real_summary['rows_after_timestamp_cleaning']:,}",
        f"- Rows after deduplication: {real_summary['rows_after_deduplication']:,}",
        f"- Duplicates removed: {real_summary['duplicates_removed']:,}",
        f"- Unique segments: {real_summary['segment_count']:,}",
        f"- Date range: {real_summary['date_range']['start']} to {real_summary['date_range']['end']}",
        f"- Target column: `{real_summary['target_column']}` derived from `{real_summary['target_source']}`",
        "",
        "### Training features kept",
        "",
    ]

    lines.extend([f"- `{column}`" for column in real_summary["feature_columns"]])
    lines.extend(
        [
            "",
            "### Leakage-prone columns excluded from training",
            "",
        ]
    )
    lines.extend(
        [f"- `{column}`" for column in real_summary["leakage_columns_excluded_from_training"]]
    )
    lines.extend(
        [
            "",
            "## Scenario dataset",
            "",
            f"- Input rows: {scenario_summary['input_rows']:,}",
            f"- Rows after cleaning: {scenario_summary['rows_after_cleaning']:,}",
            f"- Duplicates removed: {scenario_summary['duplicates_removed']:,}",
            "- Column rename: `day_type` -> `event_name`",
            "- Column rename: `traffic_volume` -> `scenario_traffic_volume`",
            "- Purpose: event simulation and UI scenarios, not direct supervised model training.",
            "",
            "## Recommended next step",
            "",
            "- Update the training script to use `processed/traffic_training_rebuilt.csv` and only the kept feature set.",
            "- Update the Flask app to use real segment IDs or a true road mapping instead of mixed synthetic road names.",
            "- Use the cleaned scenario dataset later for event simulation features, not for the base forecasting model.",
            "",
        ]
    )

    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


def audit_legacy_outputs() -> dict:
    optimized_path = ROOT / "traffic_volume_optimized.csv"
    if not optimized_path.exists():
        return {
            "optimized_total_rows": 0,
            "optimized_duplicate_rows": 0,
            "optimized_non_null_target_rows": 0,
        }

    optimized_df = pd.read_csv(optimized_path, low_memory=False)
    return {
        "optimized_total_rows": int(len(optimized_df)),
        "optimized_duplicate_rows": int(optimized_df.duplicated().sum()),
        "optimized_non_null_target_rows": int(optimized_df["traffic_volume"].notna().sum())
        if "traffic_volume" in optimized_df.columns
        else 0,
    }


def main() -> None:
    PROCESSED_DIR.mkdir(exist_ok=True)

    real_df = pd.read_csv(REAL_DATA_PATH, low_memory=False)
    synthetic_df = pd.read_csv(SYNTHETIC_DATA_PATH, low_memory=False)

    training_df, segment_catalog, real_summary = build_real_training_dataset(real_df)
    scenario_df, scenario_summary = build_scenario_dataset(synthetic_df)
    legacy_summary = audit_legacy_outputs()

    training_output = PROCESSED_DIR / "traffic_training_rebuilt.csv"
    segment_output = PROCESSED_DIR / "segment_catalog.csv"
    scenario_output = PROCESSED_DIR / "traffic_event_scenarios_clean.csv"

    training_df.to_csv(training_output, index=False)
    segment_catalog.to_csv(segment_output, index=False)
    scenario_df.to_csv(scenario_output, index=False)

    summary = {
        "outputs": {
            "training_dataset": str(training_output.relative_to(ROOT)),
            "segment_catalog": str(segment_output.relative_to(ROOT)),
            "scenario_dataset": str(scenario_output.relative_to(ROOT)),
        },
        "real_training_dataset": real_summary,
        "scenario_dataset": scenario_summary,
        "legacy_audit": legacy_summary,
    }

    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_summary(summary)

    print("Dataset rebuild complete.")
    print(f"Training dataset: {training_output}")
    print(f"Segment catalog: {segment_output}")
    print(f"Scenario dataset: {scenario_output}")
    print(f"Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "processed" / "traffic_training_rebuilt.csv"
REPORTS_DIR = ROOT / "reports"
SUMMARY_JSON_PATH = REPORTS_DIR / "analysis_summary.json"
SUMMARY_MD_PATH = REPORTS_DIR / "analysis_summary.md"

WEEKDAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at '{DATA_PATH}'. Run rebuild_dataset.py first."
        )

    df = pd.read_csv(DATA_PATH, low_memory=False)
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df = df.dropna(subset=["ts", "traffic_volume"]).copy()
    return df


def compute_summary(df: pd.DataFrame) -> dict:
    hourly_mean = df.groupby("hour")["traffic_volume"].mean().round(2)
    weekday_mean = df.groupby("weekday")["traffic_volume"].mean().round(2)
    road_condition_mean = df.groupby("road_condition")["traffic_volume"].mean().round(2)
    top_segments = (
        df.groupby("segment_id")["traffic_volume"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .round(2)
    )

    peak_hour = int(hourly_mean.idxmax())
    quiet_hour = int(hourly_mean.idxmin())

    summary = {
        "dataset_path": str(DATA_PATH.relative_to(ROOT)),
        "row_count": int(len(df)),
        "segment_count": int(df["segment_id"].nunique()),
        "date_range": {
            "start": df["ts"].min().isoformat(),
            "end": df["ts"].max().isoformat(),
        },
        "traffic_volume": {
            "mean": float(round(df["traffic_volume"].mean(), 2)),
            "median": float(round(df["traffic_volume"].median(), 2)),
            "min": int(df["traffic_volume"].min()),
            "max": int(df["traffic_volume"].max()),
        },
        "hourly_mean": {str(int(k)): float(v) for k, v in hourly_mean.items()},
        "weekday_mean": {
            WEEKDAY_LABELS[int(k)]: float(v) for k, v in weekday_mean.items()
        },
        "road_condition_mean": {
            str(k): float(v) for k, v in road_condition_mean.items()
        },
        "top_segments_by_average_volume": {
            str(k): float(v) for k, v in top_segments.items()
        },
        "peak_hour": {
            "hour": peak_hour,
            "average_volume": float(hourly_mean.loc[peak_hour]),
        },
        "quiet_hour": {
            "hour": quiet_hour,
            "average_volume": float(hourly_mean.loc[quiet_hour]),
        },
        "peak_vs_offpeak": {
            "peak_average": float(round(df[df["is_peak"] == 1]["traffic_volume"].mean(), 2)),
            "offpeak_average": float(round(df[df["is_peak"] == 0]["traffic_volume"].mean(), 2)),
        },
    }
    return summary


def save_plots(df: pd.DataFrame) -> list[str]:
    if plt is None:
        print("Skipping plots because matplotlib is not installed.")
        return []

    generated = []

    hourly = df.groupby("hour")["traffic_volume"].mean()
    plt.figure(figsize=(10, 5))
    hourly.plot(kind="bar", color="#4f46e5")
    plt.title("Average Traffic Volume by Hour")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Traffic Volume")
    plt.xticks(rotation=0)
    plt.tight_layout()
    hourly_path = REPORTS_DIR / "hourly_traffic.png"
    plt.savefig(hourly_path)
    plt.close()
    generated.append(str(hourly_path.relative_to(ROOT)))

    weekday = df.groupby("weekday")["traffic_volume"].mean()
    weekday.index = [WEEKDAY_LABELS[i] for i in weekday.index]
    plt.figure(figsize=(8, 5))
    weekday.plot(kind="bar", color="#f59e0b")
    plt.title("Average Traffic Volume by Weekday")
    plt.xlabel("Weekday")
    plt.ylabel("Average Traffic Volume")
    plt.tight_layout()
    weekday_path = REPORTS_DIR / "weekday_traffic.png"
    plt.savefig(weekday_path)
    plt.close()
    generated.append(str(weekday_path.relative_to(ROOT)))

    plt.figure(figsize=(8, 5))
    plt.scatter(df["weather_temp_c"], df["traffic_volume"], alpha=0.08, s=10)
    plt.title("Traffic Volume vs Temperature")
    plt.xlabel("Temperature (C)")
    plt.ylabel("Traffic Volume")
    plt.tight_layout()
    temp_path = REPORTS_DIR / "traffic_vs_temp.png"
    plt.savefig(temp_path)
    plt.close()
    generated.append(str(temp_path.relative_to(ROOT)))

    rainfall_df = df.copy()
    rainfall_df["rain_category"] = pd.cut(
        rainfall_df["weather_rain_mm"],
        bins=[-0.1, 0.1, 2, 10],
        labels=["No Rain", "Light Rain", "Heavy Rain"],
    )
    plt.figure(figsize=(8, 5))
    rainfall_df.boxplot(column="traffic_volume", by="rain_category", grid=False)
    plt.title("Traffic Volume by Rainfall Category")
    plt.suptitle("")
    plt.xlabel("Rainfall Category")
    plt.ylabel("Traffic Volume")
    plt.tight_layout()
    rain_path = REPORTS_DIR / "traffic_vs_rain.png"
    plt.savefig(rain_path)
    plt.close()
    generated.append(str(rain_path.relative_to(ROOT)))

    road_condition = df.groupby("road_condition")["traffic_volume"].mean().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    road_condition.plot(kind="bar", color="#16a34a")
    plt.title("Traffic Volume by Road Condition")
    plt.xlabel("Road Condition")
    plt.ylabel("Average Traffic Volume")
    plt.tight_layout()
    road_path = REPORTS_DIR / "road_condition_impact.png"
    plt.savefig(road_path)
    plt.close()
    generated.append(str(road_path.relative_to(ROOT)))

    top_segments = (
        df.groupby("segment_id")["traffic_volume"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )
    plt.figure(figsize=(10, 5))
    top_segments.plot(kind="bar", color="#0f766e")
    plt.title("Top 10 Segments by Average Traffic Volume")
    plt.xlabel("Segment")
    plt.ylabel("Average Traffic Volume")
    plt.tight_layout()
    segment_path = REPORTS_DIR / "top_segments_traffic.png"
    plt.savefig(segment_path)
    plt.close()
    generated.append(str(segment_path.relative_to(ROOT)))

    return generated


def write_markdown(summary: dict, generated_plots: list[str]) -> None:
    top_segments = summary["top_segments_by_average_volume"]
    lines = [
        "# Analysis Summary",
        "",
        f"- Dataset: `{summary['dataset_path']}`",
        f"- Rows: {summary['row_count']:,}",
        f"- Segments: {summary['segment_count']:,}",
        f"- Date range: {summary['date_range']['start']} to {summary['date_range']['end']}",
        f"- Mean traffic volume: {summary['traffic_volume']['mean']}",
        f"- Median traffic volume: {summary['traffic_volume']['median']}",
        f"- Peak hour: {summary['peak_hour']['hour']:02d}:00 with avg volume {summary['peak_hour']['average_volume']}",
        f"- Quiet hour: {summary['quiet_hour']['hour']:02d}:00 with avg volume {summary['quiet_hour']['average_volume']}",
        f"- Peak average vs off-peak average: {summary['peak_vs_offpeak']['peak_average']} vs {summary['peak_vs_offpeak']['offpeak_average']}",
        "",
        "## Road Condition Impact",
        "",
    ]

    for key, value in summary["road_condition_mean"].items():
        lines.append(f"- `{key}`: {value}")

    lines.extend(["", "## Top Segments", ""])
    for key, value in top_segments.items():
        lines.append(f"- `{key}`: {value}")

    lines.extend(["", "## Generated Plots", ""])
    if generated_plots:
        for path in generated_plots:
            lines.append(f"- `{path}`")
    else:
        lines.append("- No plots generated because matplotlib is not installed.")

    SUMMARY_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORTS_DIR.mkdir(exist_ok=True)

    print(f"Loading rebuilt dataset from '{DATA_PATH}'...")
    df = load_dataset()
    print(f"Loaded {len(df):,} rows across {df['segment_id'].nunique()} segments.")

    summary = compute_summary(df)
    generated_plots = save_plots(df)
    summary["generated_plots"] = generated_plots

    SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(summary, generated_plots)

    print(f"Analysis summary saved to '{SUMMARY_JSON_PATH}'.")
    print(f"Analysis markdown saved to '{SUMMARY_MD_PATH}'.")
    if generated_plots:
        print("Generated plots:")
        for path in generated_plots:
            print(f" - {path}")


if __name__ == "__main__":
    main()

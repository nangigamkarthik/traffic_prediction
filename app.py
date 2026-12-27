from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, url_for

from live_data import get_current_conditions

try:
    import folium
    from folium.plugins import HeatMap
except ImportError:
    folium = None
    HeatMap = None


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "traffic_model.pkl"
CONTRACT_PATH = ROOT / "reports" / "model_contract.json"
SEGMENT_CATALOG_PATH = ROOT / "processed" / "segment_catalog.csv"
METRICS_PATH = ROOT / "reports" / "metrics.json"

app = Flask(__name__)


print(f"Loading model from {MODEL_PATH}")
model = joblib.load(MODEL_PATH)
print("Model loaded.")

print(f"Loading model contract from {CONTRACT_PATH}")
with open(CONTRACT_PATH, "r", encoding="utf-8") as file:
    model_contract = json.load(file)
print("Model contract loaded.")

print(f"Loading segment catalog from {SEGMENT_CATALOG_PATH}")
segment_catalog_df = pd.read_csv(SEGMENT_CATALOG_PATH)
SEGMENT_CATALOG = {
    row["segment_id"]: {"lat": float(row["lat"]), "lon": float(row["lon"])}
    for _, row in segment_catalog_df.iterrows()
}
SEGMENT_OPTIONS = sorted(SEGMENT_CATALOG.keys())
print("Segment catalog loaded.")

print(f"Loading metrics from {METRICS_PATH}")
with open(METRICS_PATH, "r", encoding="utf-8") as file:
    model_metrics = json.load(file)
print("Metrics loaded.")

DEFAULTS = model_contract["default_inputs"]
ROAD_CONDITION_OPTIONS = model_contract["supported_categories"]["road_condition"]
WEEKDAY_OPTIONS = [
    {"value": 0, "label": "Monday"},
    {"value": 1, "label": "Tuesday"},
    {"value": 2, "label": "Wednesday"},
    {"value": 3, "label": "Thursday"},
    {"value": 4, "label": "Friday"},
    {"value": 5, "label": "Saturday"},
    {"value": 6, "label": "Sunday"},
]
COMPARISON_OPTIONS = [
    {"value": "none", "label": "No Comparison"},
    {"value": "normal_baseline", "label": "Compare vs Normal Baseline"},
    {"value": "rain_stress", "label": "Compare vs Rain Stress"},
    {"value": "event_surge", "label": "Compare vs Event Surge"},
]
MINUTE_OPTIONS = [0, 15, 30, 45]
HORIZON_MINUTES = [
    {"label": "Next 15 min", "minutes": 15},
    {"label": "Next 1 hour", "minutes": 60},
    {"label": "Next 3 hours", "minutes": 180},
    {"label": "Next 24 hours", "minutes": 1440},
]

LOW_TRAFFIC_THRESHOLD = 200
MEDIUM_TRAFFIC_THRESHOLD = 400


def segment_label(segment_id: str) -> str:
    return f"Segment {segment_id}"


def parse_checkbox(value: str | None) -> int:
    return 1 if value == "1" else 0


def comparison_label(mode: str) -> str:
    labels = {item["value"]: item["label"] for item in COMPARISON_OPTIONS}
    return labels.get(mode, "No Comparison")


def build_feature_row(form_data: dict[str, str], segment_id: str | None = None) -> dict[str, float | int | str]:
    if segment_id is None:
        segment_id = form_data.get("segment_id", SEGMENT_OPTIONS[0])
    segment = SEGMENT_CATALOG.get(segment_id, SEGMENT_CATALOG[SEGMENT_OPTIONS[0]])

    weekday = int(form_data.get("weekday", DEFAULTS["weekday"]))
    hour = int(form_data.get("hour", DEFAULTS["hour"]))
    road_condition = form_data.get("road_condition", DEFAULTS["road_condition"])

    avg_speed_kmh = float(form_data.get("avg_speed_kmh", DEFAULTS["avg_speed_kmh"]))
    occupancy = float(form_data.get("occupancy", DEFAULTS["occupancy"]))
    weather_temp_c = float(form_data.get("weather_temp_c", DEFAULTS["weather_temp_c"]))
    weather_rain_mm = float(form_data.get("weather_rain_mm", DEFAULTS["weather_rain_mm"]))

    row: dict[str, float | int | str] = {
        "lat": segment["lat"],
        "lon": segment["lon"],
        "road_condition": road_condition,
        "event_flag": parse_checkbox(form_data.get("event_flag")),
        "holiday": parse_checkbox(form_data.get("holiday")),
        "weekday": weekday,
        "hour": hour,
        "avg_speed_kmh": avg_speed_kmh,
        "occupancy": occupancy,
        "weather_temp_c": weather_temp_c,
        "weather_rain_mm": weather_rain_mm,
    }

    row["is_peak"] = 1 if hour in [7, 8, 9, 17, 18, 19] else 0
    row["hour_sin"] = float(np.sin(2 * np.pi * hour / 24.0))
    row["hour_cos"] = float(np.cos(2 * np.pi * hour / 24.0))
    row["weekday_sin"] = float(np.sin(2 * np.pi * weekday / 7.0))
    row["weekday_cos"] = float(np.cos(2 * np.pi * weekday / 7.0))
    return row


def create_features_dataframe(form_data: dict[str, str]) -> pd.DataFrame:
    row = build_feature_row(form_data)

    ordered_columns = (
        model_contract["raw_feature_columns"] + model_contract["derived_feature_columns"]
    )
    return pd.DataFrame([[row[column] for column in ordered_columns]], columns=ordered_columns)


def classify_traffic(prediction: float) -> tuple[str, str, int]:
    if prediction < LOW_TRAFFIC_THRESHOLD:
        return "Low", "green", 14
    if prediction < MEDIUM_TRAFFIC_THRESHOLD:
        return "Moderate", "orange", 22
    return "High", "red", 30


def build_confidence_summary(prediction: float, form_data: dict[str, str]) -> dict[str, float | str]:
    rmse = float(model_metrics.get("rmse", 15.0))
    mape = float(model_metrics.get("mape", 5.0))
    uncertainty_margin = max(rmse, prediction * (mape / 100.0))
    lower_68 = max(0.0, prediction - uncertainty_margin)
    upper_68 = prediction + uncertainty_margin
    lower_95 = max(0.0, prediction - (1.96 * uncertainty_margin))
    upper_95 = prediction + (1.96 * uncertainty_margin)
    relative_uncertainty = uncertainty_margin / max(prediction, 1.0)

    if relative_uncertainty <= 0.06:
        confidence_label = "High"
        confidence_color = "emerald"
    elif relative_uncertainty <= 0.12:
        confidence_label = "Moderate"
        confidence_color = "amber"
    else:
        confidence_label = "Low"
        confidence_color = "rose"

    risk_score = 0
    if relative_uncertainty > 0.12:
        risk_score += 2
    elif relative_uncertainty > 0.06:
        risk_score += 1
    if form_data.get("road_condition", "normal") != "normal":
        risk_score += 1
    if float(form_data.get("weather_rain_mm", DEFAULTS["weather_rain_mm"])) > 0:
        risk_score += 1
    if parse_checkbox(form_data.get("event_flag")) == 1:
        risk_score += 1
    if parse_checkbox(form_data.get("holiday")) == 1:
        risk_score += 1

    if risk_score <= 1:
        risk_label = "Low"
    elif risk_score <= 3:
        risk_label = "Medium"
    else:
        risk_label = "High"

    return {
        "uncertainty_margin": round(float(uncertainty_margin), 2),
        "lower_68": round(float(lower_68), 2),
        "upper_68": round(float(upper_68), 2),
        "lower_95": round(float(lower_95), 2),
        "upper_95": round(float(upper_95), 2),
        "confidence_label": confidence_label,
        "confidence_color": confidence_color,
        "forecast_risk": risk_label,
    }


def shift_time(weekday: int, hour: int, minute: int, delta_minutes: int) -> tuple[int, int, int]:
    total_minutes = weekday * 24 * 60 + hour * 60 + minute + delta_minutes
    total_minutes %= 7 * 24 * 60
    future_weekday = total_minutes // (24 * 60)
    remaining = total_minutes % (24 * 60)
    future_hour = remaining // 60
    future_minute = remaining % 60
    return int(future_weekday), int(future_hour), int(future_minute)


def predict_for_segment(form_data: dict[str, str], segment_id: str) -> float:
    feature_row = build_feature_row(form_data, segment_id)
    ordered_columns = (
        model_contract["raw_feature_columns"] + model_contract["derived_feature_columns"]
    )
    feature_df = pd.DataFrame([[feature_row[column] for column in ordered_columns]], columns=ordered_columns)
    return round(float(model.predict(feature_df)[0]), 2)


def predict_network_snapshot(form_data: dict[str, str]) -> pd.DataFrame:
    ordered_columns = (
        model_contract["raw_feature_columns"] + model_contract["derived_feature_columns"]
    )
    feature_rows = [build_feature_row(form_data, segment_id) for segment_id in SEGMENT_OPTIONS]
    features_df = pd.DataFrame(feature_rows)[ordered_columns]
    predictions = model.predict(features_df)

    rows = []
    for segment_id, prediction in zip(SEGMENT_OPTIONS, predictions):
        prediction_value = round(float(prediction), 2)
        severity_label, color, radius = classify_traffic(prediction_value)
        segment = SEGMENT_CATALOG[segment_id]
        rows.append(
            {
                "segment_id": segment_id,
                "lat": segment["lat"],
                "lon": segment["lon"],
                "prediction": prediction_value,
                "severity_label": severity_label,
                "color": color,
                "radius": radius,
            }
        )

    snapshot_df = pd.DataFrame(rows).sort_values(
        by=["prediction", "segment_id"], ascending=[False, True]
    ).reset_index(drop=True)
    snapshot_df["network_rank"] = np.arange(1, len(snapshot_df) + 1)
    return snapshot_df


def build_network_map(
    predictions_df: pd.DataFrame, selected_segment_id: str
) -> tuple[str, str]:
    selected_row = predictions_df.loc[
        predictions_df["segment_id"] == selected_segment_id
    ].iloc[0]
    severity_label = str(selected_row["severity_label"])

    if folium is None:
        top_segments = predictions_df.head(5)
        top_lines = "".join(
            f"<li>{segment_label(row.segment_id)}: {row.prediction}</li>"
            for row in top_segments.itertuples()
        )
        fallback_html = f"""
        <div style="height:100%;display:flex;align-items:center;justify-content:center;background:#f8fafc;border-radius:12px;border:1px solid #cbd5e1;">
            <div style="text-align:center;color:#334155;padding:24px;">
                <p style="font-size:18px;font-weight:700;margin-bottom:8px;">Network map unavailable</p>
                <p style="margin:0 0 12px 0;">Install folium to restore the interactive multi-segment heatmap.</p>
                <p style="margin:0 0 12px 0;">Selected: {segment_label(selected_segment_id)} with predicted volume {selected_row["prediction"]}</p>
                <div style="text-align:left;display:inline-block;">
                    <p style="font-weight:700;margin-bottom:6px;">Top predicted segments</p>
                    <ol style="margin:0;padding-left:18px;">{top_lines}</ol>
                </div>
            </div>
        </div>
        """
        return fallback_html, severity_label

    traffic_map = folium.Map(
        location=[
            predictions_df["lat"].mean(),
            predictions_df["lon"].mean(),
        ],
        zoom_start=13,
        tiles="CartoDB positron",
    )

    heat_data = [
        [row.lat, row.lon, max(row.prediction, 1.0)]
        for row in predictions_df.itertuples()
    ]
    HeatMap(
        heat_data,
        name="Traffic Heatmap",
        radius=26,
        blur=20,
        min_opacity=0.35,
    ).add_to(traffic_map)

    for row in predictions_df.itertuples():
        is_selected = row.segment_id == selected_segment_id
        folium.CircleMarker(
            location=[row.lat, row.lon],
            radius=row.radius + (6 if is_selected else 0),
            popup=(
                f"<b>{segment_label(row.segment_id)}</b><br>"
                f"Predicted Volume: {row.prediction}<br>"
                f"Severity: {row.severity_label}<br>"
                f"Network Rank: {row.network_rank}"
            ),
            color="#111827" if is_selected else row.color,
            weight=3 if is_selected else 1,
            fill=True,
            fill_color=row.color,
            fill_opacity=0.75 if is_selected else 0.55,
        ).add_to(traffic_map)

    folium.LayerControl(collapsed=False).add_to(traffic_map)

    return traffic_map._repr_html_(), severity_label


def build_hourly_predictions(form_data: dict[str, str]) -> list[float]:
    predictions = []
    for hour in range(24):
        hourly_form_data = dict(form_data)
        hourly_form_data["hour"] = str(hour)
        hourly_df = create_features_dataframe(hourly_form_data)
        predictions.append(round(float(model.predict(hourly_df)[0]), 2))
    return predictions


def build_comparison_form_data(form_data: dict[str, str], comparison_mode: str) -> dict[str, str] | None:
    if comparison_mode == "none":
        return None

    comparison_form_data = dict(form_data)

    if comparison_mode == "normal_baseline":
        comparison_form_data["road_condition"] = "normal"
        comparison_form_data["event_flag"] = "0"
        comparison_form_data["holiday"] = "0"
        comparison_form_data["weather_rain_mm"] = "0.0"
    elif comparison_mode == "rain_stress":
        comparison_form_data["road_condition"] = "flooded"
        rain_mm = max(float(form_data.get("weather_rain_mm", DEFAULTS["weather_rain_mm"])), 5.0)
        comparison_form_data["weather_rain_mm"] = str(rain_mm)
    elif comparison_mode == "event_surge":
        comparison_form_data["road_condition"] = "normal"
        comparison_form_data["event_flag"] = "1"
        comparison_form_data["holiday"] = "1"
    else:
        return None

    return comparison_form_data


def compare_network_snapshots(current_df: pd.DataFrame, comparison_df: pd.DataFrame) -> pd.DataFrame:
    merged_df = current_df.merge(
        comparison_df[["segment_id", "prediction"]],
        on="segment_id",
        suffixes=("_current", "_comparison"),
    )
    merged_df["delta"] = merged_df["prediction_current"] - merged_df["prediction_comparison"]
    merged_df["abs_delta"] = merged_df["delta"].abs()
    return merged_df.sort_values(by=["abs_delta", "segment_id"], ascending=[False, True]).reset_index(drop=True)


def build_horizon_forecasts(form_data: dict[str, str], segment_id: str) -> list[dict[str, float | int | str]]:
    weekday = int(form_data.get("weekday", DEFAULTS["weekday"]))
    hour = int(form_data.get("hour", DEFAULTS["hour"]))
    minute = int(form_data.get("minute", 0))
    forecasts = []

    for horizon in HORIZON_MINUTES:
        future_weekday, future_hour, future_minute = shift_time(
            weekday, hour, minute, horizon["minutes"]
        )
        future_form_data = dict(form_data)
        future_form_data["weekday"] = str(future_weekday)
        future_form_data["hour"] = str(future_hour)
        future_form_data["minute"] = str(future_minute)
        prediction = predict_for_segment(future_form_data, segment_id)
        network_snapshot_df = predict_network_snapshot(future_form_data)
        top_row = network_snapshot_df.iloc[0]
        confidence = build_confidence_summary(prediction, future_form_data)
        forecasts.append(
            {
                "label": horizon["label"],
                "minutes_ahead": horizon["minutes"],
                "weekday_label": WEEKDAY_OPTIONS[future_weekday]["label"],
                "hour": future_hour,
                "minute": future_minute,
                "prediction": prediction,
                "network_hotspot_label": segment_label(str(top_row["segment_id"])),
                "network_hotspot_prediction": round(float(top_row["prediction"]), 2),
                **confidence,
            }
        )

    return forecasts


def build_playback_package(
    form_data: dict[str, str], segment_id: str
) -> tuple[list[dict[str, float | int | str]], list[dict[str, float | int | str]]]:
    weekday = int(form_data.get("weekday", DEFAULTS["weekday"]))
    hour = int(form_data.get("hour", DEFAULTS["hour"]))
    minute = int(form_data.get("minute", 0))
    frames: list[dict[str, float | int | str]] = []
    segment_timelines: dict[str, list[dict[str, float | int | str]]] = {
        segment_id_value: [] for segment_id_value in SEGMENT_OPTIONS
    }

    for hour_offset in range(24):
        future_weekday, future_hour, future_minute = shift_time(
            weekday, hour, minute, hour_offset * 60
        )
        future_form_data = dict(form_data)
        future_form_data["weekday"] = str(future_weekday)
        future_form_data["hour"] = str(future_hour)
        future_form_data["minute"] = str(future_minute)

        network_snapshot_df = predict_network_snapshot(future_form_data)
        for row in network_snapshot_df.itertuples():
            segment_timelines[str(row.segment_id)].append(
                {
                    "index": hour_offset,
                    "label": f"{WEEKDAY_OPTIONS[future_weekday]['label']} {future_hour:02d}:{future_minute:02d}",
                    "prediction": float(row.prediction),
                    "rank": int(row.network_rank),
                }
            )

        selected_row = network_snapshot_df.loc[
            network_snapshot_df["segment_id"] == segment_id
        ].iloc[0]
        top_row = network_snapshot_df.iloc[0]
        confidence = build_confidence_summary(float(selected_row["prediction"]), future_form_data)

        top_segments = [
            {
                "label": segment_label(row.segment_id),
                "prediction": float(row.prediction),
            }
            for row in network_snapshot_df.head(3).itertuples()
        ]

        frames.append(
            {
                "index": hour_offset,
                "weekday": int(future_weekday),
                "weekday_label": WEEKDAY_OPTIONS[future_weekday]["label"],
                "hour": int(future_hour),
                "minute": int(future_minute),
                "label": f"{WEEKDAY_OPTIONS[future_weekday]['label']} {future_hour:02d}:{future_minute:02d}",
                "selected_prediction": round(float(selected_row["prediction"]), 2),
                "selected_rank": int(selected_row["network_rank"]),
                "network_average_prediction": round(
                    float(network_snapshot_df["prediction"].mean()), 2
                ),
                "hotspot_label": segment_label(str(top_row["segment_id"])),
                "hotspot_prediction": round(float(top_row["prediction"]), 2),
                "top_segments": top_segments,
                "confidence_label": str(confidence["confidence_label"]),
                "forecast_risk": str(confidence["forecast_risk"]),
                "lower_68": float(confidence["lower_68"]),
                "upper_68": float(confidence["upper_68"]),
            }
        )

    rising_segments: list[dict[str, float | int | str]] = []
    for replay_segment_id, timeline in segment_timelines.items():
        start_point = timeline[0]
        peak_point = max(timeline, key=lambda item: float(item["prediction"]))
        end_point = timeline[-1]
        rise_to_peak = round(float(peak_point["prediction"]) - float(start_point["prediction"]), 2)
        end_delta = round(float(end_point["prediction"]) - float(start_point["prediction"]), 2)
        rank_change = int(start_point["rank"]) - int(peak_point["rank"])
        rising_segments.append(
            {
                "segment_id": replay_segment_id,
                "label": segment_label(replay_segment_id),
                "start_prediction": round(float(start_point["prediction"]), 2),
                "peak_prediction": round(float(peak_point["prediction"]), 2),
                "rise_to_peak": rise_to_peak,
                "end_delta": end_delta,
                "peak_label": str(peak_point["label"]),
                "peak_rank": int(peak_point["rank"]),
                "rank_change": rank_change,
            }
        )

    rising_segments = sorted(
        rising_segments,
        key=lambda item: (float(item["rise_to_peak"]), float(item["peak_prediction"])),
        reverse=True,
    )[:10]

    return frames, rising_segments


def build_cause_explorer(
    form_data: dict[str, str], segment_id: str
) -> dict[str, float | int | str | list[dict[str, float | str]]]:
    current_prediction = predict_for_segment(form_data, segment_id)
    current_hour = int(form_data.get("hour", DEFAULTS["hour"]))
    current_road_condition = form_data.get("road_condition", DEFAULTS["road_condition"])
    current_event_flag = form_data.get("event_flag", str(DEFAULTS["event_flag"]))
    current_holiday = form_data.get("holiday", str(DEFAULTS["holiday"]))
    current_rain = float(form_data.get("weather_rain_mm", DEFAULTS["weather_rain_mm"]))
    current_occupancy = float(form_data.get("occupancy", DEFAULTS["occupancy"]))
    current_speed = float(form_data.get("avg_speed_kmh", DEFAULTS["avg_speed_kmh"]))
    current_temp = float(form_data.get("weather_temp_c", DEFAULTS["weather_temp_c"]))

    factors = []

    def add_counterfactual_factor(
        key: str, label: str, changed_form_data: dict[str, str], explanation: str
    ) -> None:
        counterfactual_prediction = predict_for_segment(changed_form_data, segment_id)
        impact = round(current_prediction - counterfactual_prediction, 2)
        if abs(impact) < 1:
            return
        direction = "adding pressure" if impact > 0 else "easing pressure"
        factors.append(
            {
                "key": key,
                "label": label,
                "impact": impact,
                "direction": direction,
                "explanation": explanation,
                "counterfactual_prediction": counterfactual_prediction,
            }
        )

    if current_hour in [7, 8, 9, 17, 18, 19]:
        offpeak_form = dict(form_data)
        offpeak_form["hour"] = "11"
        add_counterfactual_factor(
            "peak_period",
            "Peak-hour timing",
            offpeak_form,
            "Compares the current peak-period hour to a calmer off-peak hour while keeping the rest of the context fixed.",
        )

    if current_road_condition != "normal":
        road_form = dict(form_data)
        road_form["road_condition"] = "normal"
        add_counterfactual_factor(
            "road_condition",
            "Road condition stress",
            road_form,
            "Measures how much the current road condition is increasing traffic relative to a normal road state.",
        )

    if current_event_flag == "1":
        event_form = dict(form_data)
        event_form["event_flag"] = "0"
        add_counterfactual_factor(
            "event_flag",
            "Special event pressure",
            event_form,
            "Turns off the event flag to estimate how much nearby event activity is contributing to the forecast.",
        )

    if current_holiday == "1":
        holiday_form = dict(form_data)
        holiday_form["holiday"] = "0"
        add_counterfactual_factor(
            "holiday",
            "Holiday effect",
            holiday_form,
            "Removes holiday pressure to estimate how much the holiday flag is changing the forecast.",
        )

    if current_rain > 0:
        rain_form = dict(form_data)
        rain_form["weather_rain_mm"] = "0.0"
        add_counterfactual_factor(
            "rainfall",
            "Rainfall pressure",
            rain_form,
            "Sets rainfall back to zero to estimate how much wet weather is affecting traffic volume.",
        )

    if current_occupancy > float(DEFAULTS["occupancy"]):
        occupancy_form = dict(form_data)
        occupancy_form["occupancy"] = str(DEFAULTS["occupancy"])
        add_counterfactual_factor(
            "occupancy",
            "High occupancy",
            occupancy_form,
            "Resets occupancy to the learned default to estimate how much dense road usage is elevating traffic.",
        )

    if current_speed < float(DEFAULTS["avg_speed_kmh"]):
        speed_form = dict(form_data)
        speed_form["avg_speed_kmh"] = str(DEFAULTS["avg_speed_kmh"])
        add_counterfactual_factor(
            "speed",
            "Reduced speed flow",
            speed_form,
            "Restores average speed to the learned default to estimate how much slower flow is linked to heavier congestion.",
        )

    if current_temp != float(DEFAULTS["weather_temp_c"]):
        temp_form = dict(form_data)
        temp_form["weather_temp_c"] = str(DEFAULTS["weather_temp_c"])
        add_counterfactual_factor(
            "temperature",
            "Temperature deviation",
            temp_form,
            "Resets temperature to the default operating range to estimate whether unusual temperature is materially shifting demand.",
        )

    factors = sorted(factors, key=lambda item: abs(float(item["impact"])), reverse=True)[:6]
    baseline_form = dict(form_data)
    baseline_form["road_condition"] = "normal"
    baseline_form["event_flag"] = "0"
    baseline_form["holiday"] = "0"
    baseline_form["weather_rain_mm"] = "0.0"
    baseline_prediction = predict_for_segment(baseline_form, segment_id)

    return {
        "current_prediction": current_prediction,
        "baseline_prediction": baseline_prediction,
        "baseline_delta": round(current_prediction - baseline_prediction, 2),
        "factors": factors,
        "note": "These drivers are estimated using counterfactual comparisons, not formal SHAP values.",
    }


def default_form_values() -> dict[str, str]:
    return {
        "segment_id": SEGMENT_OPTIONS[0],
        "road_condition": DEFAULTS["road_condition"],
        "weekday": str(DEFAULTS["weekday"]),
        "hour": str(DEFAULTS["hour"]),
        "minute": "0",
        "avg_speed_kmh": str(DEFAULTS["avg_speed_kmh"]),
        "occupancy": str(DEFAULTS["occupancy"]),
        "weather_temp_c": str(DEFAULTS["weather_temp_c"]),
        "weather_rain_mm": str(DEFAULTS["weather_rain_mm"]),
        "event_flag": str(DEFAULTS["event_flag"]),
        "holiday": str(DEFAULTS["holiday"]),
        "comparison_mode": "none",
    }


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            form_data = {key: value for key, value in request.form.items()}
            form_data["event_flag"] = "1" if request.form.get("event_flag") == "1" else "0"
            form_data["holiday"] = "1" if request.form.get("holiday") == "1" else "0"

            input_df = create_features_dataframe(form_data)
            prediction = round(float(model.predict(input_df)[0]), 2)

            return redirect(url_for("dashboard", prediction=prediction, **form_data))
        except Exception as exc:
            import traceback

            return (
                "Prediction failed."
                f"<pre>{exc}\n{traceback.format_exc()}</pre>",
                500,
            )

    return render_template(
        "index.html",
        segment_options=SEGMENT_OPTIONS,
        weekday_options=WEEKDAY_OPTIONS,
        minute_options=MINUTE_OPTIONS,
        road_condition_options=ROAD_CONDITION_OPTIONS,
        comparison_options=COMPARISON_OPTIONS,
        defaults=default_form_values(),
    )


@app.route("/api/current-conditions")
def current_conditions_api():
    segment_id = request.args.get("segment_id", "")
    segment = SEGMENT_CATALOG.get(segment_id)
    if segment is None:
        return jsonify({"error": "Choose a valid road segment."}), 400

    return jsonify(
        get_current_conditions(segment_id, segment["lat"], segment["lon"])
    )


@app.route("/dashboard")
def dashboard():
    query_args = {key: value for key, value in request.args.items()}
    segment_id = query_args.get("segment_id", SEGMENT_OPTIONS[0])
    road_condition = query_args.get("road_condition", DEFAULTS["road_condition"])

    network_snapshot_df = predict_network_snapshot(query_args)
    selected_row = network_snapshot_df.loc[
        network_snapshot_df["segment_id"] == segment_id
    ].iloc[0]
    prediction = round(float(selected_row["prediction"]), 2)
    map_html, severity_label = build_network_map(network_snapshot_df, segment_id)
    predictions_by_hour = build_hourly_predictions(query_args)
    confidence_summary = build_confidence_summary(prediction, query_args)
    peak_prediction = max(predictions_by_hour)
    lowest_prediction = min(predictions_by_hour)
    network_average_prediction = round(float(network_snapshot_df["prediction"].mean()), 2)
    network_peak_row = network_snapshot_df.iloc[0]
    selected_segment_rank = int(selected_row["network_rank"])
    top_segments = [
        {
            "segment_id": row.segment_id,
            "label": segment_label(row.segment_id),
            "prediction": float(row.prediction),
            "severity_label": row.severity_label,
            "rank": int(row.network_rank),
        }
        for row in network_snapshot_df.head(5).itertuples()
    ]
    horizon_forecasts = build_horizon_forecasts(query_args, segment_id)
    playback_frames, rising_segments = build_playback_package(query_args, segment_id)
    cause_explorer = build_cause_explorer(query_args, segment_id)
    comparison_mode = query_args.get("comparison_mode", "none")
    comparison_summary = None

    comparison_form_data = build_comparison_form_data(query_args, comparison_mode)
    if comparison_form_data is not None:
        comparison_snapshot_df = predict_network_snapshot(comparison_form_data)
        comparison_selected_row = comparison_snapshot_df.loc[
            comparison_snapshot_df["segment_id"] == segment_id
        ].iloc[0]
        comparison_peak_row = comparison_snapshot_df.iloc[0]
        comparison_delta_df = compare_network_snapshots(network_snapshot_df, comparison_snapshot_df)
        biggest_shift_segments = [
            {
                "label": segment_label(row.segment_id),
                "current_prediction": float(row.prediction_current),
                "comparison_prediction": float(row.prediction_comparison),
                "delta": round(float(row.delta), 2),
            }
            for row in comparison_delta_df.head(5).itertuples()
        ]
        comparison_summary = {
            "mode": comparison_mode,
            "label": comparison_label(comparison_mode),
            "selected_prediction": round(float(comparison_selected_row["prediction"]), 2),
            "selected_delta": round(
                float(selected_row["prediction"] - comparison_selected_row["prediction"]), 2
            ),
            "network_average_prediction": round(
                float(comparison_snapshot_df["prediction"].mean()), 2
            ),
            "network_average_delta": round(
                float(
                    network_snapshot_df["prediction"].mean()
                    - comparison_snapshot_df["prediction"].mean()
                ),
                2,
            ),
            "peak_segment_label": segment_label(str(comparison_peak_row["segment_id"])),
            "peak_segment_prediction": round(float(comparison_peak_row["prediction"]), 2),
            "biggest_shift_segments": biggest_shift_segments,
        }

    weekday_value = int(query_args.get("weekday", DEFAULTS["weekday"]))
    weekday_label = next(
        option["label"] for option in WEEKDAY_OPTIONS if option["value"] == weekday_value
    )

    return render_template(
        "dashboard.html",
        prediction=prediction,
        segment_id=segment_id,
        segment_label=segment_label(segment_id),
        selected_segment_rank=selected_segment_rank,
        road_condition=road_condition.replace("_", " ").title(),
        weekday_label=weekday_label,
        selected_hour=int(query_args.get("hour", DEFAULTS["hour"])),
        selected_minute=int(query_args.get("minute", 0)),
        event_flag=int(query_args.get("event_flag", DEFAULTS["event_flag"])),
        holiday=int(query_args.get("holiday", DEFAULTS["holiday"])),
        avg_speed_kmh=float(query_args.get("avg_speed_kmh", DEFAULTS["avg_speed_kmh"])),
        occupancy=float(query_args.get("occupancy", DEFAULTS["occupancy"])),
        weather_temp_c=float(query_args.get("weather_temp_c", DEFAULTS["weather_temp_c"])),
        weather_rain_mm=float(query_args.get("weather_rain_mm", DEFAULTS["weather_rain_mm"])),
        weather_source=query_args.get("weather_source", ""),
        weather_valid_at=query_args.get("weather_valid_at", ""),
        traffic_source=query_args.get("traffic_source", ""),
        traffic_fetched_at=query_args.get("traffic_fetched_at", ""),
        severity_label=severity_label,
        confidence_summary=confidence_summary,
        peak_prediction=round(peak_prediction, 2),
        lowest_prediction=round(lowest_prediction, 2),
        network_average_prediction=network_average_prediction,
        network_peak_segment=segment_label(str(network_peak_row["segment_id"])),
        network_peak_segment_prediction=round(float(network_peak_row["prediction"]), 2),
        top_segments=top_segments,
        horizon_forecasts=horizon_forecasts,
        playback_frames=playback_frames,
        rising_segments=rising_segments,
        cause_explorer=cause_explorer,
        comparison_mode=comparison_mode,
        comparison_summary=comparison_summary,
        vjw_map=map_html,
        hours=list(range(24)),
        predictions_by_hour=predictions_by_hour,
    )


if __name__ == "__main__":
    app.run(debug=True)

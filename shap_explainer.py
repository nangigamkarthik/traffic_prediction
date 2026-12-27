"""SHAP explainability module for the Traffic Intelligence model.

This module computes SHAP values for the trained traffic model and provides:
- Precomputed SHAP summary artifacts (plots + JSON) via generate_shap_artifacts()
- Live per-prediction SHAP explanations via explain_prediction()

Usage:
    # Generate static SHAP artifacts (run once after training)
    python shap_explainer.py

    # Or import in app.py for live explanations
    from shap_explainer import SHAPExplainer
    explainer = SHAPExplainer()
    shap_result = explainer.explain_prediction(feature_df)
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    import shap
except ImportError:
    shap = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "traffic_model.pkl"
CONTRACT_PATH = ROOT / "reports" / "model_contract.json"
DATA_PATH = ROOT / "processed" / "traffic_training_rebuilt.csv"
SHAP_DIR = ROOT / "reports" / "shap"

# Feature display names for clean chart labels
FEATURE_DISPLAY_NAMES = {
    "lat": "Latitude",
    "lon": "Longitude",
    "road_condition": "Road Condition",
    "event_flag": "Event Flag",
    "holiday": "Holiday",
    "weekday": "Weekday",
    "hour": "Hour",
    "avg_speed_kmh": "Avg Speed (km/h)",
    "occupancy": "Occupancy",
    "weather_temp_c": "Temperature (°C)",
    "weather_rain_mm": "Rainfall (mm)",
    "is_peak": "Peak Hour",
    "hour_sin": "Hour (sin)",
    "hour_cos": "Hour (cos)",
    "weekday_sin": "Weekday (sin)",
    "weekday_cos": "Weekday (cos)",
}


def _add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the same derived features used in training."""
    enriched = df.copy()
    enriched["hour"] = pd.to_numeric(enriched["hour"], errors="coerce").fillna(0).astype(int)
    enriched["weekday"] = pd.to_numeric(enriched["weekday"], errors="coerce").fillna(0).astype(int)
    enriched["is_peak"] = enriched["hour"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    enriched["hour_sin"] = np.sin(2 * np.pi * enriched["hour"] / 24.0)
    enriched["hour_cos"] = np.cos(2 * np.pi * enriched["hour"] / 24.0)
    enriched["weekday_sin"] = np.sin(2 * np.pi * enriched["weekday"] / 7.0)
    enriched["weekday_cos"] = np.cos(2 * np.pi * enriched["weekday"] / 7.0)
    return enriched


class SHAPExplainer:
    """Wraps the trained model with a SHAP TreeExplainer for fast per-prediction explanations."""

    def __init__(self, model=None, contract=None, background_path=None):
        if model is None:
            model = joblib.load(MODEL_PATH)
        if contract is None:
            with open(CONTRACT_PATH, "r", encoding="utf-8") as f:
                contract = json.load(f)

        self.model = model
        self.contract = contract
        self.feature_columns = contract["raw_feature_columns"] + contract["derived_feature_columns"]

        # Extract the preprocessor and regressor from the pipeline
        self.preprocessor = model.named_steps["preprocessor"]
        self.regressor = model.named_steps["regressor"]

        # Build background dataset for the explainer (small sample)
        if background_path is None:
            background_path = SHAP_DIR / "background_sample.pkl"

        if background_path.exists():
            self.background_transformed = joblib.load(background_path)
        else:
            self.background_transformed = None

        # Create the TreeExplainer
        if shap is not None and self.background_transformed is not None:
            self.explainer = shap.TreeExplainer(
                self.regressor,
                data=self.background_transformed,
                feature_perturbation="interventional",
            )
        elif shap is not None:
            # Fallback: no background data, use default (tree path-based)
            self.explainer = shap.TreeExplainer(self.regressor)
        else:
            self.explainer = None

        # Get the transformed feature names after one-hot encoding
        self._build_transformed_feature_names()

    def _build_transformed_feature_names(self):
        """Build the mapping from transformed column indices to readable names."""
        try:
            cat_transformer = self.preprocessor.named_transformers_["categorical"]
            encoder = cat_transformer.named_steps["onehot"]
            cat_feature_names = list(encoder.get_feature_names_out(
                self.contract["categorical_features"]
            ))
        except Exception:
            cat_feature_names = []

        numeric_features = self.contract["numeric_features"]
        self.transformed_feature_names = numeric_features + cat_feature_names

    def explain_prediction(self, feature_df: pd.DataFrame) -> dict:
        """Compute SHAP values for a single prediction row.

        Args:
            feature_df: DataFrame with 1 row and the model's expected feature columns.

        Returns:
            dict with:
                - base_value: the model's expected value (mean prediction)
                - prediction: the model's actual prediction
                - factors: list of dicts sorted by |shap_value|, each with:
                    - feature: human-readable feature name
                    - value: the input value for this feature
                    - shap_value: the SHAP contribution (positive = pushes prediction up)
        """
        if self.explainer is None:
            return {"error": "SHAP is not available", "factors": []}

        # Transform through the preprocessor
        X_transformed = self.preprocessor.transform(feature_df)

        # Get SHAP values
        shap_values = self.explainer.shap_values(X_transformed)

        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        shap_row = shap_values[0] if shap_values.ndim > 1 else shap_values
        base_value = float(self.explainer.expected_value)
        prediction = float(self.model.predict(feature_df)[0])

        # Map SHAP values back to feature names
        factors = []
        for i, shap_val in enumerate(shap_row):
            if abs(shap_val) < 0.5:
                continue

            if i < len(self.transformed_feature_names):
                raw_name = self.transformed_feature_names[i]
            else:
                raw_name = f"feature_{i}"

            # Clean up one-hot encoded names (e.g., "road_condition_flooded")
            display_name = raw_name
            for orig, nice in FEATURE_DISPLAY_NAMES.items():
                if raw_name == orig or raw_name.startswith(orig + "_"):
                    if "_" in raw_name and raw_name != orig:
                        suffix = raw_name[len(orig) + 1:]
                        display_name = f"{nice}: {suffix.replace('_', ' ').title()}"
                    else:
                        display_name = nice
                    break

            # Get the input value for this feature
            if i < X_transformed.shape[1]:
                input_val = float(X_transformed[0, i]) if hasattr(X_transformed, '__getitem__') else None
            else:
                input_val = None

            factors.append({
                "feature": display_name,
                "raw_feature": raw_name,
                "value": input_val,
                "shap_value": round(float(shap_val), 2),
                "direction": "increasing" if shap_val > 0 else "decreasing",
            })

        factors.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

        return {
            "base_value": round(base_value, 2),
            "prediction": round(prediction, 2),
            "factors": factors[:8],
        }


def generate_shap_artifacts():
    """Generate and save SHAP analysis artifacts (run after training)."""
    if shap is None:
        print("SHAP is not installed. Run: pip install shap")
        return

    SHAP_DIR.mkdir(parents=True, exist_ok=True)

    # Load model and contract
    print("Loading model and contract...")
    model = joblib.load(MODEL_PATH)
    with open(CONTRACT_PATH, "r", encoding="utf-8") as f:
        contract = json.load(f)

    feature_columns = contract["raw_feature_columns"] + contract["derived_feature_columns"]
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]

    # Load and prepare data
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH, low_memory=False)
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
    df = df.dropna(subset=["ts", "traffic_volume"]).copy()
    df = _add_derived_features(df)
    X = df[feature_columns]

    # Sample for SHAP (full dataset is too large)
    sample_size = min(2000, len(X))
    np.random.seed(42)
    sample_indices = np.random.choice(len(X), sample_size, replace=False)
    X_sample = X.iloc[sample_indices].reset_index(drop=True)

    # Background sample (smaller, for interventional explainer)
    bg_size = min(500, len(X))
    bg_indices = np.random.choice(len(X), bg_size, replace=False)
    X_bg = X.iloc[bg_indices].reset_index(drop=True)
    X_bg_transformed = preprocessor.transform(X_bg)

    # Save background for live use
    joblib.dump(X_bg_transformed, SHAP_DIR / "background_sample.pkl")
    print(f"Background sample saved ({bg_size} rows).")

    # Transform sample through preprocessor
    print("Transforming features...")
    X_sample_transformed = preprocessor.transform(X_sample)

    # Get transformed feature names
    try:
        cat_transformer = preprocessor.named_transformers_["categorical"]
        encoder = cat_transformer.named_steps["onehot"]
        cat_names = list(encoder.get_feature_names_out(contract["categorical_features"]))
    except Exception:
        cat_names = []

    numeric_names = contract["numeric_features"]
    transformed_names = numeric_names + cat_names
    display_names = []
    for name in transformed_names:
        display = name
        for orig, nice in FEATURE_DISPLAY_NAMES.items():
            if name == orig:
                display = nice
                break
            if name.startswith(orig + "_"):
                suffix = name[len(orig) + 1:]
                display = f"{nice}: {suffix.replace('_', ' ').title()}"
                break
        display_names.append(display)

    # Compute SHAP values
    print(f"Computing SHAP values for {sample_size} samples (this may take a minute)...")
    explainer = shap.TreeExplainer(regressor, data=X_bg_transformed, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X_sample_transformed)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    base_value = float(explainer.expected_value)
    print(f"SHAP computation complete. Base value: {base_value:.2f}")

    # Compute global importance (mean |SHAP|)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_order = np.argsort(mean_abs_shap)[::-1]

    global_importance = []
    for idx in importance_order:
        if idx < len(display_names):
            name = display_names[idx]
            raw_name = transformed_names[idx]
        else:
            name = f"feature_{idx}"
            raw_name = name
        global_importance.append({
            "rank": len(global_importance) + 1,
            "feature": name,
            "raw_feature": raw_name,
            "mean_abs_shap": round(float(mean_abs_shap[idx]), 4),
        })

    # Save JSON summary
    summary = {
        "base_value": round(base_value, 2),
        "sample_size": sample_size,
        "background_size": bg_size,
        "total_dataset_rows": len(X),
        "feature_count": len(transformed_names),
        "global_importance": global_importance,
    }
    summary_path = SHAP_DIR / "shap_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"SHAP summary saved to {summary_path}")

    # --- Generate plots ---
    if plt is None:
        print("Matplotlib not available, skipping plots.")
        return

    # 1. Bar plot: Global feature importance
    top_n = min(15, len(global_importance))
    top_features = global_importance[:top_n]
    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(top_n)
    bars = ax.barh(
        y_pos,
        [f["mean_abs_shap"] for f in reversed(top_features)],
        color="#6366f1",
        edgecolor="none",
        height=0.65,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f["feature"] for f in reversed(top_features)], fontsize=10)
    ax.set_xlabel("Mean |SHAP Value|", fontsize=11, labelpad=10)
    ax.set_title("Global Feature Importance (SHAP)", fontsize=14, fontweight="bold", pad=15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False)
    ax.grid(axis="x", alpha=0.15)
    plt.tight_layout()
    bar_path = SHAP_DIR / "shap_feature_importance.png"
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Feature importance bar plot saved to {bar_path}")

    # 2. SHAP beeswarm / summary plot
    fig, ax = plt.subplots(figsize=(12, 7))
    shap.summary_plot(
        shap_values,
        features=X_sample_transformed,
        feature_names=display_names,
        show=False,
        max_display=15,
        plot_size=None,
    )
    plt.title("SHAP Summary Plot", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    beeswarm_path = SHAP_DIR / "shap_beeswarm.png"
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"SHAP beeswarm plot saved to {beeswarm_path}")

    # 3. Top feature dependence plots
    top_3_indices = importance_order[:3]
    for rank, feat_idx in enumerate(top_3_indices, 1):
        if feat_idx >= len(display_names):
            continue
        feat_name = display_names[feat_idx]
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(
            feat_idx,
            shap_values,
            X_sample_transformed,
            feature_names=display_names,
            show=False,
            ax=ax,
        )
        ax.set_title(f"SHAP Dependence: {feat_name}", fontsize=13, fontweight="bold", pad=12)
        plt.tight_layout()
        dep_path = SHAP_DIR / f"shap_dependence_{rank}.png"
        plt.savefig(dep_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Dependence plot #{rank} ({feat_name}) saved to {dep_path}")

    print("\nAll SHAP artifacts generated successfully!")
    print(f"Output directory: {SHAP_DIR}")


if __name__ == "__main__":
    generate_shap_artifacts()

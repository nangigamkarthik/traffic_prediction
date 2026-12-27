# Traffic Intelligence

Repository name: `traffic_prediction`.

Traffic Intelligence is a rebuilt traffic forecasting project for Vijayawada. It now uses a clean real-sensor training dataset, a retrained model, a segment-based Flask dashboard, network-wide hotspot ranking, and scenario comparison.

## What This Project Does

- Predicts traffic volume for a selected road segment using real operational inputs.
- Forecasts the same conditions across all 100 segments to show network hotspots.
- Renders a real road-segment heatmap across Vijayawada using the segment catalog and live model predictions.
- Forecasts the selected segment across multiple horizons: next 15 minutes, 1 hour, 3 hours, and 24 hours.
- Adds confidence bands and forecast risk labels so users can judge uncertainty instead of seeing a single naked point estimate.
- Compares the current scenario against alternate scenarios such as normal baseline, rain stress, or event surge.
- Generates data and model summaries from the rebuilt dataset pipeline.

## Current Architecture

### 1. Data pipeline

- [rebuild_dataset.py](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/rebuild_dataset.py>) rebuilds the project datasets from raw sources.
- Real sensor data from `traffic_volume.csv` becomes:
  - [processed/traffic_training_rebuilt.csv](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/processed/traffic_training_rebuilt.csv>)
  - [processed/segment_catalog.csv](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/processed/segment_catalog.csv>)
- Synthetic event data is kept separate as:
  - [processed/traffic_event_scenarios_clean.csv](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/processed/traffic_event_scenarios_clean.csv>)

### 2. Model training

- [traffic_model_improved.py](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/traffic_model_improved.py>) trains the active model using only the rebuilt real dataset.
- The current model is saved at:
  - [models/traffic_model.pkl](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/models/traffic_model.pkl>)
- The model contract is saved at:
  - [reports/model_contract.json](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/reports/model_contract.json>)
- Current training metrics are saved at:
  - [reports/metrics.json](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/reports/metrics.json>)

### 3. Web app

- [app.py](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/app.py>) loads the trained model and segment catalog.
- [templates/index.html](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/templates/index.html>) collects model-aligned inputs.
- [templates/dashboard.html](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/templates/dashboard.html>) shows:
  - selected segment prediction
  - network hotspot ranking and heatmap
  - multi-horizon forecasts
  - confidence bands and forecast risk
  - 24-hour trend for the selected segment
  - scenario comparison against alternate network conditions

### 4. Analysis

- [model_analysis.py](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/model_analysis.py>) analyzes the rebuilt dataset.
- It writes:
  - [reports/analysis_summary.json](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/reports/analysis_summary.json>)
  - [reports/analysis_summary.md](</C:/Users/karth/OneDrive/Desktop/Traffic-Intelligence/reports/analysis_summary.md>)

## Project Structure

```text
Traffic-Intelligence/
|-- app.py
|-- rebuild_dataset.py
|-- traffic_model_improved.py
|-- model_analysis.py
|-- requirements.txt
|-- README.md
|-- processed/
|   |-- traffic_training_rebuilt.csv
|   |-- segment_catalog.csv
|   |-- traffic_event_scenarios_clean.csv
|-- reports/
|   |-- model_contract.json
|   |-- metrics.json
|   |-- analysis_summary.json
|   |-- analysis_summary.md
|-- models/
|   |-- traffic_model.pkl
|-- templates/
|   |-- index.html
|   |-- dashboard.html
```

## How To Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Rebuild the datasets

```bash
python rebuild_dataset.py
```

This creates the clean processed datasets and the rebuild summaries.

### 3. Train the model

```bash
python traffic_model_improved.py
```

This retrains the segment-based traffic model and writes the model contract and metrics.

### 4. Run dataset analysis

```bash
python model_analysis.py
```

This writes structured analysis summaries and, when `matplotlib` is installed, chart images.

### 5. Evaluate the trained model

```bash
python model_evaluation.py
```

This evaluates the saved model on the same chronological holdout used during training, compares it with segment/hour historical-mean baselines, and writes:

- `reports/evaluation_summary.md`: overall scores and error breakdowns by segment and hour.
- `reports/evaluation_summary.json`: the same metrics in structured form, plus a dataset audit and provenance note.

### 6. Run the Flask app

```bash
python app.py
```

Then open the local app in your browser and test:

- segment-level prediction
- network hotspot ranking and heatmap
- multi-horizon forecasts
- confidence bands and forecast risk
- scenario comparison

### Current traffic and weather inputs

On the input page, choose a segment and select **Load current conditions**. Weather is retrieved for that segment's catalog coordinates from Open-Meteo. To enable the optional TomTom traffic speed lookup, set a TomTom Traffic API key before starting Flask (PowerShell example):

```powershell
$env:TOMTOM_API_KEY = "your TomTom API key"
python app.py
```

Without the key, weather can still load and traffic speed stays editable as a manual input. The UI shows each provider and its reading time. Weather is a model-based current estimate, and TomTom returns the nearest road fragment to the requested point. The segment catalog's road matches have not been locally verified; check the displayed match distance before relying on a traffic reading. Occupancy, road condition, events, and holidays remain manual. The network heatmap reuses the selected inputs for all segments, so it is a scenario view rather than 100 independent live traffic readings.

## Current Model Inputs

The live model expects these operational inputs:

- `segment_id` mapped to real `lat` and `lon`
- `road_condition`
- `event_flag`
- `holiday`
- `weekday`
- `hour`
- `avg_speed_kmh`
- `occupancy`
- `weather_temp_c`
- `weather_rain_mm`

Derived cyclical features are created automatically inside the app and training script.

Current condition providers: [Open-Meteo Forecast API](https://open-meteo.com/en/docs) and, when configured, [TomTom Flow Segment Data](https://docs.tomtom.com/traffic-api/documentation/tomtom-maps/v1/traffic-flow/flow-segment-data).

## Scenario Comparison Modes

The dashboard currently supports:

- `No Comparison`
- `Compare vs Normal Baseline`
- `Compare vs Rain Stress`
- `Compare vs Event Surge`

These modes run the same model under alternate conditions and compare:

- selected segment prediction delta
- network average delta
- top hotspot under the comparison scenario
- segments with the biggest traffic shifts

## Heatmap, Horizons, and Confidence

### Heatmap

The dashboard now predicts all 100 segments under the same selected conditions and renders a real traffic heatmap across Vijayawada. The selected segment is still highlighted so you can compare local behavior against network-wide pressure.

### Multi-horizon forecasts

For the selected segment, the dashboard projects forward to:

- next 15 minutes
- next 1 hour
- next 3 hours
- next 24 hours

The model itself is hour-based, so the horizon feature rolls the selected weekday, hour, and minute forward, then recomputes the forecast at that future time.

### Confidence and risk

The dashboard now adds:

- 68% proxy confidence band
- 95% proxy confidence band
- confidence label
- forecast risk label

These bands are derived from held-out model error metrics, especially RMSE and MAPE. They are useful operational uncertainty estimates, but they are not fully calibrated probabilistic intervals.

## Known Notes

- If `folium` is not installed, the dashboard falls back to a non-interactive network summary instead of crashing.
- If `matplotlib` is not installed, analysis still runs and writes JSON/Markdown summaries, but chart images are skipped.
- The synthetic scenario dataset is kept separate from base model training on purpose.

## What Was Fixed In This Rebuild

- Removed unsafe schema mixing between real and synthetic data.
- Rebuilt the training dataset from real sensor data only.
- Retrained the model with a stable feature contract.
- Aligned the Flask app to the trained model inputs.
- Added network-wide hotspot ranking.
- Added scenario comparison on top of the network snapshot.
- Added real road-segment heatmap rendering.
- Added multi-horizon forecasting for 15m, 1h, 3h, and 24h.
- Added confidence bands and forecast risk summaries.

## Next Recommended Improvements

- Verify and document the upstream sensor data source, collection method, and sensor validation.
- Re-run model evaluation over multiple later time periods and investigate segments where historical baselines perform better.
- Install the pinned dependencies so interactive maps and plots render fully.
- Add time playback so users can animate hour-by-hour network changes.
- Add export features for hotspot tables and scenario comparison summaries.
- Add a segment metadata layer with human-readable road names if available.

# Dataset Rebuild Summary

## What I rebuilt

- Rebuilt the model training dataset from `traffic_volume.csv` only.
- Kept `synthetic_traffic_data.csv` as a separate scenario dataset instead of merging it into training.
- Created clean processed outputs under `processed/` and an audit JSON at `dataset_rebuild_summary.json`.

## Why the old merged dataset was unsafe

- `traffic_volume_extended.csv` mixed two different schemas into one table.
- `traffic_volume_optimized.csv` had 864,100 duplicate rows.
- `traffic_volume_optimized.csv` had only 2,160 non-null `traffic_volume` rows out of 1,730,360.
- That meant the training script could end up learning from filled-in target values instead of real observations.

## New outputs

- `processed/traffic_training_rebuilt.csv`: clean training dataset from real sensor data.
- `processed/segment_catalog.csv`: one row per road segment with stable coordinates.
- `processed/traffic_event_scenarios_clean.csv`: cleaned synthetic event/scenario dataset for future simulations.

## Real training dataset

- Input rows: 864,100
- Rows after timestamp cleaning: 864,100
- Rows after deduplication: 864,100
- Duplicates removed: 0
- Unique segments: 100
- Date range: 2024-07-01T00:00:00+05:30 to 2024-07-31T00:00:00+05:30
- Target column: `traffic_volume` derived from `count_total`

### Training features kept

- `ts`
- `segment_id`
- `lat`
- `lon`
- `road_condition`
- `event_flag`
- `holiday`
- `weekday`
- `day_type`
- `hour`
- `is_peak`
- `avg_speed_kmh`
- `occupancy`
- `weather_temp_c`
- `weather_rain_mm`

### Leakage-prone columns excluded from training

- `count_total`
- `count_car`
- `count_two_wheeler`
- `count_bus`

## Scenario dataset

- Input rows: 2,160
- Rows after cleaning: 2,160
- Duplicates removed: 0
- Column rename: `day_type` -> `event_name`
- Column rename: `traffic_volume` -> `scenario_traffic_volume`
- Purpose: event simulation and UI scenarios, not direct supervised model training.

## Recommended next step

- Update the training script to use `processed/traffic_training_rebuilt.csv` and only the kept feature set.
- Update the Flask app to use real segment IDs or a true road mapping instead of mixed synthetic road names.
- Use the cleaned scenario dataset later for event simulation features, not for the base forecasting model.

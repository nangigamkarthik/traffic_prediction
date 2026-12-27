# Model Evaluation Summary

- Dataset: `processed\traffic_training_rebuilt.csv`
- Rows: 864,100; segments: 100
- Data range: 2024-07-01T00:00:00+05:30 to 2024-07-31T00:00:00+05:30
- Chronological holdout starts: 2024-07-25T00:00:00+05:30
- Holdout rows: 172,900

## Overall Holdout Metrics

| Predictor | MAE | RMSE | R² | WAPE |
|---|---:|---:|---:|---:|
| Saved model | 9.09 | 14.56 | 0.9944 | 2.75% |
| Segment + hour mean | 53.68 | 76.41 | 0.8463 | 16.24% |
| Segment + hour + weekday mean | 45.91 | 66.68 | 0.8830 | 13.89% |

## Error by Segment

| Segment | Rows | Model MAE | Segment/hour MAE | Segment/hour/weekday MAE |
|---|---:|---:|---:|---:|
| S045 | 1,729 | 17.41 | 12.77 | 10.72 |
| S006 | 1,729 | 15.81 | 11.97 | 10.32 |
| S042 | 1,729 | 14.13 | 89.31 | 75.83 |
| S057 | 1,729 | 13.74 | 86.90 | 74.42 |
| S020 | 1,729 | 13.49 | 82.75 | 71.48 |
| S038 | 1,729 | 13.31 | 13.28 | 11.57 |
| S063 | 1,729 | 13.10 | 23.12 | 19.86 |
| S009 | 1,729 | 13.03 | 11.06 | 9.44 |
| S075 | 1,729 | 12.77 | 54.04 | 45.54 |
| S100 | 1,729 | 12.26 | 18.06 | 15.43 |

## Error by Hour

| Hour | Rows | Model MAE | Segment/hour MAE | Segment/hour/weekday MAE |
|---:|---:|---:|---:|---:|
| 00:00 | 7,300 | 6.94 | 41.03 | 34.80 |
| 01:00 | 7,200 | 6.84 | 41.21 | 34.59 |
| 02:00 | 7,200 | 6.84 | 41.64 | 34.76 |
| 03:00 | 7,200 | 6.99 | 41.79 | 34.79 |
| 04:00 | 7,200 | 6.94 | 41.13 | 34.43 |
| 05:00 | 7,200 | 7.01 | 41.11 | 34.36 |
| 06:00 | 7,200 | 6.94 | 41.49 | 35.70 |
| 07:00 | 7,200 | 13.41 | 77.77 | 67.68 |
| 08:00 | 7,200 | 13.43 | 78.58 | 68.76 |
| 09:00 | 7,200 | 13.27 | 78.09 | 67.61 |
| 10:00 | 7,200 | 13.79 | 79.77 | 69.25 |
| 11:00 | 7,200 | 6.93 | 40.87 | 34.53 |
| 12:00 | 7,200 | 6.95 | 41.55 | 34.91 |
| 13:00 | 7,200 | 6.83 | 40.85 | 34.46 |
| 14:00 | 7,200 | 6.83 | 41.35 | 34.26 |
| 15:00 | 7,200 | 6.90 | 41.46 | 34.68 |
| 16:00 | 7,200 | 6.90 | 41.11 | 34.65 |
| 17:00 | 7,200 | 13.77 | 79.12 | 68.88 |
| 18:00 | 7,200 | 13.29 | 77.80 | 68.61 |
| 19:00 | 7,200 | 13.36 | 79.25 | 68.64 |
| 20:00 | 7,200 | 13.50 | 78.96 | 68.11 |
| 21:00 | 7,200 | 6.80 | 40.77 | 34.77 |
| 22:00 | 7,200 | 6.97 | 40.48 | 33.96 |
| 23:00 | 7,200 | 6.85 | 41.35 | 34.85 |

## Data Provenance

The rebuild code labels traffic_volume.csv as real sensor data and derives traffic_volume from count_total. The repository does not document the upstream provider, collection method, or sensor validation, so that claim cannot be independently verified from these files.

The historical means use training-period rows only. The model and baselines use the same chronological holdout.

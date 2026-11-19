# ML benchmark results

Data: simulated, 14 days, 5 sensors, seed 0. Train: days 0-3 (normal operation). Test: days 4-13 with injected incidents.

## Row-level detection vs. ground truth

| detector | precision | recall | f1 |
|---|---|---|---|
| Static threshold | 1.000 | 0.100 | 0.182 |
| Thesis KNN (k=6, raw T/RH) | 1.000 | 0.097 | 0.177 |
| Isolation Forest (window features) | 0.931 | 0.511 | 0.660 |

## Incident-level: share detected / median delay (minutes)

| incident | threshold: detected | threshold: delay (min) | thesis KNN: detected | thesis KNN: delay (min) | isolation forest: detected | isolation forest: delay (min) |
|---|---|---|---|---|---|---|
| cooling_failure | 0.400 | 259.000 | 0.400 | 259.000 | 1.000 | 29.000 |
| fan_failure | 0.500 | 105.000 | 0.500 | 104.000 | 1.000 | 7.000 |
| humidity_surge | 1.000 | 84.000 | 1.000 | 84.000 | 1.000 | 38.000 |
| sensor_stuck | 0.000 | nan | 0.000 | nan | 1.000 | 158.000 |
| spike | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |

## Thesis KNN K-sweep (agreement with the threshold labels)

| k | precision | recall | f1 | accuracy |
|---|---|---|---|---|
| 1 | 0.967 | 0.978 | 0.972 | 0.999 |
| 2 | 0.989 | 0.972 | 0.980 | 1.000 |
| 3 | 0.966 | 0.972 | 0.969 | 0.999 |
| 4 | 0.989 | 0.966 | 0.977 | 1.000 |
| 5 | 0.966 | 0.966 | 0.966 | 0.999 |
| 6 | 0.994 | 0.966 | 0.980 | 1.000 |
| 7 | 0.983 | 0.972 | 0.977 | 1.000 |
| 8 | 0.994 | 0.944 | 0.968 | 0.999 |
| 9 | 0.983 | 0.949 | 0.966 | 0.999 |
| 10 | 0.983 | 0.949 | 0.966 | 0.999 |
| 11 | 0.961 | 0.966 | 0.964 | 0.999 |
| 12 | 0.971 | 0.955 | 0.963 | 0.999 |
| 13 | 0.960 | 0.955 | 0.958 | 0.999 |
| 14 | 0.982 | 0.933 | 0.957 | 0.999 |
| 15 | 0.965 | 0.938 | 0.952 | 0.999 |

## 20-minute temperature forecast

MAE gradient boosting: **0.44 C**, persistence baseline: 0.59 C.

Warnings before the 55 C limit was crossed: 4 crossings, median lead time **8 min** (max 20 min).

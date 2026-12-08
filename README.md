# Server Room Monitoring & Early Warning

**IoT sensing, computer vision and machine learning for small server rooms**

Small server rooms (a few racks in a university lab or an office) usually have no
building-management system. Overheating, a failed fan or a broken air conditioner goes
unnoticed until hardware fails. This project is a low-cost monitoring system for such
rooms. Bluetooth thermometers are placed at known hot spots, a cloud camera's video is
analysed for staff activity, and an ML layer turns the raw signals into early warnings.

This is my B.Eng. thesis project at Harbin Institute of Technology (2024), *"Micro Data
Center Environment Monitoring and Automatic Warning System"*. I designed and built it
alone. The repository was refactored and extended in 2026; see
[Project history](#project-history).

![Fan failure timeline](docs/figures/fan_failure_timeline.png)

*A simulated fan failure on server A. The surface temperature never reaches the 55 °C
static limit, so a threshold alarm stays silent. The window-feature Isolation Forest
raises an alarm about 7 minutes after the fan stops.*

---

## Highlights

- **Multi-sensor BLE acquisition.** Four Xiaomi BLE thermometers are polled concurrently
  with `asyncio` + `bleak`. Each sensor reconnects automatically and readings are
  validated before they are stored in MySQL.
- **Placement-aware sensing.** Sensors sit at the server fan outlets and on the server
  surfaces, plus one room-air reference sensor. Comparing each sensor with the reference
  separates a single server fault from a room-wide cooling failure.
- **Vision-based activity logging.** YOLOv8 detection + ByteTrack tracking + geometric
  rules detect three events: *person enters*, *operating a rack* and *sitting at the
  console*. The system saves a snapshot and an alarm record only when an event happens,
  so it does not have to store hours of video. The pipeline was evaluated offline on
  pre-recorded videos; it accepts a live stream URL as input, but continuous live
  monitoring was not deployed (see [Limitations](#limitations-and-next-steps)).
- **ML anomaly detection.** An unsupervised per-sensor Isolation Forest runs on time-window
  features (rates of change, rolling variability, deviation from the reference sensor,
  frozen-value detection). On the simulated benchmark it reaches F1 0.66, compared with
  0.18 for the static-threshold rule and the thesis KNN. It detects every injected
  incident, including sensor faults that thresholds cannot see.
- **Predictive warning.** A gradient-boosting model forecasts temperature 20 minutes
  ahead. Its error is 25 % lower than the persistence baseline, so it can warn before the
  limit is crossed.
- **Tested.** Unit tests cover the BLE payload decoder, the vision rules, feature
  engineering and the detector.

## Architecture

```mermaid
flowchart LR
    subgraph Edge["Server room"]
        S1["Xiaomi BLE thermometers<br/>fan outlets · surfaces · room air"]
        C1["EZVIZ C6c camera"]
    end
    subgraph Host["Monitoring host (Python)"]
        COL["sensors.collector<br/>asyncio + bleak"]
        CAM["camera.ezviz<br/>Open API · OpenCV · ffmpeg"]
        VIS["vision.activity_monitor<br/>YOLOv8 + ByteTrack + rules"]
        ML["ml<br/>Isolation Forest · forecaster"]
    end
    DB[("MySQL<br/>digit · warning · device<br/>project · account")]
    WEB["Web dashboard<br/>Vue + ThinkJS"]

    S1 -- BLE GATT --> COL --> DB
    C1 -- HLS stream --> CAM -. recorded clips .-> VIS -- events + snapshots --> DB
    DB --> ML -- warnings --> DB
    DB --> WEB
```

## Results

### Machine-learning warning layer (simulated benchmark)

The raw 2024 measurements are not in this repository. To evaluate the detectors
reproducibly, [`monitor/ml/data.py`](monitor/ml/data.py) simulates the thesis setup:
5 sensor positions, 2-minute sampling, 14 days. It models a daily temperature cycle,
server-load heating and sensor noise, and injects labelled incidents (fan failure,
cooling failure, frozen sensor, humidity surge, spike). The detectors train on 4 days
of normal operation and are tested on the remaining 10 days.

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| Static threshold (T > 55 °C or RH > 35 %) | 1.00 | 0.10 | 0.18 |
| Thesis KNN, k = 6, raw (T, RH) | 1.00 | 0.10 | 0.18 |
| **Isolation Forest, window features** | **0.93** | **0.51** | **0.66** |

| Incident | Threshold: detected / median delay | Isolation Forest: detected / median delay |
|---|---|---|
| Cooling failure | 40 % / 259 min | **100 % / 29 min** |
| Fan failure | 50 % / 105 min | **100 % / 7 min** |
| Humidity surge | 100 % / 84 min | **100 % / 38 min** |
| Frozen sensor | 0 % / – | **100 % / 158 min** |
| Spike | 100 % / 0 min | 100 % / 0 min |

The 20-minute temperature forecast has an MAE of 0.44 °C, against 0.59 °C for the
persistence baseline. Full tables, including the KNN K sweep, are in
[`docs/ml_results.md`](docs/ml_results.md). To reproduce them:

```bash
python scripts/ml_benchmark.py
```

**What the comparison shows.** The thesis KNN agrees with its threshold-generated labels
more than 99 % of the time, as reported in the thesis. That high score is misleading:
a classifier trained on rule labels can only relearn the rule. Its recall against the
real incidents is the same 10 % as the threshold itself. The value comes from the
features. Rate of change, deviation from the room-air reference and a frozen-value
indicator expose incidents long before any absolute limit is reached.

### Computer vision (thesis evaluation)

The thesis evaluated the detector offline on 5 pre-recorded videos of staged staff
activity in the server room, over 20 evaluation rounds. These are offline results on a
small test set, not measurements from continuous live operation.

| Event | Accuracy |
|---|---|
| Person enters room | 100 % |
| Operating server | 86 % |
| Using server (seated at console) | 77 % |

## Repository layout

```
monitor/
  config.py               settings from environment variables / .env
  db.py                   MySQL access (readings, warnings)
  sensors/
    xiaomi.py             LYWSD03MMC GATT payload decoder (temp, RH, battery)
    collector.py          concurrent BLE polling with auto-reconnect
  camera/
    ezviz.py              EZVIZ Open API: token, live-stream URL, clip recording
  vision/
    rules.py              detections -> events (zones, overlap, debouncing)
    activity_monitor.py   YOLOv8 + ByteTrack pipeline with snapshot alarms
    motion.py             frame-difference scene-change trigger
    fire.py               HSV flame heuristic with area + persistence checks
  ml/
    data.py               data loaders + server-room simulator with labelled incidents
    features.py           time-window features
    anomaly.py            threshold, thesis KNN, per-sensor Isolation Forest, event scoring
    forecast.py           20-min temperature forecaster + lead-time analysis
scripts/
  ml_benchmark.py         reproduces the ML results and figures
  plot_detection_accuracy.py
db/schema.sql             MySQL schema (account, project, device, digit, warning)
tests/                    pytest suite
docs/                     results and figures
```

## Getting started

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                                 # fill in the DB and EZVIZ credentials
mysql -u root -p < db/schema.sql
```

| Task | Command |
|---|---|
| Collect sensor data (all sensors) | `python -m monitor.sensors.collector` |
| Check the sensors without a database | `python -m monitor.sensors.collector --dry-run` |
| Record a camera clip | `python -m monitor.camera.ezviz --seconds 10` |
| Activity monitor on a video or stream | `python -m monitor.vision.activity_monitor --source room.mp4 --zones zones.example.json --show` |
| Scene-change trigger | `python -m monitor.vision.motion --source room.mp4` |
| ML benchmark | `python scripts/ml_benchmark.py` |
| Tests | `pytest` |

To run the anomaly benchmark on real data, export the `digit` table to CSV and pass it
with `--csv`. Scoring needs an `anomaly` column. The YOLOv8 weights are downloaded by
ultralytics on first use.

## Hardware

| Component | Role |
|---|---|
| 4 × Xiaomi Mijia BLE thermo-hygrometer (LYWSD03MMC) | temperature / humidity, 2-minute sampling |
| ESP32 with DS18B20 + DHT11 | early wired prototype (BluetoothSerial) |
| EZVIZ C6c indoor camera | live video through the EZVIZ cloud API |
| Linux / Windows host with Bluetooth | runs collector, vision and ML |

In the thesis deployment the system collected 5,236 readings from 4 sensors.

## Project history

| | 2024 thesis | 2026 refactor & extension |
|---|---|---|
| Sensors | BLE polling scripts, one per sensor | one async collector, payload validation, battery voltage, config through env |
| Camera | EZVIZ recording script | API client with error handling, H.264 re-encoding |
| Vision | YOLOv8 tracking; rule prototype with OpenCV DNN | ultralytics pipeline with rack zones, debouncing, snapshot alarms; unit-tested rules |
| ML | KNN on (T, RH) with threshold labels | window features, Isolation Forest, 20-min forecaster, incident-level evaluation |
| Ops | hard-coded credentials | `.env` config, MySQL schema, tests |

The web dashboard (Vue front end, ThinkJS back end) and the original KNN notebook from
the thesis are not part of this repository.

## Limitations and next steps

- The ML results come from a simulator. They show how the detectors compare, not what
  accuracy to expect in a real room. The next step is to validate on several weeks of
  real readings with logged incidents.
- Frozen-sensor detection takes about 2.5 h. A dedicated rule ("no change for 30 min")
  would catch it in 30 min.
- The flame detector is a colour heuristic and does not replace a smoke detector.
- Activity rules depend on fixed rack zones, so a moved camera needs new zones.
- Video analysis ran on uploaded recordings, not on the live camera feed. The camera
  module retrieves the live EZVIZ stream and records clips, and `activity_monitor`
  accepts a stream URL, but this end-to-end path was not run continuously. Next steps:
  run it on the live stream and measure latency and false alarms over several days.

"""Data loading and a physically-motivated simulator of the server-room sensor network.

Real data format (export of the `digit` table): time, device_id, temperature, humidity.

The simulator reproduces the sensor layout of the thesis (sensors at the two server fan
outlets, on the two server surfaces, and one room-air reference) at the 2-minute
sampling interval, and injects labelled incidents so that detectors can be scored.
It exists because the raw 2024 measurements are not part of this repository.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

STEP_MIN = 2                      # sampling interval used in the thesis
STEPS_PER_DAY = 24 * 60 // STEP_MIN

SENSORS = {                       # id -> (position, mean offset over room air in C)
    0: ("fan_outlet_A", 16.0),
    1: ("fan_outlet_B", 14.0),
    2: ("surface_A", 9.0),
    3: ("surface_B", 8.0),
    4: ("room_reference", 0.0),
}
REFERENCE_ID = 4


def load_readings(path: str) -> pd.DataFrame:
    """Load a CSV export of the `digit` table."""
    df = pd.read_csv(path, parse_dates=["time"])
    return df[["time", "device_id", "temperature", "humidity"]].sort_values(["device_id", "time"])


def load_kaggle_iot(path: str) -> pd.DataFrame:
    """Load Kaggle's "Environmental Sensor Telemetry" (iot_telemetry_data.csv), the public
    dataset used in the thesis to bootstrap the KNN model."""
    raw = pd.read_csv(path)
    devices = {d: i for i, d in enumerate(sorted(raw["device"].unique()))}
    return pd.DataFrame({
        "time": pd.to_datetime(raw["ts"], unit="s"),
        "device_id": raw["device"].map(devices),
        "temperature": raw["temp"],
        "humidity": raw["humidity"],
    }).sort_values(["device_id", "time"])


@dataclass(frozen=True)
class Incident:
    kind: str
    sensors: List[int]
    start: int          # step index
    duration: int       # steps


def default_incidents() -> List[Incident]:
    d = STEPS_PER_DAY
    return [
        Incident("fan_failure", [0, 2], 4 * d + 300, 90),               # server A fan stops
        Incident("cooling_failure", [0, 1, 2, 3, 4], 6 * d + 400, 150),  # room AC off
        Incident("sensor_stuck", [3], 7 * d + 100, 180),
        Incident("humidity_surge", [4], 8 * d + 500, 120),               # condensation / leak
        Incident("spike", [1], 9 * d + 200, 1),
        Incident("fan_failure", [1, 3], 10 * d + 600, 90),
        Incident("cooling_failure", [0, 1, 2, 3, 4], 12 * d + 200, 150),
        Incident("sensor_stuck", [2], 13 * d + 50, 180),
    ]


def simulate(days: int = 14, incidents: Optional[List[Incident]] = None,
             seed: int = 0, start: str = "2024-04-01") -> pd.DataFrame:
    """Return a long DataFrame with columns
    time, device_id, position, temperature, humidity, anomaly (0/1), incident."""
    rng = np.random.default_rng(seed)
    n = days * STEPS_PER_DAY
    t = np.arange(n)
    hour = (t * STEP_MIN / 60) % 24

    room = 23 + 1.5 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.15, n)
    load = 0.5 + 0.35 * np.sin(2 * np.pi * (hour - 8) / 24).clip(0) + 0.05 * rng.standard_normal(n)
    humidity = 26 + 3 * np.sin(2 * np.pi * (hour - 4) / 24) + rng.normal(0, 0.6, n)

    temps = {}
    for sid, (_, offset) in SENSORS.items():
        temps[sid] = room + offset * (0.7 + 0.6 * load) * (sid != REFERENCE_ID) \
            + rng.normal(0, 0.25, n)
    hums = {sid: humidity - 0.4 * (temps[sid] - room) + rng.normal(0, 0.3, n) for sid in SENSORS}
    labels = {sid: np.zeros(n, dtype=int) for sid in SENSORS}
    kinds = {sid: np.array([""] * n, dtype=object) for sid in SENSORS}

    for inc in incidents if incidents is not None else default_incidents():
        s, e = inc.start, min(inc.start + inc.duration, n)
        ramp = np.linspace(0, 1, e - s)
        recover = min(60, n - e)
        tail = np.linspace(1, 0, recover)
        for sid in inc.sensors:
            if inc.kind == "fan_failure":
                gain = 22.0 if sid in (0, 1) else 14.0
                temps[sid][s:e] += gain * ramp ** 0.7
                temps[sid][e:e + recover] += gain * tail
            elif inc.kind == "cooling_failure":
                temps[sid][s:e] += 16.0 * ramp
                temps[sid][e:e + recover] += 16.0 * tail
            elif inc.kind == "sensor_stuck":
                temps[sid][s:e] = temps[sid][s]
                hums[sid][s:e] = hums[sid][s]
            elif inc.kind == "humidity_surge":
                hums[sid][s:e] += 30.0 * ramp
                hums[sid][e:e + recover] += 30.0 * tail
            elif inc.kind == "spike":
                temps[sid][s:e] += 20.0
            # the recovery phase is still abnormal for ramp-type incidents
            end = e + recover if inc.kind in ("fan_failure", "cooling_failure",
                                              "humidity_surge") else e
            labels[sid][s:end] = 1
            kinds[sid][s:end] = inc.kind

    times = pd.Timestamp(start) + pd.to_timedelta(t * STEP_MIN, unit="min")
    frames = [pd.DataFrame({
        "time": times, "device_id": sid, "position": SENSORS[sid][0],
        "temperature": temps[sid].round(2), "humidity": hums[sid].round(0),
        "anomaly": labels[sid], "incident": kinds[sid],
    }) for sid in SENSORS]
    return pd.concat(frames, ignore_index=True)

"""Time-window features for sensor anomaly detection.

A single reading says little; what matters is how a reading relates to its own recent
history (rate of change, variability) and to the room-air reference sensor (a server
heating up while the room does not points to a server fault, everything heating up
together points to the cooling system).
"""
import numpy as np
import pandas as pd

from monitor.ml.data import REFERENCE_ID

FEATURES = [
    "temperature", "humidity",
    "temp_slope_10m", "temp_slope_30m", "temp_std_30m", "temp_dev_2h", "temp_frozen_30m",
    "hum_slope_30m", "hum_std_30m",
    "delta_ref", "delta_ref_slope_30m", "ref_slope_30m",
    "hour_sin", "hour_cos",
]


def build_features(df: pd.DataFrame, reference_id: int = REFERENCE_ID) -> pd.DataFrame:
    """df: long format with time, device_id, temperature, humidity (2-minute steps)."""
    df = df.sort_values(["device_id", "time"]).copy()
    g = df.groupby("device_id", group_keys=False)

    df["temp_slope_10m"] = g["temperature"].diff(5)
    df["temp_slope_30m"] = g["temperature"].diff(15)
    df["temp_std_30m"] = g["temperature"].transform(lambda s: s.rolling(15).std())
    df["temp_dev_2h"] = df["temperature"] - g["temperature"].transform(
        lambda s: s.rolling(60).median())
    # share of unchanged consecutive readings: a frozen sensor repeats the same value
    df["temp_frozen_30m"] = g["temperature"].transform(
        lambda s: (s.diff() == 0).astype(float).rolling(15).mean())
    df["hum_slope_30m"] = g["humidity"].diff(15)
    df["hum_std_30m"] = g["humidity"].transform(lambda s: s.rolling(15).std())

    ref = (df[df["device_id"] == reference_id].set_index("time")["temperature"]
           .rename("ref_temp"))
    df = df.join(ref, on="time")
    df["delta_ref"] = df["temperature"] - df["ref_temp"]
    g = df.groupby("device_id", group_keys=False)
    df["delta_ref_slope_30m"] = g["delta_ref"].diff(15)
    df["ref_slope_30m"] = g["ref_temp"].diff(15)

    hour = df["time"].dt.hour + df["time"].dt.minute / 60
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return df.dropna(subset=FEATURES)

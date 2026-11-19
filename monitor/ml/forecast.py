"""Short-horizon temperature forecasting for *predictive* early warning.

A threshold alarm fires when a server is already too hot. Forecasting the temperature
`horizon` steps ahead lets the system warn before the limit is crossed, which is the
time an operator needs to react (open a door, restart the AC, shut a server down).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

LAGS = (1, 2, 3, 5, 10, 15, 30)


def lag_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = df.sort_values(["device_id", "time"]).copy()
    g = df.groupby("device_id", group_keys=False)
    for lag in LAGS:
        df[f"d{lag}"] = df["temperature"] - g["temperature"].shift(lag)
    df["ref_d15"] = df["ref_slope_30m"] if "ref_slope_30m" in df else 0.0
    df["hour"] = df["time"].dt.hour + df["time"].dt.minute / 60
    df["target"] = g["temperature"].shift(-horizon) - df["temperature"]  # future change
    return df


@dataclass
class TemperatureForecaster:
    horizon: int = 10            # steps; 10 x 2 min = 20 minutes ahead
    seed: int = 0

    @property
    def inputs(self):
        return ["temperature", "humidity", "device_id", "hour", "ref_d15",
                *[f"d{lag}" for lag in LAGS]]

    def fit(self, feats: pd.DataFrame) -> "TemperatureForecaster":
        data = lag_features(feats, self.horizon).dropna(subset=self.inputs + ["target"])
        self.model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                   categorical_features=[2],
                                                   random_state=self.seed)
        self.model.fit(data[self.inputs], data["target"])
        return self

    def predict(self, feats: pd.DataFrame) -> pd.DataFrame:
        data = lag_features(feats, self.horizon).dropna(subset=self.inputs)
        data["forecast"] = data["temperature"] + self.model.predict(data[self.inputs])
        data["actual"] = data["temperature"] + data["target"]
        return data


def lead_time(pred: pd.DataFrame, limit: float, step_min: int = 2,
              calm_steps: int = 30) -> pd.DataFrame:
    """For every crossing of `limit` by the actual temperature, how many minutes earlier
    did the forecast cross it? A crossing counts only after `calm_steps` readings below
    the limit, so sensor noise around the limit is not counted as many events."""
    rows = []
    for sid, part in pred.groupby("device_id"):
        part = part.sort_values("time").reset_index(drop=True)
        hot = (part["temperature"] > limit).to_numpy()
        recent_hot = pd.Series(hot).rolling(calm_steps, min_periods=1).max().shift(1)
        starts = np.flatnonzero(hot & (recent_hot.fillna(0).to_numpy() == 0))
        warn = (part["forecast"] > limit).to_numpy()
        for s in starts:
            # walk back over the uninterrupted run of forecast warnings that leads to s
            first = s
            while first > 0 and warn[first - 1]:
                first -= 1
            lead = (s - first) * step_min if warn[first] else 0
            rows.append({"device_id": sid, "crossing": part["time"].iloc[s], "lead_min": lead})
    return pd.DataFrame(rows)

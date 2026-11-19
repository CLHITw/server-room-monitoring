"""Anomaly detectors for the environmental sensor stream.

* ThresholdDetector  - the static rule (temp > 55 C or RH > 35 %) used to label data in the thesis.
* ThesisKNN          - reproduction of the thesis model: a KNN classifier on raw
                       (temperature, humidity), trained on threshold-generated labels.
* WindowIsolationForest - unsupervised per-sensor Isolation Forest on time-window features;
                       trained on normal operation only, so it needs no labelled incidents.
"""
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from monitor.ml.features import FEATURES


@dataclass
class ThresholdDetector:
    max_temp: float = 55.0
    max_humidity: float = 35.0

    def labels(self, df: pd.DataFrame) -> np.ndarray:
        return ((df["temperature"] > self.max_temp) |
                (df["humidity"] > self.max_humidity)).astype(int).to_numpy()

    predict = labels


@dataclass
class ThesisKNN:
    k: int = 6                      # best K reported in the thesis (fig. 3-8)
    rule: ThresholdDetector = field(default_factory=ThresholdDetector)

    def fit(self, df: pd.DataFrame) -> "ThesisKNN":
        self.model = make_pipeline(StandardScaler(), KNeighborsClassifier(self.k))
        self.model.fit(df[["temperature", "humidity"]], self.rule.labels(df))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(df[["temperature", "humidity"]])


@dataclass
class WindowIsolationForest:
    """One Isolation Forest per sensor (each position has its own normal range).
    The alarm threshold is the `quantile` of anomaly scores on the training (normal) data."""
    quantile: float = 0.998
    n_estimators: int = 300
    seed: int = 0
    models: Dict[int, object] = field(default_factory=dict)
    thresholds: Dict[int, float] = field(default_factory=dict)

    def fit(self, feats: pd.DataFrame) -> "WindowIsolationForest":
        for sid, part in feats.groupby("device_id"):
            model = make_pipeline(RobustScaler(), IsolationForest(
                n_estimators=self.n_estimators, random_state=self.seed))
            model.fit(part[FEATURES])
            self.models[sid] = model
            self.thresholds[sid] = float(np.quantile(-model.score_samples(part[FEATURES]),
                                                     self.quantile))
        return self

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(feats))
        for sid, idx in feats.groupby("device_id").indices.items():
            out[idx] = -self.models[sid].score_samples(feats.iloc[idx][FEATURES])
        return out

    def predict(self, feats: pd.DataFrame) -> np.ndarray:
        scores = self.score(feats)
        thr = feats["device_id"].map(self.thresholds).to_numpy()
        return (scores > thr).astype(int)


def event_report(df: pd.DataFrame, pred: np.ndarray, step_min: int = 2) -> pd.DataFrame:
    """Per-incident view: was it detected, and how many minutes after it started?"""
    df = df.assign(pred=pred)
    rows: List[dict] = []
    for (sid, kind), part in df[df["anomaly"] == 1].groupby(["device_id", "incident"]):
        # split into contiguous runs (one incident may occur several times)
        run_id = (part["time"].diff() != pd.Timedelta(minutes=step_min)).cumsum()
        for _, run in part.groupby(run_id):
            hits = np.flatnonzero(run["pred"].to_numpy())
            rows.append({
                "incident": kind, "device_id": sid, "start": run["time"].iloc[0],
                "detected": bool(len(hits)),
                "delay_min": float(hits[0] * step_min) if len(hits) else np.nan,
            })
    return pd.DataFrame(rows)

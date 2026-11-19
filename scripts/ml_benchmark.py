"""Benchmark the anomaly detectors and the forecaster, write figures and a results table.

    python scripts/ml_benchmark.py                 # simulated data (default)
    python scripts/ml_benchmark.py --csv digit.csv # your own export of the `digit` table
                                                   # (needs an `anomaly` column to be scored)
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from monitor.ml.anomaly import (ThesisKNN, ThresholdDetector,  # noqa: E402
                                WindowIsolationForest, event_report)
from monitor.ml.data import STEPS_PER_DAY, load_readings, simulate  # noqa: E402
from monitor.ml.features import build_features  # noqa: E402
from monitor.ml.forecast import TemperatureForecaster, lead_time  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "docs")


def md(df: pd.DataFrame, index: bool = True) -> str:
    """Minimal DataFrame -> GitHub markdown table (avoids the tabulate dependency)."""
    df = df.reset_index() if index else df
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def scores(y, p):
    return {"precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0),
            "f1": f1_score(y, p, zero_division=0)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)

    raw = load_readings(args.csv) if args.csv else simulate(days=14, seed=args.seed)
    feats = build_features(raw).reset_index(drop=True)
    t0 = feats["time"].min()
    day = (feats["time"] - t0) / pd.Timedelta(days=1)
    train, test = feats[day < 4].reset_index(drop=True), feats[day >= 4].reset_index(drop=True)
    y = test["anomaly"].to_numpy()

    # 1) thesis reproduction: K sweep of the raw-feature KNN against the rule labels
    sweep = []
    rule = ThresholdDetector()
    knn_train = pd.concat([train, test.sample(frac=0.5, random_state=0)])
    knn_val = test.drop(test.sample(frac=0.5, random_state=0).index)
    for k in range(1, 16):
        p = ThesisKNN(k=k).fit(knn_train).predict(knn_val)
        sweep.append({"k": k, **scores(rule.labels(knn_val), p),
                      "accuracy": float((p == rule.labels(knn_val)).mean())})
    sweep = pd.DataFrame(sweep)

    # 2) detectors scored against the true incidents
    detectors = {
        "Static threshold": rule.predict(test),
        "Thesis KNN (k=6, raw T/RH)": ThesisKNN(k=6).fit(knn_train).predict(test),
        "Isolation Forest (window features)": WindowIsolationForest().fit(train).predict(test),
    }
    table = pd.DataFrame({name: scores(y, p) for name, p in detectors.items()}).T
    events = {name: event_report(test, p) for name, p in detectors.items()}
    short = dict(zip(detectors, ("threshold", "thesis KNN", "isolation forest")))
    ev_table = pd.concat([
        ev.groupby("incident").agg(**{f"{short[name]}: detected": ("detected", "mean"),
                                      f"{short[name]}: delay (min)": ("delay_min", "median")})
        for name, ev in events.items()
    ], axis=1)
    ev_table.index.name = "incident"
    table.index.name = "detector"

    # 3) predictive warning: train on days < 9, test on the rest
    split = t0 + pd.Timedelta(days=9)
    fc = TemperatureForecaster(horizon=10).fit(feats[feats["time"] < split])
    pred = fc.predict(feats[feats["time"] >= split]).dropna(subset=["actual"])
    mae_model = float((pred["forecast"] - pred["actual"]).abs().mean())
    mae_persist = float((pred["temperature"] - pred["actual"]).abs().mean())
    leads = lead_time(pred, limit=55.0)

    # ---- figures
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for col in ("accuracy", "recall", "f1"):
        ax.plot(sweep["k"], sweep[col], marker="o", label=col)
    ax.set_xlabel("K"), ax.set_ylabel("score"), ax.set_title("Thesis KNN: metrics vs. K")
    ax.legend(), ax.grid(alpha=0.3)
    fig.tight_layout(), fig.savefig(os.path.join(OUT, "figures", "knn_k_sweep.png"), dpi=150)

    inc = test[(test["incident"] == "fan_failure") & (test["device_id"] == 2)]
    if len(inc):
        lo, hi = inc["time"].min() - pd.Timedelta(hours=3), inc["time"].max() + pd.Timedelta(hours=3)
        mask = (test["device_id"] == 2) & test["time"].between(lo, hi)
        part = test[mask]
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(part["time"], part["temperature"], color="black", lw=1, label="surface_A temperature")
        ax.axhline(55, color="red", ls="--", lw=1, label="static limit 55 C")
        ax.axvspan(inc["time"].min(), inc["time"].max(), color="orange", alpha=0.15,
                   label="injected fan failure")
        for name, marker, yoff in (("Isolation Forest (window features)", "v", 2),
                                   ("Static threshold", "x", 4)):
            hit = detectors[name][mask.to_numpy()].astype(bool)
            ax.scatter(part["time"][hit], part["temperature"][hit] + yoff, marker=marker,
                       s=14, label=f"alarm: {name}")
        ax.set_ylabel("C"), ax.legend(fontsize=7, loc="upper left"), ax.grid(alpha=0.3)
        ax.set_title("Fan failure on server A: window-feature model alarms before the limit")
        fig.autofmt_xdate(), fig.tight_layout()
        fig.savefig(os.path.join(OUT, "figures", "fan_failure_timeline.png"), dpi=150)

    # ---- markdown report
    with open(os.path.join(OUT, "ml_results.md"), "w", encoding="utf-8") as fh:
        src = args.csv or f"simulated, 14 days, 5 sensors, seed {args.seed}"
        fh.write(f"# ML benchmark results\n\nData: {src}. Train: days 0-3 (normal operation). "
                 "Test: days 4-13 with injected incidents.\n\n")
        fh.write("## Row-level detection vs. ground truth\n\n")
        fh.write(md(table.round(3)) + "\n\n")
        fh.write("## Incident-level: share detected / median delay (minutes)\n\n")
        fh.write(md(ev_table.round(2)) + "\n\n")
        fh.write("## Thesis KNN K-sweep (agreement with the threshold labels)\n\n")
        fh.write(md(sweep.round(3), index=False) + "\n\n")
        fh.write("## 20-minute temperature forecast\n\n")
        fh.write(f"MAE gradient boosting: **{mae_model:.2f} C**, persistence baseline: "
                 f"{mae_persist:.2f} C.\n\n")
        if len(leads):
            fh.write(f"Warnings before the 55 C limit was crossed: {len(leads)} crossings, "
                     f"median lead time **{leads['lead_min'].median():.0f} min** "
                     f"(max {leads['lead_min'].max():.0f} min).\n")
    pd.set_option('display.width', 200), pd.set_option('display.max_columns', 20)
    print(table.round(3)), print(ev_table.round(2))
    print(f"forecast MAE {mae_model:.2f} vs persistence {mae_persist:.2f}")
    print(leads)


if __name__ == "__main__":
    main()

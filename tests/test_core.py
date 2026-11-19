import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from monitor.ml.anomaly import ThresholdDetector, WindowIsolationForest, event_report  # noqa: E402
from monitor.ml.data import STEPS_PER_DAY, Incident, simulate  # noqa: E402
from monitor.ml.features import FEATURES, build_features  # noqa: E402
from monitor.sensors.xiaomi import decode  # noqa: E402
from monitor.vision.rules import Detection, EventDebouncer, classify, overlap_ratio  # noqa: E402


# ---- sensor payload --------------------------------------------------------------
def test_decode_payload():
    # 23.45 C -> 2345 = 0x0929, 41 %RH, 2950 mV = 0x0B86
    r = decode(bytes([0x29, 0x09, 41, 0x86, 0x0B]))
    assert r.temperature == pytest.approx(23.45)
    assert r.humidity == 41
    assert r.battery_mv == 2950


def test_decode_negative_and_short():
    assert decode((-512).to_bytes(2, "little", signed=True) + bytes([50])).temperature == -5.12
    with pytest.raises(ValueError):
        decode(b"\x00\x01")


# ---- vision rules ----------------------------------------------------------------
ZONES = {"rack_A": (800, 100, 1200, 720)}


def test_operating_server_when_feet_in_rack_zone():
    events = classify([Detection("person", (900, 200, 1000, 650), track_id=1)], ZONES)
    assert {e.kind for e in events} == {"person_present", "operating_server"}


def test_using_server_when_sitting_on_chair():
    dets = [Detection("person", (100, 200, 300, 600), track_id=2),
            Detection("chair", (120, 400, 280, 650))]
    assert "using_server" in {e.kind for e in classify(dets, ZONES)}


def test_overlap_ratio():
    assert overlap_ratio((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(0.5)


def test_debouncer_needs_consecutive_frames():
    deb = EventDebouncer(min_frames=3, cooldown_frames=100)
    ev = classify([Detection("person", (0, 0, 10, 10), track_id=7)], {})
    assert deb.update(ev) == [] and deb.update(ev) == []
    assert len(deb.update(ev)) == 1
    assert deb.update(ev) == []  # cooldown


# ---- ML ------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sim():
    inc = [Incident("fan_failure", [0, 2], 3 * STEPS_PER_DAY + 100, 90)]
    return simulate(days=4, incidents=inc, seed=1)


def test_features_have_no_nans(sim):
    feats = build_features(sim)
    assert not feats[FEATURES].isna().any().any()
    assert len(feats) > 0.95 * len(sim)


def test_isolation_forest_detects_fan_failure(sim):
    feats = build_features(sim).reset_index(drop=True)
    day = (feats["time"] - feats["time"].min()).dt.days
    model = WindowIsolationForest(n_estimators=100).fit(feats[day < 3])
    test = feats[day >= 3].reset_index(drop=True)
    report = event_report(test, model.predict(test))
    assert report["detected"].all()
    # the static 55 C rule misses the surface sensor entirely
    rule = event_report(test, ThresholdDetector().predict(test))
    assert not rule.loc[rule["device_id"] == 2, "detected"].any()
    assert np.nanmedian(report["delay_min"]) <= 30

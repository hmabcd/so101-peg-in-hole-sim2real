"""Safety behaviour of the trial harness on the mock rig (review REVIEW_FIXES.md P0-1, P0-2)."""
import threading
import time

import numpy as np
import pytest

from common.config import Config
from common.primitives import CONTINUE
from real.run_trial import build_rig, run_trial
from tests.test_run_trial import AlwaysContinue, FakePrimitives


@pytest.fixture(scope="module")
def cfg():
    return Config.load(overrides={"trial_timeout_s": 8.0, "max_speed_deg_s": 120.0, "park_speed_deg_s": 120.0})


def test_sensor_stops_mid_trial_aborts_fast(cfg, tmp_path):
    rig = build_rig(cfg, "mock", "", "")
    device = rig.sensor.transport
    stamp = {}

    def stop_later():
        time.sleep(1.5)
        stamp["last_frame_t"] = rig.sensor.latest().t
        device.paused = True

    try:
        rig.sensor.start()
        with rig.arm:
            threading.Thread(target=stop_later, daemon=True).start()
            r = run_trial(rig, AlwaysContinue(), FakePrimitives(cfg), cfg, tmp_path / "t.csv")
            t_abort = time.monotonic()
    finally:
        rig.close()
    assert r["result"].startswith("abort_sensor_stale")
    # detection latency: from the last tick that still had fresh force data to the abort tick.
    # Bound: max_force_age_s (0.1 s) + one 20 Hz tick (0.05 s) = 0.15 s.
    import csv
    rows = list(csv.DictReader(open(tmp_path / "t.csv")))
    valid = [float(r_["t"]) for r_ in rows if r_["fz"] not in ("nan", "")]
    assert rows[-1]["fz"] == "nan" and len(valid) > 10
    assert float(rows[-1]["t"]) - valid[-1] <= 0.15 + 1e-6


def test_no_data_at_start_aborts(cfg, tmp_path):
    rig = build_rig(cfg, "mock", "", "")
    try:
        rig.sensor.start()
        rig.sensor.transport.paused = True
        time.sleep(0.2)
        with rig.arm:
            q0 = rig.arm.read_q()
            r = run_trial(rig, AlwaysContinue(), FakePrimitives(cfg), cfg, tmp_path / "t.csv")
    finally:
        rig.close()
    assert r["result"].startswith("abort_sensor_stale") and r["decisions"] == 0


def test_abort_reason_order(cfg):
    """Stale data beats everything (a dead sensor reads as nan, never 0 N), then force, load,
    temperature. Negative servo load counts too."""
    from real.run_trial import abort_reason
    ok = {"load_frac": np.zeros(5), "temperature_c": np.full(5, 30.0)}
    bad = {"load_frac": np.full(5, 0.9), "temperature_c": np.full(5, 70.0)}
    assert abort_reason(cfg, np.nan, bad) == "abort_sensor_stale"
    assert abort_reason(cfg, cfg.fz_abort_n + 0.1, bad) == "abort_force"
    assert abort_reason(cfg, 1.0, bad) == "abort_load"
    assert abort_reason(cfg, 1.0, {**ok, "load_frac": np.array([0, -0.7, 0, 0, 0])}) == "abort_load"
    assert abort_reason(cfg, 1.0, {**ok, "temperature_c": np.full(5, 61.0)}) == "abort_temperature"
    assert abort_reason(cfg, cfg.fz_abort_n, ok) is None

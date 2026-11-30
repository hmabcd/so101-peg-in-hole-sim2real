"""Harness tests on the mock rig, with stand-ins for the user's primitives and policy.

The fakes are deliberately minimal (straight down / straight up); they are NOT a reference
implementation of common/primitives.py.
"""
import csv

import numpy as np
import pytest

from common.config import Config
from common.primitives import CONTINUE, ControlState
from real.run_trial import build_rig, run_trial


class FakePrimitives:
    def __init__(self, cfg):
        self.cfg = cfg

    def reset(self):
        pass

    def target(self, action, state: ControlState):
        t = np.array(state.commanded_mm, float)
        t[2] = max(t[2] - self.cfg.continue_step_mm, -self.cfg.target_depth_mm)
        return t


class AlwaysContinue:
    def reset(self):
        pass

    def act(self, obs, state):
        return CONTINUE


@pytest.fixture(scope="module")
def cfg():
    return Config.load(overrides={"continue_step_mm": 4.0, "trial_timeout_s": 8.0,
                                  "max_speed_deg_s": 120.0, "park_speed_deg_s": 120.0})


def _run(cfg, tmp_path, offset, hole_error=(0.0, 0.0), **kw):
    rig = build_rig(cfg, "mock", "", "", hole_error)
    try:
        rig.sensor.start()
        with rig.arm:
            return run_trial(rig, AlwaysContinue(), FakePrimitives(cfg), cfg, tmp_path / "t.csv", offset, **kw)
    finally:
        rig.close()


def test_aligned_insertion_succeeds_and_logs(cfg, tmp_path):
    asked = []
    r = _run(cfg, tmp_path, (0.5, -0.5),                   # within the 2 mm per-side clearance of D24
             verify_depth=True, ask=lambda prompt: asked.append(prompt) or "24.6")
    assert r["result"] == "success" and r["max_fz_n"] < 0.3 and r["CONTINUE"] >= 5
    assert asked and r["measured_depth_mm"] == 24.6 and abs(r["fk_depth_mm"] - cfg.target_depth_mm) < 1.0
    assert r["frames_dropped"] == 0 and r["crc_errors"] == 0 and r["cycle_mean_ms"] < 50
    rows = list(csv.DictReader(open(tmp_path / "t.csv")))
    assert len(rows) > 20 and float(rows[-1]["tip_z"]) <= -cfg.target_depth_mm + cfg.success_depth_tol_mm


def test_misaligned_push_aborts_on_force(cfg, tmp_path):
    r = _run(cfg, tmp_path, (5.0, 0.0))                    # lands on the top face
    assert r["result"] == "abort_force"
    assert cfg.fz_abort_n < r["max_fz_n"] < cfg.fz_abort_n + 3


def test_scripted_policy_recovers_from_top_face(tmp_path):
    """Real primitives + scripted baseline: the hole is 4.5 mm from where the controller thinks,
    so the peg lands on the top face; CoP-guided REALIGN must bring it in."""
    from common.policies import ScriptedPolicy
    from common.primitives import Primitives
    cfg = Config.load(overrides={"max_speed_deg_s": 120.0, "park_speed_deg_s": 120.0})
    rig = build_rig(cfg, "mock", "", "", hole_error_mm=(4.5, 0.0))
    try:
        rig.sensor.start()
        with rig.arm:
            r = run_trial(rig, ScriptedPolicy(cfg), Primitives(cfg), cfg, tmp_path / "s.csv")
    finally:
        rig.close()
    assert r["result"] == "success", r
    assert r["REALIGN"] >= 2 and r["max_fz_n"] < cfg.fz_abort_n


def _realign_steps(csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    cmd = [np.array([float(r["cmd_x"]), float(r["cmd_y"])]) for r in rows]
    return [cmd[i] - cmd[i - 1] for i, r in enumerate(rows) if r["action"] == "REALIGN" and i > 0]


def test_realign_converges_without_swinging(tmp_path):
    """REVIEW_FIXES P0-3 acceptance: 3 mm off (on the chamfer, with the outward chamfer bias and
    sliding friction in the mock), every REALIGN step must point towards the hole."""
    from common.policies import ScriptedPolicy
    from common.primitives import Primitives
    for err in [(3.0, 0.0), (-2.0, 2.4), (4.5, 0.0)]:
        cfg = Config.load(overrides={"max_speed_deg_s": 120.0, "park_speed_deg_s": 120.0})
        rig = build_rig(cfg, "mock", "", "", hole_error_mm=err)
        log = tmp_path / f"r_{err[0]}_{err[1]}.csv"
        try:
            rig.sensor.start()
            with rig.arm:
                r = run_trial(rig, ScriptedPolicy(cfg), Primitives(cfg), cfg, log)
        finally:
            rig.close()
        assert r["result"] == "success", (err, r)
        steps = _realign_steps(log)
        moving = [s for s in steps if np.linalg.norm(s) > 1e-6]
        assert moving, err
        towards = np.array(err) / np.linalg.norm(err)
        assert all(s @ towards > 0.5 * np.linalg.norm(s) for s in moving), (err, moving)

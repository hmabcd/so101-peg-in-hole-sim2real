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


def test_verify_depth_counts_only_successes(cfg, tmp_path, monkeypatch):
    """--verify-depth N must count successes, not trial indices: an earlier failed trial must not
    consume a verification slot for a later success."""
    import builtins
    import common.policies as pol_mod
    import real.run_trial as rt

    offsets = [(5.0, 0.0), (0.5, -0.5), (0.5, -0.5)]     # fail (top face), succeed, succeed
    real_run_trial = rt.run_trial
    asked = []

    def _wrapped(rig, policy, prim, cfg_, log_path, start_offset_mm=(0.0, 0.0), *a, **kw):
        return real_run_trial(rig, policy, prim, cfg_, log_path, offsets.pop(0), *a, **kw)

    monkeypatch.setattr(Config, "load", classmethod(lambda cls, **kw: cfg))
    monkeypatch.setattr(pol_mod, "ScriptedPolicy", lambda _c: AlwaysContinue())
    monkeypatch.setattr(rt, "run_trial", _wrapped)
    monkeypatch.setattr(builtins, "input", lambda prompt: asked.append(prompt) or "24.5")

    summary = rt.main(["--backend", "mock", "--policy", "scripted", "--trials", "3",
                       "--verify-depth", "1", "--out", str(tmp_path)])
    assert [r["result"] for r in summary] == ["abort_force", "success", "success"]
    assert summary[0]["measured_depth_mm"] is None
    assert summary[1]["measured_depth_mm"] == 24.5
    assert summary[2]["measured_depth_mm"] is None
    assert len(asked) == 1


def test_real_backend_requires_calibrated_joint_map(cfg, tmp_path, monkeypatch):
    """Real backend refuses to run while config/joint_map.json has calibrated=false unless
    --allow-uncalibrated is passed; mock backend is unaffected."""
    import real.arm as arm_mod
    import real.forcesense as fs_mod
    import real.run_trial as rt

    uncal_map = arm_mod.JointMap(np.ones(5), np.zeros(5), calibrated=False)
    monkeypatch.setattr(arm_mod.JointMap, "load", classmethod(lambda cls, path=None: uncal_map))

    with pytest.raises(RuntimeError, match=r"SOFTWARE_PREP\.md.*4"):
        build_rig(cfg, "real", "/dev/null", "/dev/null")
    with pytest.raises(RuntimeError, match=r"--allow-uncalibrated"):
        rt.main(["--backend", "real", "--trials", "1", "--out", str(tmp_path)])

    # Mock backend works even when joint_map.json is uncalibrated
    rig = build_rig(cfg, "mock", "", "")
    rig.close()

    # allow_uncalibrated=True or calibrated=True lets build_rig proceed
    seen = {}

    class DummyBackend:
        def __init__(self, port):
            seen["arm_port"] = port

    monkeypatch.setattr(arm_mod, "LeRobotBackend", DummyBackend)
    monkeypatch.setattr(fs_mod.ForceSensor, "open", classmethod(lambda cls, port: seen.setdefault("lc_port", port)))

    rig_override = build_rig(cfg, "real", "/dev/arm0", "/dev/lc0", allow_uncalibrated=True)
    assert seen == {"arm_port": "/dev/arm0", "lc_port": "/dev/lc0"}
    assert rig_override.arm.map.calibrated is False

    cal_map = arm_mod.JointMap(np.ones(5), np.zeros(5), calibrated=True)
    monkeypatch.setattr(arm_mod.JointMap, "load", classmethod(lambda cls, path=None: cal_map))
    rig_cal = build_rig(cfg, "real", "/dev/arm1", "/dev/lc1")
    assert rig_cal.arm.map.calibrated is True

    # CLI --allow-uncalibrated forwards the flag to build_rig
    forwarded = {}

    def _fake_build(cfg_, backend, arm_port, loadcell_port, err, allow_uncalibrated=False):
        forwarded["allow_uncalibrated"] = allow_uncalibrated
        raise RuntimeError("stop_after_check")

    monkeypatch.setattr(rt, "build_rig", _fake_build)
    with pytest.raises(RuntimeError, match="stop_after_check"):
        rt.main(["--backend", "real", "--allow-uncalibrated", "--out", str(tmp_path)])
    assert forwarded["allow_uncalibrated"] is True


# ----------------------------------------------------------------------------- on_step (ROS hook)

def test_on_step_sees_every_tick(cfg, tmp_path):
    """One call per control tick, in order, with the data the CSV row has; the last call carries
    the outcome. Passing a callback must not change the trial itself."""
    calls = []
    r = _run(cfg, tmp_path, (0.5, -0.5), on_step=lambda q, s, info: calls.append((q, s, info)))
    assert r["result"] == "success"
    rows = list(csv.DictReader(open(tmp_path / "t.csv")))
    assert len(calls) == len(rows)
    infos = [c[2] for c in calls]
    assert [i.tick for i in infos] == list(range(len(rows)))
    assert all(i.result is None for i in infos[:-1]) and infos[-1].result == "success"
    assert [i.action or "" for i in infos] == [row["action"] for row in rows]
    assert infos[-1].decisions == r["decisions"]
    q, sample, info = calls[-1]
    assert q.shape == (5,) and sample is not None and np.isfinite(info.fz_n)
    assert np.allclose(info.tip_mm, [float(rows[-1][k]) for k in ("tip_x", "tip_y", "tip_z")], atol=1e-3)


def test_on_step_true_cancels_and_lifts_out(cfg, tmp_path):
    """Returning True mid-insertion takes the normal exit path: the peg leaves the bore."""
    rig = build_rig(cfg, "mock", "", "")
    try:
        rig.sensor.start()
        with rig.arm:
            r = run_trial(rig, AlwaysContinue(), FakePrimitives(cfg), cfg, tmp_path / "t.csv", (0.5, -0.5),
                          on_step=lambda q, s, info: info.tip_mm[2] < -5.0)
            z_after = rig.arm.tip_mm()[2]
    finally:
        rig.close()
    assert r["result"] == "cancelled" and -cfg.target_depth_mm < -r["fk_depth_mm"] < -5.0
    assert abs(z_after - cfg.approach_height_mm) < 1.0


def test_on_step_exception_ends_trial_cleanly(cfg, tmp_path):
    def broken(q, s, info):
        if info.tick == 3:
            raise ValueError("publisher broke")
    r = _run(cfg, tmp_path, (0.5, -0.5), on_step=broken)
    assert r["result"] == "abort_callback: ValueError: publisher broke"
    assert len(list(csv.DictReader(open(tmp_path / "t.csv")))) == 4


def test_scripted_policy_gets_into_tight_hole(tmp_path):
    """The two D20.5 timeouts of the first mock baseline (docs/baseline_mock.md): hole 1.8 mm off,
    these starts. With a fixed 1 mm REALIGN step the peg jumped across the 0.25 mm per-side capture
    window until the 20 s timeout; halving the step on each CoP reversal must get it in."""
    from common.config import hole_overrides
    from common.policies import ScriptedPolicy
    from common.primitives import Primitives
    for start in [(0.12, 0.03), (-0.93, -0.26)]:
        cfg = Config.load(overrides={**hole_overrides("D20.5"), "max_speed_deg_s": 120.0,
                                     "park_speed_deg_s": 120.0})
        rig = build_rig(cfg, "mock", "", "", hole_error_mm=(1.5, -1.0))
        try:
            rig.sensor.start()
            with rig.arm:
                r = run_trial(rig, ScriptedPolicy(cfg), Primitives(cfg), cfg, tmp_path / "d.csv", start)
        finally:
            rig.close()
        assert r["result"] == "success", (start, r)
        assert r["max_fz_n"] < cfg.fz_abort_n

"""Run insertion trials on the real rig or the mock, with logging and safety aborts.

    python real/run_trial.py --backend mock --policy scripted --trials 5 --start-offset-mm 1.5
    python real/run_trial.py --backend real --policy scripted --trials 5 --hole D24-easy
    python real/run_trial.py --backend real --policy scripted --trials 30 --hole D24
    python real/run_trial.py --backend real --policy dqn --model runs/p2/best_model.zip --trials 30

One trial: move above the hole (optionally offset laterally) -> tare the load cells ->
loop at obs_hz: read joints, force and servo status, check safety, add an observation frame;
every frames_per_decision ticks ask the policy for an action, turn it into a tip target with the
primitives (common/primitives.py, user) and into joints with IK; stream rate-limited joint
commands every tick -> stop on success, timeout or abort -> lift back above the hole.

Outputs runs/<stamp>_<policy>/: trial_NNN.csv (one row per tick), summary.csv, config.json.

Embedding (e.g. a ROS 2 node, see the ROS notes §8.5): build_rig() + run_trial(..., on_step=cb).
cb(q_deg, sample, info) is called once per control tick; returning True stops the trial through
the normal exit path. Safety stays in this loop, not in the caller.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import HOLE_BLOCKS, Config, hole_overrides  # noqa: E402
from common.kinematics import JOINTS, IKError, Kinematics  # noqa: E402
from common.observations import ACTIONS, FrameInput, ObservationBuilder  # noqa: E402
from common.primitives import REALIGN, ControlState, Primitives  # noqa: E402
from real.arm import Arm, SafetyError  # noqa: E402

@dataclass
class Rig:
    arm: Arm
    sensor: object          # real.forcesense.ForceSensor
    kin: Kinematics
    world: object = None    # MockWorld for the mock backend

    def close(self):
        self.sensor.close()


def build_rig(cfg: Config, backend: str, arm_port: str, loadcell_port: str,
              hole_error_mm=(0.0, 0.0), allow_uncalibrated: bool = False) -> Rig:
    from real.forcesense import ForceSensor
    kin = Kinematics(cfg)
    if backend == "real":
        from real.arm import JointMap, LeRobotBackend
        jmap = JointMap.load()
        if not jmap.calibrated and not allow_uncalibrated:
            raise RuntimeError(
                "config/joint_map.json 的 calibrated 仍为 false：请先完成 SOFTWARE_PREP.md 第三部分第 4 步"
                "（核对关节正负号和零点偏置，再将 calibrated 改为 true）。"
                "仅在执行第 4 步核对映射时使用 --allow-uncalibrated。"
            )
        return Rig(Arm(LeRobotBackend(arm_port), kin, jmap), ForceSensor.open(loadcell_port), kin)
    from real.arm import JointMap, MujocoBackend
    from real.forcesense import MockLoadCellDevice
    from real.mock_world import MockWorld
    q0 = kin.ik([0, 0, cfg.approach_height_mm], [0, -20, 30, 80, 0])
    be = MujocoBackend(kin, q0)
    world = MockWorld(cfg, be.tip_task_mm, hole_error_mm)
    be.world = world
    sensor = ForceSensor(MockLoadCellDevice(load_fn=lambda t: world.load()))
    sensor.tare()
    for cell in range(4):                    # the mock's cells are "calibrated" like real ones
        sensor.calibrate_cell(cell, 500)
    identity = JointMap(np.ones(len(JOINTS)), np.zeros(len(JOINTS)), True)
    return Rig(Arm(be, kin, identity), sensor, kin, world)


def abort_reason(cfg: Config, fz: float, status: dict) -> str | None:
    """The safety checks of every control cycle, in this order (AGENTS.md, safety invariants).

    fz is nan when the newest load-cell frame is older than max_force_age_s: missing force data
    must never read as 0 N, so it is checked first. Shared by run_trial and
    real/measure_stiffness.py so both stop on exactly the same conditions."""
    if not np.isfinite(fz):
        return "abort_sensor_stale"
    if fz > cfg.fz_abort_n:
        return "abort_force"
    if np.any(np.abs(status["load_frac"]) > cfg.load_abort_frac):
        return "abort_load"
    if np.any(status["temperature_c"] > cfg.temp_abort_c):
        return "abort_temperature"
    return None


@dataclass(frozen=True)
class StepInfo:
    """One control tick of run_trial, for the on_step callback (the ROS notes call it `decision`)."""
    t: float                        # s since the trial loop started
    tick: int
    tip_mm: np.ndarray              # FK of the measured joints, task frame
    commanded_mm: np.ndarray        # current tip target, task frame
    fz_n: float                     # nan when the force data is stale
    cop_mm: tuple[float, float]     # rig frame; nan when unloaded or stale
    action: str | None              # action name if the policy decided on this tick, else None
    decisions: int                  # decisions so far, this one included
    result: str | None              # None while running; the outcome on the last tick


def lift_to(rig: Rig, xy, cfg: Config, speed=20.0):
    q = rig.kin.ik([xy[0], xy[1], cfg.approach_height_mm], rig.arm.read_q())
    rig.arm.move_to(q, speed_deg_s=speed)


def run_trial(rig: Rig, policy, prim: Primitives, cfg: Config, log_path: Path,
              start_offset_mm=(0.0, 0.0), mode: str = "history", verify_depth: bool = False,
              ask=None, on_step: Callable[[np.ndarray, object, StepInfo], bool | None] | None = None
              ) -> dict:
    """One trial; returns its summary row. See the module docstring for the sequence.

    on_step(q_deg, sample, info), if given, is called once per control tick, after the safety
    checks and the policy decision and before the joint command is sent:
      q_deg   measured joints, sim-frame degrees, common.kinematics.JOINTS order (a copy);
      sample  newest real.forcesense.ForceSample, or None (may be stale: then info.fz_n is nan);
      info    StepInfo; info.result is set on the last call (success / abort / timeout).
    Returning True asks to stop: result "cancelled", then the normal exit path (hold, lift
    straight out of the hole; parking is up to the caller's `with rig.arm`). An exception in the
    callback ends the trial the same way, as "abort_callback: ...", instead of leaving the peg
    pressed into the hole. The callback runs inside the 20 Hz loop and counts toward
    cycle_mean_ms, so it must only hand data over (e.g. publish), never block. It is the only
    place a caller may get joint positions during a trial: the servo bus is not thread-safe, so
    nothing else may read it while run_trial runs. With on_step=None nothing changes.
    """
    ask = input if ask is None else ask
    kin, arm, sensor = rig.kin, rig.arm, rig.sensor
    lift_to(rig, start_offset_mm, cfg)
    sensor.tare()
    sensor.wait_for_samples(4)
    builder = ObservationBuilder(cfg, mode)
    prim.reset()
    policy.reset()

    q = arm.read_q()
    commanded = kin.fk(q)
    q_goal = q
    last_action, action_name = None, ""
    counts: Counter = Counter()
    result, max_fz = "timeout", 0.0
    dt = 1.0 / cfg.obs_hz
    static_cops: list[tuple[float, float]] = []     # CoP while the peg is not moving sideways
    prev_tip = None
    cycle_ms: list[float] = []
    nan2 = (np.nan, np.nan)
    t0 = time.monotonic()
    rows = []
    tick = 0
    while True:
        t_tick = time.monotonic()
        t = t_tick - t0
        q = arm.read_q()
        tip = kin.fk(q)
        s = sensor.latest()
        status = arm.read_status()
        fresh = s is not None and time.monotonic() - s.t <= cfg.max_force_age_s
        fz = s.fz if fresh else np.nan
        cop_mm = (s.cop[0] * 1e3, s.cop[1] * 1e3) if fresh else nan2
        if fresh:
            max_fz = max(max_fz, fz)
        lateral_speed = 0.0 if prev_tip is None else float(np.hypot(*(tip[:2] - prev_tip[:2]))) * cfg.obs_hz
        prev_tip = tip

        # -- safety first; stale force data first of all (a stuck sensor must not read as 0 N)
        result = abort_reason(cfg, fz, status)
        if result is None:
            if -tip[2] >= cfg.target_depth_mm - cfg.success_depth_tol_mm:
                result = "success"
            elif t > cfg.trial_timeout_s:
                result = "timeout"

        # CoP for REALIGN: only frames in which the peg is not sliding sideways (friction while
        # sliding biases the CoP by mu * h and can flip its sign; docs in common/primitives.py)
        if result is None:
            if lateral_speed > cfg.static_speed_mm_s or last_action == REALIGN:
                static_cops.clear()
            elif fz >= cfg.realign_min_fz_n and np.all(np.isfinite(cop_mm)):
                static_cops.append(cop_mm)
                del static_cops[:-cfg.history_frames]
        cop_static = tuple(np.mean(static_cops, axis=0)) if static_cops else nan2

        builder.add(FrameInput(fz if fresh else 0.0, cop_mm, tip, status["load_frac"], last_action,
                               max(0.0, 1 - t / cfg.trial_timeout_s)))
        action_name = ""
        if result is None and tick % cfg.frames_per_decision == 0:
            state = ControlState(tip, commanded, fz, cop_mm, cop_static)
            action = int(policy.act(builder.observation(), state))
            target = np.asarray(prim.target(action, state), float)
            try:
                q_goal = kin.ik(target, q)
                commanded = target
            except IKError:
                result = "ik_fail"
            last_action, action_name = action, ACTIONS[action]
            counts[action_name] += 1

        rows.append([round(t, 4), *np.round(q, 3), *np.round(tip, 3), round(fz, 4),
                     *np.round(cop_mm, 3), *np.round(cop_static, 3),
                     *(np.round(s.forces, 4) if s is not None else [np.nan] * 4),
                     *np.round(status["load_frac"], 4), action_name, *np.round(commanded, 3)])
        if on_step is not None:
            info = StepInfo(round(t, 4), tick, tip.copy(), np.array(commanded, float), fz, cop_mm,
                            action_name or None, sum(counts.values()), result)
            try:
                stop = on_step(q.copy(), s, info)
            except Exception as e:             # a bug in the caller must not leave the peg pressed in
                stop = False
                result = result or f"abort_callback: {type(e).__name__}: {e}"
            if stop and result is None:
                result = "cancelled"
        if result is not None:
            break
        try:
            arm.command(q_goal)
        except SafetyError as e:
            result = f"abort_safety: {e}"
            break
        cycle_ms.append((time.monotonic() - t_tick) * 1e3)
        tick += 1
        time.sleep(max(0.0, t0 + tick * dt - time.monotonic()))

    arm.hold()
    elapsed = time.monotonic() - t0
    fk_depth = float(-kin.fk(arm.read_q())[2])
    measured_depth = None
    if verify_depth and result == "success":
        # peg still in the hole: check the FK depth against a caliper (REVIEW_FIXES.md P1-6)
        reply = ask(f"插到底了（正运动学深度 {fk_depth:.1f} mm）。用卡尺量实际插入深度（mm），直接回车跳过：")
        try:
            measured_depth = float(reply)
        except (TypeError, ValueError):
            measured_depth = None
    try:
        arm.lift_vertical(cfg.approach_height_mm)      # straight up along the peg axis
    except (IKError, SafetyError) as e:
        result += f" (lift failed: {e})"
    header = (["t", *[f"q_{j}" for j in JOINTS], "tip_x", "tip_y", "tip_z", "fz", "cop_x", "cop_y",
               "cop_static_x", "cop_static_y", "f0", "f1", "f2", "f3", *[f"load_{j}" for j in JOINTS],
               "action", "cmd_x", "cmd_y", "cmd_z"])
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    cyc = np.array(cycle_ms) if cycle_ms else np.zeros(1)
    if cyc.mean() > 0.8 * dt * 1e3:
        print(f"WARNING: mean control cycle {cyc.mean():.1f} ms is close to the {dt * 1e3:.0f} ms budget")
    return dict(result=result, time_s=round(elapsed, 2), decisions=sum(counts.values()),
                max_fz_n=round(max_fz, 3), **{a: counts.get(a, 0) for a in ACTIONS},
                cycle_mean_ms=round(float(cyc.mean()), 2), cycle_max_ms=round(float(cyc.max()), 2),
                cycles_over_budget=int((cyc > dt * 1e3).sum()),
                fk_depth_mm=round(fk_depth, 2), measured_depth_mm=measured_depth,
                frames_dropped=sensor.dropped, crc_errors=sensor.parser.crc_errors)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mock", "real"], default="mock")
    ap.add_argument("--policy", choices=["scripted", "dqn"], default="scripted")
    ap.add_argument("--model", help="SB3 DQN checkpoint for --policy dqn")
    ap.add_argument("--mode", choices=["history", "current"], default="history")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--hole", choices=list(HOLE_BLOCKS), default="D24",
                    help="hole block on the rig; D24-easy (6 mm chamfer) for the first runs")
    ap.add_argument("--start-offset-mm", type=float, default=0.0,
                    help="random lateral start offset of this radius (mm), like the perturbed starts")
    ap.add_argument("--hole-error-mm", default="0,0", help="mock only: true hole minus nominal (mm)")
    ap.add_argument("--arm-port", default="/dev/so101_arm")
    ap.add_argument("--loadcell-port", default="/dev/loadcell")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify-depth", type=int, default=0, metavar="N",
                    help="for the first N successes, pause and ask for the caliper-measured depth")
    ap.add_argument("--allow-uncalibrated", action="store_true",
                    help="allow --backend real when config/joint_map.json has calibrated=false (step 4 only)")
    ap.add_argument("--out", default=str(ROOT / "runs"))
    args = ap.parse_args(argv)

    cfg = Config.load(overrides=hole_overrides(args.hole))
    if args.policy == "dqn":
        from common.policies import DQNPolicy
        policy = DQNPolicy(args.model)
    else:
        from common.policies import ScriptedPolicy
        policy = ScriptedPolicy(cfg)
    prim = Primitives(cfg)
    out = Path(args.out) / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.backend}_{args.policy}_{args.hole}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"args": vars(args), "config": cfg.to_dict()}, indent=2))

    rng = np.random.default_rng(args.seed)
    err = tuple(float(v) for v in args.hole_error_mm.split(","))
    rig = build_rig(cfg, args.backend, args.arm_port, args.loadcell_port, err,
                    allow_uncalibrated=args.allow_uncalibrated)
    summary = []
    verified = 0
    try:
        rig.sensor.start()
        with rig.arm:
            for i in range(args.trials):
                ang, rad = rng.uniform(0, 2 * np.pi), args.start_offset_mm * np.sqrt(rng.uniform())
                offset = (rad * np.cos(ang), rad * np.sin(ang))
                r = run_trial(rig, policy, prim, cfg, out / f"trial_{i:03d}.csv", offset, args.mode,
                              verify_depth=verified < args.verify_depth)
                if r["result"].startswith("success") and verified < args.verify_depth:
                    verified += 1
                r = dict(trial=i, start_x=round(offset[0], 2), start_y=round(offset[1], 2), **r)
                summary.append(r)
                print(r, flush=True)
    finally:
        rig.close()
        if summary:
            with open(out / "summary.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(summary[0]))
                w.writeheader()
                w.writerows(summary)
            ok = sum(r["result"] == "success" for r in summary)
            print(f"{ok}/{len(summary)} succeeded -> {out}")
    return summary


if __name__ == "__main__":
    main()

"""Run insertion trials on the real rig or the mock, with logging and safety aborts.

    python real/run_trial.py --backend mock --policy scripted --trials 5 --start-offset-mm 1.5
    python real/run_trial.py --backend real --policy scripted --trials 30 --hole D24
    python real/run_trial.py --backend real --policy dqn --model runs/p2/best_model.zip --trials 30

One trial: move above the hole (optionally offset laterally) -> tare the load cells ->
loop at obs_hz: read joints, force and servo status, check safety, add an observation frame;
every frames_per_decision ticks ask the policy for an action, turn it into a tip target with the
primitives (common/primitives.py, user) and into joints with IK; stream rate-limited joint
commands every tick -> stop on success, timeout or abort -> lift back above the hole.

Outputs runs/<stamp>_<policy>/: trial_NNN.csv (one row per tick), summary.csv, config.json.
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import Config  # noqa: E402
from common.kinematics import JOINTS, IKError, Kinematics  # noqa: E402
from common.observations import ACTIONS, FrameInput, ObservationBuilder  # noqa: E402
from common.primitives import ControlState, Primitives  # noqa: E402
from real.arm import Arm, SafetyError  # noqa: E402

HOLES = {"D24": 24.0, "D22": 22.0, "D21": 21.0, "D20.5": 20.5}


@dataclass
class Rig:
    arm: Arm
    sensor: object          # real.forcesense.ForceSensor
    kin: Kinematics
    world: object = None    # MockWorld for the mock backend

    def close(self):
        self.sensor.close()


def build_rig(cfg: Config, backend: str, arm_port: str, loadcell_port: str,
              hole_error_mm=(0.0, 0.0)) -> Rig:
    from real.forcesense import ForceSensor
    kin = Kinematics(cfg)
    if backend == "real":
        from real.arm import LeRobotBackend
        return Rig(Arm(LeRobotBackend(arm_port), kin), ForceSensor.open(loadcell_port), kin)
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


def lift_to(rig: Rig, xy, cfg: Config, speed=20.0):
    q = rig.kin.ik([xy[0], xy[1], cfg.approach_height_mm], rig.arm.read_q())
    rig.arm.move_to(q, speed_deg_s=speed)


def run_trial(rig: Rig, policy, prim: Primitives, cfg: Config, log_path: Path,
              start_offset_mm=(0.0, 0.0), mode: str = "history") -> dict:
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
    t0 = time.monotonic()
    rows = []
    tick = 0
    while True:
        t = time.monotonic() - t0
        q = arm.read_q()
        tip = kin.fk(q)
        s = sensor.latest()
        status = arm.read_status()
        fz = s.fz if s is not None else 0.0
        cop_mm = (s.cop[0] * 1e3, s.cop[1] * 1e3) if s is not None else (np.nan, np.nan)
        max_fz = max(max_fz, fz)

        # -- safety first
        if fz > cfg.fz_abort_n:
            result = "abort_force"
        elif np.any(np.abs(status["load_frac"]) > cfg.load_abort_frac):
            result = "abort_load"
        elif np.any(status["temperature_c"] > cfg.temp_abort_c):
            result = "abort_temperature"
        elif -tip[2] >= cfg.target_depth_mm - cfg.success_depth_tol_mm:
            result = "success"
        elif t > cfg.trial_timeout_s:
            result = "timeout"
        else:
            result = None

        builder.add(FrameInput(fz, cop_mm, tip, status["load_frac"], last_action,
                               max(0.0, 1 - t / cfg.trial_timeout_s)))
        action_name = ""
        if result is None and tick % cfg.frames_per_decision == 0:
            state = ControlState(tip, commanded, fz, cop_mm)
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
                     *np.round(cop_mm, 3), *(np.round(s.forces, 4) if s is not None else [np.nan] * 4),
                     *np.round(status["load_frac"], 4), action_name, *np.round(commanded, 3)])
        if result is not None:
            break
        try:
            arm.command(q_goal)
        except SafetyError as e:
            result = f"abort_safety: {e}"
            break
        tick += 1
        time.sleep(max(0.0, t0 + tick * dt - time.monotonic()))

    arm.hold()
    elapsed = time.monotonic() - t0
    try:
        lift_to(rig, kin.fk(arm.read_q())[:2], cfg)   # straight up, out of the hole
    except (IKError, SafetyError) as e:
        result += f" (lift failed: {e})"
    header = (["t", *[f"q_{j}" for j in JOINTS], "tip_x", "tip_y", "tip_z", "fz", "cop_x", "cop_y",
               "f0", "f1", "f2", "f3", *[f"load_{j}" for j in JOINTS], "action", "cmd_x", "cmd_y", "cmd_z"])
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return dict(result=result, time_s=round(elapsed, 2), decisions=sum(counts.values()),
                max_fz_n=round(max_fz, 3), **{a: counts.get(a, 0) for a in ACTIONS})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mock", "real"], default="mock")
    ap.add_argument("--policy", choices=["scripted", "dqn"], default="scripted")
    ap.add_argument("--model", help="SB3 DQN checkpoint for --policy dqn")
    ap.add_argument("--mode", choices=["history", "current"], default="history")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--hole", choices=sorted(HOLES), default="D24")
    ap.add_argument("--start-offset-mm", type=float, default=0.0,
                    help="random lateral start offset of this radius (mm), like the perturbed starts")
    ap.add_argument("--hole-error-mm", default="0,0", help="mock only: true hole minus nominal (mm)")
    ap.add_argument("--arm-port", default="/dev/so101_arm")
    ap.add_argument("--loadcell-port", default="/dev/loadcell")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs"))
    args = ap.parse_args(argv)

    cfg = Config.load(overrides={"hole_diameter_mm": HOLES[args.hole]})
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
    rig = build_rig(cfg, args.backend, args.arm_port, args.loadcell_port, err)
    summary = []
    try:
        rig.sensor.start()
        with rig.arm:
            for i in range(args.trials):
                ang, rad = rng.uniform(0, 2 * np.pi), args.start_offset_mm * np.sqrt(rng.uniform())
                offset = (rad * np.cos(ang), rad * np.sin(ang))
                r = run_trial(rig, policy, prim, cfg, out / f"trial_{i:03d}.csv", offset, args.mode)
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

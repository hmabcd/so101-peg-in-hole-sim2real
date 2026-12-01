"""Measure the rig's contact stiffness: newtons of Fz per millimetre the command goes below a surface.

    python real/measure_stiffness.py --backend real --hole D24-easy    # writes config/default.json
    python real/measure_stiffness.py --backend mock                    # self-test: gives the mock's value

Why this number matters. The servos are position-controlled; there is no force command. When the
peg is blocked, CONTINUE keeps lowering the *command* 1 mm per decision and the servos press
harder the further the command is below the surface, like a spring (common/primitives.py). How
stiff that spring is decides how many CONTINUE steps fit below the 3 N unload threshold and the
6 N abort, and the mock (real/mock_world.py) needs it to produce realistic forces. Until this has
been run on the real arm, config says 2 N/mm, which is a guess.

One press cycle (the peg is pressed onto the flat top face of the hole block, beside the hole):
  1. move above --at-mm (default 12 mm from the hole axis: the peg's edge is on the top face, not
     on the chamfer, so the contact pushes straight down) and tare the load cells;
  2. step down: 1 mm steps in the air, --step-mm (0.2) from --start-mm (3 mm above the mouth);
     after each step wait --settle-s, then average Fz over --avg-s and log the commanded tip z,
     the FK tip z of the measured joints, Fz and servo load;
  3. stop pressing at --max-fz-n (4 N, below the 6 N abort) or --max-press-mm past first contact;
  4. step back up the same way (the unloading branch: gearbox friction shows as hysteresis).
Every step runs the same safety checks as a trial (real.run_trial.abort_reason); any abort lifts
the peg and nothing is written. The cycle is repeated --repeats times.

Fit (loading branch, points with 0.5 N <= Fz <= max): Fz = k * (z0 - z_cmd), least squares.
  k      N/mm of command below the surface: the number the mock and the policy care about;
  z0     where the command meets the surface (a check of hole_offset_mm z, ideally ~0);
  k_fk   the same fit against the FK tip of the *measured* joints. The servo encoders sit on the
         output shafts, so the measured joints stop where the structure stops; k_fk is the
         stiffness of everything outside the servo loop (links, grip, peg, block, load cells).
  k_servo = 1 / (1/k - 1/k_fk): the servo loop itself (P gain, backlash). Springs in series.
  hysteresis_mm = z0 of the unloading branch minus z0 of the loading branch.

Output: runs/<stamp>_stiffness/points.csv (every step) and result.json. With --backend real (and
no --no-write) also config/default.json: contact_stiffness_n_per_mm = mean k, and the details
under extra.contact_stiffness.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.config import DEFAULT_JSON, HOLE_BLOCKS, Config, hole_overrides  # noqa: E402
from common.kinematics import IKError  # noqa: E402
from real.arm import SafetyError  # noqa: E402
from real.run_trial import Rig, abort_reason, build_rig  # noqa: E402

FIT_MIN_N = 0.5          # below this the contact is still settling (backlash, tare noise)


class Abort(RuntimeError):
    pass


def fit_line(z, fz, lo: float, hi: float) -> dict | None:
    """Least-squares Fz = k * (z0 - z) over the points with lo <= Fz <= hi; None if < 4 points.
    k is inf when z did not change at all over those points (the force rose without motion)."""
    z, fz = np.asarray(z, float), np.asarray(fz, float)
    m = (fz >= lo) & (fz <= hi) & np.isfinite(z)
    if m.sum() < 4:
        return None
    z, fz = z[m], fz[m]
    if np.ptp(z) < 0.01:
        return dict(k_n_per_mm=float("inf"), z0_mm=float(z.mean()), r2=float("nan"), n=int(m.sum()))
    a, b = np.polyfit(z, fz, 1)
    resid = fz - (a * z + b)
    ss_tot = float(((fz - fz.mean()) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    k = -a
    return dict(k_n_per_mm=float(k), z0_mm=float(b / k) if k else float("nan"), r2=r2, n=int(m.sum()))


def check_press_point(cfg: Config, at_xy) -> None:
    """The peg (radius r) must rest on the flat top face: farther than R + chamfer + 1 mm from
    the hole axis (else it touches the chamfer and is pushed sideways) and at least 1 mm inside
    the 56 mm block."""
    r_peg = cfg.peg_diameter_mm / 2
    e = float(np.hypot(*at_xy))
    near = cfg.hole_diameter_mm / 2 + cfg.hole_chamfer_mm - r_peg + 1.0
    far = 28.0 - r_peg - 1.0
    if not near <= e <= far:
        raise SystemExit(f"--at-mm {at_xy}: {e:.1f} mm from the hole axis; for this block use "
                         f"{near:.1f} ... {far:.1f} mm so the peg rests on the flat top face")


def measure_point(rig: Rig, cfg: Config, avg_s: float) -> dict:
    """Average Fz over the last avg_s; nan if the force data is stale (abort_reason catches it)."""
    q = rig.arm.read_q()
    status = rig.arm.read_status()
    now = time.monotonic()
    latest = rig.sensor.latest()
    window = rig.sensor.window(avg_s)
    fresh = latest is not None and now - latest.t <= cfg.max_force_age_s and len(window) > 0
    fz = np.array([s.fz for s in window]) if fresh else np.array([np.nan])
    return dict(z_fk=float(rig.kin.fk(q)[2]), fz=float(fz.mean()), fz_std=float(fz.std()),
                load_max=float(np.max(np.abs(status["load_frac"]))), status=status, q=q)


def press_cycle(rig: Rig, cfg: Config, at_xy, args, repeat: int) -> list[dict]:
    """One load/unload cycle; returns the logged points. Raises Abort on a safety stop."""
    arm, kin, sensor = rig.arm, rig.kin, rig.sensor
    q = kin.ik([at_xy[0], at_xy[1], cfg.approach_height_mm], arm.read_q())
    arm.move_to(q)
    sensor.tare()
    sensor.wait_for_samples(4)
    points: list[dict] = []
    z, z_contact, branch = cfg.approach_height_mm, None, "load"
    t0 = time.monotonic()
    while True:
        fine = z <= args.start_mm + 1e-9
        q = kin.ik([at_xy[0], at_xy[1], z], q)
        arm.command(q)                          # each step is < 1 deg: one command, no rate limit hit
        time.sleep(args.settle_s if fine else 0.1)
        p = measure_point(rig, cfg, args.avg_s)
        reason = abort_reason(cfg, p["fz"], p["status"])
        if reason:
            raise Abort(f"{reason} at z_cmd {z:.2f} mm (Fz {p['fz']:.2f} N)")
        points.append(dict(repeat=repeat, branch=branch, t=round(time.monotonic() - t0, 3),
                           z_cmd=round(z, 4), z_fk=round(p["z_fk"], 4), fz=round(p["fz"], 4),
                           fz_std=round(p["fz_std"], 4), load_max=round(p["load_max"], 4)))
        if branch == "load":
            if z_contact is None and p["fz"] >= args.contact_n:
                z_contact = z
            if p["fz"] >= args.max_fz_n or (z_contact is not None and z_contact - z >= args.max_press_mm - 1e-9):
                branch = "unload"
            elif z_contact is None and z < args.start_mm - args.max_travel_mm:
                raise Abort(f"no contact down to z_cmd {z:.1f} mm: is the block where config says "
                            "(hole_offset_mm) and --at-mm on its top face?")
        if branch == "load":
            z -= args.step_mm if fine else min(1.0, z - args.start_mm)
        else:
            z += args.step_mm
            if z > args.start_mm + 1e-9:
                break
    arm.lift_vertical(cfg.approach_height_mm)
    return points


def summarise(points: list[dict], cfg: Config, args) -> dict:
    fits = []
    for rep in sorted({p["repeat"] for p in points}):
        pts = [p for p in points if p["repeat"] == rep]
        load = [p for p in pts if p["branch"] == "load"]
        unload = [p for p in pts if p["branch"] == "unload"]
        f_cmd = fit_line([p["z_cmd"] for p in load], [p["fz"] for p in load], FIT_MIN_N, args.max_fz_n)
        f_fk = fit_line([p["z_fk"] for p in load], [p["fz"] for p in load], FIT_MIN_N, args.max_fz_n)
        f_un = fit_line([p["z_cmd"] for p in unload], [p["fz"] for p in unload], FIT_MIN_N, args.max_fz_n)
        fits.append(dict(repeat=rep, load=f_cmd, load_fk=f_fk, unload=f_un))
    good = [f for f in fits if f["load"] is not None]
    if not good:
        return dict(ok=False, reason="too few points between 0.5 N and --max-fz-n; use a smaller --step-mm",
                    fits=fits)
    k = np.array([f["load"]["k_n_per_mm"] for f in good])
    k_fk = np.array([f["load_fk"]["k_n_per_mm"] if f["load_fk"] else np.inf for f in good])
    z0 = np.array([f["load"]["z0_mm"] for f in good])
    hyst = [f["unload"]["z0_mm"] - f["load"]["z0_mm"] for f in good if f["unload"]]
    k_mean, k_fk_mean = float(k.mean()), float(np.mean(k_fk))
    k_servo = 1.0 / (1.0 / k_mean - 1.0 / k_fk_mean) if np.isfinite(k_fk_mean) and k_fk_mean > k_mean else k_mean
    return dict(
        ok=True, k_n_per_mm=round(k_mean, 3), k_std=round(float(k.std()), 3),
        k_fk_n_per_mm=round(k_fk_mean, 2) if np.isfinite(k_fk_mean) else "inf",
        k_servo_n_per_mm=round(float(k_servo), 3), z0_mm=round(float(z0.mean()), 2),
        hysteresis_mm=round(float(np.mean(hyst)), 2) if hyst else None,
        r2_min=round(min(f["load"]["r2"] for f in good), 4),
        force_per_continue_step_n=round(k_mean * cfg.continue_step_mm, 2),
        repeats=len(good), fits=fits)


def write_config(result: dict, meta: dict, path: Path = DEFAULT_JSON) -> None:
    d = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    d["contact_stiffness_n_per_mm"] = result["k_n_per_mm"]
    d.setdefault("extra", {})["contact_stiffness"] = {
        **meta, **{k: v for k, v in result.items() if k not in ("fits", "ok")}}
    Path(path).write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mock", "real"], default="mock")
    ap.add_argument("--hole", choices=list(HOLE_BLOCKS), default="D24-easy", help="block on the rig")
    ap.add_argument("--at-mm", default="12,0", help="press point x,y in the task frame (mm)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--step-mm", type=float, default=0.2)
    ap.add_argument("--start-mm", type=float, default=3.0, help="fine steps below this tip height")
    ap.add_argument("--settle-s", type=float, default=0.3)
    ap.add_argument("--avg-s", type=float, default=0.1)
    ap.add_argument("--contact-n", type=float, default=0.3)
    ap.add_argument("--max-fz-n", type=float, default=4.0)
    ap.add_argument("--max-press-mm", type=float, default=5.0, help="past first contact")
    ap.add_argument("--max-travel-mm", type=float, default=8.0, help="below --start-mm without contact")
    ap.add_argument("--arm-port", default="/dev/so101_arm")
    ap.add_argument("--loadcell-port", default="/dev/loadcell")
    ap.add_argument("--allow-uncalibrated", action="store_true")
    ap.add_argument("--no-write", action="store_true", help="do not update config/default.json")
    ap.add_argument("--out", default=str(ROOT / "runs"))
    args = ap.parse_args(argv)

    cfg = Config.load(overrides=hole_overrides(args.hole))
    if args.max_fz_n >= cfg.fz_abort_n:
        raise SystemExit(f"--max-fz-n must stay below the {cfg.fz_abort_n} N abort")
    at_xy = tuple(float(v) for v in args.at_mm.split(","))
    check_press_point(cfg, at_xy)
    out = Path(args.out) / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.backend}_stiffness"
    out.mkdir(parents=True, exist_ok=True)

    rig = build_rig(cfg, args.backend, args.arm_port, args.loadcell_port,
                    allow_uncalibrated=args.allow_uncalibrated)
    points: list[dict] = []
    error = None
    try:
        rig.sensor.start()
        with rig.arm:
            for rep in range(args.repeats):
                try:
                    points += press_cycle(rig, cfg, at_xy, args, rep)
                except (Abort, SafetyError, IKError) as e:
                    error = f"{type(e).__name__}: {e}"
                    print("stopped:", error)
                    rig.arm.hold()
                    rig.arm.lift_vertical(cfg.approach_height_mm)
                    break
    finally:
        rig.close()

    if points:
        with open(out / "points.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(points[0]))
            w.writeheader()
            w.writerows(points)
    result = summarise(points, cfg, args) if points and error is None else dict(ok=False, reason=error)
    meta = dict(date=time.strftime("%Y-%m-%d"), backend=args.backend, hole=args.hole, at_mm=list(at_xy),
                step_mm=args.step_mm, settle_s=args.settle_s, max_fz_n=args.max_fz_n)
    (out / "result.json").write_text(json.dumps({**meta, **result}, indent=2, default=str))

    if not result["ok"]:
        print("no result:", result["reason"], "->", out)
        return result
    print(f"k = {result['k_n_per_mm']} +- {result['k_std']} N/mm (R^2 >= {result['r2_min']}), "
          f"z0 = {result['z0_mm']} mm, k_fk = {result['k_fk_n_per_mm']}, k_servo = {result['k_servo_n_per_mm']}, "
          f"hysteresis = {result['hysteresis_mm']} mm")
    step_n = result["force_per_continue_step_n"]
    print(f"one CONTINUE step ({cfg.continue_step_mm} mm) into a blocked surface adds ~{step_n} N "
          f"(ScriptedPolicy unloads above {cfg.policy_unload_fz_n} N, abort at {cfg.fz_abort_n} N)")
    if step_n > cfg.policy_unload_fz_n - cfg.policy_contact_fz_n:
        print("WARNING: one step jumps from contact past the unload threshold; reduce continue_step_mm")
    if abs(result["z0_mm"]) > 1.0:
        print(f"WARNING: the surface is at z = {result['z0_mm']} mm, not 0: re-check hole_offset_mm z")
    if args.backend == "real" and not args.no_write:
        write_config(result, meta)
        print(f"written to {DEFAULT_JSON.relative_to(ROOT)} (contact_stiffness_n_per_mm)")
    print("->", out)
    return result


if __name__ == "__main__":
    main()

"""P1 feasibility: can an SO-101 follower hold the peg vertical and push it into the hole?

Top-down grasp: the peg is coaxial with the wrist-roll axis and pointed straight down.
For every candidate hole position (x, y) we check the whole insertion stroke
(20 mm above the mouth -> 25 mm deep):
  1. reach    - an IK solution exists with the peg axis vertical (< 0.01 deg)
  2. posture  - every joint stays >= MARGIN_DEG inside its limits, the solution does
                not jump branch, and the arm touches neither the rig nor the table
  3. torque   - static actuator torque = gravity - J^T F for an upward reaction F on
                the peg tip; we report the largest F every joint can hold
  4. backlash - peg-tip position error from +/-0.5 deg of play in each arm joint

The robot base sits on a printed riser of RISER mm (base underside on its top); the rig stands
on the surface below. The rig position used for figures is fixed by print/src (rig_x).

    MUJOCO_GL=egl python sim/feasibility/so101_feasibility.py --scan     # riser 0..120 mm, coarse grid
    MUJOCO_GL=egl python sim/feasibility/so101_feasibility.py --riser 80 # full sweep + figures
Outputs: docs/figures/*.png and docs/feasibility_results.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]                       # .../sim2real
SO101_XML = ROOT / "third_party/SO-ARM100/Simulation/SO101/so101_new_calib.xml"
LAYOUT = json.loads((ROOT / "print/sensor_layout.json").read_text())
P, H = LAYOUT["params"], LAYOUT["heights_from_table"]
FIG = ROOT / "docs/figures"
MM = 1e-3

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
PAN_AXIS_X = 0.0388           # shoulder_pan axis in the base frame (m)
BASE_FOOTPRINT = (-0.031, 0.0646, -0.0555, 0.0555)   # x0, x1, y0, y1 of the base meshes (m)
BASE_UNDERSIDE = 0.0024       # base underside is 2.4 mm below the MuJoCo base origin (Base_SO101.step)
# printed riser incl. its flange (print/src/make_parts.py), x0, x1, y0, y1 in m
RISER_FOOTPRINT = ((P["riser_x"][0] - P["riser_flange"]) * MM, (P["riser_x"][1] + P["riser_flange"]) * MM,
                   -(P["riser_y"] + P["riser_flange"]) * MM, (P["riser_y"] + P["riser_flange"]) * MM)
MARGIN_DEG = 5.0
BACKLASH_DEG = 0.5            # joints_properties.xml in the official repo models +/-0.5 deg
# STS3215 C001 (7.4 V, 1/345): 16.5 kg.cm stall at 6 V (official SO-ARM100 README).
# The kit runs it from a 5 V supply: ~16.5 * 5/6 = 13.75 kg.cm = 1.35 N.m.
STALL_NM = 13.75 * 0.0980665
BUDGETS = {"stall_5V": 1.0, "half_stall": 0.5}
APPROACH_MM = 20.0            # start of the stroke above the hole mouth
DEPTH_MM = 25.0               # target depth, as in the original task
STROKE_STEPS = 10
GRIP_Q = 0.22                 # jaw angle when closed on the 34 mm tab (from the jaw meshes)


# ----------------------------------------------------------------------------- gripper geometry

def measure_gripper(model, data):
    """Fixed-jaw tip height and inner face, in the gripper body frame (from the meshes)."""
    gb = model.body("gripper").id
    data.qpos[:] = 0
    mujoco.mj_forward(model, data)
    R, p = data.xmat[gb].reshape(3, 3), data.xpos[gb]
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == gb and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH \
                and model.mesh(model.geom_dataid[g]).name.startswith("wrist_roll_follower"):
            mid = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[mid]: model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            pts.append(((data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T) - p) @ R)
    F = np.vstack(pts)
    tip_z = F[:, 2].min()
    near_tip = F[(F[:, 2] < tip_z + 0.020) & (np.abs(F[:, 1]) < 0.004)]
    return float(tip_z), float(near_tip[:, 0].max())     # inner face = largest x of the fixed finger


# ----------------------------------------------------------------------------- model

def build_model(riser_mm: float):
    base = mujoco.MjModel.from_xml_path(str(SO101_XML))
    tip_z, fixed_face_x = measure_gripper(base, mujoco.MjData(base))
    peg_axis_x = fixed_face_x + P["grip_w"] / 2 * MM             # tab pressed against the fixed jaw
    flange_top = tip_z                                             # flange rests under the fingertips
    peg_tip = np.array([peg_axis_x, 0.0, flange_top - (P["flange_t"] + P["peg_len"]) * MM])
    floor = -(riser_mm * MM + BASE_UNDERSIDE)          # surface the rig stands on

    spec = mujoco.MjSpec.from_file(str(SO101_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[1, 1, 1], rgb2=[0.88, 0.9, 0.93], width=64, height=64)
    wb = spec.worldbody
    wb.add_light(pos=[0.3, -0.4, 1.2], dir=[-0.2, 0.3, -1], diffuse=[0.5, 0.5, 0.5])
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.6, 0.6, 0.01],
                pos=[0, 0, floor], rgba=[0.93, 0.92, 0.88, 1])
    riser_stl = ROOT / f"print/stl/robot_riser_{riser_mm:.0f}mm.stl"
    if riser_stl.exists():                                         # visual only: the printed part
        spec.add_mesh(name="riser_mesh", file=str(riser_stl), scale=[MM] * 3)
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="riser_mesh", contype=0, conaffinity=0,
                    group=2, pos=[0, 0, floor], rgba=[0.62, 0.5, 0.38, 1])
    elif riser_mm > 0:
        x0, x1 = P["riser_x"][0] * MM, P["riser_x"][1] * MM
        wb.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=0, group=2,
                    size=[(x1 - x0) / 2, P["riser_y"] * MM, riser_mm * MM / 2],
                    pos=[(x0 + x1) / 2, 0, floor + riser_mm * MM / 2], rgba=[0.62, 0.5, 0.38, 1])

    # peg: visual mesh + a site at the tip; mass of a ~60 % infill PLA print
    gripper = spec.body("gripper")
    spec.add_mesh(name="peg_mesh", file=str(ROOT / "print/stl/peg_d20.stl"), scale=[MM] * 3)
    peg = gripper.add_body(name="peg", pos=peg_tip.tolist())
    peg.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="peg_mesh", contype=0, conaffinity=0,
                 group=2, rgba=[0.42, 0.57, 0.82, 1], mass=0.025)
    peg.add_site(name="peg_tip", pos=[0, 0, 0], size=[0.002, 0, 0])

    # the rig: collision boxes (group 3) + visual parts (group 2), as a mocap body we can move
    fixture = wb.add_body(name="fixture", mocap=True, pos=[0.2, 0, floor])
    half = P["plate"] / 2 * MM
    base_h = H["upper_plate_top"] * MM
    fixture.add_geom(name="rig_base", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, half, base_h / 2],
                     pos=[0, 0, base_h / 2], group=3, rgba=[0.8, 0.8, 0.76, 1])
    bh = (P["hole_depth"] + P["block_floor"]) * MM
    fixture.add_geom(name="rig_block", type=mujoco.mjtGeom.mjGEOM_BOX,
                     size=[P["block_size"] / 2 * MM] * 2 + [bh / 2],
                     pos=[0, 0, base_h + bh / 2], group=3, rgba=[0.9, 0.7, 0.32, 1])
    spec.add_mesh(name="block_mesh", file=str(ROOT / "print/stl/hole_D22p0_c2.stl"), scale=[MM] * 3)
    fixture.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="block_mesh", pos=[0, 0, base_h],
                     contype=0, conaffinity=0, group=2, rgba=[0.9, 0.7, 0.32, 1])
    # printed plates: the lower plate STL is in assembly pose; the upper plate STL is flipped for
    # printing (rotated 180 deg about x), so rotate it back and lift its top face to upper_plate_top
    spec.add_mesh(name="lower_mesh", file=str(ROOT / "print/stl/base_lower_plate.stl"), scale=[MM] * 3)
    spec.add_mesh(name="upper_mesh", file=str(ROOT / "print/stl/base_upper_plate.stl"), scale=[MM] * 3)
    fixture.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="lower_mesh", contype=0, conaffinity=0,
                     group=2, rgba=[0.8, 0.8, 0.76, 1])
    fixture.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="upper_mesh", contype=0, conaffinity=0,
                     group=2, pos=[0, 0, base_h], quat=[0, 1, 0, 0], rgba=[0.8, 0.8, 0.76, 1])
    for c in LAYOUT["cells"]:
        fx, fy = np.mean(c["fixed_holes"], axis=0); lx, ly = np.mean(c["load_holes"], axis=0)
        ang = np.arctan2(ly - fy, lx - fx)
        fixture.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                         size=[P["cell_len"] / 2 * MM, P["cell_w"] / 2 * MM, P["cell_h"] / 2 * MM],
                         pos=[(fx + lx) / 2 * MM, (fy + ly) / 2 * MM, (H["cell_bottom"] + P["cell_h"] / 2) * MM],
                         quat=[np.cos(ang / 2), 0, 0, np.sin(ang / 2)],
                         contype=0, conaffinity=0, group=2, rgba=[0.55, 0.56, 0.62, 1])
    model = spec.compile()
    return model, dict(tip_z=tip_z, fixed_face_x=fixed_face_x, peg_tip_in_gripper=peg_tip)


# ----------------------------------------------------------------------------- IK

class Arm:
    def __init__(self, model, riser_mm):
        self.m, self.d = model, mujoco.MjData(model)
        self.riser = riser_mm * MM + BASE_UNDERSIDE     # rig surface below the base origin
        self.qadr = np.array([model.joint(n).qposadr[0] for n in ARM])
        self.dadr = np.array([model.joint(n).dofadr[0] for n in ARM])
        ids = [model.joint(n).id for n in ARM]
        self.lo, self.hi = model.jnt_range[ids, 0], model.jnt_range[ids, 1]
        self.site = model.site("peg_tip").id
        self.gripper = model.body("gripper").id
        self.jp, self.jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        arm_bodies = {model.body(n).id for n in
                      ("shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")}
        self.arm_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] in arm_bodies}
        self.env_geoms = {model.geom("table").id, model.geom("rig_base").id, model.geom("rig_block").id}
        self._build_seed_table()

    def set(self, q, full=False):
        self.d.qpos[:] = 0
        self.d.qpos[self.qadr] = q
        self.d.qpos[self.m.joint("gripper").qposadr[0]] = GRIP_Q
        if full:
            self.d.qvel[:] = 0
            mujoco.mj_forward(self.m, self.d)
        else:                                   # enough for positions and Jacobians, no collision
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)

    def tip(self):
        return self.d.site_xpos[self.site].copy()

    def axis(self):
        """Peg axis pointing towards the tip (= -z of the gripper body)."""
        return -self.d.xmat[self.gripper].reshape(3, 3)[:, 2]

    def _build_seed_table(self, step=0.04):
        """Peg tip (r, z) for a grid of (shoulder_lift, elbow_flex) with the tool vertical.

        With pan = roll = 0 the arm is planar, and the tool points straight down when
        wrist_flex = pi/2 - shoulder_lift - elbow_flex (checked numerically).
        """
        rows = []
        for lift in np.arange(self.lo[1], self.hi[1], step):
            for elbow in np.arange(self.lo[2], self.hi[2], step):
                flex = np.pi / 2 - lift - elbow
                if not self.lo[3] < flex < self.hi[3]:
                    continue
                q = np.array([0.0, lift, elbow, flex, 0.0])
                self.set(q)
                t = self.tip()
                rows.append((t[0] - PAN_AXIS_X, t[2], *q))
        self.table = np.array(rows)

    def seeds(self, target, k=4):
        r = np.hypot(target[0] - PAN_AXIS_X, target[1])
        dist = np.hypot(self.table[:, 0] - r, self.table[:, 1] - target[2])
        out = []
        for idx in np.argsort(dist):
            if dist[idx] > 0.03:
                break
            q = self.table[idx, 2:].copy()
            if all(np.max(np.abs(q[1:3] - s[1:3])) > 0.3 for s in out):    # distinct branches
                q[0] = np.arctan2(target[1], target[0] - PAN_AXIS_X)
                out.append(q)
            if len(out) == k:
                break
        return out

    def ik(self, target, q0, iters=200):
        q = q0.copy()
        down = np.array([0.0, 0.0, -1.0])
        for _ in range(iters):
            self.set(q)
            ep = target - self.tip()
            er = np.cross(self.axis(), down)
            if np.linalg.norm(ep) < 1e-6 and np.linalg.norm(er) < 1e-5:
                return q, True
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
            J = np.vstack([self.jp[:, self.dadr], 0.2 * self.jr[:, self.dadr]])
            e = np.r_[ep, 0.2 * er]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), self.lo, self.hi)
        self.set(q)
        ok = np.linalg.norm(target - self.tip()) < 1e-5 and np.linalg.norm(np.cross(self.axis(), down)) < 2e-4
        return q, ok

    def margin_deg(self, q):
        return float(np.rad2deg(np.min(np.r_[q - self.lo, self.hi - q])))

    def collisions(self, q):
        self.set(q, full=True)
        hits = []
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            pair = {c.geom1, c.geom2}
            if pair & self.arm_geoms and pair & self.env_geoms and c.dist < 0:
                hits.append(tuple(sorted(self.m.geom(g).name or self.m.body(self.m.geom_bodyid[g]).name
                                         for g in pair)))
        return hits

    def statics(self, q):
        """Gravity torque and d(tip)/dq at q, arm joints only."""
        self.set(q, full=True)
        g = self.d.qfrc_bias[self.dadr].copy()
        mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
        return g, self.jp[2, self.dadr].copy(), self.jp[:2, self.dadr].copy()


def max_push(g, Jz, tau_max):
    """Largest F >= 0 with |g_j - F * Jz_j| <= tau_max for every joint (actuator torque = g - J^T F)."""
    lo, hi = 0.0, np.inf
    for gj, jz in zip(g, Jz):
        if abs(jz) < 1e-9:
            if abs(gj) > tau_max:
                return 0.0
            continue
        a, b = sorted(((gj - tau_max) / jz, (gj + tau_max) / jz))
        lo, hi = max(lo, a), min(hi, b)
    return float(hi) if hi >= lo else 0.0


# ----------------------------------------------------------------------------- sweep

def stroke_targets(arm, x, y):
    top = H["hole_top"] * MM - arm.riser
    zs = np.linspace(top + APPROACH_MM * MM, top - DEPTH_MM * MM, STROKE_STEPS)
    return [np.array([x, y, z]) for z in zs]


def evaluate(arm, x, y, warm=None):
    arm.d.mocap_pos[0] = [x, y, -arm.riser]
    targets = stroke_targets(arm, x, y)
    best = None
    for s in ([warm] if warm is not None else []) + arm.seeds(targets[0]):
        q0, ok = arm.ik(targets[0], s.copy())
        if not ok:
            continue
        qs = [q0]
        for t in targets[1:]:
            q, ok = arm.ik(t, qs[-1], iters=60)
            if not ok or np.max(np.abs(q - qs[-1])) > 0.3:      # failed or jumped branch
                break
            qs.append(q)
        if len(qs) < len(targets):
            continue
        margin = min(arm.margin_deg(q) for q in qs)
        hits = sorted({h for q in qs[::3] + [qs[-1]] for h in arm.collisions(q)})
        score = margin - (100 if hits else 0)
        if best is None or score > best["score"]:
            best = dict(q=qs, margin=margin, collisions=hits, score=score)
        if not hits and margin > 15:
            break
    if best is None:
        return None
    g, Jz, Jxy = arm.statics(best["q"][-1])                      # fully inserted
    sig = np.deg2rad(BACKLASH_DEG)
    best.update(gravity=g, Jz=Jz,
                F_max={k: max_push(g, Jz, f * STALL_NM) for k, f in BUDGETS.items()},
                backlash_worst_mm=float(np.sum(np.linalg.norm(Jxy, axis=0)) * sig / MM),
                backlash_rms_mm=float(np.sqrt(np.sum(np.linalg.norm(Jxy, axis=0) ** 2)) * sig / np.sqrt(3) / MM))
    return best


def base_overlap(x, y):
    """Rig footprint vs the riser flange (base collision meshes are removed upstream), 5 mm gap."""
    half = P["plate"] / 2 * MM + 0.005
    bx0, bx1, by0, by1 = RISER_FOOTPRINT
    return not (x - half > bx1 or x + half < bx0 or y - half > by1 or y + half < by0)


def sweep(arm, xs, ys):
    shape = (len(ys), len(xs))
    out = dict(margin=np.full(shape, np.nan), fmax=np.full(shape, np.nan), backlash=np.full(shape, np.nan),
               status=np.zeros(shape, dtype=int), results={})
    # status: 0 unreachable, 1 collides (rig/table/base), 2 joint margin < MARGIN_DEG, 3 OK
    for j, x in enumerate(xs):
        warm = None
        for i, y in enumerate(ys):
            if base_overlap(x, y):
                out["status"][i, j] = 1
                continue
            r = evaluate(arm, x, y, warm)
            if r is None:
                warm = None
                continue
            warm = r["q"][0]
            out["results"][(i, j)] = r
            out["margin"][i, j], out["fmax"][i, j] = r["margin"], r["F_max"]["half_stall"]
            out["backlash"][i, j] = r["backlash_worst_mm"]
            out["status"][i, j] = 1 if r["collisions"] else (2 if r["margin"] < MARGIN_DEG else 3)
    return out


def scan(risers):
    xs, ys = np.arange(0.08, 0.36, 0.02), np.arange(-0.24, 0.2401, 0.02)
    rows = []
    for riser in risers:
        model, _ = build_model(riser)
        res = sweep(Arm(model, riser), xs, ys)
        ok = res["status"] == 3
        fm = res["fmax"][ok]
        rows.append(dict(riser_mm=riser, ok_cells=int(ok.sum()), reachable=int(len(res["results"])),
                         F_half_stall_best=float(fm.max()) if fm.size else 0.0,
                         F_half_stall_median=float(np.median(fm)) if fm.size else 0.0))
        print(rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--riser", type=float, default=80.0, help="robot base height above the rig's surface (mm)")
    ap.add_argument("--scan", action="store_true", help="coarse scan over riser heights first")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    scan_rows = scan([0, 40, 60, 80, 100, 120]) if args.scan else None

    riser = args.riser
    model, geo = build_model(riser)
    arm = Arm(model, riser)
    xs, ys = np.arange(0.08, 0.36, 0.01), np.arange(-0.25, 0.2501, 0.01)
    res = sweep(arm, xs, ys)
    ok, margin, fmax, backlash = res["status"] == 3, res["margin"], res["fmax"], res["backlash"]
    print(f"riser {riser} mm, grid {len(xs)} x {len(ys)}: reachable {len(res['results'])}, OK {ok.sum()}")
    if not ok.any():
        raise SystemExit("no feasible hole position")

    # recommended spot: deepest inside the feasible region (room for placement error and
    # REALIGN moves), then more push force, then closer to straight ahead (y = 0)
    from scipy.ndimage import distance_transform_edt
    depth_in = distance_transform_edt(np.pad(ok, 1))[1:-1, 1:-1]          # in grid cells (10 mm)
    yy = np.abs(ys)[:, None] * np.ones_like(margin)
    score = np.where(ok, np.minimum(depth_in, 4) + 0.05 * np.nan_to_num(fmax) - 0.5 * yy, -np.inf)
    i, j = np.unravel_index(np.argmax(score), score.shape)
    auto_xy = (float(xs[j]), float(ys[i]))
    # the rig position is fixed by the baseboard template (P["rig_x"], 0); report it if feasible
    jd, id_ = int(np.argmin(np.abs(xs - P["rig_x"] * MM))), int(np.argmin(np.abs(ys)))
    if ok[id_, jd]:
        i, j = id_, jd
    print(f"auto-recommended {tuple(round(v * 1e3) for v in auto_xy)} mm; "
          f"fixed rig position ({P['rig_x']:.0f}, 0) mm is {'OK' if ok[id_, jd] else 'NOT OK'}, "
          f"{depth_in[id_, jd]:.1f} cells from the edge")
    rec, rec_xy = res["results"][(i, j)], (float(xs[j]), float(ys[i]))

    # ---- reach map
    extent = [xs[0] * 1e3 - 5, xs[-1] * 1e3 + 5, ys[0] * 1e3 - 5, ys[-1] * 1e3 + 5]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), dpi=140)
    panels = [(np.where(ok, margin, np.nan), "Worst joint-limit margin over the stroke (deg)", "Greys"),
              (np.where(ok, fmax, np.nan), "Max downward push, 50 % of 5 V stall, inserted (N)", "Greys"),
              (np.where(ok, backlash, np.nan), "Peg-tip error from ±0.5° backlash, worst case (mm)", "Greys_r")]
    x0, x1, y0, y1 = RISER_FOOTPRINT
    for ax, (val, title, cmap) in zip(axes, panels):
        im = ax.imshow(val, origin="lower", extent=extent, cmap=cmap, aspect="equal")
        ax.contour(xs * 1e3, ys * 1e3, ok.astype(float), levels=[0.5], colors="k", linewidths=0.8)
        ax.add_patch(plt.Rectangle((x0 * 1e3, y0 * 1e3), (x1 - x0) * 1e3, (y1 - y0) * 1e3,
                                   fill=False, ec="k", lw=0.8, ls="--"))
        ax.plot(*np.array(rec_xy) * 1e3, marker="x", color="k", ms=8, mew=1.5)
        ax.set_title(title, fontsize=8.5, family="serif")
        ax.set_xlabel("hole x (mm)", fontsize=8, family="serif"); ax.set_ylabel("hole y (mm)", fontsize=8, family="serif")
        ax.tick_params(labelsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8).ax.tick_params(labelsize=7)
    fig.suptitle(f"SO-101 top-down insertion on an {riser:.0f} mm riser: "
                 "feasible hole centres (outlined; dashed = riser; x = recommended)",
                 fontsize=9, family="serif")
    fig.tight_layout(); fig.savefig(FIG / "reach_map.png"); plt.close(fig)

    # ---- torque along the stroke at the recommended spot, gravity only and with a 5 N push
    arm.d.mocap_pos[0] = [*rec_xy, -arm.riser]
    depth = np.linspace(-APPROACH_MM, DEPTH_MM, STROKE_STEPS)
    tg, tf = [], []
    for q in rec["q"]:
        g, Jz, _ = arm.statics(q)
        tg.append(g); tf.append(g - 5.0 * Jz)
    tg, tf = np.array(tg), np.array(tf)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=140, sharey=True)
    for ax, val, title in ((axes[0], tg, "gravity only"), (axes[1], tf, "gravity + 5 N downward push")):
        for k, name in enumerate(ARM):
            ax.plot(depth, val[:, k], label=name, lw=1.2, color=str(0.1 + 0.16 * k), ls=["-", "--", "-.", ":", "-"][k])
        for s, ls in ((1, "-"), (0.5, ":")):
            ax.axhline(s * STALL_NM, color="k", lw=0.6, ls=ls); ax.axhline(-s * STALL_NM, color="k", lw=0.6, ls=ls)
        ax.set_title(title, fontsize=8.5, family="serif")
        ax.set_xlabel("peg-tip depth below the hole mouth (mm)", fontsize=8, family="serif")
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("actuator torque (N m)", fontsize=8, family="serif")
    axes[0].text(depth[0], STALL_NM * 1.04, "est. stall at 5 V", fontsize=7, family="serif")
    axes[0].text(depth[0], STALL_NM * 0.54, "50 %", fontsize=7, family="serif")
    axes[1].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(f"Joint torques along the stroke, hole at ({rec_xy[0]*1e3:.0f}, {rec_xy[1]*1e3:.0f}) mm",
                 fontsize=9, family="serif")
    fig.tight_layout(); fig.savefig(FIG / "torque_stroke.png"); plt.close(fig)

    # ---- renders: approach and inserted, two views
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [rec_xy[0] * 0.55, rec_xy[1] * 0.55, 0.08 - arm.riser / 2]
    cam.distance = 0.78
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0; opt.geomgroup[0] = opt.geomgroup[2] = 1
    with mujoco.Renderer(model, height=720, width=960) as r:
        for tag, q in (("approach", rec["q"][0]), ("inserted", rec["q"][-1])):
            for az in (140, 220):
                arm.set(q, full=True)
                cam.azimuth, cam.elevation = az, -16
                r.update_scene(arm.d, camera=cam, scene_option=opt)
                plt.imsave(FIG / f"so101_{tag}_az{az}.png", r.render())

    okx, oky = xs[ok.any(0)], ys[ok.any(1)]
    out = dict(
        assumptions=dict(
            model=str(SO101_XML.relative_to(ROOT)), grasp="top-down, peg coaxial with wrist_roll",
            riser_mm=riser, stall_torque_nm_at_5V=round(STALL_NM, 3), backlash_deg=BACKLASH_DEG,
            margin_deg=MARGIN_DEG, approach_mm=APPROACH_MM, depth_mm=DEPTH_MM, hole_top_above_rig_surface_mm=H["hole_top"],
            peg_tip_in_gripper_mm=(geo["peg_tip_in_gripper"] / MM).round(1).tolist(),
            fixed_jaw_tip_z_mm=round(geo["tip_z"] / MM, 1), fixed_jaw_inner_face_x_mm=round(geo["fixed_face_x"] / MM, 1)),
        riser_scan=scan_rows,
        grid=dict(x_mm=[round(xs[0] * 1e3), round(xs[-1] * 1e3)], y_mm=[round(ys[0] * 1e3), round(ys[-1] * 1e3)],
                  step_mm=10, reachable=len(res["results"]), ok=int(ok.sum())),
        ok_region=dict(x_mm=[round(okx.min() * 1e3), round(okx.max() * 1e3)],
                       y_mm=[round(oky.min() * 1e3), round(oky.max() * 1e3)],
                       F_max_half_stall_N=[round(float(np.nanmin(fmax[ok])), 2), round(float(np.nanmax(fmax[ok])), 2)],
                       backlash_worst_mm=[round(float(np.nanmin(backlash[ok])), 2), round(float(np.nanmax(backlash[ok])), 2)]),
        recommended=dict(
            hole_xy_mm=[round(rec_xy[0] * 1e3), round(rec_xy[1] * 1e3)], margin_deg=round(rec["margin"], 1),
            F_max_N={k: round(v, 2) for k, v in rec["F_max"].items()},
            backlash_worst_mm=round(rec["backlash_worst_mm"], 2), backlash_rms_mm=round(rec["backlash_rms_mm"], 2),
            q_approach_deg=dict(zip(ARM, np.rad2deg(rec["q"][0]).round(1).tolist())),
            q_inserted_deg=dict(zip(ARM, np.rad2deg(rec["q"][-1]).round(1).tolist())),
            gravity_torque_inserted_nm=dict(zip(ARM, rec["gravity"].round(3).tolist())),
            torque_per_newton_push_nm=dict(zip(ARM, (-rec["Jz"]).round(4).tolist()))),
    )
    (ROOT / "docs/feasibility_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("ok_region", "recommended")}, indent=1))


if __name__ == "__main__":
    main()

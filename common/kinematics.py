"""SO-101 kinematics with the peg held top-down, in the task frame (see common/config.py).

The numerical IK is the one validated in P1 (sim/feasibility/so101_feasibility.py): damped
least squares on tip position + vertical tool axis, joint limits enforced.

`ik_analytic` is the user's P3 work (SOFTWARE_PREP.md §5): derive it by hand, then make
tests/test_kinematics.py::test_analytic_matches_numeric pass.

Angles in degrees, positions in mm, joint order = JOINTS.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sim" / "feasibility"))
import so101_feasibility as feas  # noqa: E402

from common.config import Config  # noqa: E402

JOINTS = tuple(feas.ARM)                 # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll


class IKError(RuntimeError):
    pass


class Kinematics:
    """Not thread-safe (one MjData); give each thread its own instance."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config.load()
        self.model, geo = feas.build_model(self.cfg.riser_mm)
        self.arm = feas.Arm(self.model, self.cfg.riser_mm)
        self.peg_tip_in_gripper_mm = geo["peg_tip_in_gripper"] * 1e3
        mouth_z = feas.H["hole_top"] - self.cfg.riser_mm - feas.BASE_UNDERSIDE * 1e3
        self.mouth_base_mm = np.array([*self.cfg.hole_xy_mm, mouth_z]) + np.array(self.cfg.hole_offset_mm)

    # -- limits
    def joint_limits_deg(self, margin_deg: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        m = self.cfg.joint_margin_deg if margin_deg is None else margin_deg
        return np.rad2deg(self.arm.lo) + m, np.rad2deg(self.arm.hi) - m

    # -- forward
    def fk_base(self, q_deg) -> tuple[np.ndarray, np.ndarray]:
        """Peg tip (mm, robot base frame) and peg axis (unit, pointing to the tip)."""
        self.arm.set(np.deg2rad(np.asarray(q_deg, float)))
        return self.arm.tip() * 1e3, self.arm.axis()

    def fk(self, q_deg) -> np.ndarray:
        """Peg tip in the task frame (mm). depth = -fk(q)[2]."""
        tip, _ = self.fk_base(q_deg)
        return tip - self.mouth_base_mm

    def tilt_deg(self, q_deg) -> float:
        _, axis = self.fk_base(q_deg)
        return float(np.rad2deg(np.arccos(np.clip(-axis[2], -1, 1))))

    # -- inverse
    def ik(self, target_task_mm, q0_deg, iters: int = 100) -> np.ndarray:
        """Joint angles (deg) that put the peg tip at `target_task_mm` with the peg vertical.

        Warm-started from q0 (use the current joints so the solution does not jump branch).
        Raises IKError if no solution within the joint limits is found.
        """
        target = (self.mouth_base_mm + np.asarray(target_task_mm, float)) * 1e-3
        q, ok = self.arm.ik(target, np.deg2rad(np.asarray(q0_deg, float)), iters=iters)
        if not ok:
            for seed in self.arm.seeds(target):
                q, ok = self.arm.ik(target, seed)
                if ok:
                    break
        if not ok:
            raise IKError(f"no vertical-peg IK for task target {np.round(target_task_mm, 2)} mm")
        return np.rad2deg(q)

    # ------------------------------------------------------------------ analytic IK (P3)
    def _analytic_constants(self) -> dict:
        """Geometry the closed form needs, read off the model by forward kinematics (mm).

        q = 0: every joint anchor and axis. The model is built so that shoulder_lift, elbow_flex
        and wrist_flex all turn about +y and their anchors share y = -18.28 mm; shoulder_pan
        turns about -z through P0.
        q_ref = (0, 0, 0, 90 deg, 0): the tool points straight down. From there on, keeping
        lift + elbow + flex = 90 deg keeps the gripper orientation (all pitch axes are parallel),
        so the vectors wrist_flex -> wrist_roll anchor (G - W) and wrist_roll anchor -> peg tip
        (T - G) are constant apart from wrist_roll, which turns T - G about the vertical.
        """
        if hasattr(self, "_ac"):
            return self._ac
        a, d = self.arm, self.arm.d
        jid = [self.model.joint(n).id for n in JOINTS]
        a.set(np.zeros(5))
        anchor = {n: d.xanchor[j] * 1e3 for n, j in zip(JOINTS, jid)}
        axis = {n: d.xaxis[j].copy() for n, j in zip(JOINTS, jid)}
        for n in ("shoulder_lift", "elbow_flex", "wrist_flex"):
            assert np.allclose(axis[n], [0, 1, 0], atol=1e-9), n
        assert np.allclose(axis["shoulder_pan"], [0, 0, -1], atol=1e-9)
        flex_ref = np.pi / 2
        a.set(np.array([0, 0, 0, flex_ref, 0]))
        assert np.allclose(a.axis(), [0, 0, -1], atol=1e-9), "tool not vertical at q_ref"
        g_ref = d.xanchor[jid[4]] * 1e3
        roll_axis = d.xaxis[jid[4]].copy()
        t_ref = a.tip() * 1e3
        self._ac = dict(P0=anchor["shoulder_pan"], S0=anchor["shoulder_lift"], E0=anchor["elbow_flex"],
                        W0=anchor["wrist_flex"], GW=g_ref - anchor["wrist_flex"], TG=t_ref - g_ref,
                        roll_axis=roll_axis, flex_ref=flex_ref)
        return self._ac

    def ik_analytic(self, target_task_mm, elbow_up: bool = True, roll_deg: float = 0.0) -> np.ndarray:
        """Closed-form IK for the vertical-peg pose (P3). Joint angles in degrees.

        wrist_roll is a free parameter (the peg is coaxial with the roll axis up to a 9.1 mm
        offset), so it is an input: pass the current roll to avoid spinning the gripper.

        Derivation (constants from _analytic_constants, everything in mm):
        1. Roll. With the tool vertical the tip is
               T = W + c,   c = (G - W) + Rz(roll) (T - G)_ref,
           W the wrist_flex anchor. c is known once roll is chosen.
        2. Pan. Work in the arm's own frame (pan = 0). There W lies in the plane y = S0_y, so the
           tip's horizontal position relative to the pan axis is (X, Y) with
               Y = S0_y + c_y - P0_y          (lateral offset: -0.6 mm at roll = 0, +-9.1 mm with
                                               roll; the pitch joints sit 18.3 mm to one side and
                                               the wrist brings the tool 18.1 mm back)
               X = sqrt(|u|^2 - Y^2),         u = T*_xy - P0_xy  (rotation keeps the length).
           The pan rotation (about -z) must turn (X, Y) into u:
               shoulder_pan = atan2(Y, X) - atan2(u_y, u_x).
        3. Planar 2R. The wrist must be at  W* = (P0_x + X - c_x, S0_y, T*_z - c_z)  in the arm
           frame. With D = W* - S0, e1 = E0 - S0, e2 = W0 - E0 (x-z components) and the complex
           form C(v) = v_z + i v_x, a rotation about +y by t is multiplication by exp(i t), so
               C(D) = exp(i lift) (C(e1) + exp(i elbow) C(e2)).
           Taking |.|^2:  A cos(elbow) - B sin(elbow) = K,  with  A + iB = conj(C(e1)) C(e2),
               K = (|D|^2 - |e1|^2 - |e2|^2) / 2   ->   elbow = +-acos(K / |A + iB|) - atan2(B, A),
           then  lift = arg C(D) - arg(C(e1) + exp(i elbow) C(e2)).
           "elbow_up" picks the branch whose elbow anchor is higher.
        4. Vertical tool:  wrist_flex = 90 deg - lift - elbow.
        Raises IKError if the target is out of reach or a joint leaves its range.
        """
        k = self._analytic_constants()
        target = self.mouth_base_mm + np.asarray(target_task_mm, float)
        roll = np.deg2rad(roll_deg)
        ax = k["roll_axis"]
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        r_roll = np.eye(3) + np.sin(roll) * K + (1 - np.cos(roll)) * K @ K
        c = k["GW"] + r_roll @ k["TG"]

        # 2. pan
        P0, S0, E0, W0 = k["P0"], k["S0"], k["E0"], k["W0"]
        Y = S0[1] + c[1] - P0[1]
        u = target[:2] - P0[:2]
        rho2 = float(u @ u)
        if rho2 < Y * Y:
            raise IKError("target inside the pan-axis offset circle")
        X = np.sqrt(rho2 - Y * Y)
        pan = np.arctan2(Y, X) - np.arctan2(u[1], u[0])

        # 3. planar two-link problem in the x-z plane of the arm frame
        cplx = lambda v: complex(v[2], v[0])          # noqa: E731  C(v) = v_z + i v_x
        w_star = np.array([P0[0] + X - c[0], S0[1], target[2] - c[2]])
        D, c1, c2 = cplx(w_star - S0), cplx(E0 - S0), cplx(W0 - E0)
        w = c1.conjugate() * c2
        kk = (abs(D) ** 2 - abs(c1) ** 2 - abs(c2) ** 2) / 2
        ratio = kk / abs(w)
        if abs(ratio) > 1:
            raise IKError(f"target out of reach (cos = {ratio:.3f})")
        phi = np.arctan2(w.imag, w.real)
        best = None
        for sgn in (1.0, -1.0):
            elbow = sgn * np.arccos(ratio) - phi
            lift = np.angle(D) - np.angle(c1 + np.exp(1j * elbow) * c2)
            elbow_z = (c1 * np.exp(1j * lift)).real        # height of the elbow anchor above S0
            if best is None or (elbow_z > best[0]) == elbow_up:
                best = (elbow_z, lift, elbow)
        _, lift, elbow = best

        # 4. vertical tool
        flex = k["flex_ref"] - lift - elbow
        q = np.array([pan, lift, elbow, flex, roll])
        q = (q + np.pi) % (2 * np.pi) - np.pi
        q_deg = np.rad2deg(q)
        lo, hi = self.joint_limits_deg(margin_deg=0)
        if np.any(q_deg < lo) or np.any(q_deg > hi):
            bad = [j for j, v, l, h in zip(JOINTS, q_deg, lo, hi) if v < l or v > h]
            raise IKError(f"analytic IK outside joint range: {bad}")
        return q_deg

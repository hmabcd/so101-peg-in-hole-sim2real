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

    def ik_analytic(self, target_task_mm, elbow_up: bool = True) -> np.ndarray:
        """USER (P3): closed-form IK for the vertical-peg pose.

        Hints (docs/feasibility.md §7): shoulder_pan follows from the azimuth of the target
        (mind the 9.1 mm offset of the peg axis from the wrist-roll axis and the lateral
        offsets of the links); after that the arm is a planar 3-link chain in which the tool
        is vertical iff  wrist_flex = 90 deg - shoulder_lift - elbow_flex.
        Get link lengths and offsets from so101_new_calib.xml (body pos/quat), not from photos.
        """
        raise NotImplementedError("P3: derive the analytic IK (user)")

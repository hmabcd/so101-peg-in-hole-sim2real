"""The four motion primitives, shared by simulation and the real rig.

Each decision (4 Hz) the caller asks `target(action, state)` for the next peg-tip target
(task frame, mm, see common/config.py) and moves there with the peg kept vertical. The policy
only chooses *which* primitive; how far and where each one moves is fixed here, so a policy
trained in simulation means the same thing on the real arm.

  CONTINUE  lower the commanded tip by continue_step_mm, never below -target_depth_mm.
            Steps from the *commanded* target, not the measured tip: when the peg is blocked,
            the command goes below the measured tip and the servos press with a force that
            grows with each step (position control acts like a spring). That force is what
            the load cells see, and the 6 N abort bounds it.
  HOLD      latch the measured tip on entry and keep it while HOLD repeats (re-latching every
            decision would follow the arm as it sags or slides, i.e. drift).
  WITHDRAW  raise by withdraw_step_mm from the higher of commanded and measured tip, so that
            the first step really lifts the peg even when the command was pressed far below
            it; never above +approach_height_mm.
  REALIGN   lateral correction, only while the peg is not yet in the bore (tip z >= -chamfer,
            i.e. on the chamfer or above the mouth); in the bore it is infeasible and acts as
            HOLD, because dragging a peg sideways inside the bore only jams it.
            - With a usable *static* centre of pressure (state.cop_static_mm finite and
              Fz >= realign_min_fz_n): step OPPOSITE to its DIRECTION. The CoP is where the plate
              is being pushed, i.e. on the rim on the side towards which the peg is offset, so the
              hole centre is the other way. This is the decided rule (SOFTWARE_PREP.md §5) and
              replaces ME5418's spiral, which needed a position estimate the real rig does not have.
              Step size: realign_step_mm (1 mm), HALVED every time the CoP direction reverses
              (points more than 90 deg away from the previous REALIGN's), down to
              realign_min_step_mm. A reversal means the last step carried the peg across the hole
              axis, i.e. the offset is now smaller than the step. With a fixed step the peg can
              jump back and forth across a capture window smaller than the step forever: the
              first mock baseline (docs/baseline_mock.md) timed out 2/5 on D20.5 that way, the
              peg alternating 0.72 / 0.28 mm off a 0.25 mm per-side window. Halving is a
              bisection on the offset; large offsets keep the full step because the direction
              does not reverse. The step only shrinks within a trial (reset() restores it), and
              CONTINUE / WITHDRAW in between do not reset it, because the scripted policy's
              press-and-back-off cycle (REALIGN, CONTINUE, WITHDRAW, ...) sits between the
              REALIGNs of one search.
              Why only the direction, and only the static CoP (REVIEW_FIXES.md P0-3): the load
              cells are h ~ 44 mm below the hole mouth, so a horizontal contact force F_h moves
              the measured CoP by h * F_h / Fz. On the 45 deg chamfer that adds ~h *outward* -
              right direction, useless size. While the peg slides, friction adds mu * h ~ 13-18 mm
              *along the motion*, which can cancel or flip the true offset and make REALIGN swing
              back and forth. The caller therefore averages the CoP only over frames in which
              the peg is not moving sideways (see real/run_trial.py).
            - Otherwise (no contact, or no static frames since the last sideways move): next
              point of a spiral around the point where this REALIGN run started. The spiral index
              keeps growing over the trial, so repeated searches widen (up to spiral_max_radius_mm).
            z is kept at the commanded height.
  Always    the lateral target is clipped to workspace_radius_mm around the nominal hole axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.config import Config

CONTINUE, HOLD, WITHDRAW, REALIGN = range(4)


@dataclass
class ControlState:
    tip_mm: np.ndarray              # measured tip, task frame (from FK of measured joints)
    commanded_mm: np.ndarray        # last commanded tip target, task frame
    fz_n: float                     # total vertical force
    cop_mm: tuple[float, float]     # centre of pressure, rig frame; nan when unloaded
    cop_static_mm: tuple[float, float] = (float("nan"), float("nan"))
    # mean CoP over the latest frames in which the peg was NOT sliding sideways (and was in
    # contact); nan if there are none. Computed by the caller (real/run_trial.py, the sim env).


class Primitives:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.reset()

    def reset(self):
        """Called at the start of every trial / episode."""
        self.hold_latch: np.ndarray | None = None
        self.spiral_center: np.ndarray | None = None
        self.spiral_index = 0
        self.prev_action: int | None = None
        self.realign_step = self.cfg.realign_step_mm     # halved on each CoP reversal (see above)
        self.last_realign_dir: np.ndarray | None = None

    # ------------------------------------------------------------------ helpers
    def _clip_lateral(self, target: np.ndarray) -> np.ndarray:
        r = float(np.hypot(target[0], target[1]))
        lim = self.cfg.workspace_radius_mm
        if r > lim:
            target[:2] *= lim / r
        return target

    def _in_bore(self, tip: np.ndarray) -> bool:
        return tip[2] < -self.cfg.hole_chamfer_mm

    def _hold(self, tip: np.ndarray) -> np.ndarray:
        if self.hold_latch is None:
            self.hold_latch = tip.copy()
        return self.hold_latch.copy()

    def _cop_direction(self, state: ControlState) -> np.ndarray | None:
        """Unit vector from the hole axis to the static CoP, or None if it carries no direction.
        The instantaneous state.cop_mm is deliberately not used (friction bias, see above)."""
        if not state.fz_n >= self.cfg.realign_min_fz_n:          # also False for nan
            return None
        cop = np.asarray(state.cop_static_mm, float)
        if not np.all(np.isfinite(cop)):
            return None
        norm = float(np.hypot(*cop))
        if norm < 0.3:                      # contact right on the axis: no usable direction
            return None
        return cop / norm

    def _spiral_point(self) -> np.ndarray:
        c = self.cfg
        self.spiral_index += 1
        k = self.spiral_index
        radius = min(k * c.spiral_radius_step_mm, c.spiral_max_radius_mm)
        angle = np.deg2rad(k * c.spiral_angle_step_deg)
        return self.spiral_center + radius * np.array([np.cos(angle), np.sin(angle)])

    # ------------------------------------------------------------------ main
    def target(self, action: int, state: ControlState) -> np.ndarray:
        """Return the next tip target (task frame, mm, shape (3,))."""
        c = self.cfg
        tip = np.asarray(state.tip_mm, float)
        cmd = np.asarray(state.commanded_mm, float).copy()
        if action != HOLD:
            self.hold_latch = None
        if action != REALIGN:
            self.spiral_center = None           # the next REALIGN run starts a new centre

        if action == CONTINUE:
            cmd[2] = max(cmd[2] - c.continue_step_mm, -c.target_depth_mm)
            out = cmd
        elif action == HOLD:
            out = self._hold(tip)
        elif action == WITHDRAW:
            cmd[2] = min(max(cmd[2], tip[2]) + c.withdraw_step_mm, c.approach_height_mm)
            out = cmd
        elif action == REALIGN:
            if self._in_bore(tip):
                out = self._hold(tip)           # infeasible: behave like HOLD
            else:
                self.hold_latch = None
                direction = self._cop_direction(state)
                if direction is not None:
                    self.spiral_center = None
                    if self.last_realign_dir is not None and float(direction @ self.last_realign_dir) < 0:
                        # the contact moved to the other side of the axis: we overshot
                        self.realign_step = max(self.realign_step / 2, c.realign_min_step_mm)
                    self.last_realign_dir = direction
                    cmd[:2] -= self.realign_step * direction
                else:
                    if self.spiral_center is None:
                        self.spiral_center = cmd[:2].copy()
                    cmd[:2] = self._spiral_point()
                out = cmd
        else:
            raise ValueError(f"unknown action {action}")
        self.prev_action = action
        return self._clip_lateral(np.asarray(out, float))

"""USER: the four motion primitives, shared by simulation and the real rig.

SOFTWARE_PREP.md §5 assigns this file to the user. The interface below is fixed (the trial
harness and the training environment call it); fill in the bodies. Make
tests/test_primitives.py pass — those tests are skipped while the methods still raise
NotImplementedError.

Each decision (4 Hz) the harness calls `target(action, state)` and moves the peg tip to the
returned point (task frame, mm, see common/config.py) with the peg kept vertical. Steps and
limits are in `self.cfg` (continue_step_mm, withdraw_step_mm, realign_step_mm, ...).

Required behaviour (what the tests check):
  CONTINUE  lower the commanded tip by continue_step_mm, never below -target_depth_mm;
            x, y unchanged.
  HOLD      latch the *measured* tip on entry and keep returning it while HOLD repeats
            (do not chase a drifting measurement).
  WITHDRAW  raise by withdraw_step_mm, never above +approach_height_mm; x, y unchanged.
  REALIGN   decided rule (SOFTWARE_PREP.md §5): only when the tip is at or above the mouth.
            - if state.fz_n >= realign_min_fz_n and the CoP is valid: move laterally by
              realign_step_mm in the direction OPPOSITE to the CoP (the contact point lies on
              the side towards which the peg is offset);
            - otherwise: next point of a spiral around the current lateral position
              (spiral_radius_step_mm, spiral_angle_step_deg, spiral_max_radius_mm).
            If the tip is below the mouth, REALIGN must behave like HOLD (infeasible).
  Always    clip the lateral target to workspace_radius_mm around the nominal hole axis.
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


class Primitives:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.reset()

    def reset(self):
        """Called at the start of every trial / episode. Clear any internal state here."""

    def target(self, action: int, state: ControlState) -> np.ndarray:
        """Return the next tip target (task frame, mm, shape (3,))."""
        raise NotImplementedError("common/primitives.py is the user's part")

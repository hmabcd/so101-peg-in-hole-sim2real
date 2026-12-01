"""P2 training environment (SKELETON): SO-101 peg-in-hole with real contact, for DQN.

Only the interface is fixed here; the physics is the next piece of work (SOFTWARE_PREP.md §2 F).
The interface is the one the real rig uses, so a policy trained here runs unchanged on
real/run_trial.py:
  - action: Discrete(4), common.observations.ACTIONS, turned into tip targets by
    common.primitives.Primitives and into joints by common.kinematics.Kinematics;
  - observation: common.observations.ObservationBuilder (20 Hz frames, 11-frame history);
  - one env step = one decision (4 Hz) = frames_per_decision (5) frames of 50 ms.

Plan for the physics (each item replaces a mock in real/):
  1. Scene: sim/feasibility build_model() plus collision geometry. Peg: cylinder with a tip
     chamfer, welded to the gripper at peg_tip_in_gripper. Hole: the bore as a ring of N
     boxes (MuJoCo collides convex pieces only), the chamfer as N tilted boxes, a floor.
  2. Load cells: weld the rig to the world through a site with force + torque sensors. Put that
     site IN THE PLANE OF THE LOAD CELLS (height cell_top, on the hole axis), not at the hole
     mouth: the cells feel horizontal contact forces through their moment about that plane
     (CoP shift = h * F_h / Fz, h ~ 44 mm; REVIEW_FIXES.md P0-3). From the full force and torque
     at that site, solve the four bar forces (sum = Fz, moments = Mx, My; minimum-norm, as in
     real.forcesense.cells_from_wrench), add HX711 noise, and sample each cell on its own 80 Hz
     clock with random phase, holding the last value (as the firmware does). Compute
     ControlState.cop_static_mm exactly as real/run_trial.py does.
  3. Actuators: position servos with forcerange +-1.35 N m (5 V stall, not the 3.35 N m in
     the official MJCF), the official kp/kv, and +-0.5 deg backlash per joint (the official
     `backlash` joint class). Servo load = actuator force / 1.35 N m. Check: pressing the peg on
     the block top, Fz per mm of command must match cfg.contact_stiffness_n_per_mm (measured on
     the real arm by real/measure_stiffness.py); tune kp until it does.
  4. Domain randomisation per episode: hole position +-3 mm (the controller only knows the
     nominal one), friction, clearance (D24 ... D20.5), cell gains +-2 %, backlash, latency.
  5. Reward and termination as in ME5418: +10 success, -5 failure, time cost, force-exposure
     cost above 3 N; end on success, the 20 s deadline, or Fz > fz_abort_n (6 N).
  6. Training (SB3 DQN, demonstrations from the scripted policy) on the RTX 4060 later.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from common.config import Config
from common.observations import ACTIONS, ObservationBuilder


class InsertEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: Config | None = None, mode: str = "history"):
        self.cfg = cfg or Config.load()
        self.builder = ObservationBuilder(self.cfg, mode)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(-5.0, 5.0, (self.builder.size,), np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        raise NotImplementedError("P2: contact physics not built yet (see module docstring)")

    def step(self, action: int):
        raise NotImplementedError("P2: contact physics not built yet (see module docstring)")

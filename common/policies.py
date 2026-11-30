"""Decision makers: obs (+ info) -> action index (common/observations.ACTIONS).

ScriptedPolicy is the USER's part (SOFTWARE_PREP.md §5): the conventional baseline the RL
policy is compared against, as in the ME5418 project. DQNPolicy loads a policy trained in P2.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from common.config import Config
from common.primitives import CONTINUE, HOLD, REALIGN, WITHDRAW, ControlState  # noqa: F401


class Policy(Protocol):
    def reset(self) -> None: ...
    def act(self, obs: np.ndarray, state: ControlState) -> int: ...


class ScriptedPolicy:
    """Reactive rule baseline, using only what the real rig measures (Fz, CoP, FK tip height).

    Adapted from the ME5418 rule (yield_to_fit/policies.py: on contact HOLD, WITHDRAW until
    lifted and unloaded, REALIGN, then CONTINUE). That rule searched *after* lifting because its
    REALIGN used a camera-like position estimate. Here REALIGN steps against the centre of
    pressure, which exists only while the peg touches the block, so the rule searches *in light
    contact* instead:

      1. Fz > policy_unload_fz_n           -> WITHDRAW   (back off before the 6 N abort)
      2. tip in the bore (z < -chamfer):
           pressing (Fz >= contact) with no depth progress after a CONTINUE
                                           -> WITHDRAW   (one step up: wiggle out of a jam)
           otherwise                       -> CONTINUE
      3. outside the bore, Fz >= policy_contact_fz_n:
           right after a REALIGN           -> CONTINUE   (press straight down once: see below)
           otherwise                       -> REALIGN    (step against the static CoP)
      4. otherwise                         -> CONTINUE

    Why CONTINUE between REALIGNs (REVIEW_FIXES.md P0-3d): REALIGN may only trust the CoP
    measured while the peg is not sliding sideways (friction biases it). A REALIGN step slides
    the peg, so the next decision needs a fresh, still reading. The review suggested a HOLD
    pause, but HOLD latches the *measured* tip: a blocked position servo told to stay where it
    is stops pressing, Fz drops to ~0 and there is no CoP to read. Pressing straight down
    (CONTINUE) gives still frames *with* force, and at the same time tests whether the
    correction already let the peg drop in.

    The contact test is on force, not on stalled depth: a blocked peg on the real arm stops
    moving, but position-controlled servos keep "moving" the command, so force is the reliable
    signal on both the real arm and the kinematic mock.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.last_z: float | None = None
        self.last_action: int | None = None

    def act(self, obs: np.ndarray, state: ControlState) -> int:
        c = self.cfg
        z = float(state.tip_mm[2])
        progress = (self.last_z - z) if self.last_z is not None else float("inf")
        self.last_z = z
        in_bore = z < -c.hole_chamfer_mm
        if state.fz_n > c.policy_unload_fz_n:
            action = WITHDRAW
        elif in_bore:
            jammed = (state.fz_n >= c.policy_contact_fz_n and self.last_action == CONTINUE
                      and progress < c.policy_stall_mm)
            action = WITHDRAW if jammed else CONTINUE
        elif state.fz_n >= c.policy_contact_fz_n:
            action = CONTINUE if self.last_action == REALIGN else REALIGN
        else:
            action = CONTINUE
        self.last_action = action
        return action


class DQNPolicy:
    """Greedy policy from an SB3 DQN checkpoint trained in sim/env_insert.py (P2)."""

    def __init__(self, path: str):
        from stable_baselines3 import DQN  # imported lazily: not needed for the scripted runs
        self.model = DQN.load(path, device="cpu")

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, state: ControlState) -> int:
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)

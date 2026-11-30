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
    """USER: rule baseline.

    Port of the ME5418 reactive rule (yield_to_fit/policies.py in the submitted code), using
    only what the real rig measures:
      - CONTINUE while the peg goes down and Fz stays below a contact threshold;
      - when stalled (no depth progress over a few decisions while Fz is high):
        WITHDRAW until unloaded and lifted to just above the mouth,
        then REALIGN for a few decisions (or until the CoP-based correction is small),
        then CONTINUE again;
      - HOLD is available but optional.
    Keep its thresholds in Config (add fields) so the comparison with the policy is fair.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray, state: ControlState) -> int:
        raise NotImplementedError("common/policies.ScriptedPolicy is the user's part")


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

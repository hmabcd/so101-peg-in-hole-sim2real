"""Policy input, identical in simulation and on the real rig (SOFTWARE_PREP.md §2 D).

Only quantities the real rig can measure: the four load cells (-> Fz, CoP), the peg tip from
forward kinematics of the measured joints, servo loads, the last action and the time left.
No ground-truth hole pose ever enters the observation.

One frame per 1/obs_hz (20 Hz); the observation is the last `history_frames` frames (0.5 s ->
11 frames), oldest first, each followed by a validity mask, like the ME5418 encoding.
`mode="current"` keeps only the newest frame and zeroes the rest (the Current baseline).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from common.config import Config

ACTIONS = ("CONTINUE", "HOLD", "WITHDRAW", "REALIGN")
FEATURES = (
    "fz", "cop_x", "cop_y", "contact",
    "tip_x", "tip_y", "depth", "vz",
    "load_pan", "load_lift", "load_elbow", "load_wrist_flex", "load_wrist_roll",
    "act_continue", "act_hold", "act_withdraw", "act_realign",
    "time_left",
)


@dataclass
class FrameInput:
    fz_n: float                      # total vertical force on the plate
    cop_mm: tuple[float, float]      # rig frame; nan when unloaded
    tip_mm: np.ndarray               # task frame (x, y, z), from FK
    load_frac: np.ndarray            # 5 arm joints, Present_Load / max torque (signed)
    last_action: int | None          # index into ACTIONS, None before the first decision
    time_left_frac: float            # 1 at start, 0 at the deadline


class ObservationBuilder:
    def __init__(self, cfg: Config, mode: str = "history"):
        if mode not in ("history", "current"):
            raise ValueError(mode)
        self.cfg, self.mode = cfg, mode
        self.frames: deque[np.ndarray] = deque(maxlen=cfg.history_frames)
        self._last_tip_z: float | None = None

    @property
    def size(self) -> int:
        return self.cfg.history_frames * (len(FEATURES) + 1)

    def reset(self):
        self.frames.clear()
        self._last_tip_z = None

    def frame(self, x: FrameInput) -> np.ndarray:
        c = self.cfg
        contact = x.fz_n >= c.contact_fz_n
        cop = np.nan_to_num(np.asarray(x.cop_mm, float)) if contact else np.zeros(2)
        tip = np.asarray(x.tip_mm, float)
        vz = 0.0 if self._last_tip_z is None else (tip[2] - self._last_tip_z) * c.obs_hz
        self._last_tip_z = tip[2]
        act = np.zeros(4)
        if x.last_action is not None:
            act[int(x.last_action)] = 1.0
        values = np.r_[x.fz_n / c.fz_abort_n, cop / 20.0, float(contact),
                       tip[:2] / 5.0, -tip[2] / c.target_depth_mm, vz / 10.0,
                       np.asarray(x.load_frac, float) / c.load_abort_frac, act, x.time_left_frac]
        return np.clip(values, -5, 5).astype(np.float32)

    def add(self, x: FrameInput) -> np.ndarray:
        f = self.frame(x)
        self.frames.append(f)
        return f

    def observation(self) -> np.ndarray:
        n, width = self.cfg.history_frames, len(FEATURES) + 1
        out = np.zeros((n, width), np.float32)
        frames = list(self.frames)
        if self.mode == "current":
            frames = frames[-1:]
        for i, f in enumerate(frames):
            row = n - len(frames) + i            # newest frame in the last row
            out[row, :-1], out[row, -1] = f, 1.0
        return out.ravel()

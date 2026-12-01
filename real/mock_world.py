"""A small contact model of peg + hole block, to run the whole real-rig stack without hardware.

The kinematic mock arm (real/arm.py MujocoBackend) stops on the surface while the servo
setpoint keeps going; the setpoint's distance below the surface becomes Fz = stiffness * d,
standing in for the compliance of the servos and printed parts. It is enough to test plumbing,
logging, safety aborts and the logic of the primitives; it is NOT the P2 training simulator
(sim/env_insert.py does real MuJoCo contact).

Geometry, in the task frame of the TRUE hole (z up, mouth at 0), radii in mm:
  top face at z = 0 for r >= R + c, 45 deg chamfer from (R + c, 0) down to (R, -c), bore below,
  floor at z = -hole_depth. A peg of radius rp centred at lateral offset e rests on the
  highest surface point under its footprint.

Horizontal force on the block (it biases the measured centre of pressure by h * F_h / Fz, see
real/forcesense.cells_from_wrench; REVIEW_FIXES.md P0-3):
  - on the chamfer, the contact normal is tilted 45 deg, so pressing down with Fz also pushes
    the block outward (away from the hole axis, towards the peg) with Fz * tan(45 deg) = Fz;
  - on the top face, while the peg slides sideways, friction mu * Fz drags the block along the
    peg's motion; at rest there is no horizontal force;
  - the contact is h = force_lever_mm + surface height above the plane of the load cells.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from common.config import Config


class MockWorld:
    def __init__(self, cfg: Config, tip_fn, hole_error_mm=(0.0, 0.0), stiffness_n_per_mm: float | None = None,
                 mu: float | None = None, clock=time.monotonic):
        """tip_fn() -> the servo setpoint's peg tip in the nominal task frame (mm).
        hole_error_mm: where the hole really is, relative to where the controller thinks it is
        (calibration error the controller does not know about)."""
        self.cfg = cfg
        self.tip_fn = tip_fn
        self.err = np.array(hole_error_mm, float)
        # measured on the real arm by real/measure_stiffness.py (config), unless a test overrides it
        self.k = cfg.contact_stiffness_n_per_mm if stiffness_n_per_mm is None else stiffness_n_per_mm
        self.mu = cfg.mock_friction_mu if mu is None else mu
        self.clock = clock
        self.block_half_mm = 28.0                         # hole block is 56 x 56 mm (print/src/make_parts.py)
        self.lock = threading.Lock()
        self._track: deque[tuple[float, np.ndarray]] = deque()

    def surface(self, tip_xy_mm) -> tuple[float, np.ndarray]:
        """Height (nominal task frame, mm) the peg tip rests on at this lateral position, and the
        contact point (mm, rig frame = relative to the true hole axis)."""
        height, point, _, _ = self._contact(tip_xy_mm)
        return height, point

    def _contact(self, tip_xy_mm):
        c = self.cfg
        R, rp, ch = c.hole_diameter_mm / 2, c.peg_diameter_mm / 2, c.hole_chamfer_mm
        rel = np.asarray(tip_xy_mm, float)[:2] - self.err
        e = float(np.hypot(*rel))
        u = rel / e if e > 1e-9 else np.array([1.0, 0.0])
        if e <= R - rp:                                   # peg fits the bore: rests on the floor
            return -c.hole_depth_mm, rel, "floor", u
        reach = self.block_half_mm + rp                   # beyond the block: nothing under the peg
        if abs(rel[0]) > reach or abs(rel[1]) > reach:
            return -np.inf, rel, "none", u
        outer = e + rp                                    # farthest footprint radius
        height = -max(0.0, min(ch, R + ch - outer))       # top face (0) or on the chamfer
        if height < 0:
            return height, u * outer, "chamfer", u
        return height, u * (outer + max(R + ch, e - rp)) / 2, "top", u

    def _lateral_velocity(self, xy: np.ndarray) -> np.ndarray:
        now = self.clock()
        self._track.append((now, xy.copy()))
        while len(self._track) > 2 and now - self._track[0][0] > 0.1:
            self._track.popleft()
        t0, xy0 = self._track[0]
        return (xy - xy0) / (now - t0) if now - t0 >= 0.03 else np.zeros(2)

    def load(self) -> tuple[float, float, float, float, float, float]:
        """(fz, x, y, fx, fy, h) for real.forcesense.cells_from_wrench, SI units, rig frame.

        tip_fn gives the servos' *setpoint* tip; how far it is below the surface is how much the
        position servos are being held back, and Fz = stiffness * that distance."""
        with self.lock:
            tip = np.asarray(self.tip_fn(), float)
            v = self._lateral_velocity(tip[:2])
        height, point, kind, u = self._contact(tip[:2])
        depth_into = height - tip[2]
        if not np.isfinite(height) or depth_into <= 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        h = (self.cfg.force_lever_mm + height) * 1e-3
        if depth_into <= 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, h
        fz = self.k * depth_into
        f_h = np.zeros(2)
        if kind == "chamfer":
            f_h = fz * u                                  # 45 deg normal: horizontal = vertical
        elif kind == "top":
            speed = float(np.hypot(*v))
            if speed > self.cfg.static_speed_mm_s:
                f_h = self.mu * fz * v / speed            # friction drags the block along the motion
        return fz, float(point[0]) * 1e-3, float(point[1]) * 1e-3, float(f_h[0]), float(f_h[1]), h

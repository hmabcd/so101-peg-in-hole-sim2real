"""A small contact model of peg + hole block, to run the whole real-rig stack without hardware.

The kinematic mock arm (real/arm.py MujocoBackend) does not get pushed back by contact, so
contact is a penalty: pressing the peg tip `d` mm into a surface gives Fz = stiffness * d.
That stands in for the compliance of the servos and the printed parts. It is enough to test
plumbing, logging, safety aborts and the logic of the primitives; it is NOT the P2 training
simulator (sim/env_insert.py does real MuJoCo contact).

Geometry, in the task frame of the TRUE hole (z up, mouth at 0), radii in mm:
  top face at z = 0 for r >= R + c, chamfer from (R + c, 0) down to (R, -c), bore below,
  floor at z = -hole_depth. A peg of radius rp centred at lateral offset e rests on the
  highest surface point under its footprint.
"""

from __future__ import annotations

import threading

import numpy as np

from common.config import Config


class MockWorld:
    def __init__(self, cfg: Config, tip_fn, hole_error_mm=(0.0, 0.0), stiffness_n_per_mm: float = 2.0):
        """tip_fn() -> peg tip in the nominal task frame (mm), e.g. from the mock arm's FK.
        hole_error_mm: where the hole really is, relative to where the controller thinks it is
        (calibration error the controller does not know about)."""
        self.cfg = cfg
        self.tip_fn = tip_fn
        self.err = np.array(hole_error_mm, float)
        self.k = stiffness_n_per_mm
        self.lock = threading.Lock()

    def surface(self, tip_xy_mm) -> tuple[float, np.ndarray]:
        """Height (nominal task frame, mm) the peg tip rests on at this lateral position, and the
        contact point (mm, rig frame = relative to the true hole axis)."""
        c = self.cfg
        R, rp, ch = c.hole_diameter_mm / 2, c.peg_diameter_mm / 2, c.hole_chamfer_mm
        rel = np.asarray(tip_xy_mm, float)[:2] - self.err
        e = float(np.hypot(*rel))
        u = rel / e if e > 1e-9 else np.array([1.0, 0.0])
        if e <= R - rp:                                   # peg fits the bore: rests on the floor
            return -c.hole_depth_mm, rel
        outer = e + rp                                    # farthest footprint radius
        height = -max(0.0, min(ch, R + ch - outer))       # top face (0) or on the chamfer
        rho = outer if height < 0 else (outer + max(R + ch, e - rp)) / 2
        return height, u * rho

    def load(self) -> tuple[float, float, float]:
        """(Fz in N, contact x in m, contact y in m) in the rig frame (origin on the true hole axis).

        tip_fn gives the servos' *setpoint* tip; how far it is below the surface is how much the
        position servos are being held back, and Fz = stiffness * that distance."""
        with self.lock:
            tip = np.asarray(self.tip_fn(), float)
        height, point = self.surface(tip[:2])
        depth_into = height - tip[2]
        if depth_into <= 0:
            return 0.0, 0.0, 0.0
        return self.k * depth_into, float(point[0]) * 1e-3, float(point[1]) * 1e-3

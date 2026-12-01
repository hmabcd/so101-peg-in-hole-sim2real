"""The hole blocks the controller is configured for (common.config.HOLE_BLOCKS) are the ones
that get printed: bore diameter and mouth chamfer measured on the exported STLs."""
from pathlib import Path

import numpy as np

from common.config import HOLE_BLOCKS, Config, hole_overrides

STL_DIR = Path(__file__).resolve().parents[1] / "print" / "stl"


def read_stl_vertices(path: Path) -> np.ndarray:
    """Vertices (n, 3) of a binary STL, mm."""
    data = path.read_bytes()
    n = int(np.frombuffer(data, np.uint32, 1, 80)[0])
    rec = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    tris = np.frombuffer(data, rec, n, 84)
    return tris["v"].reshape(-1, 3).astype(float)


def measure_block(path: Path) -> tuple[float, float]:
    """(bore diameter, chamfer) of a hole block STL. The block is exported as modelled: hole axis
    on z, bottom face at z = 0. The mouth is the smallest circle on the top face; the bore is the
    smallest radius above the floor (the bottom edge of the chamfer); the vent hole is below."""
    v = read_stl_vertices(path)
    r = np.hypot(v[:, 0], v[:, 1])
    top = v[:, 2].max()
    mouth_r = r[np.abs(v[:, 2] - top) < 1e-3].min()
    above_floor = v[:, 2] > 6.0                    # block_floor is 5 mm
    i = np.argmin(np.where(above_floor, r, np.inf))
    bore_r, chamfer_depth = r[i], top - v[i, 2]
    assert abs((mouth_r - bore_r) - chamfer_depth) < 0.05, "chamfer is not 45 deg"
    return 2 * bore_r, chamfer_depth


def test_printed_blocks_match_config():
    measured = {p.name: measure_block(p) for p in sorted(STL_DIR.glob("hole_*.stl"))}
    assert len(measured) == len(HOLE_BLOCKS), measured
    for name, (d, chamfer) in HOLE_BLOCKS.items():
        hits = [f for f, (dm, cm) in measured.items() if abs(dm - d) < 0.05 and abs(cm - chamfer) < 0.05]
        assert len(hits) == 1, f"{name}: no STL with D{d} and a {chamfer} mm chamfer in {measured}"


def test_hole_overrides_reach_the_controller():
    from common.policies import ScriptedPolicy
    from common.primitives import Primitives
    cfg = Config.load(overrides=hole_overrides("D24-easy"))
    assert (cfg.hole_diameter_mm, cfg.hole_chamfer_mm) == (24.0, 6.0)
    # 4 mm down the 6 mm funnel is still "on the chamfer": REALIGN must stay feasible there
    assert not Primitives(cfg)._in_bore(np.array([0.0, 0.0, -4.0]))
    assert ScriptedPolicy(cfg).cfg.hole_chamfer_mm == 6.0
    assert Config.load(overrides=hole_overrides("D24")).hole_chamfer_mm == 1.5

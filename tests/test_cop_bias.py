"""Centre-of-pressure bias from horizontal contact forces (REVIEW_FIXES.md P0-3)."""
import numpy as np

from common.config import Config
from real.forcesense import cells_from_wrench, fz_cop, load_points
from real.mock_world import MockWorld

PTS = load_points()


def test_wrench_split_satisfies_statics():
    rng = np.random.default_rng(1)
    for _ in range(20):
        fz, x, y = rng.uniform(0.5, 8), *rng.uniform(-0.03, 0.03, 2)
        fx, fy, h = *rng.uniform(-5, 5, 2), rng.uniform(0, 0.06)
        n = cells_from_wrench(fz, x, y, fx, fy, h, PTS)
        # moments about the origin of the cell plane: applied force (fx, fy, -fz) at (x, y, h)
        # plus bar reactions (0, 0, n_i) at (x_i, y_i, 0) must cancel about x and y
        applied = np.cross([x, y, h], [fx, fy, -fz])
        reactions = sum(np.cross([px, py, 0.0], [0.0, 0.0, ni]) for (px, py), ni in zip(PTS, n))
        assert np.isclose(n.sum(), fz)
        assert np.allclose((applied + reactions)[:2], 0, atol=1e-12)


def _measured_cop(world):
    fz, x, y, fx, fy, h = world.load()
    _, cx, cy = fz_cop(cells_from_wrench(fz, x, y, fx, fy, h, PTS), PTS)
    return fz, np.array([x, y]), np.array([cx, cy]), h


def test_chamfer_contact_shifts_cop_outward_by_h():
    cfg = Config.load()
    tip = np.array([3.0, 0.0, -0.75])                          # on the chamfer, pressing 0.25 mm
    w = MockWorld(cfg, lambda: tip, mu=0.0)
    fz, contact, cop, h = _measured_cop(w)
    assert fz > 0
    assert np.allclose(cop, contact + [h, 0.0], atol=1e-9)    # ~ 13 mm + 43.5 mm
    assert cop[0] > 0.05                                       # direction still right, size useless


def test_sliding_friction_flips_cop_but_static_does_not():
    cfg = Config.load()                                        # mu = 0.4, h = 44 mm
    clock = [0.0]
    tip = np.array([4.0, 0.0, -1.0])                           # top face, contact at x ~ +13.75 mm
    w = MockWorld(cfg, lambda: tip, clock=lambda: clock[0])
    _, contact, cop_static, _ = _measured_cop(w)               # at rest
    assert contact[0] > 0 and cop_static[0] > 0               # points the right way (towards +x)
    for _ in range(10):                                        # slide towards the hole: -x at 2 mm/s
        clock[0] += 0.01
        tip[0] -= 0.02
        _, contact, cop_sliding, _ = _measured_cop(w)
    assert contact[0] > 0 and cop_sliding[0] < 0              # friction flipped the sign

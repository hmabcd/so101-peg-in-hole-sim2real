import numpy as np
import pytest

from common.config import Config
from common.kinematics import IKError, Kinematics


@pytest.fixture(scope="module")
def kin():
    return Kinematics(Config.load())


def test_ik_fk_roundtrip_along_stroke(kin):
    q = kin.ik([0, 0, 20], np.zeros(5) + [0, -20, 30, 80, 0])
    for z in (20, 5, 0, -10, -25):
        q = kin.ik([0, 0, z], q)
        assert np.allclose(kin.fk(q), [0, 0, z], atol=1e-3)
        assert kin.tilt_deg(q) < 0.05
        lo, hi = kin.joint_limits_deg(margin_deg=0)
        assert np.all(q >= lo) and np.all(q <= hi)


def test_lateral_targets_reachable(kin):
    q = kin.ik([0, 0, 5], [0, -20, 30, 80, 0])
    for x, y in [(5, 0), (-5, 0), (0, 5), (0, -5), (3.5, -3.5)]:
        assert np.allclose(kin.fk(kin.ik([x, y, 2], q)), [x, y, 2], atol=1e-3)


def test_unreachable_raises(kin):
    with pytest.raises(IKError):
        kin.ik([0, 0, 300], [0, -20, 30, 80, 0])


def test_analytic_matches_numeric(kin):
    """USER (P3): passes once Kinematics.ik_analytic is implemented."""
    try:
        kin.ik_analytic([0, 0, 0])
    except NotImplementedError:
        pytest.skip("ik_analytic not implemented yet (P3, user)")
    q_num = kin.ik([0, 0, 20], [0, -20, 30, 80, 0])
    for target in ([0, 0, 20], [0, 0, -25], [4, -3, 0], [-5, 2, 10]):
        q_num = kin.ik(target, q_num)
        q_an = kin.ik_analytic(target)
        assert np.allclose(kin.fk(q_an), target, atol=1e-3)     # analytic solution is exact
        assert kin.tilt_deg(q_an) < 1e-3

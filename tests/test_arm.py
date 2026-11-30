import time

import numpy as np
import pytest

from common.config import Config
from common.kinematics import Kinematics
from real.arm import Arm, JointMap, MujocoBackend, SafetyError
from real.mock_world import MockWorld


@pytest.fixture(scope="module")
def kin():
    return Kinematics(Config.load())


@pytest.fixture
def mock_arm(kin):
    q0 = kin.ik([0, 0, 20], [0, -20, 30, 80, 0])
    return Arm(MujocoBackend(kin, q0, speed_deg_s=200), kin, JointMap(np.ones(5), np.zeros(5))), q0


def test_joint_map_roundtrip():
    m = JointMap(np.array([1, -1, 1, -1, 1.0]), np.array([0, 90, -3, 2.5, 0.0]))
    q = np.array([10, -20, 30, -40, 50.0])
    assert np.allclose(m.to_real(m.to_sim(q)), q)


def test_limits_and_step_clamp(mock_arm):
    arm, q0 = mock_arm
    with arm:
        with pytest.raises(SafetyError):
            arm.command(q0 + [0, 0, 0, 40, 0])                 # wrist_flex beyond its limit
        q = arm.command(q0 + [5, 0, 0, 0, 0])
        assert np.allclose(q - q0, [arm.max_step, 0, 0, 0, 0], atol=1e-6)


def test_move_to_reaches_goal(mock_arm, kin):
    arm, q0 = mock_arm
    goal = kin.ik([0, 0, 5], q0)
    with arm:
        q = arm.move_to(goal, timeout=5)
    assert np.allclose(kin.fk(q), [0, 0, 5], atol=0.5)


def test_exception_holds_and_releases(mock_arm):
    arm, q0 = mock_arm
    with pytest.raises(ZeroDivisionError):
        with arm:
            arm.command(q0 + [1, 0, 0, 0, 0])
            1 / 0
    assert arm.backend.torque is False


def test_mock_world_contact_model():
    cfg = Config.load()                                       # D24 hole, D20 peg, 1.5 mm chamfer
    tip = np.array([0.0, 0.0, 5.0])
    w = MockWorld(cfg, lambda: tip, hole_error_mm=(0.0, 0.0), stiffness_n_per_mm=2.0)
    assert w.load()[0] == 0.0                                  # above the mouth
    tip[:] = [1.0, 0.0, -10.0]                                 # inside the bore (e = 1 < R - rp = 2)
    assert w.load()[0] == 0.0
    tip[:] = [6.0, 0.0, -0.5]                                  # off by 6 mm: rests on the top face
    fz, x, y = w.load()
    assert np.isclose(fz, 1.0) and x > 0.012 and abs(y) < 1e-12  # contact on the +x side of the axis
    tip[:] = [3.0, 0.0, -0.75]                                 # off by 3 mm: rests on the chamfer at z = -0.5
    fz, x, _ = w.load()
    assert np.isclose(fz, 0.5) and np.isclose(x, 0.013)


def test_mock_status_reasonable(mock_arm):
    arm, _ = mock_arm
    with arm:
        s = arm.read_status()
    assert np.all(np.abs(s["load_frac"]) < 0.4)              # gravity only: ~25 % at most

import time

import numpy as np
import pytest

from common.config import Config
from common.kinematics import Kinematics
from real.arm import Arm, JointMap, MujocoBackend, SafetyError
from real.mock_world import MockWorld


FAST = {"max_speed_deg_s": 120.0, "park_speed_deg_s": 120.0}   # mock only: keeps parking quick


@pytest.fixture(scope="module")
def kin():
    return Kinematics(Config.load(overrides=FAST))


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


def test_exception_parks_before_torque_off(mock_arm):
    """REVIEW_FIXES P0-2: on an error the arm is parked first; torque goes off only at the park pose."""
    arm, q0 = mock_arm
    with pytest.raises(ZeroDivisionError):
        with arm:
            arm.command(q0 + [1, 0, 0, 0, 0])
            1 / 0
    calls = arm.backend.calls
    off = [i for i, c in enumerate(calls) if c[0] == "torque" and c[1] is False]
    assert len(off) == 1
    last_write = [c for c in calls[:off[0]] if c[0] == "write"][-1][1]
    park = np.array(arm.cfg.park_q_deg)
    assert np.allclose(last_write, park, atol=1e-6)                 # parked command came first
    assert np.allclose(calls[off[0]][2], park, atol=arm.cfg.move_tol_deg)   # and the arm was there
    assert arm.backend.torque is False


def test_failed_parking_keeps_torque_until_confirmed(kin):
    q0 = kin.ik([0, 0, 20], [0, -20, 30, 80, 0])
    cfg = Config.load(overrides={**FAST, "park_q_deg": (0.0, 0.0, 0.0, 200.0, 0.0)})   # unreachable
    k2 = Kinematics(cfg)
    asked = []

    def operator_says_no(prompt):
        asked.append(prompt)
        raise KeyboardInterrupt

    arm = Arm(MujocoBackend(k2, q0, speed_deg_s=200), k2, JointMap(np.ones(5), np.zeros(5)), confirm=operator_says_no)
    with arm:
        pass
    assert asked and arm.backend.torque is True                     # never dropped
    asked.clear()
    arm2 = Arm(MujocoBackend(k2, q0, speed_deg_s=200), k2, JointMap(np.ones(5), np.zeros(5)), confirm=lambda p: asked.append(p))
    with arm2:
        pass
    assert asked and arm2.backend.torque is False                   # released after confirmation


def test_move_to_accepts_steady_state_error(kin):
    """A real arm sags under gravity: move_to must finish when it is settled within move_tol_deg."""
    q0 = kin.ik([0, 0, 20], [0, -20, 30, 80, 0])

    class Sagging(MujocoBackend):
        def read_positions(self):
            return super().read_positions() + np.array([0, -0.7, 0.4, 0, 0])

    arm = Arm(Sagging(kin, q0, speed_deg_s=200), kin, JointMap(np.ones(5), np.zeros(5)))
    with arm:
        q = arm.move_to(q0 + [5, 0, 0, 0, 0], timeout=5)
    assert np.allclose(q, q0 + [5, -0.7, 0.4, 0, 0], atol=1e-6)


def test_mock_world_contact_model():
    cfg = Config.load()                                       # D24 hole, D20 peg, 1.5 mm chamfer
    tip = np.array([0.0, 0.0, 5.0])
    w = MockWorld(cfg, lambda: tip, hole_error_mm=(0.0, 0.0), stiffness_n_per_mm=2.0, mu=0.0)
    assert w.load()[0] == 0.0                                  # above the mouth
    tip[:] = [1.0, 0.0, -10.0]                                 # inside the bore (e = 1 < R - rp = 2)
    assert w.load()[0] == 0.0
    tip[:] = [6.0, 0.0, -0.5]                                  # off by 6 mm: rests on the top face
    fz, x, y, fx, fy, h = w.load()
    assert np.isclose(fz, 1.0) and x > 0.012 and abs(y) < 1e-12 and fx == fy == 0.0
    assert np.isclose(h, cfg.force_lever_mm * 1e-3)
    tip[:] = [3.0, 0.0, -0.75]                                 # off by 3 mm: rests on the chamfer at z = -0.5
    fz, x, _, fx, _, h = w.load()
    assert np.isclose(fz, 0.5) and np.isclose(x, 0.013)
    assert np.isclose(fx, fz)                                  # 45 deg chamfer pushes the block outward
    assert np.isclose(h, (cfg.force_lever_mm - 0.5) * 1e-3)


def test_mock_status_reasonable(mock_arm):
    arm, _ = mock_arm
    with arm:
        s = arm.read_status()
    assert np.all(np.abs(s["load_frac"]) < 0.4)              # gravity only: ~25 % at most


def test_decode_load_sign_bit():
    from real.arm import decode_load
    assert [decode_load(v) for v in (0, 500, 1000, 1024 + 300, 2047, -300)] == [0, 500, 1000, -300, -1023, -300]

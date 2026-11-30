"""SO-101 follower interface with safety limits; real (LeRobot 0.7.0) or mock (MuJoCo) backend.

All angles at this level are in the SIMULATION frame (MuJoCo so101_new_calib.xml joint angles,
degrees). The backend speaks its own frame; `JointMap` converts:  q_sim = sign * q_real + offset.
The map starts as identity and is filled in during bring-up step 4 (config/joint_map.json).

    arm = Arm(LeRobotBackend("/dev/so101_arm"), kin)      # or Arm(MujocoBackend(kin, q0), kin)
    with arm:                                             # torque on; on any exception: hold, torque off
        arm.move_to(q_goal)                               # blocking, rate-limited
        arm.command(q_next)                               # one rate-limited step, for streaming
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from common.kinematics import JOINTS, IKError, Kinematics

ROOT = Path(__file__).resolve().parents[1]
JOINT_MAP_JSON = ROOT / "config" / "joint_map.json"
STALL_NM = 1.35                     # STS3215 C001 at 5 V, docs/feasibility.md
GRIPPER_CLOSED = 13.0               # LeRobot gripper units (0..100) when closed on the 34 mm tab; measure


class SafetyError(RuntimeError):
    pass


@dataclass
class JointMap:
    sign: np.ndarray
    offset_deg: np.ndarray
    calibrated: bool = False

    @classmethod
    def load(cls, path: Path = JOINT_MAP_JSON) -> "JointMap":
        if not Path(path).exists():
            return cls(np.ones(len(JOINTS)), np.zeros(len(JOINTS)), False)
        d = json.loads(Path(path).read_text())
        return cls(np.array([d[j]["sign"] for j in JOINTS], float),
                   np.array([d[j]["offset_deg"] for j in JOINTS], float), bool(d.get("calibrated", False)))

    def to_sim(self, q_real) -> np.ndarray:
        return self.sign * np.asarray(q_real, float) + self.offset_deg

    def to_real(self, q_sim) -> np.ndarray:
        return (np.asarray(q_sim, float) - self.offset_deg) / self.sign


class ArmBackend(Protocol):
    def connect(self) -> None: ...
    def read_positions(self) -> np.ndarray: ...            # backend frame, degrees, JOINTS order
    def read_status(self) -> dict[str, np.ndarray]: ...     # "load_frac", "temperature_c"
    def write_positions(self, q: np.ndarray) -> None: ...
    def set_torque(self, on: bool) -> None: ...
    def close(self) -> None: ...


# ----------------------------------------------------------------------------- real backend

class LeRobotBackend:
    """LeRobot 0.7.0 `SO101Follower` (run `lerobot-calibrate` first; see setup/README.md)."""

    def __init__(self, port: str = "/dev/so101_arm", robot_id: str = "so101_sim2real",
                 max_relative_target: float = 5.0):
        self.port, self.robot_id, self.max_rel = port, robot_id, max_relative_target
        self.robot = None

    def connect(self):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        cfg = SO101FollowerConfig(port=self.port, id=self.robot_id, use_degrees=True,
                                  max_relative_target=self.max_rel)
        self.robot = SO101Follower(cfg)
        self.robot.connect(calibrate=False)
        if not self.robot.is_calibrated:
            raise RuntimeError("robot not calibrated: run lerobot-calibrate (setup/README.md)")

    def read_positions(self) -> np.ndarray:
        obs = self.robot.get_observation()
        return np.array([obs[f"{j}.pos"] for j in JOINTS], float)

    def read_status(self) -> dict[str, np.ndarray]:
        bus = self.robot.bus
        load = bus.sync_read("Present_Load", list(JOINTS))          # 0.1 % of max torque, signed
        temp = bus.sync_read("Present_Temperature", list(JOINTS))   # deg C
        return {"load_frac": np.array([load[j] for j in JOINTS], float) / 1000.0,
                "temperature_c": np.array([temp[j] for j in JOINTS], float)}

    def write_positions(self, q: np.ndarray) -> None:
        self.robot.send_action({f"{j}.pos": float(v) for j, v in zip(JOINTS, q)})

    def set_gripper(self, value: float) -> None:
        self.robot.send_action({"gripper.pos": float(value)})

    def set_torque(self, on: bool) -> None:
        (self.robot.bus.enable_torque if on else self.robot.bus.disable_torque)()

    def close(self) -> None:
        if self.robot is not None:
            self.robot.disconnect()                # disables torque (LeRobot default)


# ----------------------------------------------------------------------------- mock backend

class MujocoBackend:
    """Kinematic stand-in for the arm, behaving like position-controlled servos meeting a block.

    `self.q` is the servos' setpoint; it moves toward the goal at `speed_deg_s` in real time.
    Without contact the arm is where the setpoint is. With a `world` (MockWorld), the arm cannot
    go below the surface under the peg: the reported joints are those of the setpoint tip with
    its height clamped to the surface (it still follows the setpoint sideways, i.e. slides),
    while MockWorld turns the setpoint's distance below the surface into force. That is what a
    real position-controlled arm does: it stops at contact, the command keeps going, and the
    servo error becomes force.

    Load is the static torque (gravity + reaction to that force) over the estimated stall torque.
    """

    def __init__(self, kin: Kinematics, q0_deg, speed_deg_s: float = 90.0, world=None):
        self.kin, self.speed, self.world = kin, speed_deg_s, world
        self.q = np.asarray(q0_deg, float).copy()
        self.goal = self.q.copy()
        self.torque = False
        self.t = time.monotonic()
        self.lock = threading.Lock()
        self._kin_world = Kinematics(kin.cfg)          # separate MjData for MockWorld's thread
        self._q_actual = self.q.copy()

    def _update(self):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        if self.torque:
            step = self.speed * dt
            self.q += np.clip(self.goal - self.q, -step, step)

    def connect(self):
        pass

    def read_positions(self) -> np.ndarray:
        with self.lock:
            self._update()
            q_set = self.q.copy()
        if self.world is None:
            return q_set
        tip = self.kin.fk(q_set)
        height, _ = self.world.surface(tip[:2])
        if tip[2] >= height:
            self._q_actual = q_set
        else:                                           # blocked: stay on the surface
            tip[2] = height
            try:
                self._q_actual = self.kin.ik(tip, self._q_actual, iters=50)
            except IKError:
                pass
        return self._q_actual.copy()

    def tip_task_mm(self) -> np.ndarray:
        """For MockWorld (its own thread): FK of the servo setpoint."""
        with self.lock:
            q = self.q.copy()
        return self._kin_world.fk(q)

    def read_status(self) -> dict[str, np.ndarray]:
        q = self.read_positions()
        g, jz, _ = self.kin.arm.statics(np.deg2rad(q))
        fz = self.world.load()[0] if self.world is not None else 0.0
        tau = g - fz * jz
        return {"load_frac": tau / STALL_NM, "temperature_c": np.full(len(JOINTS), 30.0)}

    def write_positions(self, q: np.ndarray) -> None:
        with self.lock:
            self._update()
            self.goal = np.asarray(q, float).copy()

    def set_gripper(self, value: float) -> None:
        pass

    def set_torque(self, on: bool) -> None:
        with self.lock:
            self._update()
            self.torque = on
            if on:
                self.goal = self.q.copy()

    def close(self) -> None:
        self.set_torque(False)


# ----------------------------------------------------------------------------- safe wrapper

class Arm:
    def __init__(self, backend: ArmBackend, kin: Kinematics, joint_map: JointMap | None = None):
        self.backend, self.kin = backend, kin
        self.map = joint_map or JointMap.load()
        cfg = kin.cfg
        self.lo, self.hi = kin.joint_limits_deg()
        self.max_step, self.max_speed, self.rate = cfg.max_step_deg, cfg.max_speed_deg_s, cfg.arm_rate_hz
        self.last_cmd: np.ndarray | None = None

    # -- lifecycle
    def __enter__(self):
        self.backend.connect()
        self.backend.set_torque(True)
        self.last_cmd = self.read_q()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is not None:
                self.hold()
        finally:
            self.backend.set_torque(False)
            self.backend.close()
        return False

    # -- reading
    def read_q(self) -> np.ndarray:
        return self.map.to_sim(self.backend.read_positions())

    def read_status(self) -> dict[str, np.ndarray]:
        return self.backend.read_status()

    def tip_mm(self) -> np.ndarray:
        return self.kin.fk(self.read_q())

    # -- commanding
    def check(self, q) -> np.ndarray:
        q = np.asarray(q, float)
        if q.shape != (len(JOINTS),) or not np.all(np.isfinite(q)):
            raise SafetyError(f"bad joint command {q}")
        bad = (q < self.lo) | (q > self.hi)
        if bad.any():
            names = [j for j, b in zip(JOINTS, bad) if b]
            raise SafetyError(f"joint limit: {names} -> {np.round(q[bad], 1)} deg")
        return q

    def command(self, q_goal) -> np.ndarray:
        """One step toward q_goal, at most max_step_deg per joint from the last command."""
        q_goal = self.check(q_goal)
        base = self.last_cmd if self.last_cmd is not None else self.read_q()
        q = base + np.clip(q_goal - base, -self.max_step, self.max_step)
        self.backend.write_positions(self.map.to_real(q))
        self.last_cmd = q
        return q

    def move_to(self, q_goal, speed_deg_s: float | None = None, tol_deg: float = 0.5, timeout: float = 10.0):
        """Blocking move at <= speed (and <= max_step per tick). Returns the measured joints."""
        q_goal = self.check(q_goal)
        speed = min(speed_deg_s or self.max_speed, self.max_speed)
        step = min(speed / self.rate, self.max_step)
        t_end = time.monotonic() + timeout
        base = self.last_cmd if self.last_cmd is not None else self.read_q()
        while True:
            delta = q_goal - base
            base = base + np.clip(delta, -step, step)
            self.backend.write_positions(self.map.to_real(base))
            self.last_cmd = base
            time.sleep(1.0 / self.rate)
            q = self.read_q()
            if np.all(np.abs(q_goal - q) < tol_deg) and np.allclose(base, q_goal):
                return q
            if time.monotonic() > t_end:
                raise SafetyError(f"move_to timed out; error {np.round(q_goal - q, 2)} deg")

    def hold(self):
        """Command the measured position (stop where we are)."""
        q = self.read_q()
        self.backend.write_positions(self.map.to_real(q))
        self.last_cmd = q

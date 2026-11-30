"""PC side of the load-cell base: serial frames -> four forces -> Fz and centre of pressure.

Geometry comes from print/sensor_layout.json: the load point of each bar, in mm, in the rig
frame (origin on the hole axis at the top of the upper plate, z up). Forces are positive in
compression (a mass on the plate reads positive after CAL).

    sensor = ForceSensor.open("/dev/loadcell")        # or ForceSensor(MockLoadCellDevice(...))
    sensor.start(); sensor.tare()
    s = sensor.latest()                               # ForceSample: forces, fz, cop
    window = sensor.window(0.5)                       # last 0.5 s, oldest first
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from real.loadcell_protocol import NUM_CELLS, DataFrame, FrameParser, encode_data, encode_text

ROOT = Path(__file__).resolve().parents[1]
LAYOUT_JSON = ROOT / "print" / "sensor_layout.json"
GRAVITY = 9.80665


# ----------------------------------------------------------------------------- geometry

def load_points(path: Path = LAYOUT_JSON) -> np.ndarray:
    """(4, 2) load points in metres, rig frame, ordered by cell index S0..S3."""
    cells = sorted(json.loads(Path(path).read_text())["cells"], key=lambda c: c["index"])
    return np.array([c["load_point"] for c in cells], dtype=float) * 1e-3


def fz_cop(forces, points: np.ndarray, min_fz: float = 0.2) -> tuple[float, float, float]:
    """Total vertical force and centre of pressure. CoP is nan when |Fz| < min_fz."""
    f = np.asarray(forces, dtype=float)
    fz = float(f.sum())
    if abs(fz) < min_fz:
        return fz, float("nan"), float("nan")
    cop = f @ points / fz
    return fz, float(cop[0]), float(cop[1])


def cells_from_load(fz: float, x: float, y: float, points: np.ndarray) -> np.ndarray:
    """Forces on the four bars for a vertical load fz at (x, y).

    Three equations (sum, two moments) for four unknowns: the minimum-norm solution is the
    physical one for a rigid plate on four equally stiff supports. Used by the mock and the sim.
    """
    return cells_from_wrench(fz, x, y, 0.0, 0.0, 0.0, points)


def cells_from_wrench(fz: float, x: float, y: float, fx: float, fy: float, h: float,
                      points: np.ndarray) -> np.ndarray:
    """Forces on the four bars for a contact force applied at (x, y) and height h (m) above the
    plane of the load cells. The peg pushes ON the block with (fx, fy, -fz): fz > 0 is downward.

    The bars only measure vertical force, so a horizontal force acts on them through its moment.
    Moment balance about the y axis through the origin of the cell plane, with upward bar
    reactions N_i at (x_i, y_i, 0):
        applied force at r = (x, y, h):    M_y = r_z F_x - r_x F_z = h fx - x (-fz) = h fx + x fz
        reactions:                         M_y = sum(0 * 0 - x_i N_i) = -sum(x_i N_i)
        equilibrium (sum = 0)          =>  sum(x_i N_i) = x fz + h fx
    and likewise about x: sum(y_i N_i) = y fz + h fy; sum(N_i) = fz. So the measured centre of
    pressure is
        CoP = (x, y) + h (fx, fy) / fz,
    i.e. a horizontal force shifts it by h * (horizontal / vertical). On a 45 deg chamfer that is
    a shift of about h (~44 mm here) outward; friction mu*fz while sliding shifts it by mu*h along
    the motion. Minimum-norm split over the four bars as in cells_from_load.
    """
    A = np.vstack([np.ones(len(points)), points[:, 0], points[:, 1]])
    return np.linalg.pinv(A) @ np.array([fz, x * fz + h * fx, y * fz + h * fy])


# ----------------------------------------------------------------------------- samples

@dataclass
class Calibration:
    offset: np.ndarray = field(default_factory=lambda: np.zeros(NUM_CELLS))
    counts_per_newton: np.ndarray = field(default_factory=lambda: np.ones(NUM_CELLS))

    @classmethod
    def from_reply(cls, reply: str) -> "Calibration":
        d = json.loads(reply[reply.index("{"):])
        return cls(np.array(d["offset"], float), np.array(d["counts_per_newton"], float))

    def to_newton(self, raw) -> np.ndarray:
        return (np.asarray(raw, float) - self.offset) / self.counts_per_newton


@dataclass(frozen=True)
class ForceSample:
    t: float                    # host time (time.monotonic) when the frame arrived
    seq: int
    t_us: tuple[int, ...]       # device time of each cell's sample
    raw: tuple[int, ...]
    forces: np.ndarray          # N, per cell
    fz: float                   # N, sum
    cop: tuple[float, float]    # m, rig frame; nan when unloaded

    @property
    def skew_ms(self) -> float:
        """Spread of the four cells' sample times within this frame. micros() wraps every
        ~71.6 min, so differences are taken modulo 2^32 (as signed 32-bit) relative to cell 0."""
        t = np.array(self.t_us, dtype=np.int64)
        d = (t - t[0] + 2**31) % 2**32 - 2**31
        return float((d.max() - d.min()) / 1e3)


# ----------------------------------------------------------------------------- reader

class ForceSensor:
    """Reads frames in a background thread and keeps the last `history_s` seconds."""

    def __init__(self, transport, points: np.ndarray | None = None, history_s: float = 5.0,
                 clock: Callable[[], float] = time.monotonic):
        self.transport = transport
        self.points = load_points() if points is None else points
        self.clock = clock
        self.cal = Calibration()
        self.parser = FrameParser()
        self.buffer: deque[ForceSample] = deque(maxlen=int(history_s * 200))
        self.replies: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self.dropped = 0
        self._last_seq: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @classmethod
    def open(cls, port: str = "/dev/loadcell", **kw) -> "ForceSensor":
        import serial  # pyserial
        return cls(serial.Serial(port, 921600, timeout=0.02), **kw)

    # -- background thread
    def _run(self):
        while not self._stop.is_set():
            data = self.transport.read(512)
            if not data:
                continue
            for item in self.parser.feed(data):
                if isinstance(item, str):
                    self.replies.put(item)
                else:
                    self._add(item)

    def _add(self, frame: DataFrame):
        if self._last_seq is not None and frame.seq != (self._last_seq + 1) & 0xFFFFFFFF:
            self.dropped += (frame.seq - self._last_seq - 1) & 0xFFFFFFFF
        self._last_seq = frame.seq
        forces = self.cal.to_newton(frame.raw)
        fz, cx, cy = fz_cop(forces, self.points)
        with self.lock:
            self.buffer.append(ForceSample(self.clock(), frame.seq, frame.t_us, frame.raw, forces, fz, (cx, cy)))

    # -- commands
    def command(self, cmd: str, timeout: float = 30.0) -> str:
        while not self.replies.empty():
            self.replies.get_nowait()
        self.transport.write((cmd + "\n").encode("ascii"))
        try:
            reply = self.replies.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"no reply to {cmd!r}") from None
        if reply.startswith("ERR"):
            raise RuntimeError(reply)
        return reply

    def refresh_calibration(self):
        self.cal = Calibration.from_reply(self.command("GET"))

    def start(self):
        self.refresh_calibration()
        self.command("START")

    def stop(self):
        self.command("STOP")

    def tare(self):
        """Zero all cells with nothing touching the plate (takes ~2 s at 80 Hz)."""
        self.cal = Calibration.from_reply(self.command("TARE"))

    def calibrate_cell(self, cell: int, grams: float):
        self.cal = Calibration.from_reply(self.command(f"CAL {cell} {grams}"))

    def info(self) -> dict:
        reply = self.command("INFO")
        return json.loads(reply[reply.index("{"):])

    # -- data
    def latest(self) -> ForceSample | None:
        with self.lock:
            return self.buffer[-1] if self.buffer else None

    def window(self, seconds: float) -> list[ForceSample]:
        with self.lock:
            if not self.buffer:
                return []
            t0 = self.buffer[-1].t - seconds
            return [s for s in self.buffer if s.t >= t0]

    def wait_for_samples(self, n: int = 1, timeout: float = 2.0) -> bool:
        target = (self._last_seq or 0) + n
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            if self._last_seq is not None and self._last_seq >= target:
                return True
            time.sleep(0.005)
        return False

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        close = getattr(self.transport, "close", None)
        if close:
            close()


# ----------------------------------------------------------------------------- mock device

class MockLoadCellDevice:
    """Behaves like the firmware on the other end of a serial port, without hardware.

    `load_fn(t) -> (fz_newton, x_m, y_m)` gives the true vertical load and where it acts, in the
    rig frame. Each cell samples on its own clock (rate +/- 1 %, random phase) like real HX711s,
    so frames have the same timing skew; counts get Gaussian noise.
    """

    def __init__(self, load_fn: Callable[[float], tuple[float, float, float]] | None = None,
                 points: np.ndarray | None = None, rate_hz: float = 80.0, noise_counts: float = 60.0,
                 counts_per_newton=(42000, -41000, 43500, 40500), offset=(8200, -3100, 15000, 600),
                 seed: int = 0, clock: Callable[[], float] = time.monotonic):
        self.load_fn = load_fn or (lambda t: (0.0, 0.0, 0.0))
        self.points = load_points() if points is None else points
        self.rng = np.random.default_rng(seed)
        self.k = np.array(counts_per_newton, float)
        self.off = np.array(offset, float)
        self.noise = noise_counts
        self.clock = clock
        self.periods = 1.0 / (rate_hz * (1 + self.rng.uniform(-0.01, 0.01, NUM_CELLS)))
        self.t0 = clock()
        self.next_t = self.t0 + self.rng.uniform(0, 1, NUM_CELLS) * self.periods
        self.cal_offset = np.zeros(NUM_CELLS, dtype=np.int64)
        self.cal_k = np.ones(NUM_CELLS)
        self.streaming = False
        self.seq = 0
        self.out = bytearray()
        self.lock = threading.Lock()
        self._fresh = np.zeros(NUM_CELLS, bool)
        self._last_raw = np.zeros(NUM_CELLS, dtype=np.int64)
        self._last_t = np.zeros(NUM_CELLS)
        self.paused = False             # True: the "device" stops converting (a dead HX711 / hung MCU)

    # -- simulated conversions
    def _sample(self, i: int, t: float) -> int:
        load = self.load_fn(t - self.t0)
        if len(load) == 6:              # (fz, x, y, fx, fy, h): includes horizontal contact force
            f = cells_from_wrench(*load, self.points)[i]
        else:
            f = cells_from_load(*load, self.points)[i]
        return int(round(self.off[i] + self.k[i] * f + self.rng.normal(0, self.noise)))

    def _advance(self):
        now = self.clock()
        if self.paused:
            self.next_t = np.maximum(self.next_t, now)
            return
        while True:
            i = int(np.argmin(self.next_t))
            t = self.next_t[i]
            if t > now:
                return
            self._last_raw[i] = self._sample(i, t)
            self._last_t[i] = t
            self._fresh[i] = True
            self.next_t[i] += self.periods[i]
            if self._fresh.all():
                if self.streaming:
                    t_us = ((self._last_t - self.t0) * 1e6).astype(np.int64)
                    self.out += encode_data(self.seq, t_us, self._last_raw)
                    self.seq += 1
                self._fresh[:] = False

    def _average(self, n: int) -> np.ndarray:
        t = self.clock() - self.t0
        return np.array([np.mean([self._sample(i, self.t0 + t) for _ in range(n)]) for i in range(NUM_CELLS)])

    def _cal_json(self) -> str:
        return json.dumps({"fw": "mock", "offset": self.cal_offset.tolist(),
                           "counts_per_newton": [round(float(k), 3) for k in self.cal_k]})

    def _handle(self, line: str):
        parts = line.strip().split()
        if not parts:
            return
        cmd = parts[0].upper()
        if cmd == "START":
            self.streaming, reply = True, "OK START"
        elif cmd == "STOP":
            self.streaming, reply = False, "OK STOP"
        elif cmd == "TARE":
            self.cal_offset = np.round(self._average(160)).astype(np.int64)
            reply = "OK TARE " + self._cal_json()
        elif cmd == "CAL" and len(parts) == 3:
            cell, grams = int(parts[1]), float(parts[2])
            # single-cell CAL: the mass hangs on this bar alone (before the upper plate is fitted)
            n = grams * 1e-3 * GRAVITY
            self.cal_k[cell] = (self.off[cell] + self.k[cell] * n - self.cal_offset[cell]) / n
            reply = "OK CAL " + self._cal_json()
        elif cmd == "GET":
            reply = "OK GET " + self._cal_json()
        elif cmd == "RESET_CAL":
            self.cal_offset[:] = 0
            self.cal_k[:] = 1.0
            reply = "OK RESET_CAL " + self._cal_json()
        elif cmd == "INFO":
            reply = "OK INFO " + json.dumps({"fw": "mock", "streaming": self.streaming,
                                             "cells": [{"rate_hz": round(1 / p, 1), "stale": False} for p in self.periods]})
        else:
            reply = f"ERR unknown command: {cmd}"
        self.out += encode_text(reply)

    # -- serial-port interface
    def write(self, data: bytes) -> int:
        with self.lock:
            for line in data.decode("ascii").splitlines():
                self._handle(line)
        return len(data)

    def read(self, n: int = 1) -> bytes:
        deadline = time.monotonic() + 0.02
        while True:
            with self.lock:
                self._advance()
                if self.out:
                    chunk = bytes(self.out[:n])
                    del self.out[:n]
                    return chunk
            if time.monotonic() >= deadline:
                return b""
            time.sleep(0.002)

    def close(self):
        pass

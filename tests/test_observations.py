import numpy as np

from common.config import Config
from common.observations import FEATURES, FrameInput, ObservationBuilder


def _frame(fz=0.0, cop=(np.nan, np.nan), z=10.0, action=None):
    return FrameInput(fz, cop, np.array([0.5, -0.5, z]), np.zeros(5), action, 1.0)


def test_shape_and_mask():
    cfg = Config.load()
    b = ObservationBuilder(cfg)
    assert cfg.history_frames == 11 and b.size == 11 * (len(FEATURES) + 1)
    for z in (10, 9, 8):
        b.add(_frame(z=z))
    obs = b.observation().reshape(11, -1)
    assert obs[:, -1].tolist() == [0] * 8 + [1] * 3          # oldest rows empty, newest last
    assert np.isclose(obs[-1, FEATURES.index("vz")], -1 * cfg.obs_hz / 10)


def test_current_mode_keeps_only_newest():
    b = ObservationBuilder(Config.load(), mode="current")
    for z in (10, 9, 8):
        b.add(_frame(z=z))
    obs = b.observation().reshape(11, -1)
    assert obs[:, -1].tolist() == [0] * 10 + [1]


def test_cop_only_counts_in_contact():
    cfg = Config.load()
    b = ObservationBuilder(cfg)
    f0 = b.frame(_frame(fz=0.1, cop=(10.0, 0.0)))
    f1 = b.frame(_frame(fz=3.0, cop=(10.0, -4.0), action=3))
    i = FEATURES.index("cop_x")
    assert f0[i] == 0 and np.isclose(f1[i], 0.5) and np.isclose(f1[i + 1], -0.2)
    assert f1[FEATURES.index("act_realign")] == 1 and f1[FEATURES.index("contact")] == 1

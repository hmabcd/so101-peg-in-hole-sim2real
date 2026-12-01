"""USER: acceptance tests for common/primitives.py (skipped until it is implemented)."""
import numpy as np
import pytest

from common.config import Config
from common.primitives import CONTINUE, HOLD, REALIGN, WITHDRAW, ControlState, Primitives

NAN = (float("nan"), float("nan"))


def _state(tip, commanded=None, fz=0.0, cop=NAN, cop_static=None):
    """cop_static defaults to cop: a peg pressed straight down is not sliding."""
    tip = np.asarray(tip, float)
    return ControlState(tip, tip.copy() if commanded is None else np.asarray(commanded, float), fz, cop,
                        cop if cop_static is None else cop_static)


@pytest.fixture
def prim():
    p = Primitives(Config.load())
    try:
        p.target(HOLD, _state([0, 0, 5]))
    except NotImplementedError:
        pytest.skip("common/primitives.py not implemented yet (user)")
    p.reset()
    return p


def test_continue_steps_down_and_stops_at_target(prim):
    c = prim.cfg
    assert np.allclose(prim.target(CONTINUE, _state([0.3, -0.2, -5])), [0.3, -0.2, -5 - c.continue_step_mm])
    assert np.isclose(prim.target(CONTINUE, _state([0, 0, -c.target_depth_mm + 0.4]))[2], -c.target_depth_mm)
    assert np.isclose(prim.target(CONTINUE, _state([0, 0, -c.target_depth_mm]))[2], -c.target_depth_mm)


def test_withdraw_steps_up_and_stops_at_approach(prim):
    c = prim.cfg
    assert np.allclose(prim.target(WITHDRAW, _state([1, 1, -10])), [1, 1, -10 + c.withdraw_step_mm])
    assert np.isclose(prim.target(WITHDRAW, _state([0, 0, c.approach_height_mm - 0.5]))[2], c.approach_height_mm)


def test_hold_latches_measured_tip(prim):
    first = prim.target(HOLD, _state([0.2, 0.1, -3.0], commanded=[0, 0, -4.0]))
    assert np.allclose(first, [0.2, 0.1, -3.0])
    again = prim.target(HOLD, _state([0.5, 0.4, -3.3], commanded=first))
    assert np.allclose(again, first)


def test_realign_moves_against_cop(prim):
    c = prim.cfg
    out = prim.target(REALIGN, _state([1.0, 0.0, 0.5], fz=2.0, cop=(6.0, 0.0)))
    assert np.allclose(out, [1.0 - c.realign_step_mm, 0.0, 0.5], atol=1e-6)
    prim.reset()           # a separate case: in the same trial this reversal would halve the step
    out = prim.target(REALIGN, _state([0.0, 0.0, 0.5], fz=2.0, cop=(-3.0, 4.0)))
    assert np.allclose(out[:2], np.array([3.0, -4.0]) / 5.0 * c.realign_step_mm, atol=1e-6)


def test_realign_uses_static_cop_direction_only(prim):
    """While sliding, friction can flip the instantaneous CoP; REALIGN must follow the static one,
    and only its direction (on the chamfer it is ~44 mm too far out)."""
    c = prim.cfg
    out = prim.target(REALIGN, _state([1.0, 0.0, 0.5], fz=2.0, cop=(-4.0, 0.0), cop_static=(57.0, 0.0)))
    assert np.allclose(out, [1.0 - c.realign_step_mm, 0.0, 0.5], atol=1e-6)
    prim.reset()
    out = prim.target(REALIGN, _state([0.0, 0.0, 0.5], fz=2.0, cop=(6.0, 0.0), cop_static=NAN))
    assert np.linalg.norm(out[:2]) <= c.spiral_max_radius_mm + 1e-9    # no static CoP -> spiral
    assert not np.allclose(out[:2], [-c.realign_step_mm, 0.0])         # did not trust the sliding CoP


def test_realign_spirals_without_force(prim):
    c = prim.cfg
    pts = [prim.target(REALIGN, _state([0, 0, 1.0])) for _ in range(6)]
    lateral = np.array([p[:2] for p in pts])
    assert np.all(np.linalg.norm(lateral, axis=1) <= c.spiral_max_radius_mm + 1e-9)
    assert len({tuple(np.round(p, 6)) for p in lateral}) > 3          # it actually searches
    assert all(np.isclose(p[2], 1.0) for p in pts)


def test_realign_below_mouth_is_hold(prim):
    s = _state([0.4, 0.0, -5.0], fz=2.0, cop=(5.0, 0.0))
    assert np.allclose(prim.target(REALIGN, s), s.tip_mm)


def test_workspace_clip(prim):
    c = prim.cfg
    out = prim.target(REALIGN, _state([c.workspace_radius_mm - 0.2, 0, 1.0], fz=2.0, cop=(-5.0, 0.0)))
    assert np.linalg.norm(out[:2]) <= c.workspace_radius_mm + 1e-9


def test_realign_halves_step_when_cop_direction_flips(prim):
    """A fixed step overshoots a capture window smaller than itself forever (mock D20.5: 0.72 <->
    0.28 mm around a 0.25 mm window, docs/baseline_mock.md). Each reversal of the CoP direction
    means the last step crossed the hole axis: halve the step, down to realign_min_step_mm."""
    c = prim.cfg
    full = c.realign_step_mm
    out = prim.target(REALIGN, _state([0.7, 0.0, 0.5], fz=2.0, cop=(30.0, 0.0)))
    assert np.allclose(out[:2], [0.7 - full, 0.0])
    out = prim.target(REALIGN, _state([-0.3, 0.0, 0.5], fz=2.0, cop=(-30.0, 0.0)))      # crossed
    assert np.allclose(out[:2], [-0.3 + full / 2, 0.0])
    # CONTINUE / WITHDRAW in between (the scripted policy's press-and-back-off cycle) keep the step
    prim.target(CONTINUE, _state([0.2, 0.0, 0.5]))
    prim.target(WITHDRAW, _state([0.2, 0.0, -0.5]))
    out = prim.target(REALIGN, _state([0.2, 0.0, 0.5], fz=2.0, cop=(30.0, 0.0)))        # crossed again
    assert np.allclose(out[:2], [0.2 - full / 4, 0.0])
    out = prim.target(REALIGN, _state([0.2, 0.0, 0.5], fz=2.0, cop=(30.0, 0.0)))        # same side
    assert np.allclose(out[:2], [0.2 - full / 4, 0.0])
    for k in range(12):                                                                  # keeps flipping
        out = prim.target(REALIGN, _state([0.0, 0.0, 0.5], fz=2.0, cop=((-1) ** (k + 1) * 30.0, 0.0)))
    assert np.isclose(np.linalg.norm(out[:2]), c.realign_min_step_mm)
    prim.reset()
    out = prim.target(REALIGN, _state([0.0, 0.0, 0.5], fz=2.0, cop=(30.0, 0.0)))
    assert np.allclose(out[:2], [-full, 0.0])                                             # new trial

"""real/measure_stiffness.py: the fit, a full press cycle on the mock, and the write-back to config."""
from types import SimpleNamespace

import numpy as np
import pytest

from common.config import Config, hole_overrides
from real.measure_stiffness import check_press_point, fit_line, press_cycle, summarise, write_config
from real.run_trial import build_rig


def test_fit_recovers_slope_despite_dead_zone_and_noise():
    rng = np.random.default_rng(0)
    z = np.arange(2.0, -3.0, -0.2)
    k, z0 = 3.0, 0.4
    press = z0 - z
    fz = np.where(press > 0.3, k * press, 0.0)        # 0.3 mm of backlash before force builds
    fz += rng.normal(0.0, 0.03, fz.size)              # HX711-like noise
    f = fit_line(z, fz, 0.5, 4.0)
    assert abs(f["k_n_per_mm"] - k) < 0.1 and abs(f["z0_mm"] - z0) < 0.05 and f["r2"] > 0.99
    assert fit_line(z[:3], fz[:3], 0.5, 4.0) is None
    assert fit_line(np.zeros(6), np.linspace(1, 3, 6), 0.5, 4.0)["k_n_per_mm"] == float("inf")


def test_press_point_must_be_on_the_flat_top_face():
    cfg = Config.load(overrides=hole_overrides("D24-easy"))
    check_press_point(cfg, (12.0, 0.0))
    for bad in [(5.0, 0.0), (0.0, 8.5), (18.0, 0.0)]:       # chamfer, chamfer, over the block edge
        with pytest.raises(SystemExit):
            check_press_point(cfg, bad)


def test_press_cycle_on_mock_recovers_configured_stiffness():
    """The mock's contact stiffness comes from config; one load/unload cycle must measure it back,
    find the top face at z = 0, and stop near max_fz_n."""
    cfg = Config.load(overrides={**hole_overrides("D24-easy"), "contact_stiffness_n_per_mm": 3.5,
                                 "max_speed_deg_s": 120.0, "park_speed_deg_s": 120.0})
    args = SimpleNamespace(step_mm=0.25, start_mm=1.5, settle_s=0.1, avg_s=0.05, contact_n=0.3,
                           max_fz_n=4.0, max_press_mm=5.0, max_travel_mm=8.0)
    rig = build_rig(cfg, "mock", "", "")
    try:
        rig.sensor.start()
        with rig.arm:
            pts = press_cycle(rig, cfg, (12.0, 0.0), args, 0)
            z_after = rig.arm.tip_mm()[2]
    finally:
        rig.close()
    r = summarise(pts, cfg, args)
    assert r["ok"] and abs(r["k_n_per_mm"] - 3.5) < 0.2 and abs(r["z0_mm"]) < 0.3, r
    # the kinematic mock's joints stop dead at the surface: no compliance outside the "servo loop"
    assert r["k_fk_n_per_mm"] == "inf" or r["k_fk_n_per_mm"] > 20 * r["k_n_per_mm"]
    assert {p["branch"] for p in pts} == {"load", "unload"}
    assert max(p["fz"] for p in pts) < args.max_fz_n + 3.5 * args.step_mm + 0.3
    assert abs(z_after - cfg.approach_height_mm) < 1.0


def test_write_config_feeds_the_mock(tmp_path):
    path = tmp_path / "default.json"
    path.write_text('{"hole_diameter_mm": 24.0}')
    write_config({"ok": True, "k_n_per_mm": 4.2, "k_std": 0.1, "z0_mm": 0.3, "fits": []},
                 {"date": "2026-12-20", "backend": "real"}, path)
    cfg = Config.load(path)
    assert cfg.contact_stiffness_n_per_mm == 4.2 and cfg.hole_diameter_mm == 24.0
    assert cfg.extra["contact_stiffness"]["z0_mm"] == 0.3 and "fits" not in cfg.extra["contact_stiffness"]
    from real.mock_world import MockWorld
    assert MockWorld(cfg, lambda: np.zeros(3)).k == 4.2

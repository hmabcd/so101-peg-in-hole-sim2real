"""Force-sense tests that need no hardware."""
import time

import numpy as np

from real.forcesense import ForceSensor, MockLoadCellDevice, cells_from_load, fz_cop, load_points
from real.loadcell_protocol import FrameParser, crc16_ccitt, encode_data, encode_text


def test_crc_reference_vector():
    assert crc16_ccitt(b"123456789") == 0x29B1          # CRC-16/CCITT-FALSE check value


def test_parser_roundtrip_and_resync():
    p = FrameParser()
    data = b"\x00garbage\xA5" + encode_data(7, [1, 2, 3, 4], [-5, 6, -7, 8]) + encode_text("OK GET {}")
    bad = bytearray(encode_data(8, [0] * 4, [0] * 4)); bad[-1] ^= 0xFF
    out = p.feed(data[:10]) + p.feed(data[10:] + bytes(bad))
    assert out[0].seq == 7 and out[0].raw == (-5, 6, -7, 8) and out[1] == "OK GET {}"
    assert len(out) == 2 and p.crc_errors == 1


def test_cop_of_known_point_load():
    pts = load_points()
    for fz, x, y in [(5.0, 0.0, 0.0), (3.0, 0.012, -0.008), (8.0, -0.03, 0.02)]:
        f = cells_from_load(fz, x, y, pts)
        got = fz_cop(f, pts)
        assert np.allclose(got, (fz, x, y), atol=1e-9)
    assert np.isnan(fz_cop(np.zeros(4), pts)[1])


def test_mock_device_end_to_end():
    truth = (4.0, 0.010, -0.005)                                    # 4 N at (10, -5) mm
    t_on = [None]
    dev = MockLoadCellDevice(load_fn=lambda t: truth if t_on[0] and t >= t_on[0] else (0.0, 0.0, 0.0))
    s = ForceSensor(dev)
    try:
        s.tare()
        for cell in range(4):
            s.calibrate_cell(cell, 500)
        s.start()
        t_on[0] = time.monotonic() - dev.t0
        time.sleep(0.4)
        w = s.window(0.2)
        assert len(w) >= 12                                         # ~80 Hz
        fz = np.mean([x.fz for x in w]); cop = np.nanmean([x.cop for x in w], axis=0)
        assert abs(fz - truth[0]) < 0.05
        assert np.allclose(cop, truth[1:], atol=1e-3)
        assert max(x.skew_ms for x in w) < 12.6                     # cells are not synchronised
        assert s.dropped == 0
    finally:
        s.close()


def test_skew_survives_micros_wraparound():
    from real.forcesense import ForceSample
    t = (2**32 - 1000, 500, 2**32 - 100, 2000)          # cells sampled across the 32-bit wrap
    s = ForceSample(0.0, 0, t, (0, 0, 0, 0), np.zeros(4), 0.0, (np.nan, np.nan))
    assert np.isclose(s.skew_ms, 3.0)

"""Frames exchanged with firmware/loadcell_esp32 (see its README for the byte layout).

    0xA5 0x5A | type u8 | len u16 | payload | crc u16      (little-endian)

crc = CRC-16/CCITT-FALSE over type, len and payload.
DATA (0x01): seq u32, then 4 x (t_us u32, raw i32).   TEXT (0x02): ASCII.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

SYNC = b"\xA5\x5A"
TYPE_DATA, TYPE_TEXT = 0x01, 0x02
NUM_CELLS = 4
_DATA = struct.Struct("<I" + "Ii" * NUM_CELLS)
MAX_PAYLOAD = 1024


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def encode_frame(ftype: int, payload: bytes) -> bytes:
    body = struct.pack("<BH", ftype, len(payload)) + payload
    return SYNC + body + struct.pack("<H", crc16_ccitt(body))


@dataclass(frozen=True)
class DataFrame:
    seq: int
    t_us: tuple[int, ...]     # device time of each cell's sample (wraps every ~71.6 min)
    raw: tuple[int, ...]      # signed 24-bit counts


def encode_data(seq: int, t_us, raw) -> bytes:
    flat = [v for pair in zip((int(t) & 0xFFFFFFFF for t in t_us), (int(r) for r in raw)) for v in pair]
    return encode_frame(TYPE_DATA, _DATA.pack(seq & 0xFFFFFFFF, *flat))


def encode_text(text: str) -> bytes:
    return encode_frame(TYPE_TEXT, text.encode("ascii"))


class FrameParser:
    """Incremental parser: feed() bytes, get complete frames back. Resyncs after garbage."""

    def __init__(self):
        self.buf = bytearray()
        self.crc_errors = 0

    def feed(self, data: bytes) -> list[DataFrame | str]:
        self.buf.extend(data)
        out: list[DataFrame | str] = []
        while True:
            start = self.buf.find(SYNC)
            if start < 0:
                del self.buf[:-1]          # keep a possible first sync byte
                return out
            if start:
                del self.buf[:start]
            if len(self.buf) < 5:
                return out
            ftype, length = struct.unpack_from("<BH", self.buf, 2)
            if length > MAX_PAYLOAD:
                del self.buf[:2]
                continue
            total = 2 + 3 + length + 2
            if len(self.buf) < total:
                return out
            body = bytes(self.buf[2:5 + length])
            (crc,) = struct.unpack_from("<H", self.buf, 5 + length)
            if crc != crc16_ccitt(body):
                self.crc_errors += 1
                del self.buf[:2]
                continue
            payload = body[3:]
            del self.buf[:total]
            if ftype == TYPE_DATA and len(payload) == _DATA.size:
                vals = _DATA.unpack(payload)
                out.append(DataFrame(seq=vals[0], t_us=tuple(vals[1::2]), raw=tuple(vals[2::2])))
            elif ftype == TYPE_TEXT:
                out.append(payload.decode("ascii", errors="replace"))

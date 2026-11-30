#pragma once
// Framing shared with real/loadcell_protocol.py. Little-endian throughout.
//
//   0xA5 0x5A | type u8 | len u16 | payload[len] | crc u16
//
// crc = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over type, len and payload.
// type 0x01 DATA: seq u32, then for each of the 4 cells: t_us u32, raw i32  (36 bytes)
// type 0x02 TEXT: ASCII reply to a command (no terminator)
#include <Arduino.h>

constexpr uint8_t SYNC0 = 0xA5, SYNC1 = 0x5A;
constexpr uint8_t TYPE_DATA = 0x01, TYPE_TEXT = 0x02;

inline uint16_t crc16_ccitt(const uint8_t* data, size_t n, uint16_t crc = 0xFFFF) {
  for (size_t i = 0; i < n; ++i) {
    crc ^= static_cast<uint16_t>(data[i]) << 8;
    for (int b = 0; b < 8; ++b) crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : (crc << 1);
  }
  return crc;
}

inline void send_frame(uint8_t type, const uint8_t* payload, uint16_t len) {
  uint8_t head[5] = {SYNC0, SYNC1, type, static_cast<uint8_t>(len & 0xFF), static_cast<uint8_t>(len >> 8)};
  uint16_t crc = crc16_ccitt(head + 2, 3);
  crc = crc16_ccitt(payload, len, crc);
  uint8_t tail[2] = {static_cast<uint8_t>(crc & 0xFF), static_cast<uint8_t>(crc >> 8)};
  Serial.write(head, sizeof(head));
  Serial.write(payload, len);
  Serial.write(tail, sizeof(tail));
}

inline void send_text(const String& s) {
  send_frame(TYPE_TEXT, reinterpret_cast<const uint8_t*>(s.c_str()), static_cast<uint16_t>(s.length()));
}

inline void put_u32(uint8_t* p, uint32_t v) {
  p[0] = v & 0xFF; p[1] = (v >> 8) & 0xFF; p[2] = (v >> 16) & 0xFF; p[3] = (v >> 24) & 0xFF;
}

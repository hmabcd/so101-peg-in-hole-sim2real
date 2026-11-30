#pragma once
// Minimal HX711 driver: channel A, gain 128. No library, so the timing is visible.
//
// Datasheet timing: DOUT goes low when a conversion is ready. Each SCK pulse shifts out
// one bit, MSB first (24 bits, two's complement). A 25th pulse selects channel A / gain
// 128 for the next conversion. SCK must not stay high for more than 60 us, or the chip
// powers down, so the read runs inside a critical section (about 50 us).
#include <Arduino.h>

class HX711 {
 public:
  HX711(uint8_t dout, uint8_t sck) : dout_(dout), sck_(sck) {}

  void begin() {
    pinMode(sck_, OUTPUT);
    digitalWrite(sck_, LOW);
    pinMode(dout_, INPUT);
  }

  // True when a new conversion can be read.
  bool ready() const { return digitalRead(dout_) == LOW; }

  // Call only after ready() returned true. Returns the signed 24-bit result.
  int32_t read() {
    uint32_t v = 0;
    portENTER_CRITICAL(&mux_);
    for (int i = 0; i < 24; ++i) {
      digitalWrite(sck_, HIGH);
      delayMicroseconds(1);
      v = (v << 1) | (digitalRead(dout_) ? 1u : 0u);
      digitalWrite(sck_, LOW);
      delayMicroseconds(1);
    }
    digitalWrite(sck_, HIGH);  // 25th pulse: channel A, gain 128
    delayMicroseconds(1);
    digitalWrite(sck_, LOW);
    portEXIT_CRITICAL(&mux_);
    if (v & 0x800000u) v |= 0xFF000000u;  // sign-extend
    return static_cast<int32_t>(v);
  }

 private:
  uint8_t dout_, sck_;
  static portMUX_TYPE mux_;
};

portMUX_TYPE HX711::mux_ = portMUX_INITIALIZER_UNLOCKED;

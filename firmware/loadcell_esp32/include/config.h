#pragma once
#include <stdint.h>

// Firmware version, reported by INFO and GET.
#define FW_VERSION "loadcell_esp32 1.0"

// Four HX711 boards, one DOUT and one SCK each (clocks are not shared).
// Cell numbering S0..S3 matches print/sensor_layout.json ("cells[i].index").
// ESP32-S3-DevKitC-1: avoid strapping pins 0/3/45/46, USB 19/20, flash/PSRAM 26-37
// and the RGB LED (38 or 48).
constexpr uint8_t NUM_CELLS = 4;
constexpr uint8_t PIN_DOUT[NUM_CELLS] = {4, 6, 15, 17};
constexpr uint8_t PIN_SCK[NUM_CELLS] = {5, 7, 16, 18};

// Samples averaged for TARE and CAL. At 80 Hz this is 2 s; at 10 Hz, 16 s.
constexpr uint16_t AVERAGE_SAMPLES = 160;

// A channel that has not produced a sample for this long is reported as stale (INFO).
constexpr uint32_t STALE_US = 500000;

// Standard gravity, used to turn a calibration mass in grams into newtons.
constexpr float GRAVITY = 9.80665f;

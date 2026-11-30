// Four HX711 load cells -> USB serial, with per-cell timestamps.
//
// The four HX711 run on their own oscillators, so their conversions are not
// synchronised. The loop polls every cell, reads it as soon as DOUT goes low and
// stamps it with micros(). A DATA frame is sent once every cell has produced a new
// sample since the previous frame, so the frame rate equals the slowest cell's rate
// (about 80 Hz with RATE high, 10 Hz with RATE low).
//
// The firmware sends raw counts. Calibration (offset, counts per newton) is kept in
// NVS and read by the PC with GET; the PC converts counts to newtons, so logs keep raw data.
//
// Commands (ASCII line, '\n'-terminated), each answered with a TEXT frame:
//   START | STOP            start / stop streaming DATA frames
//   TARE                    average AVERAGE_SAMPLES per cell, store as zero offset
//   CAL <cell> <grams>      with a known mass on the plate, store counts per newton for <cell>
//   GET                     calibration as JSON
//   INFO                    firmware version, pins, measured rate per cell
//   RESET_CAL               offsets 0, scales 1
#include <Arduino.h>
#include <Preferences.h>

#include "config.h"
#include "hx711.h"
#include "protocol.h"

static HX711 cells[NUM_CELLS] = {
    HX711(PIN_DOUT[0], PIN_SCK[0]), HX711(PIN_DOUT[1], PIN_SCK[1]),
    HX711(PIN_DOUT[2], PIN_SCK[2]), HX711(PIN_DOUT[3], PIN_SCK[3])};

struct Calibration {
  int32_t offset[NUM_CELLS];
  float counts_per_newton[NUM_CELLS];
};

static Calibration cal;
static Preferences prefs;
static bool streaming = false;
static uint32_t seq = 0;

static int32_t last_raw[NUM_CELLS];
static uint32_t last_t[NUM_CELLS];
static bool fresh[NUM_CELLS];
static float rate_hz[NUM_CELLS];  // exponential average of the measured sample rate

static void load_calibration() {
  prefs.begin("loadcell", true);
  bool ok = prefs.getBytes("cal", &cal, sizeof(cal)) == sizeof(cal);
  prefs.end();
  if (!ok) {
    for (int i = 0; i < NUM_CELLS; ++i) { cal.offset[i] = 0; cal.counts_per_newton[i] = 1.0f; }
  }
}

static void save_calibration() {
  prefs.begin("loadcell", false);
  prefs.putBytes("cal", &cal, sizeof(cal));
  prefs.end();
}

// Poll all cells once; returns true if any new sample was read.
static bool poll_cells() {
  bool any = false;
  for (int i = 0; i < NUM_CELLS; ++i) {
    if (!cells[i].ready()) continue;
    uint32_t now = micros();
    int32_t v = cells[i].read();
    if (last_t[i] != 0) {
      float hz = 1e6f / static_cast<float>(now - last_t[i]);
      rate_hz[i] = rate_hz[i] == 0 ? hz : 0.9f * rate_hz[i] + 0.1f * hz;
    }
    last_raw[i] = v;
    last_t[i] = now;
    fresh[i] = true;
    any = true;
  }
  return any;
}

static void send_data_frame() {
  uint8_t payload[4 + NUM_CELLS * 8];
  put_u32(payload, seq++);
  for (int i = 0; i < NUM_CELLS; ++i) {
    put_u32(payload + 4 + 8 * i, last_t[i]);
    put_u32(payload + 8 + 8 * i, static_cast<uint32_t>(last_raw[i]));
  }
  send_frame(TYPE_DATA, payload, sizeof(payload));
}

// Average n fresh samples of every cell (blocks; streaming is paused meanwhile).
static void average_all(uint16_t n, double out[NUM_CELLS]) {
  uint16_t count[NUM_CELLS] = {0};
  double sum[NUM_CELLS] = {0};
  for (int i = 0; i < NUM_CELLS; ++i) fresh[i] = false;
  uint32_t start = millis();
  bool done = false;
  while (!done && millis() - start < 60000) {
    poll_cells();
    done = true;
    for (int i = 0; i < NUM_CELLS; ++i) {
      if (fresh[i] && count[i] < n) { sum[i] += last_raw[i]; ++count[i]; }
      fresh[i] = false;
      if (count[i] < n) done = false;
    }
  }
  for (int i = 0; i < NUM_CELLS; ++i) out[i] = count[i] ? sum[i] / count[i] : 0.0;
}

static String calibration_json() {
  String s = "{\"fw\":\"" FW_VERSION "\",\"offset\":[";
  for (int i = 0; i < NUM_CELLS; ++i) s += String(cal.offset[i]) + (i + 1 < NUM_CELLS ? "," : "");
  s += "],\"counts_per_newton\":[";
  for (int i = 0; i < NUM_CELLS; ++i) s += String(cal.counts_per_newton[i], 3) + (i + 1 < NUM_CELLS ? "," : "");
  s += "]}";
  return s;
}

static void handle_command(String line) {
  line.trim();
  if (line.isEmpty()) return;
  String cmd = line, arg;
  int sp = line.indexOf(' ');
  if (sp > 0) { cmd = line.substring(0, sp); arg = line.substring(sp + 1); arg.trim(); }
  cmd.toUpperCase();

  if (cmd == "START") {
    streaming = true;
    for (int i = 0; i < NUM_CELLS; ++i) fresh[i] = false;
    send_text("OK START");
  } else if (cmd == "STOP") {
    streaming = false;
    send_text("OK STOP");
  } else if (cmd == "TARE") {
    bool was = streaming;
    streaming = false;
    double avg[NUM_CELLS];
    average_all(AVERAGE_SAMPLES, avg);
    for (int i = 0; i < NUM_CELLS; ++i) cal.offset[i] = static_cast<int32_t>(lround(avg[i]));
    save_calibration();
    streaming = was;
    send_text("OK TARE " + calibration_json());
  } else if (cmd == "CAL") {
    int sp2 = arg.indexOf(' ');
    int cell = sp2 > 0 ? arg.substring(0, sp2).toInt() : -1;
    float grams = sp2 > 0 ? arg.substring(sp2 + 1).toFloat() : 0.0f;
    if (cell < 0 || cell >= NUM_CELLS || grams <= 0) {
      send_text("ERR usage: CAL <cell 0-3> <grams>");
      return;
    }
    bool was = streaming;
    streaming = false;
    double avg[NUM_CELLS];
    average_all(AVERAGE_SAMPLES, avg);
    float newton = grams * 1e-3f * GRAVITY;
    float k = static_cast<float>((avg[cell] - cal.offset[cell]) / newton);
    if (fabsf(k) < 1.0f) {
      streaming = was;
      send_text("ERR no load change on cell " + String(cell) + "; check wiring or put the mass over that cell");
      return;
    }
    cal.counts_per_newton[cell] = k;  // negative k is fine: wiring polarity is absorbed here
    save_calibration();
    streaming = was;
    send_text("OK CAL " + calibration_json());
  } else if (cmd == "GET") {
    send_text("OK GET " + calibration_json());
  } else if (cmd == "RESET_CAL") {
    for (int i = 0; i < NUM_CELLS; ++i) { cal.offset[i] = 0; cal.counts_per_newton[i] = 1.0f; }
    save_calibration();
    send_text("OK RESET_CAL " + calibration_json());
  } else if (cmd == "INFO") {
    String s = "OK INFO {\"fw\":\"" FW_VERSION "\",\"streaming\":" + String(streaming ? "true" : "false") + ",\"cells\":[";
    uint32_t now = micros();
    for (int i = 0; i < NUM_CELLS; ++i) {
      bool stale = last_t[i] == 0 || now - last_t[i] > STALE_US;
      s += "{\"dout\":" + String(PIN_DOUT[i]) + ",\"sck\":" + String(PIN_SCK[i]) + ",\"rate_hz\":" +
           String(rate_hz[i], 1) + ",\"stale\":" + (stale ? "true" : "false") + "}" + (i + 1 < NUM_CELLS ? "," : "");
    }
    s += "]}";
    send_text(s);
  } else {
    send_text("ERR unknown command: " + cmd);
  }
}

void setup() {
  Serial.begin(921600);
  for (int i = 0; i < NUM_CELLS; ++i) {
    cells[i].begin();
    last_t[i] = 0;
    fresh[i] = false;
    rate_hz[i] = 0;
  }
  load_calibration();
}

void loop() {
  static String line;
  poll_cells();
  bool all = true;
  for (int i = 0; i < NUM_CELLS; ++i) all &= fresh[i];
  if (all) {
    if (streaming) send_data_frame();
    for (int i = 0; i < NUM_CELLS; ++i) fresh[i] = false;
  }
  while (Serial.available()) {
    char c = static_cast<char>(Serial.read());
    if (c == '\n' || c == '\r') {
      if (line.length()) handle_command(line);
      line = "";
    } else if (line.length() < 64) {
      line += c;
    }
  }
}

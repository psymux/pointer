#include "display.h"

#include <Adafruit_GFX.h>
#include <Adafruit_ST7789.h>
#include <SPI.h>

#include "board.h"
#include "config.h"
#include "net.h"
#include "tracker.h"

namespace {

const char *COMPASS[] = {"N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                         "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"};

String compass(float az) {
  int i = (int)lroundf(fmodf(fmodf(az, 360) + 360, 360) / 22.5f) % 16;
  return COMPASS[i];
}

#if defined(BOARD_TDISPLAY_ORIGINAL)
// T-Display: 1.14" ST7789, 135x240, drawn landscape (240x135). Each line is
// redrawn only when its text changes, padded to its full width, so there's no
// flicker and no frame buffer (which would cost 64 KB of RAM).
class TftDisplay : public Display {
  SPIClass spi{HSPI};
  Adafruit_ST7789 tft{&spi, board::TFT_CS, board::TFT_DC, board::TFT_RST};
  String shown[8];

  static constexpr uint16_t BG = ST77XX_BLACK;
  static constexpr uint16_t ACCENT = 0xFE8C;  // the web UI's amber
  static constexpr uint16_t MUTED = 0x9DF7;
  static constexpr uint16_t UP = 0x06B4;
  static constexpr uint16_t DOWN = 0xE24D;

  void line(int slot, int y, int size, uint16_t colour, const String &text, int h) {
    String key = text + "#" + String(colour);
    if (shown[slot] == key) return;
    shown[slot] = key;
    int max_chars = 240 / (6 * size);
    String t = text.length() > (size_t)max_chars ? text.substring(0, max_chars - 1) + "~" : text;
    tft.fillRect(0, y, 240, h, BG);
    tft.setTextSize(size);
    tft.setTextColor(colour, BG);
    tft.setCursor(2, y);
    tft.print(t);
  }

 public:
  bool begin() override {
    pinMode(board::TFT_BL, OUTPUT);
    digitalWrite(board::TFT_BL, HIGH);
    spi.begin(board::TFT_SCLK, -1, board::TFT_MOSI, board::TFT_CS);
    tft.init(135, 240);
    tft.setSPISpeed(40000000);
    tft.setRotation(config.display_rotation);
    tft.fillScreen(BG);
    tft.setTextWrap(false);
    return true;
  }

  void show(const DisplayContent &c) override {
    line(0, 2, 2, ACCENT, c.title, 16);
    if (c.has_position) {
      line(1, 22, 1, c.visible ? UP : DOWN, String(c.visible ? "ABOVE HORIZON" : "BELOW HORIZON") + "  " + c.kind, 10);
      line(2, 38, 3, ST77XX_WHITE, "Az " + String(c.az_deg, 1) + " " + compass(c.az_deg), 24);
      line(3, 64, 3, ST77XX_WHITE, "Alt " + String(c.alt_deg, 1), 24);
      line(4, 92, 1, MUTED, c.distance, 10);
    } else {
      line(1, 22, 1, MUTED, c.kind, 10);
      line(2, 38, 3, ST77XX_WHITE, "", 24);
      line(3, 64, 3, ST77XX_WHITE, "", 24);
      line(4, 92, 1, MUTED, "", 10);
    }
    line(5, 104, 1, DOWN, c.note, 10);
    line(6, 116, 1, MUTED, c.footer, 8);
    line(7, 126, 1, MUTED, c.clock, 8);
  }

  const char *name() const override { return "ST7789 LCD"; }
};
#endif

Display *panel = nullptr;
bool ok = false;
String last_title, last_distance;
uint32_t last_refresh = 0;

String formatDistance(const TargetState &s) {
  if (isnan(s.distance) || !s.distance_unit) return "";
  char buf[48];
  if (!strcmp(s.distance_unit, "km")) {
    if (s.distance >= 1e6) snprintf(buf, sizeof buf, "%.2f million km", s.distance / 1e6);
    else snprintf(buf, sizeof buf, "%.0f km", s.distance);
  } else {
    double km = s.distance * 149597870.7;
    if (s.distance >= 1000) snprintf(buf, sizeof buf, "%.1f AU", s.distance);
    else if (km >= 1e9) snprintf(buf, sizeof buf, "%.3f AU (%.2f billion km)", s.distance, km / 1e9);
    else snprintf(buf, sizeof buf, "%.3f AU (%.1f million km)", s.distance, km / 1e6);
  }
  return buf;
}

}  // namespace

namespace display {

void begin() {
#if defined(BOARD_TDISPLAY_ORIGINAL)
  panel = new TftDisplay();
  ok = panel->begin();
#endif
}

void loop() {
  static uint32_t last = 0;
  if (!ok || millis() - last < 250) return;
  last = millis();

  TrackerSnapshot s = tracker::snapshot();
  DisplayContent c;
  if (s.has_state) {
    c.title = s.state.display_name;
    c.kind = s.state.kind;
    c.has_position = true;
    c.visible = s.state.is_visible;
    c.az_deg = s.state.az_deg;
    c.alt_deg = s.state.alt_deg;
    c.distance = formatDistance(s.state);
  } else if (s.has_target) {
    c.title = s.spec.query;
    c.kind = s.spec.kind;
  } else if (s.manual) {
    c.title = "Manual control";
    c.kind = "az " + String(s.last_command.az_cmd_deg, 1) + "  alt " + String(s.last_command.alt_cmd_deg, 1);
  } else {
    c.title = "No target";
    c.kind = "Pick one in the web UI";
  }
  c.note = s.error;
  if (!s.servo_present && (s.has_state || s.manual)) c.note = c.note.length() ? c.note : "No servo responding";

  if (net::online()) c.footer = "http://" + net::ip() + "/  " + config.hostname + ".local";
  else if (net::apMode()) c.footer = "Setup: join Wi-Fi " + net::apName() + ", open " + net::ip();
  else c.footer = "Joining Wi-Fi " + config.wifi_ssid + "...";

  if (net::timeValid()) {
    time_t t = time(nullptr);
    struct tm tm;
    gmtime_r(&t, &tm);
    char buf[24];
    strftime(buf, sizeof buf, "%H:%M:%S UTC", &tm);
    c.clock = buf;
  } else {
    c.clock = "Clock not set yet";
  }

  panel->show(c);
  last_title = c.title;
  last_distance = c.distance;
  last_refresh = millis();
}

bool attached() { return ok; }
String lastTitle() { return last_title; }
String lastDistance() { return last_distance; }
uint32_t lastRefreshMillis() { return last_refresh; }
const char *panelName() { return panel ? panel->name() : "none"; }

}  // namespace display

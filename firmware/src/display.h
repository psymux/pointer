// The status screen, behind an interface so the final e-ink panel (GxEPD2,
// also Adafruit_GFX based) can replace the T-Display's LCD.
#pragma once
#include <Arduino.h>

struct DisplayContent {
  String title;      // target name, or what's going on
  String kind;
  bool has_position = false;
  bool visible = false;
  float az_deg = 0, alt_deg = 0;
  String distance;   // already formatted, "" if none
  String note;       // error or hint line
  String footer;     // IP address / setup network
  String clock;      // "HH:MM:SS UTC" or ""
};

class Display {
 public:
  virtual ~Display() = default;
  virtual bool begin() = 0;
  virtual void show(const DisplayContent &c) = 0;
  virtual const char *name() const = 0;
};

namespace display {
void begin();
void loop();           // builds content from the tracker and redraws
bool attached();
String lastTitle();
String lastDistance();
uint32_t lastRefreshMillis();
const char *panelName();
}  // namespace display

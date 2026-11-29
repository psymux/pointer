// Persistent settings, stored as /config.json on LittleFS. Field names match
// opi/pointer_config.json so the calibration concepts carry over.
#pragma once
#include <Arduino.h>

// "base" is the outer servo (column, azimuth), "alt" the inner one (shaft
// inside the column, altitude through bevel gears); pointer.h has the model.
struct ServoConfig {
  // Reference pose: both encoder readings at a known az/alt. The default
  // puts the outer servo's seam to the south and the inner servo mid-turn
  // at the zenith.
  int base_reference_ticks = 2048;
  int alt_reference_ticks = 2048;
  float base_reference_az_deg = 0;
  float alt_reference_alt_deg = 90;
  int base_dir = 1;     // +1 / -1: which way ticks run for increasing angle
  int alt_dir = 1;
  float az_gear = 1;    // outer servo turns per turn of the column
  float alt_gear = 1;   // inner servo turns (relative to the column) per turn of the pointer's axle
  // Inner servo ticks per outer servo tick that keep the pointer's altitude
  // still: -1 when exactly one of the two shafts is driven through a 1:1 spur
  // mesh, +1 when both or neither are, 0 for independent axes.
  float alt_coupling = -1;
  float az_offset_deg = 0;   // trim added to every command
  float alt_offset_deg = 0;
  float az_min_deg = 0, az_max_deg = 360;
  float alt_min_deg = -90, alt_max_deg = 90;  // joint altitude: up to 180 lets it flip over the top
  float slew_deg_per_s = 20;  // tracking / manual move speed
  bool reference_set = false; // false = still the uncalibrated default
};

struct Config {
  double lat_deg = -36.8485;  // default observer, as in opi/pointer_config.json
  double lon_deg = 174.7633;
  double elevation_m = 0;
  ServoConfig servo;
  String wifi_ssid;
  String wifi_password;
  String hostname = "pointer";
  int display_rotation = 1;  // Adafruit_GFX rotation, 1 or 3 for landscape
  // Pre-fetched TLEs and ephemerides (github.com/psymux/pointer-data).
  // Empty: fetch from Celestrak and Horizons directly.
  String data_url = "https://psymux.github.io/pointer-data/v1/";
};

extern Config config;

bool loadConfig();   // false if no file (defaults kept)
bool saveConfig();

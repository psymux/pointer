// Persistent settings, stored as /config.json on LittleFS. Field names match
// opi/pointer_config.json so the calibration concepts carry over.
#pragma once
#include <Arduino.h>

struct ServoConfig {
  // Reference pose: the encoder reading at a known az/alt.
  int base_reference_ticks = 0;
  int alt_reference_ticks = 0;
  float base_reference_az_deg = 0;
  float alt_reference_alt_deg = 0;
  int base_dir = 1;     // +1 / -1: which way ticks run for increasing angle
  int alt_dir = 1;
  float az_offset_deg = 0;   // trim added to every command
  float alt_offset_deg = 0;
  float az_min_deg = 0, az_max_deg = 360;
  float alt_min_deg = -90, alt_max_deg = 90;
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

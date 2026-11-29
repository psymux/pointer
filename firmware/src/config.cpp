#include "config.h"

#include <ArduinoJson.h>
#include <LittleFS.h>

Config config;

static const char *PATH = "/config.json";

bool loadConfig() {
  File f = LittleFS.open(PATH, "r");
  if (!f) return false;
  JsonDocument doc;
  DeserializationError err = deserializeJson(doc, f);
  f.close();
  if (err) {
    Serial.printf("config: %s unreadable (%s), using defaults\n", PATH, err.c_str());
    return false;
  }
  JsonObject obs = doc["observer"];
  config.lat_deg = obs["lat"] | config.lat_deg;
  config.lon_deg = obs["lon"] | config.lon_deg;
  config.elevation_m = obs["elevation_m"] | config.elevation_m;

  ServoConfig &s = config.servo;
  JsonObject sv = doc["servo"];
  s.reference_set = sv["reference_set"] | s.reference_set;
  // An uncalibrated file holds the old defaults (all 0), which leave the
  // gimbal almost nothing in reach: keep the current defaults instead.
  if (s.reference_set) {
    s.base_reference_ticks = sv["base_reference_ticks"] | s.base_reference_ticks;
    s.alt_reference_ticks = sv["alt_reference_ticks"] | s.alt_reference_ticks;
    s.base_reference_az_deg = sv["base_reference_az_deg"] | s.base_reference_az_deg;
    s.alt_reference_alt_deg = sv["alt_reference_alt_deg"] | s.alt_reference_alt_deg;
  }
  s.base_dir = (sv["base_dir"] | s.base_dir) < 0 ? -1 : 1;
  s.alt_dir = (sv["alt_dir"] | s.alt_dir) < 0 ? -1 : 1;
  s.az_gear = sv["az_gear"] | s.az_gear;
  s.alt_gear = sv["alt_gear"] | s.alt_gear;
  s.alt_coupling = sv["alt_coupling"] | s.alt_coupling;
  if (!(s.az_gear > 0.01f)) s.az_gear = 1;
  if (!(s.alt_gear > 0.01f)) s.alt_gear = 1;
  s.az_offset_deg = sv["az_offset_deg"] | s.az_offset_deg;
  s.alt_offset_deg = sv["alt_offset_deg"] | s.alt_offset_deg;
  s.az_min_deg = sv["az_min_deg"] | s.az_min_deg;
  s.az_max_deg = sv["az_max_deg"] | s.az_max_deg;
  s.alt_min_deg = sv["alt_min_deg"] | s.alt_min_deg;
  s.alt_max_deg = sv["alt_max_deg"] | s.alt_max_deg;
  s.slew_deg_per_s = sv["slew_deg_per_s"] | s.slew_deg_per_s;

  config.wifi_ssid = doc["wifi"]["ssid"] | "";
  config.wifi_password = doc["wifi"]["password"] | "";
  config.hostname = doc["hostname"] | config.hostname.c_str();
  config.display_rotation = doc["display"]["rotation"] | config.display_rotation;
  if (doc["data"]["url"].is<const char *>()) config.data_url = doc["data"]["url"].as<const char *>();
  return true;
}

bool saveConfig() {
  JsonDocument doc;
  doc["version"] = 1;
  doc["observer"]["lat"] = config.lat_deg;
  doc["observer"]["lon"] = config.lon_deg;
  doc["observer"]["elevation_m"] = config.elevation_m;
  const ServoConfig &s = config.servo;
  JsonObject sv = doc["servo"].to<JsonObject>();
  sv["base_reference_ticks"] = s.base_reference_ticks;
  sv["alt_reference_ticks"] = s.alt_reference_ticks;
  sv["base_reference_az_deg"] = s.base_reference_az_deg;
  sv["alt_reference_alt_deg"] = s.alt_reference_alt_deg;
  sv["base_dir"] = s.base_dir;
  sv["alt_dir"] = s.alt_dir;
  sv["az_gear"] = s.az_gear;
  sv["alt_gear"] = s.alt_gear;
  sv["alt_coupling"] = s.alt_coupling;
  sv["az_offset_deg"] = s.az_offset_deg;
  sv["alt_offset_deg"] = s.alt_offset_deg;
  sv["az_min_deg"] = s.az_min_deg;
  sv["az_max_deg"] = s.az_max_deg;
  sv["alt_min_deg"] = s.alt_min_deg;
  sv["alt_max_deg"] = s.alt_max_deg;
  sv["slew_deg_per_s"] = s.slew_deg_per_s;
  sv["reference_set"] = s.reference_set;
  doc["wifi"]["ssid"] = config.wifi_ssid;
  doc["wifi"]["password"] = config.wifi_password;
  doc["hostname"] = config.hostname;
  doc["display"]["rotation"] = config.display_rotation;
  doc["data"]["url"] = config.data_url;

  // Write a temp file then rename, so a reset mid-write can't lose the config.
  File f = LittleFS.open("/config.tmp", "w");
  if (!f) return false;
  bool ok = serializeJsonPretty(doc, f) > 0;
  f.close();
  if (!ok) return false;
  LittleFS.remove(PATH);
  return LittleFS.rename("/config.tmp", PATH);
}

#include "web.h"

#include <ArduinoJson.h>
#include <WebServer.h>
#include <WiFi.h>

#include <new>

#include "config.h"
#include "display.h"
#include "datasite.h"
#include "net.h"
#include "ratelimit.h"
#include "pointer.h"
#include "servos.h"
#include "tracker.h"
#include "web_index.h"

namespace web {

static WebServer server(80);

// ---------------------------------------------------------------- helpers

static void noCache() { server.sendHeader("Cache-Control", "no-store"); }

static void sendJson(int code, JsonDocument &doc) {
  String out;
  serializeJson(doc, out);
  noCache();
  server.send(code, "application/json", out);
}

static void sendError(int code, const String &message) {
  JsonDocument doc;
  doc["error"] = message;
  sendJson(code, doc);
}

static bool readBody(JsonDocument &doc) {
  String body = server.arg("plain");
  if (body.isEmpty()) return true;
  if (deserializeJson(doc, body)) {
    sendError(400, "Request body is not valid JSON");
    return false;
  }
  return true;
}

static String urlDecode(const String &s) {
  String out;
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (c == '%' && i + 2 < s.length()) {
      out += (char)strtol(s.substring(i + 1, i + 3).c_str(), nullptr, 16);
      i += 2;
    } else if (c == '+') {
      out += ' ';
    } else {
      out += c;
    }
  }
  return out;
}

static std::vector<String> pathSegments(const String &path) {
  std::vector<String> out;
  int start = 0;
  while (start < (int)path.length()) {
    int end = path.indexOf('/', start);
    if (end < 0) end = path.length();
    if (end > start) out.push_back(urlDecode(path.substring(start, end)));
    start = end + 1;
  }
  return out;
}

static void sendIndex() {
  noCache();
  server.sendHeader("Content-Encoding", "gzip");
  server.send_P(200, "text/html; charset=utf-8", (const char *)WEB_INDEX_GZ, WEB_INDEX_GZ_LEN);
}

// ------------------------------------------------------------------ status

static void handleStatus() {
  TrackerSnapshot s = tracker::snapshot();
  JsonDocument doc;
  if (s.has_target) s.spec.toJson(doc["active_target"].to<JsonObject>());
  else doc["active_target"] = nullptr;
  if (s.has_state) s.state.toJson(doc["state"].to<JsonObject>());
  else doc["state"] = nullptr;
  if (s.error.length()) doc["error"] = s.error; else doc["error"] = nullptr;
  doc["manual"] = s.manual;
  bool any_servo = azAxis.present() || elAxis.present();
  doc["servo_enabled"] = any_servo;
  doc["servo_disabled"] = false;
  if (!any_servo) doc["servo_error"] = "no servo answered on GPIO" + String(azAxis.pin) + " or GPIO" + String(elAxis.pin);
  else doc["servo_error"] = nullptr;
  doc["torque_held"] = tracker::torqueHeld();
  if (s.horizon_list.length()) doc["horizon_mode_list"] = s.horizon_list;
  else doc["horizon_mode_list"] = nullptr;

  JsonObject d = doc["display"].to<JsonObject>();
  d["enabled"] = display::attached();
  d["attached"] = display::attached();
  d["panel"] = display::panelName();
  d["target_name"] = display::lastTitle();
  if (display::lastDistance().length()) d["distance_text"] = display::lastDistance();
  d["seconds_since_refresh"] = (millis() - display::lastRefreshMillis()) / 1000.0;

  JsonObject t = doc["time"].to<JsonObject>();
  t["valid"] = net::timeValid();
  t["unix"] = (uint32_t)time(nullptr);  // whole seconds: a double would print as 1.79e9
  sendJson(200, doc);
}

// ------------------------------------------------------------------ search

static void handleSearch() {
  String q = server.arg("q");
  String kind = server.hasArg("kind") ? server.arg("kind") : "auto";
  String err;
  auto matches = targets::search(q, kind, 20, err);
  JsonDocument doc;
  JsonArray arr = doc["matches"].to<JsonArray>();
  for (auto &m : matches) {
    JsonObject o = arr.add<JsonObject>();
    o["kind"] = m.spec.kind;
    o["query"] = m.spec.query;
    o["display_name"] = m.display_name;
    if (m.spec.identifier.length()) o["identifier"] = m.spec.identifier; else o["identifier"] = nullptr;
    o["source"] = m.spec.source;
    if (m.description.length()) o["description"] = m.description; else o["description"] = nullptr;
    if (m.launch_date.length()) o["launch_date"] = m.launch_date; else o["launch_date"] = nullptr;
    if (m.has_state) m.state.toJson(o["state"].to<JsonObject>());
    else if (m.state_error.length()) o["state_error"] = m.state_error;
  }
  if (err.length()) doc["warning"] = err;
  // A network failure with nothing else found is an error, not "no matches".
  if (matches.empty() && err.length()) {
    sendError(502, err);
    return;
  }
  sendJson(200, doc);
}

static void handleActiveTarget() {
  JsonDocument body;
  if (!readBody(body)) return;
  TargetSpec spec = TargetSpec::fromJson(body["spec"]);
  if (spec.empty()) return sendError(400, "Missing target spec");
  String err;
  auto t = targets::resolve(spec, err);
  if (!t) return sendError(400, err);
  t->spec = spec;
  String e;
  tracker::setHorizonMode("", e);  // picking a target by hand ends horizon mode
  tracker::setTarget(t);
  JsonDocument doc;
  doc["ok"] = true;
  sendJson(200, doc);
}

// ------------------------------------------------------------------- lists

// Streamed one item at a time: the 128-item Electron list as one document
// (~40 KB) plus its serialised copy (~40 KB more) ran the heap out.
static void listStatus(const String &id) {
  auto items = tracker::listItems(id);
  double now = net::nowUnix();
  astro::Observer obs = targets::observer();
  noCache();
  server.setContentLength(CONTENT_LENGTH_UNKNOWN);
  server.send(200, "application/json", "");
  // Batched into ~2 KB chunks: one small chunk per item waited on TCP acks.
  String batch = "{\"items\":[";
  bool first = true;
  for (auto &it : items) {
    JsonDocument doc;
    JsonObject o = doc.to<JsonObject>();
    o["name"] = it.name;
    it.spec.toJson(o["spec"].to<JsonObject>());
    if (!net::timeValid()) {
      o["error"] = "Clock not set yet";
    } else {
      String err;
      auto t = targets::resolveOffline(it.spec, err);
      TargetState st;
      if (t && t->stateAt(now, obs, st, err)) st.toJson(o["state"].to<JsonObject>());
      else o["error"] = err;
    }
    if (!first) batch += ',';
    first = false;
    String item;  // serializeJson replaces a String's contents, so not into batch
    serializeJson(doc, item);
    batch += item;
    if (batch.length() > 2048) {
      server.sendContent(batch);
      batch = "";
    }
  }
  batch += "]}";
  server.sendContent(batch);
  server.sendContent("");  // end of the chunked reply
}

static void handleLists(const std::vector<String> &seg) {
  // seg: "api", "lists", <id>, ...
  if (seg.size() < 3) return sendError(404, "No list given");
  const String &id = seg[2];
  if (!tracker::listExists(id)) return sendError(404, "Unknown list '" + id + "'");
  HTTPMethod m = server.method();
  String err;
  JsonDocument ok;
  ok["ok"] = true;

  if (seg.size() == 4 && seg[3] == "status" && m == HTTP_GET) return listStatus(id);
  if (seg.size() == 3 && m == HTTP_POST) {
    JsonDocument body;
    if (!readBody(body)) return;
    String name = body["name"] | "";
    name.trim();
    if (name.isEmpty()) return sendError(400, "Give the item a name");
    if (!tracker::saveCurrent(id, name, err)) return sendError(400, err);
    return sendJson(200, ok);
  }
  if (seg.size() == 4 && seg[3] == "reorder" && m == HTTP_POST) {
    JsonDocument body;
    if (!readBody(body)) return;
    std::vector<String> names;
    for (JsonVariant v : body["names"].as<JsonArray>()) names.push_back(v.as<String>());
    if (!tracker::reorder(id, names, err)) return sendError(400, err);
    return sendJson(200, ok);
  }
  if (seg.size() == 4 && seg[3] == "reset" && m == HTTP_POST) {
    if (!tracker::resetList(id, err)) return sendError(400, err);
    return sendJson(200, ok);
  }
  if (seg.size() == 4 && m == HTTP_DELETE) {
    if (!tracker::deleteItem(id, seg[3])) return sendError(404, "No item '" + seg[3] + "'");
    return sendJson(200, ok);
  }
  if (seg.size() == 5 && seg[4] == "activate" && m == HTTP_POST) {
    if (!tracker::activateItem(id, seg[3], err)) return sendError(400, err);
    tracker::setHorizonMode("", err);
    return sendJson(200, ok);
  }
  sendError(404, "Unknown list request");
}

static void handleHorizonMode() {
  JsonDocument body;
  if (!readBody(body)) return;
  String id = body["list"].isNull() ? "" : body["list"].as<String>();
  String err;
  if (!tracker::setHorizonMode(id, err)) return sendError(400, err);
  if (id.isEmpty()) tracker::clearTarget();
  JsonDocument doc;
  doc["ok"] = true;
  sendJson(200, doc);
}

// ------------------------------------------------------------------- servo

static void axisJson(JsonObject o, Axis &a, const ServoStatus &st, float deg) {
  o["present"] = st.present;
  o["id"] = a.id;
  o["gpio"] = a.pin;
  if (!st.present) {
    o["position_ticks"] = nullptr;
    o["position_deg"] = 0;
    o["temperature_c"] = 0;
    o["voltage_v"] = 0;
    o["torque_enabled"] = false;
    o["hardware_error_status"] = 0;
    return;
  }
  o["position_ticks"] = st.position;
  o["position_deg"] = deg;
  o["temperature_c"] = st.temperature;
  o["voltage_v"] = st.voltage;
  o["torque_enabled"] = st.torque;
  o["hardware_error_status"] = st.status;
  o["load_pct"] = st.load_pct;
  o["current_ma"] = st.current_ma;
  o["moving"] = st.moving;
}

static void handleServoStatus() {
  JsonDocument doc;
  bool any = azAxis.present() || elAxis.present();
  doc["available"] = any;
  doc["disabled"] = false;
  if (!any) doc["error"] = "no servo answered on GPIO" + String(azAxis.pin) + " or GPIO" + String(elAxis.pin);
  ServoStatus outer, inner;
  {
    tracker::Guard g;
    outer = azAxis.readStatus();
    inner = elAxis.readStatus();
  }
  // Coupled axes: the altitude depends on both servos (pointer.h).
  float az, alt;
  pointer::ticksToAzAlt(outer.present ? outer.position : -1, inner.present ? inner.position : -1, az, alt);
  axisJson(doc["base"].to<JsonObject>(), azAxis, outer, az);
  axisJson(doc["alt"].to<JsonObject>(), elAxis, inner, alt);
  sendJson(200, doc);
}

static void handleTorque() {
  JsonDocument body;
  if (!readBody(body)) return;
  if (!azAxis.present() && !elAxis.present()) return sendError(503, "No servo connected");
  tracker::setTorque(body["enabled"] | false);
  JsonDocument doc;
  doc["ok"] = true;
  sendJson(200, doc);
}

static void commandJson(JsonObject o, const PointCommand &c) {
  o["az_deg"] = c.az_deg;
  o["alt_deg"] = c.alt_deg;
  o["az_cmd_deg"] = c.az_cmd_deg;
  o["alt_cmd_deg"] = c.alt_cmd_deg;
  o["az_clamped"] = c.az_clamped;
  o["alt_clamped"] = c.alt_clamped;
  o["flipped"] = c.flipped;
  o["base_goal"] = c.base_goal;
  o["alt_goal"] = c.alt_goal;
}

static void handlePoint() {
  JsonDocument body;
  if (!readBody(body)) return;
  if (!azAxis.present() && !elAxis.present()) return sendError(503, "No servo connected");
  PointCommand c = tracker::manualPoint(body["az_deg"] | 0.0f, body["alt_deg"] | 0.0f);
  JsonDocument doc;
  commandJson(doc["command"].to<JsonObject>(), c);
  sendJson(200, doc);
}

// ------------------------------------------------------------- calibration

static void calibrationJson(JsonDocument &doc) {
  const ServoConfig &s = config.servo;
  doc["base_reference_ticks"] = s.base_reference_ticks;
  doc["alt_reference_ticks"] = s.alt_reference_ticks;
  doc["base_reference_az_deg"] = s.base_reference_az_deg;
  doc["alt_reference_alt_deg"] = s.alt_reference_alt_deg;
  doc["base_dir"] = s.base_dir;
  doc["alt_dir"] = s.alt_dir;
  doc["az_gear"] = s.az_gear;
  doc["alt_gear"] = s.alt_gear;
  doc["alt_coupling"] = s.alt_coupling;
  doc["az_offset_deg"] = s.az_offset_deg;
  doc["alt_offset_deg"] = s.alt_offset_deg;
  doc["az_min_deg"] = s.az_min_deg;
  doc["az_max_deg"] = s.az_max_deg;
  doc["alt_min_deg"] = s.alt_min_deg;
  doc["alt_max_deg"] = s.alt_max_deg;
  doc["slew_deg_per_s"] = s.slew_deg_per_s;
  doc["reference_is_assumed"] = !s.reference_set;
}

static void handleCalibration() {
  JsonDocument doc;
  calibrationJson(doc);
  sendJson(200, doc);
}

static void handleCalibrationReference() {
  JsonDocument body;
  if (!readBody(body)) return;
  if (!body["az_deg"].is<float>() || !body["alt_deg"].is<float>())
    return sendError(400, "Give az_deg and alt_deg");
  int az_ticks, alt_ticks;
  {
    tracker::Guard g;
    az_ticks = azAxis.readPosition();
    alt_ticks = elAxis.readPosition();
  }
  if (az_ticks < 0 && alt_ticks < 0) return sendError(503, "Couldn't read either servo's position");
  ServoConfig &s = config.servo;
  // An axis with no servo keeps its old reference.
  if (az_ticks >= 0) {
    s.base_reference_ticks = az_ticks;
    s.base_reference_az_deg = body["az_deg"].as<float>();
  }
  if (alt_ticks >= 0) {
    s.alt_reference_ticks = alt_ticks;
    s.alt_reference_alt_deg = body["alt_deg"].as<float>();
  }
  s.reference_set = true;
  saveConfig();
  JsonDocument doc;
  calibrationJson(doc);
  sendJson(200, doc);
}

static void handleCalibrationDirections() {
  JsonDocument body;
  if (!readBody(body)) return;
  config.servo.base_dir = (body["base_dir"] | config.servo.base_dir) < 0 ? -1 : 1;
  config.servo.alt_dir = (body["alt_dir"] | config.servo.alt_dir) < 0 ? -1 : 1;
  config.servo.alt_coupling = body["alt_coupling"] | config.servo.alt_coupling;
  float az_gear = body["az_gear"] | config.servo.az_gear, alt_gear = body["alt_gear"] | config.servo.alt_gear;
  if (az_gear > 0.01f) config.servo.az_gear = az_gear;
  if (alt_gear > 0.01f) config.servo.alt_gear = alt_gear;
  saveConfig();
  JsonDocument doc;
  calibrationJson(doc);
  sendJson(200, doc);
}

static void handleCalibrationOffsets() {
  JsonDocument body;
  if (!readBody(body)) return;
  config.servo.az_offset_deg = body["az_offset_deg"] | config.servo.az_offset_deg;
  config.servo.alt_offset_deg = body["alt_offset_deg"] | config.servo.alt_offset_deg;
  saveConfig();
  JsonDocument doc;
  calibrationJson(doc);
  sendJson(200, doc);
}

static void handleCalibrationLimits() {
  JsonDocument body;
  if (!readBody(body)) return;
  ServoConfig &s = config.servo;
  s.az_min_deg = body["az_min_deg"] | s.az_min_deg;
  s.az_max_deg = body["az_max_deg"] | s.az_max_deg;
  s.alt_min_deg = body["alt_min_deg"] | s.alt_min_deg;
  s.alt_max_deg = body["alt_max_deg"] | s.alt_max_deg;
  float slew = body["slew_deg_per_s"] | s.slew_deg_per_s;
  s.slew_deg_per_s = constrain(slew, 1.0f, 200.0f);
  saveConfig();
  JsonDocument doc;
  calibrationJson(doc);
  sendJson(200, doc);
}

// ----------------------------------------------------------- settings/wifi

static void handleSettings() {
  JsonDocument doc;
  JsonObject obs = doc["observer"].to<JsonObject>();
  obs["lat"] = config.lat_deg;
  obs["lon"] = config.lon_deg;
  obs["elevation_m"] = config.elevation_m;
  doc["hostname"] = config.hostname;
  JsonObject w = doc["wifi"].to<JsonObject>();
  w["connected"] = net::online();
  w["ap_mode"] = net::apMode();
  w["ap_name"] = net::apName();
  w["saved_ssid"] = config.wifi_ssid;
  w["ssid"] = net::ssid();
  w["ip"] = net::ip();
  w["rssi"] = net::rssi();
  JsonObject t = doc["time"].to<JsonObject>();
  t["valid"] = net::timeValid();
  t["unix"] = (uint32_t)time(nullptr);  // whole seconds: a double would print as 1.79e9
  JsonObject sys = doc["system"].to<JsonObject>();
  sys["free_heap"] = ESP.getFreeHeap();
  sys["min_free_heap"] = ESP.getMinFreeHeap();
  sys["uptime_s"] = millis() / 1000;
  sys["build"] = __DATE__ " " __TIME__;
  sys["display"] = display::panelName();
  datasite::statusJson(doc["data_site"].to<JsonObject>());
  ratelimit::statusJson(doc["requests"].to<JsonObject>());
  sendJson(200, doc);
}

static void handleObserver() {
  JsonDocument body;
  if (!readBody(body)) return;
  double lat = body["lat"] | config.lat_deg;
  double lon = body["lon"] | config.lon_deg;
  if (lat < -90 || lat > 90 || lon < -180 || lon > 180) return sendError(400, "Latitude or longitude out of range");
  config.lat_deg = lat;
  config.lon_deg = lon;
  config.elevation_m = body["elevation_m"] | config.elevation_m;
  saveConfig();
  handleSettings();
}

static void handleWifi() {
  JsonDocument body;
  if (!readBody(body)) return;
  String ssid = body["ssid"] | "";
  ssid.trim();
  if (ssid.isEmpty()) return sendError(400, "Give the network name");
  JsonDocument doc;
  doc["ok"] = true;
  doc["message"] = "Joining \"" + ssid + "\". If it works, this page moves to the new network.";
  sendJson(200, doc);
  // Reply first: switching networks drops this connection.
  delay(200);
  net::setCredentials(ssid, body["password"] | "");
}

static void handleWifiScan() {
  int n = WiFi.scanNetworks(false, false);
  JsonDocument doc;
  JsonArray arr = doc["networks"].to<JsonArray>();
  for (int i = 0; i < n; i++) {
    String s = WiFi.SSID(i);
    if (s.isEmpty()) continue;
    bool dup = false;
    for (JsonObject o : arr)
      if (s == o["ssid"].as<String>()) dup = true;
    if (dup) continue;
    JsonObject o = arr.add<JsonObject>();
    o["ssid"] = s;
    o["rssi"] = WiFi.RSSI(i);
    o["secure"] = WiFi.encryptionType(i) != WIFI_AUTH_OPEN;
  }
  WiFi.scanDelete();
  sendJson(200, doc);
}

// ---------------------------------------------------------------- dispatch

static void route() {
  String path = server.uri();
  HTTPMethod m = server.method();
  if (!path.startsWith("/api/")) {
    // Anything else gets the page: it's a single-page app, and in setup (AP)
    // mode this makes phones' captive-portal checks open it.
    if (m == HTTP_GET) return sendIndex();
    return sendError(404, "Not found");
  }
  auto seg = pathSegments(path);
  if (seg.size() >= 2 && seg[1] == "lists") return handleLists(seg);
  struct Route {
    HTTPMethod method;
    const char *path;
    void (*fn)();
  };
  static const Route routes[] = {
      {HTTP_GET, "/api/status", handleStatus},
      {HTTP_GET, "/api/search", handleSearch},
      {HTTP_POST, "/api/active-target", handleActiveTarget},
      {HTTP_POST, "/api/horizon-mode", handleHorizonMode},
      {HTTP_GET, "/api/servo/status", handleServoStatus},
      {HTTP_POST, "/api/servo/torque", handleTorque},
      {HTTP_POST, "/api/servo/point", handlePoint},
      {HTTP_GET, "/api/calibration", handleCalibration},
      {HTTP_POST, "/api/calibration/reference", handleCalibrationReference},
      {HTTP_POST, "/api/calibration/directions", handleCalibrationDirections},
      {HTTP_POST, "/api/calibration/offsets", handleCalibrationOffsets},
      {HTTP_POST, "/api/calibration/limits", handleCalibrationLimits},
      {HTTP_GET, "/api/settings", handleSettings},
      {HTTP_POST, "/api/settings/observer", handleObserver},
      {HTTP_POST, "/api/wifi", handleWifi},
      {HTTP_GET, "/api/wifi/scan", handleWifiScan},
  };
  for (const auto &r : routes)
    if (r.method == m && path == r.path) return r.fn();
  sendError(404, "Unknown API path " + path);
}

// Out of memory in a handler (e.g. while the background task is busy too)
// fails that request instead of rebooting the board. Locks are RAII, so
// they're released as the exception unwinds.
static void routeSafely() {
  try {
    route();
  } catch (const std::bad_alloc &) {
    Serial.printf("web: out of memory handling %s (%lu bytes free)\n", server.uri().c_str(),
                  (unsigned long)ESP.getFreeHeap());
    try {
      sendError(503, "The pointer ran short of memory; try again in a moment.");
    } catch (const std::bad_alloc &) {
    }
  }
}

void begin() {
  server.onNotFound(routeSafely);
  server.begin();
}

void loop() { server.handleClient(); }

}  // namespace web

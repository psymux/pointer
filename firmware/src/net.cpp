#include "net.h"

#include <DNSServer.h>
#include <ESPmDNS.h>
#include <HTTPClient.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <sys/time.h>

#include "config.h"

namespace net {

static DNSServer dns;
static bool ap_up = false;
static bool mdns_up = false;
static uint32_t last_attempt = 0;
static String ap_name;

static constexpr uint32_t CONNECT_TIMEOUT_MS = 20000;
static constexpr uint32_t RETRY_MS = 60000;

static void startAp() {
  if (ap_up) return;
  WiFi.mode(config.wifi_ssid.length() ? WIFI_AP_STA : WIFI_AP);
  WiFi.softAP(ap_name.c_str());  // open network: only used for setup
  dns.start(53, "*", WiFi.softAPIP());  // captive portal: every name -> us
  ap_up = true;
  Serial.printf("wifi: setup access point \"%s\" at http://%s/\n", ap_name.c_str(),
                WiFi.softAPIP().toString().c_str());
}

static void stopAp() {
  if (!ap_up) return;
  dns.stop();
  WiFi.softAPdisconnect(true);
  WiFi.mode(WIFI_STA);
  ap_up = false;
  Serial.println("wifi: setup access point closed");
}

static void connectSta() {
  if (!config.wifi_ssid.length()) return;
  Serial.printf("wifi: joining \"%s\"\n", config.wifi_ssid.c_str());
  WiFi.begin(config.wifi_ssid.c_str(), config.wifi_password.c_str());
  last_attempt = millis();
}

void begin() {
  uint8_t mac[6];
  WiFi.macAddress(mac);
  ap_name = "Pointer-" + String(mac[4] << 8 | mac[5], HEX);
  ap_name.toUpperCase();
  ap_name.replace("POINTER", "Pointer");
  WiFi.persistent(false);  // credentials live in config.json, not NVS
  WiFi.setHostname(config.hostname.c_str());
  WiFi.mode(WIFI_STA);
  configTime(0, 0, "pool.ntp.org", "time.google.com", "time.cloudflare.com");
  if (config.wifi_ssid.length()) connectSta();
  else startAp();
}

void loop() {
  if (ap_up) dns.processNextRequest();
  bool connected = WiFi.status() == WL_CONNECTED;
  if (connected) {
    if (!mdns_up) {
      mdns_up = MDNS.begin(config.hostname.c_str());
      if (mdns_up) MDNS.addService("http", "tcp", 80);
      Serial.printf("wifi: connected to \"%s\", http://%s/ (http://%s.local/)\n", config.wifi_ssid.c_str(),
                    WiFi.localIP().toString().c_str(), config.hostname.c_str());
    }
    if (ap_up) stopAp();
    return;
  }
  if (mdns_up) {
    MDNS.end();
    mdns_up = false;
  }
  // Not connected: after the first attempt times out, open the setup AP
  // (keeping STA retries going in the background).
  if (config.wifi_ssid.length() && millis() - last_attempt > CONNECT_TIMEOUT_MS) {
    startAp();
    if (millis() - last_attempt > RETRY_MS) connectSta();
  }
}

bool online() { return WiFi.status() == WL_CONNECTED; }
bool apMode() { return ap_up; }
bool timeValid() { return time(nullptr) > 1700000000; }

double nowUnix() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  return tv.tv_sec + tv.tv_usec / 1e6;
}

String ip() { return online() ? WiFi.localIP().toString() : (ap_up ? WiFi.softAPIP().toString() : String()); }
String ssid() { return online() ? WiFi.SSID() : String(); }
String apName() { return ap_name; }
int rssi() { return online() ? WiFi.RSSI() : 0; }

void setCredentials(const String &s, const String &p) {
  config.wifi_ssid = s;
  config.wifi_password = p;
  saveConfig();
  WiFi.disconnect();
  if (ap_up) WiFi.mode(WIFI_AP_STA);
  connectSta();
}

String urlEncode(const String &s) {
  String out;
  const char *hex = "0123456789ABCDEF";
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (isalnum((unsigned char)c) || c == '-' || c == '_' || c == '.' || c == '~') {
      out += c;
    } else {
      out += '%';
      out += hex[(c >> 4) & 0xF];
      out += hex[c & 0xF];
    }
  }
  return out;
}

// GET url and, on a 200, hand the open connection to read(), which returns
// the status to report. Everything else (no network, TLS failure, non-200)
// returns before read() with err set.
static int withGet(const String &url, const char *root_ca, uint32_t timeout_ms, String &err,
                   const std::function<int(HTTPClient &, WiFiClient *)> &read) {
  if (!online()) {
    err = "no internet connection";
    return -1;
  }
  WiFiClientSecure client;
  if (root_ca) client.setCACert(root_ca);
  else client.setInsecure();  // public, non-secret data only (TLEs, ephemerides)
  HTTPClient http;
  http.useHTTP10(true);  // no chunked encoding, so the body can be read as lines
  http.setTimeout(timeout_ms);
  http.setConnectTimeout(timeout_ms);
  http.setUserAgent("pointer-esp32/1.0");
  if (!http.begin(client, url)) {
    err = "bad URL";
    return -1;
  }
  int code = http.GET();
  if (code != HTTP_CODE_OK) {
    err = code > 0 ? "HTTP " + String(code) : http.errorToString(code);
    // A refused certificate shows up only as a failed connection; say so.
    char buf[96];
    if (code < 0 && root_ca && client.lastError(buf, sizeof buf)) err += String(" (TLS: ") + buf + ")";
    http.end();
    return code;
  }
  code = read(http, http.getStreamPtr());
  http.end();
  return code;
}

int getLines(const String &url, const std::function<bool(const String &)> &onLine, String &err,
             uint32_t timeout_ms, const char *root_ca) {
  return withGet(url, root_ca, timeout_ms, err, [&](HTTPClient &http, WiFiClient *stream) {
    String line;
    bool stopped = false;
    uint32_t last_data = millis();
    while (http.connected() || stream->available()) {
      if (!stream->available()) {
        if (millis() - last_data > timeout_ms) {
          err = "timed out reading reply";
          return -1;
        }
        delay(2);
        continue;
      }
      last_data = millis();
      int c = stream->read();
      if (c == '\n') {
        if (line.endsWith("\r")) line.remove(line.length() - 1);
        if (!onLine(line)) {
          stopped = true;
          break;
        }
        line = "";
      } else if (line.length() < 2048) {
        line += (char)c;
      }
    }
    if (!stopped && line.length()) onLine(line);
    return (int)HTTP_CODE_OK;
  });
}

int getJson(const String &url, JsonDocument &doc, const JsonDocument *filter, String &err, uint32_t timeout_ms,
            const char *root_ca) {
  return withGet(url, root_ca, timeout_ms, err, [&](HTTPClient &, WiFiClient *stream) {
    DeserializationError e = filter ? deserializeJson(doc, *stream, DeserializationOption::Filter(*filter))
                                    : deserializeJson(doc, *stream);
    if (e) {
      err = String("JSON: ") + e.c_str();
      return -1;
    }
    return (int)HTTP_CODE_OK;
  });
}

int getText(const String &url, String &body, String &err, size_t max_bytes, uint32_t timeout_ms,
            const char *root_ca) {
  body = "";
  return getLines(
      url,
      [&](const String &l) {
        body += l;
        body += '\n';
        return body.length() < max_bytes;
      },
      err, timeout_ms, root_ca);
}

}  // namespace net

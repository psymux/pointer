#include "net.h"

#include <DNSServer.h>
#include <ESPmDNS.h>
#include <HTTPClient.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <sys/time.h>

#include <atomic>
#include <mutex>

#include "config.h"
#include "ratelimit.h"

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
//
// One request at a time: each TLS session takes ~40 KB of heap, and a web
// search running alongside a background fetch ran the classic ESP32 out of
// memory. Recursive so a callback that fetched again couldn't deadlock.
static std::recursive_mutex request_mu;
// Requests from the background task wait while one from anywhere else (a
// web handler: someone is waiting for the page) is queued, so a list
// refresh can't keep a search waiting for tens of seconds.
static TaskHandle_t background_task = nullptr;
static std::atomic<int> foreground_waiting{0};
// Requests from other tasks waiting or running: the background task holds
// off its own heavy work meanwhile (foregroundBusy()), as a TLS session
// takes ~70 KB and the two together ran the heap out.
static std::atomic<int> foreground_active{0};

void markBackgroundTask() { background_task = xTaskGetCurrentTaskHandle(); }
bool foregroundBusy() { return foreground_active.load() > 0; }

// "https://celestrak.org/NORAD/..." -> "celestrak.org"
static String hostOf(const String &url) {
  int start = url.indexOf("://");
  start = start < 0 ? 0 : start + 3;
  int end = start;
  while (end < (int)url.length() && url[end] != '/' && url[end] != ':' && url[end] != '?') end++;
  String host = url.substring(start, end);
  host.toLowerCase();
  return host;
}

static int withGet(const String &url, const char *root_ca, uint32_t timeout_ms, String &err,
                   const std::function<int(HTTPClient &, WiFiClient *)> &read) {
  if (!online()) {
    err = "no internet connection";
    return -1;
  }
  uint32_t t_start = millis();
  bool background = background_task && xTaskGetCurrentTaskHandle() == background_task;
  struct Active {
    bool on;
    explicit Active(bool fg) : on(fg) { if (on) foreground_active++; }
    ~Active() { if (on) foreground_active--; }
  } active(!background);
  if (background)
    while (foreground_waiting.load() > 0) vTaskDelay(pdMS_TO_TICKS(50));
  else
    foreground_waiting++;
  request_mu.lock();
  if (!background) foreground_waiting--;
  std::lock_guard<std::recursive_mutex> one_at_a_time(request_mu, std::adopt_lock);
  // Every request is logged against its host's limit, which survives reboots.
  if (!ratelimit::allow(hostOf(url), err)) return RATE_LIMITED;
  uint32_t t_locked = millis(), t_headers = 0;
  // Slow requests are worth knowing about: say where the time went.
  struct SlowLog {
    const String &url;
    uint32_t &start, &locked, &headers;
    ~SlowLog() {
      uint32_t now = millis();
      if (now - start > 3000)
        Serial.printf("net: %lu ms (queued %lu, connect+headers %lu, body %lu): %s\n", (unsigned long)(now - start),
                      (unsigned long)(locked - start), (unsigned long)((headers ? headers : now) - locked),
                      (unsigned long)(headers ? now - headers : 0), url.c_str());
    }
  } slow_log{url, t_start, t_locked, t_headers};
  // A TLS handshake occasionally fails inside mbedTLS for lack of memory
  // (-141) on the classic ESP32 and works on the next try, so a connection
  // that fails before any reply gets one retry. The retry goes through the
  // rate limit too: for Celestrak or Horizons its minimum gap refuses it.
  for (int attempt = 0;; attempt++) {
    WiFiClientSecure client;
    if (root_ca) client.setCACert(root_ca);
    else client.setInsecure();  // public, non-secret data only (TLEs, ephemerides)
    // The handshake has its own timeout (120 s by default), which held the
    // single request slot, and with it the web server, for two minutes.
    client.setHandshakeTimeout((timeout_ms + 999) / 1000);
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
      char buf[96] = "";
      int tls_code = code < 0 ? client.lastError(buf, sizeof buf) : 0;
      if (tls_code) {
        Serial.printf("net: TLS failed (try %d, %d: %s) with %lu bytes free, largest block %lu: %s\n", attempt + 1,
                      tls_code, buf, (unsigned long)ESP.getFreeHeap(), (unsigned long)ESP.getMaxAllocHeap(),
                      url.c_str());
        // -141 is PSA_ERROR_INSUFFICIENT_MEMORY; mbedTLS 4 reports the same
        // shortage as "UNKNOWN ERROR CODE (0080) : (000D)" or "(3B00)". Say
        // what it means rather than the codes.
        bool no_memory = tls_code == -141 || strstr(buf, "(0080)") || strstr(buf, "(3B00)");
        err = no_memory ? String("not enough memory for a secure connection just now; try again in a moment")
                        : err + " (TLS: " + buf + ")";
      }
      http.end();
      if (code < 0 && attempt == 0) {  // no reply at all: try once more
        delay(500);
        if (!ratelimit::allow(hostOf(url), err)) return RATE_LIMITED;  // the retry counts too
        continue;
      }
      return code;
    }
    t_headers = millis();
    code = read(http, http.getStreamPtr());
    http.end();
    return code;
  }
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

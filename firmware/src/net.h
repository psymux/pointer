// Wi-Fi, time and HTTPS fetches.
//
// With saved credentials the pointer joins that network; if it can't (or has
// none) it opens a setup access point "Pointer-XXXX" whose web UI has a Wi-Fi
// form. The clock comes from NTP; nothing is tracked until it's set.
#pragma once
#include <Arduino.h>
#include <ArduinoJson.h>

#include <functional>

namespace net {

void begin();
void loop();                     // call often from loop()
bool online();                   // joined a network with internet access
bool apMode();                   // setup access point is up
bool timeValid();                // NTP has set the clock
double nowUnix();                // seconds, with sub-second fraction
String ip();
String ssid();
String apName();
int rssi();
// Save new credentials and reconnect (also leaves AP mode if it works).
void setCredentials(const String &ssid, const String &password);

// Returned (with err "rate limit: ...") when the host is over its request
// limit (see ratelimit.h); nothing was sent.
constexpr int RATE_LIMITED = -100;

// HTTPS GET. onLine is called for each line of the body (without CR/LF);
// return false from it to stop early. Returns the HTTP status (or a
// negative HTTPClient error, or RATE_LIMITED) and fills err on failure. With root_ca (PEM,
// one or more certificates) the server's chain must verify against it;
// without, the certificate isn't checked.
int getLines(const String &url, const std::function<bool(const String &)> &onLine, String &err,
             uint32_t timeout_ms = 15000, const char *root_ca = nullptr);
// HTTPS GET of a small body into a String (capped at max_bytes).
int getText(const String &url, String &body, String &err, size_t max_bytes = 32768, uint32_t timeout_ms = 15000,
            const char *root_ca = nullptr);
// HTTPS GET of a JSON body, parsed straight from the stream (through filter,
// if it isn't null, to keep only the fields needed). 200 only on success.
int getJson(const String &url, JsonDocument &doc, const JsonDocument *filter, String &err,
            uint32_t timeout_ms = 15000, const char *root_ca = nullptr);
String urlEncode(const String &s);
// Call from the background fetch task: its requests then give way to
// queued requests from other tasks (web handlers). One request runs at a
// time either way.
void markBackgroundTask();
// A request from another task (a web handler) is waiting or running.
bool foregroundBusy();

}  // namespace net

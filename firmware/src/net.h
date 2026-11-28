// Wi-Fi, time and HTTPS fetches.
//
// With saved credentials the pointer joins that network; if it can't (or has
// none) it opens a setup access point "Pointer-XXXX" whose web UI has a Wi-Fi
// form. The clock comes from NTP; nothing is tracked until it's set.
#pragma once
#include <Arduino.h>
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

// HTTPS GET. onLine is called for each line of the body (without CR/LF);
// return false from it to stop early. Returns the HTTP status (or a
// negative HTTPClient error) and fills err on failure.
int getLines(const String &url, const std::function<bool(const String &)> &onLine, String &err,
             uint32_t timeout_ms = 15000);
// HTTPS GET of a small body into a String (capped at max_bytes).
int getText(const String &url, String &body, String &err, size_t max_bytes = 32768, uint32_t timeout_ms = 15000);
String urlEncode(const String &s);

}  // namespace net

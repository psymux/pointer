// Per-host request limits, kept on flash so a reboot (or a crash loop)
// can't reset them: the pointer must never flood a site, however its other
// code misbehaves. Celestrak firewalled this network on 28 Nov 2026 after a
// few reboots' worth of repeated lookups.
//
// Every HTTPS request goes through allow() first (net::withGet does this).
// Each host has an hourly budget and a minimum gap between requests; a
// request over either is refused without connecting. The log of each host's
// last request and count this hour is /net/hosts.json.
#pragma once
#include <Arduino.h>
#include <ArduinoJson.h>

namespace ratelimit {

// Records the request and returns true, or returns false with err set if
// host is over its limit. host is the URL's host name.
bool allow(const String &host, String &err);
// Each host: last request (unix), requests this hour, the limit.
void statusJson(JsonObject o);
void print();  // the same, for the serial monitor ("hosts")

}  // namespace ratelimit

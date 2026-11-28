#include "ratelimit.h"

#include <LittleFS.h>

#include <map>
#include <mutex>

namespace ratelimit {

namespace {

struct Policy {
  const char *host;  // matches this host and its subdomains; nullptr = default
  uint16_t per_hour;
  uint16_t min_gap_s;
};

// Celestrak asks for no more than one download of the same data per 2 h
// and blocks clients that keep asking for objects it has no data for; with
// the data site, the pointer shouldn't need it at all. Horizons asks for
// reasonable, sequential use. The data site (GitHub Pages) is ours, but a
// loop fetching it is still a bug worth stopping.
const Policy POLICIES[] = {
    {"celestrak.org", 12, 5},
    {"ssd.jpl.nasa.gov", 30, 2},
    {nullptr, 300, 0},
};

const char *LOG_PATH = "/net/hosts.json";
constexpr uint32_t WINDOW_S = 3600;

struct Entry {
  uint32_t window_start = 0;  // unix
  uint16_t count = 0;         // requests since window_start
  uint32_t last = 0;          // unix time of the last request
  uint32_t last_ms = 0;       // millis() of the last request (gap before NTP)
};

std::mutex mu;
std::map<String, Entry> hosts;
bool loaded = false;

const Policy &policyFor(const String &host) {
  for (const auto &p : POLICIES) {
    if (!p.host) return p;
    String h(p.host);
    if (host == h || host.endsWith("." + h)) return p;
  }
  return POLICIES[sizeof POLICIES / sizeof POLICIES[0] - 1];
}

bool clockSet() { return time(nullptr) > 1700000000; }

void load() {  // with mu held
  if (loaded) return;
  loaded = true;
  File f = LittleFS.open(LOG_PATH, "r");
  if (!f) return;
  JsonDocument doc;
  if (!deserializeJson(doc, f)) {
    for (JsonPair kv : doc.as<JsonObject>()) {
      Entry e;
      e.window_start = kv.value()["window_start"] | 0;
      e.count = kv.value()["count"] | 0;
      e.last = kv.value()["last"] | 0;
      hosts[kv.key().c_str()] = e;
    }
  }
  f.close();
}

void save() {  // with mu held
  JsonDocument doc;
  for (auto &kv : hosts) {
    JsonObject o = doc[kv.first].to<JsonObject>();
    o["window_start"] = kv.second.window_start;
    o["count"] = kv.second.count;
    o["last"] = kv.second.last;
  }
  if (!LittleFS.exists("/net")) LittleFS.mkdir("/net");
  File f = LittleFS.open("/net/hosts.tmp", "w");
  if (!f) return;
  serializeJson(doc, f);
  f.close();
  LittleFS.rename("/net/hosts.tmp", LOG_PATH);
}

}  // namespace

bool allow(const String &host, String &err) {
  std::lock_guard<std::mutex> l(mu);
  load();
  const Policy &p = policyFor(host);
  Entry &e = hosts[host];
  uint32_t now_ms = millis();
  bool clock = clockSet();
  uint32_t now = clock ? (uint32_t)time(nullptr) : 0;

  // Minimum gap: by the clock if set (so it holds across a reboot), else by
  // uptime.
  if (p.min_gap_s) {
    bool too_soon = clock && e.last && now >= e.last ? now - e.last < p.min_gap_s
                                                      : e.last_ms && now_ms - e.last_ms < p.min_gap_s * 1000u;
    if (too_soon) {
      err = "rate limit: " + host + " was asked less than " + String(p.min_gap_s) + " s ago";
      return false;
    }
  }
  if (clock) {
    if (!e.window_start || now < e.window_start || now - e.window_start >= WINDOW_S) {
      e.window_start = now;
      e.count = 0;
    }
    if (e.count >= p.per_hour) {
      uint32_t wait = WINDOW_S - (now - e.window_start);
      err = "rate limit: " + host + " has had " + String(e.count) + " requests this hour; next in " +
            String(wait / 60 + 1) + " min";
      Serial.printf("ratelimit: refused %s (%u this hour)\n", host.c_str(), (unsigned)e.count);
      return false;
    }
  }
  e.count++;
  e.last = now;
  e.last_ms = now_ms;
  // Logged on every request, so no reboot or crash loop loses any of the
  // count. The file is <200 bytes and LittleFS levels wear: even 300 writes
  // an hour is years of flash life.
  if (clock) save();
  return true;
}

void statusJson(JsonObject o) {
  std::lock_guard<std::mutex> l(mu);
  load();
  uint32_t now = time(nullptr);
  for (auto &kv : hosts) {
    JsonObject h = o[kv.first].to<JsonObject>();
    bool in_window = kv.second.window_start && now - kv.second.window_start < WINDOW_S;
    h["last_unix"] = kv.second.last;
    h["this_hour"] = in_window ? kv.second.count : 0;
    h["per_hour"] = policyFor(kv.first).per_hour;
  }
}

void print() {
  std::lock_guard<std::mutex> l(mu);
  load();
  uint32_t now = time(nullptr);
  if (hosts.empty()) Serial.println("hosts: no requests logged yet");
  for (auto &kv : hosts) {
    const Entry &e = kv.second;
    bool in_window = e.window_start && now - e.window_start < WINDOW_S;
    Serial.printf("hosts: %-24s last %5lu s ago, %3u/%u this hour\n", kv.first.c_str(),
                  e.last && now >= e.last ? (unsigned long)(now - e.last) : 0UL, in_window ? (unsigned)e.count : 0u,
                  (unsigned)policyFor(kv.first).per_hour);
  }
}

}  // namespace ratelimit

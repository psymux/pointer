#include "datasite.h"

#include <LittleFS.h>

#include <mutex>

#include "config.h"
#include "data_certs.h"
#include "net.h"
#include "targets.h"

namespace datasite {

namespace {

constexpr uint32_t POLL_MS = 3600 * 1000;
constexpr uint32_t RETRY_MS = 300 * 1000;
constexpr uint32_t STALE_S = 48 * 3600;  // TLEs 1-2 days old still aim well; GitHub runs the site's build about daily

std::mutex mu;  // everything below: the fetch task writes, web handlers read
using Lock = std::lock_guard<std::mutex>;

bool have_manifest = false;
uint32_t last_poll_ms = 0;
bool polled_once = false;
bool last_ok = false;
uint32_t generated_unix = 0, tle_updated_unix = 0, spacecraft_count = 0, spacecraft_ok = 0;
String error;

String url(const String &path) {
  String base = config.data_url;
  if (!base.endsWith("/")) base += '/';
  return base + path;
}

// The site's certificate isn't checked by default (as for Celestrak and
// Horizons): on the classic ESP32, one handshake that ran short of memory
// left every later checked connection failing until a reboot (mbedTLS 4),
// cutting the pointer off from the site. The data is public; the risk is a
// party on the network path serving false positions. Build with
// -D DATA_SITE_CHECK_CERT=1 to check against src/data_certs.h (worth trying
// on the ESP32-S3, which has far more memory).
#ifndef DATA_SITE_CHECK_CERT
#define DATA_SITE_CHECK_CERT 0
#endif
const char *ca() {
  return DATA_SITE_CHECK_CERT && config.data_url.startsWith("https://") ? DATA_SITE_ROOT_CAS : nullptr;
}

bool fetchManifest(String &err) {
  JsonDocument doc;
  int code = net::getJson(url("manifest.json"), doc, nullptr, err, 15000, ca());
  if (code != 200) return false;
  if ((doc["schema"] | 0) != 1) {
    err = "manifest schema " + String(doc["schema"] | 0) + ", expected 1";
    return false;
  }
  Lock l(mu);
  generated_unix = doc["generated_unix"] | 0;
  tle_updated_unix = doc["tle"]["updated_unix"] | 0;
  spacecraft_count = doc["spacecraft"]["count"] | 0;
  spacecraft_ok = doc["spacecraft"]["with_ephemeris"] | 0;
  have_manifest = true;
  return true;
}

Ephem ephemFromStatus(const char *s) {
  if (!s) return Ephem::Unknown;
  if (!strcmp(s, "ok")) return Ephem::Ok;
  if (!strcmp(s, "none")) return Ephem::None;
  if (!strcmp(s, "earth-orbit")) return Ephem::EarthOrbit;
  return Ephem::Unknown;
}

// Streams spacecraft/index.txt (id|name|designation|status), one entry at a
// time, so the index never has to fit in memory. onEntry returns false to
// stop.
bool eachSpacecraft(const std::function<bool(const SpacecraftEntry &)> &onEntry, String &err) {
  int code = net::getLines(
      url("spacecraft/index.txt"),
      [&](const String &line) {
        int a = line.indexOf('|'), b = line.indexOf('|', a + 1), c = line.indexOf('|', b + 1);
        if (a < 0 || b < 0 || c < 0) return true;
        SpacecraftEntry e{line.substring(0, a), line.substring(a + 1, b), line.substring(b + 1, c),
                          ephemFromStatus(line.substring(c + 1).c_str())};
        return onEntry(e);
      },
      err, 15000, ca());
  return code == 200;
}

// Lower-cased runs of a-z0-9, as the site's index splits names.
std::vector<String> words(const String &s) {
  std::vector<String> out;
  String w;
  for (size_t i = 0; i <= s.length(); i++) {
    char c = i < s.length() ? tolower((unsigned char)s[i]) : 0;
    if (isalnum((unsigned char)c)) {
      w += c;
    } else if (w.length()) {
      out.push_back(w);
      w = "";
    }
  }
  return out;
}

bool allDigits(const String &s) {
  for (size_t i = 0; i < s.length(); i++)
    if (!isdigit((unsigned char)s[i])) return false;
  return s.length() > 0;
}

}  // namespace

bool enabled() { return config.data_url.length() > 0; }

void fetchTest(int n) {
  for (int pinned = 1; pinned >= 0; pinned--) {
    int ok = 0;
    uint32_t total = 0, worst = 0;
    for (int i = 0; i < n; i++) {
      String body, err;
      uint32_t t = millis();
      int code = net::getText(url("manifest.json"), body, err, 4096, 15000, pinned ? DATA_SITE_ROOT_CAS : nullptr);
      uint32_t dt = millis() - t;
      total += dt;
      worst = max(worst, dt);
      if (code == 200) ok++;
      else Serial.printf("fetchtest: %s #%d: %s (%lu ms)\n", pinned ? "pinned" : "unchecked", i, err.c_str(), (unsigned long)dt);
    }
    Serial.printf("fetchtest: %s certificate: %d/%d ok, mean %lu ms, worst %lu ms, heap %lu, largest block %lu\n",
                  pinned ? "pinned" : "unchecked", ok, n, (unsigned long)(total / max(n, 1)), (unsigned long)worst,
                  (unsigned long)ESP.getFreeHeap(), (unsigned long)ESP.getMaxAllocHeap());
  }
}

// The last manifest check, kept on flash: after a reboot the pointer uses
// the saved manifest and waits out the rest of the hour (or of the 5 minutes
// after a failure) rather than fetching again on every boot.
namespace {

const char *SAVED_PATH = "/net/manifest.json";

void saveCheck(bool ok) {  // with mu held
  JsonDocument doc;
  doc["checked_unix"] = (uint32_t)time(nullptr);
  doc["ok"] = ok;
  doc["url"] = config.data_url;
  if (have_manifest) {
    doc["generated_unix"] = generated_unix;
    doc["tle_updated_unix"] = tle_updated_unix;
    doc["spacecraft_count"] = spacecraft_count;
    doc["spacecraft_ok"] = spacecraft_ok;
  }
  if (!LittleFS.exists("/net")) LittleFS.mkdir("/net");
  File f = LittleFS.open(SAVED_PATH, "w");
  if (!f) return;
  serializeJson(doc, f);
  f.close();
}

void loadCheck() {  // with mu held; once, at the first poll
  File f = LittleFS.open(SAVED_PATH, "r");
  if (!f) return;
  JsonDocument doc;
  bool bad = deserializeJson(doc, f) || doc["url"].as<String>() != config.data_url;
  f.close();
  if (bad) return;
  if (doc["tle_updated_unix"].is<uint32_t>()) {
    generated_unix = doc["generated_unix"] | 0;
    tle_updated_unix = doc["tle_updated_unix"] | 0;
    spacecraft_count = doc["spacecraft_count"] | 0;
    spacecraft_ok = doc["spacecraft_ok"] | 0;
    have_manifest = true;
  }
  uint32_t checked = doc["checked_unix"] | 0, now = time(nullptr);
  bool ok = doc["ok"] | false;
  uint32_t wait_s = (ok ? POLL_MS : RETRY_MS) / 1000;
  if (checked && now >= checked && now - checked < wait_s) {
    // Pretend the check happened at that time, in millis(): the next poll
    // is due when it would have been without the reboot.
    last_poll_ms = millis() - (now - checked) * 1000;
    polled_once = true;
    last_ok = ok;
    Serial.printf("data site: manifest checked %lu s ago, before the restart; next check in %lu s\n",
                  (unsigned long)(now - checked), (unsigned long)(wait_s - (now - checked)));
  }
}

}  // namespace

bool poll() {
  if (!enabled() || !net::online() || !net::timeValid()) return false;
  uint32_t now = millis();
  {
    Lock l(mu);
    static bool loaded = false;
    if (!loaded) {
      loaded = true;
      loadCheck();
    }
    if (polled_once && now - last_poll_ms < (last_ok ? POLL_MS : RETRY_MS)) return false;
    last_poll_ms = now;
    polled_once = true;
  }
  String err;
  bool ok = fetchManifest(err);
  {
    Lock l(mu);
    last_ok = ok;
    error = ok ? "" : err;
    saveCheck(ok);
  }
  if (ok) Serial.printf("data site: TLEs from %lu, %lu/%lu spacecraft with ephemerides\n",
                        (unsigned long)tle_updated_unix, (unsigned long)spacecraft_ok, (unsigned long)spacecraft_count);
  else Serial.printf("data site: manifest: %s\n", err.c_str());
  return true;
}

bool fresh() {
  if (!enabled() || !net::timeValid()) return false;
  Lock l(mu);
  uint32_t now = time(nullptr);
  return have_manifest && now >= tle_updated_unix && now - tle_updated_unix < STALE_S;
}

uint32_t tleUpdated() {
  Lock l(mu);
  return tle_updated_unix;
}

void statusJson(JsonObject o) {
  bool is_fresh = fresh();
  Lock l(mu);
  o["url"] = config.data_url;
  o["fresh"] = is_fresh;
  o["generated_unix"] = generated_unix;
  o["tle_updated_unix"] = tle_updated_unix;
  o["spacecraft_with_ephemeris"] = spacecraft_ok;
  if (error.length()) o["error"] = error; else o["error"] = nullptr;
}

bool tleShard(uint32_t catnr, const std::function<void(const Tle &)> &onTle, String &err) {
  String lines[3];
  int n = 0;
  uint32_t updated = tleUpdated();
  int code = net::getLines(
      url("tle/" + String(catnr / 100) + ".txt"),
      [&](const String &line) {
        lines[n++] = line;
        if (n == 3) {
          n = 0;
          if (lines[1].startsWith("1 ") && lines[2].startsWith("2 ")) {
            Tle t{lines[0], lines[1], lines[2], updated};
            t.name.trim();
            onTle(t);
          } else {
            lines[0] = lines[1];  // out of step: resync on the next line 1
            lines[1] = lines[2];
            n = 2;
          }
        }
        return true;
      },
      err, 15000, ca());
  if (code == 404) err = "no TLE on the data site for " + String(catnr);
  return code == 200;
}

bool searchSatellites(const String &query, int limit, std::vector<SatelliteEntry> &out, String &err) {
  std::vector<String> q = words(query);
  String key;
  for (auto &w : q)
    if (w.length() >= 2 && allDigits(w)) {
      key = "num" + w.substring(0, 2);
      break;
    }
  if (key.isEmpty())
    for (auto &w : q)
      if (w.length() >= 2) {
        key = w.substring(0, 2);
        break;
      }
  if (key.isEmpty()) return true;  // nothing indexable, e.g. "x"
  int code = net::getLines(
      url("search/" + key + ".txt"),
      [&](const String &line) {
        int a = line.indexOf('|'), b = line.indexOf('|', a + 1), c = line.indexOf('|', b + 1);
        if (a < 0 || b < 0 || c < 0) return true;
        String name = line.substring(a + 1, b);
        String lower = name;
        lower.toLowerCase();
        for (auto &w : q)
          if (lower.indexOf(w) < 0) return true;
        out.push_back({line.substring(0, a), name, line.substring(b + 1, c), line.substring(c + 1)});
        return (int)out.size() < limit;
      },
      err, 15000, ca());
  if (code == 404) {
    err = "";
    return true;
  }
  return code == 200;
}

bool searchSpacecraft(const String &query, int limit, std::vector<SpacecraftEntry> &out, String &err) {
  String needle = targets::normalizeName(query);
  if (needle.isEmpty() || limit <= 0) return true;
  // Craft with an ephemeris first, then the rest, each in name order.
  std::vector<SpacecraftEntry> rest;
  int ok_count = 0;
  bool ok = eachSpacecraft(
      [&](const SpacecraftEntry &s) {
        if (targets::normalizeName(s.name).indexOf(needle) < 0 && targets::normalizeName(s.designation) != needle &&
            s.id != query)
          return true;
        if (s.ephem == Ephem::Ok) {
          out.push_back(s);
          ok_count++;
        } else if ((int)rest.size() < limit) {
          rest.push_back(s);
        }
        return ok_count < limit;
      },
      err);
  if (!ok) return false;
  for (auto &s : rest)
    if ((int)out.size() < limit) out.push_back(s);
  return true;
}

bool findSpacecraft(const String &id, SpacecraftEntry &out, String &err) {
  bool found = false;
  bool ok = eachSpacecraft(
      [&](const SpacecraftEntry &s) {
        if (s.id != id) return true;
        out = s;
        found = true;
        return false;
      },
      err);
  if (ok && !found) err = "spacecraft " + id + " isn't on the data site";
  return ok && found;
}

bool ephemeris(const String &id, size_t max_samples, const std::function<void(const GeoSample &)> &onSample,
               String &err) {
  double now = net::nowUnix();
  GeoSample before{};
  bool have_before = false;
  size_t count = 0;
  int code = net::getLines(
      url("spacecraft/" + id + ".csv"),
      [&](const String &line) {
        if (line.isEmpty() || line[0] == '#') return true;
        const char *p = line.c_str();
        char *end;
        double jd = strtod(p, &end);
        float ra = strtof(end + 1, &end);
        float dec = strtof(end + 1, &end);
        float dist = strtof(end + 1, &end);
        GeoSample s{(jd - 2440587.5) * 86400.0, ra, dec, dist};
        if (s.unix < now) {
          before = s;
          have_before = true;
          return true;
        }
        if (count == 0 && have_before) {
          onSample(before);
          count++;
        }
        onSample(s);
        return ++count < max_samples;
      },
      err, 20000, ca());
  if (code == 404) {
    err = "no ephemeris";
    return false;
  }
  if (code != 200) return false;
  if (count < 2) {
    err = "the data site's ephemeris for " + id + " has run out";
    return false;
  }
  return true;
}

}  // namespace datasite

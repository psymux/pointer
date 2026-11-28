#include "datasite.h"

#include <mutex>

#include "config.h"
#include "data_certs.h"
#include "net.h"
#include "targets.h"

namespace datasite {

namespace {

constexpr uint32_t POLL_MS = 3600 * 1000;
constexpr uint32_t RETRY_MS = 300 * 1000;
constexpr uint32_t STALE_S = 24 * 3600;

std::mutex mu;  // everything below: the fetch task writes, web handlers read
using Lock = std::lock_guard<std::mutex>;

bool have_manifest = false;
uint32_t last_poll_ms = 0;
bool polled_once = false;
bool last_ok = false;
uint32_t generated_unix = 0, tle_updated_unix = 0, spacecraft_count = 0, spacecraft_ok = 0;
String spacecraft_sha, error;

// The spacecraft index, kept until the manifest says it changed.
std::vector<SpacecraftEntry> sc_index;
String sc_index_sha;

String url(const String &path) {
  String base = config.data_url;
  if (!base.endsWith("/")) base += '/';
  return base + path;
}

const char *ca() { return config.data_url.startsWith("https://") ? DATA_SITE_ROOT_CAS : nullptr; }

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
  spacecraft_sha = doc["spacecraft"]["sha256"] | "";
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

// Loads the spacecraft index unless the cached copy is current.
bool loadSpacecraft(String &err) {
  String want;
  {
    Lock l(mu);
    if (!sc_index.empty() && sc_index_sha == spacecraft_sha) return true;
    want = spacecraft_sha;
  }
  JsonDocument filter;
  filter[0]["id"] = true;
  filter[0]["name"] = true;
  filter[0]["designation"] = true;
  filter[0]["status"] = true;
  JsonDocument doc;
  if (net::getJson(url("spacecraft/index.json"), doc, &filter, err, 20000, ca()) != 200) {
    Lock l(mu);
    return !sc_index.empty();  // an older index beats none
  }
  std::vector<SpacecraftEntry> fresh_index;
  for (JsonObject o : doc.as<JsonArray>())
    fresh_index.push_back({o["id"] | "", o["name"] | "", o["designation"] | "", ephemFromStatus(o["status"])});
  Lock l(mu);
  sc_index.swap(fresh_index);
  sc_index_sha = want;
  return true;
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

bool poll() {
  if (!enabled() || !net::online()) return false;
  uint32_t now = millis();
  {
    Lock l(mu);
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
  if (!loadSpacecraft(err)) return false;
  err = "";
  String needle = targets::normalizeName(query);
  Lock l(mu);
  // Craft with an ephemeris first, then the rest, each in index (name) order.
  for (int pass = 0; pass < 2; pass++)
    for (auto &s : sc_index) {
      if ((int)out.size() >= limit) return true;
      if ((s.ephem == Ephem::Ok) != (pass == 0)) continue;
      if (targets::normalizeName(s.name).indexOf(needle) >= 0 || targets::normalizeName(s.designation) == needle ||
          s.id == query)
        out.push_back(s);
    }
  return true;
}

bool findSpacecraft(const String &id, SpacecraftEntry &out, String &err) {
  if (!loadSpacecraft(err)) return false;
  Lock l(mu);
  for (auto &s : sc_index)
    if (s.id == id) {
      out = s;
      return true;
    }
  err = "spacecraft " + id + " isn't on the data site";
  return false;
}

bool ephemeris(const String &id, std::vector<GeoSample> &out, size_t max_samples, String &err) {
  out.clear();
  double now = net::nowUnix();
  GeoSample before{};
  bool have_before = false;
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
        if (out.empty() && have_before) out.push_back(before);
        out.push_back(s);
        return out.size() < max_samples;
      },
      err, 20000, ca());
  if (code == 404) {
    err = "no ephemeris";
    return false;
  }
  if (code != 200) return false;
  if (out.size() < 2) {
    err = "the data site's ephemeris for " + id + " has run out";
    return false;
  }
  return true;
}

}  // namespace datasite

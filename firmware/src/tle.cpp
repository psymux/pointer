#include "tle.h"

#include <LittleFS.h>

#include <algorithm>
#include <map>
#include <mutex>

#include "datasite.h"
#include "net.h"

static const char *CELESTRAK = "https://celestrak.org/NORAD/elements/gp.php";
static const char *ALPHA5 = "ABCDEFGHJKLMNPQRSTUVWXYZ";  // skips I and O

String Tle::catnr() const {
  String raw = line1.substring(2, 7);
  raw.trim();
  if (raw.length() && isalpha((unsigned char)raw[0])) {
    const char *p = strchr(ALPHA5, toupper(raw[0]));
    if (p) return String(10 + (p - ALPHA5)) + raw.substring(1);
  }
  while (raw.length() > 1 && raw[0] == '0') raw.remove(0, 1);
  return raw;
}

namespace tle {

static std::map<String, Tle> ram;
// Failed fetches, so the background refresher doesn't hammer Celestrak for
// objects it has no data for (e.g. classified payloads).
static std::map<String, uint32_t> failed;
static constexpr uint32_t FAIL_BACKOFF_S = 6 * 3600;
// The web handlers and the background fetch task both use the cache.
// Held only around map and file access, never across a fetch.
static std::recursive_mutex mu;
using Lock = std::lock_guard<std::recursive_mutex>;

static String pathFor(const String &catnr) { return "/tle/" + catnr + ".txt"; }

std::vector<Tle> parse(const String &text) {
  std::vector<Tle> out;
  std::vector<String> lines;
  int start = 0;
  while (start < (int)text.length()) {
    int end = text.indexOf('\n', start);
    if (end < 0) end = text.length();
    String l = text.substring(start, end);
    l.trim();
    if (l.length()) lines.push_back(l);
    start = end + 1;
  }
  for (size_t i = 0; i + 2 < lines.size();) {
    if (lines[i + 1].startsWith("1 ") && lines[i + 2].startsWith("2 ")) {
      out.push_back({lines[i], lines[i + 1], lines[i + 2], 0});
      i += 3;
    } else {
      i++;
    }
  }
  return out;
}

void store(const Tle &t) {
  Lock l(mu);
  String c = t.catnr();
  ram[c] = t;
  failed.erase(c);
  File f = LittleFS.open(pathFor(c), "w", true);
  if (!f) return;
  f.printf("%lu\n%s\n%s\n%s\n", (unsigned long)t.fetched, t.name.c_str(), t.line1.c_str(), t.line2.c_str());
  f.close();
}

bool cached(const String &catnr, Tle &out) {
  Lock l(mu);
  auto it = ram.find(catnr);
  if (it != ram.end()) {
    out = it->second;
    return true;
  }
  File f = LittleFS.open(pathFor(catnr), "r");
  if (!f) return false;
  Tle t;
  t.fetched = f.readStringUntil('\n').toInt();
  t.name = f.readStringUntil('\n');
  t.line1 = f.readStringUntil('\n');
  t.line2 = f.readStringUntil('\n');
  f.close();
  t.name.trim(); t.line1.trim(); t.line2.trim();
  if (!t.line1.startsWith("1 ") || !t.line2.startsWith("2 ")) return false;
  ram[catnr] = t;
  out = t;
  return true;
}

void remember(const Tle &t) {
  Lock l(mu);
  ram[t.catnr()] = t;
}

// Within the TTL, or as new as anything the data site has: refetching then
// would only bring back the same elements.
static bool fresh(const Tle &t) {
  uint32_t now = time(nullptr);
  if (t.fetched && now >= t.fetched && now - t.fetched < TTL_SECONDS) return true;
  return datasite::fresh() && t.fetched >= datasite::tleUpdated();
}

// From the data site's file for catnr. Every TLE in that file whose catalog
// number is in also, and stale here, is refreshed too (one request instead of
// several, as list items often share a file).
static bool fromSite(const String &catnr, Tle &out, String &err, const std::vector<String> *also = nullptr) {
  bool found = false;
  bool ok = datasite::tleShard(
      catnr.toInt(),
      [&](const Tle &t) {
        String c = t.catnr();
        if (c == catnr) {
          out = t;
          found = true;
          store(t);
        } else if (also && std::find(also->begin(), also->end(), c) != also->end()) {
          Tle mine;
          if (!cached(c, mine) || !fresh(mine)) store(t);
        }
      },
      err);
  if (ok && !found) err = "not on the data site";
  return ok && found;
}

static bool fetchCatnr(const String &catnr, Tle &out, String &err) {
  // The data site first; Celestrak directly if the site is stale or
  // unreachable, or doesn't carry this object (it has the active group).
  if (datasite::fresh()) {
    String e;
    if (fromSite(catnr, out, e)) return true;
    Serial.printf("tle: %s: data site: %s; trying Celestrak\n", catnr.c_str(), e.c_str());
  }
  String body;
  int code = net::getText(String(CELESTRAK) + "?CATNR=" + catnr + "&FORMAT=TLE", body, err, 1024);
  if (code != 200) return false;
  auto found = parse(body);
  if (found.empty()) {
    err = "no TLE found for catalog number " + catnr;
    Lock l(mu);
    failed[catnr] = time(nullptr);
    return false;
  }
  out = found[0];
  out.fetched = time(nullptr);
  store(out);
  return true;
}

bool get(const String &catnr, Tle &out, String &err) {
  Tle c;
  bool have = cached(catnr, c);
  if (have && fresh(c)) {
    out = c;
    return true;
  }
  if (fetchCatnr(catnr, out, err)) return true;
  if (have) {  // stale beats nothing: TLEs stay usable for days
    out = c;
    err = "";
    return true;
  }
  return false;
}

std::vector<Tle> searchName(const String &name, String &err) {
  String body;
  std::vector<Tle> out;
  int code = net::getText(String(CELESTRAK) + "?NAME=" + net::urlEncode(name) + "&FORMAT=TLE", body, err, 24576);
  if (code != 200) return out;
  out = parse(body);
  uint32_t now = time(nullptr);
  Lock l(mu);
  for (auto &t : out) {
    t.fetched = now;
    ram[t.catnr()] = t;  // RAM only: a broad search can return hundreds
  }
  return out;
}

bool refreshOne(const std::vector<String> &catnrs) {
  uint32_t now = time(nullptr);
  for (const String &c : catnrs) {
    if (c.isEmpty()) continue;
    {
      Lock l(mu);
      auto f = failed.find(c);
      if (f != failed.end() && now - f->second < FAIL_BACKOFF_S) continue;
    }
    Tle t;
    if (cached(c, t) && fresh(t)) continue;
    String err;
    if (datasite::fresh() && fromSite(c, t, err, &catnrs)) return true;
    if (!fetchCatnr(c, t, err)) {
      Lock l(mu);
      failed[c] = now;
      Serial.printf("tle: %s: %s\n", c.c_str(), err.c_str());
    }
    return true;
  }
  return false;
}

}  // namespace tle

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

// TLEs in RAM, capped: each is ~280 bytes, and the 128-item Electron list
// alone would hold ~34 KB, leaving too little heap for a TLS session (the
// classic ESP32 needs ~70 KB). Stored TLEs are read back from flash.
static std::map<String, Tle> ram;
static constexpr size_t RAM_MAX = 32;

static void keep(const String &catnr, const Tle &t) {  // call with mu held
  if (ram.size() >= RAM_MAX && !ram.count(catnr)) ram.erase(ram.begin());
  ram[catnr] = t;
}
// Failed Celestrak fetches, so the pointer doesn't keep asking for objects it
// has no data for (classified or re-entered payloads). Celestrak firewalls
// clients that repeatedly do (it blocked this network on 28 Nov 2026 after a
// few reboots' worth of retries), so the list is kept on flash: a reboot
// mustn't start the retries over.
static std::map<String, uint32_t> failed;
static bool failed_loaded = false;
// Objects the data site didn't have, by the site's TLE timestamp then: no
// point asking again until the site updates (every 2 h).
static std::map<String, uint32_t> missing;
static constexpr uint32_t FAIL_BACKOFF_S = 24 * 3600;
static const char *FAILED_PATH = "/tle/failed.txt";
// The web handlers and the background fetch task both use the cache.
// Held only around map and file access, never across a fetch.
static std::recursive_mutex mu;
using Lock = std::lock_guard<std::recursive_mutex>;

static void migrateOld();  // below: once, from the old one-file-per-TLE layout

static void loadFailed() {  // call with mu held
  if (failed_loaded) return;
  failed_loaded = true;
  File f = LittleFS.open(FAILED_PATH, "r");
  if (!f) return;
  while (f.available()) {
    String line = f.readStringUntil('\n');
    int sp = line.indexOf(' ');
    if (sp > 0) failed[line.substring(0, sp)] = line.substring(sp + 1).toInt();
  }
  f.close();
}

static void markFailed(const String &catnr) {
  Lock l(mu);
  loadFailed();
  uint32_t now = time(nullptr);
  failed[catnr] = now;
  File f = LittleFS.open(FAILED_PATH, "w", true);
  if (!f) return;
  for (auto &kv : failed)
    if (now - kv.second < FAIL_BACKOFF_S) f.printf("%s %lu\n", kv.first.c_str(), (unsigned long)kv.second);
  f.close();
}

static bool recentlyFailed(const String &catnr) {
  Lock l(mu);
  loadFailed();
  auto it = failed.find(catnr);
  return it != failed.end() && (uint32_t)time(nullptr) - it->second < FAIL_BACKOFF_S;
}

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

// Stored TLEs: one file of fixed-size records, kept open, with an index of
// catalog number -> record in RAM (~8 bytes each). One file per TLE made
// every read an open() in a 130-file directory, ~50-80 ms each on LittleFS:
// the Electron list's status took 20-35 s, blocking the web server.
struct Record {
  uint32_t catnr, fetched;
  char name[28], line1[70], line2[70];
};
static const char *STORE_PATH = "/tle/store.bin";
static File store_file;
static std::map<uint32_t, uint16_t> slots;  // catnr -> record number
static bool store_open = false;

static bool openStore() {  // call with mu held
  if (store_open) return (bool)store_file;
  store_open = true;
  if (!LittleFS.exists(STORE_PATH)) {
    File f = LittleFS.open(STORE_PATH, "w", true);
    if (f) f.close();
  }
  store_file = LittleFS.open(STORE_PATH, "r+");
  if (!store_file) {
    Serial.println("tle: can't open the TLE store");
    return false;
  }
  Record r;
  uint16_t n = store_file.size() / sizeof(Record);
  for (uint16_t i = 0; i < n; i++) {
    store_file.seek((size_t)i * sizeof(Record));
    if (store_file.read((uint8_t *)&r, sizeof r) != sizeof r) break;
    if (r.catnr) slots[r.catnr] = i;
  }
  migrateOld();
  return true;
}

static void copyField(char *dst, size_t size, const String &src) {
  strlcpy(dst, src.c_str(), size);
}

static void writeRecord(const Tle &t) {  // call with mu held
  if (!openStore()) return;
  uint32_t c = t.catnr().toInt();
  if (!c) return;
  auto it = slots.find(c);
  uint16_t slot = it != slots.end() ? it->second : store_file.size() / sizeof(Record);
  Record r{};
  r.catnr = c;
  r.fetched = t.fetched;
  copyField(r.name, sizeof r.name, t.name);
  copyField(r.line1, sizeof r.line1, t.line1);
  copyField(r.line2, sizeof r.line2, t.line2);
  store_file.seek((size_t)slot * sizeof(Record));
  store_file.write((const uint8_t *)&r, sizeof r);
  store_file.flush();
  slots[c] = slot;
}

static bool readRecord(uint32_t c, Tle &out) {  // call with mu held
  if (!openStore()) return false;
  auto it = slots.find(c);
  if (it == slots.end()) return false;
  Record r;
  store_file.seek((size_t)it->second * sizeof(Record));
  if (store_file.read((uint8_t *)&r, sizeof r) != sizeof r || r.catnr != c) return false;
  r.name[sizeof r.name - 1] = r.line1[sizeof r.line1 - 1] = r.line2[sizeof r.line2 - 1] = 0;
  out = Tle{r.name, r.line1, r.line2, r.fetched};
  return out.line1.startsWith("1 ") && out.line2.startsWith("2 ");
}

// Once: move TLEs from the old one-file-per-TLE layout (/tle/<catnr>.txt)
// into the store.
static void migrateOld() {  // call with mu held
  std::vector<String> paths;
  File dir = LittleFS.open("/tle");
  if (!dir || !dir.isDirectory()) return;
  for (File f = dir.openNextFile(); f; f = dir.openNextFile()) {
    String name = f.name();
    f.close();
    if (name.endsWith(".txt") && isdigit((unsigned char)name[0])) paths.push_back("/tle/" + name);
  }
  dir.close();
  int moved = 0;
  for (auto &path : paths) {
    File f = LittleFS.open(path, "r");
    if (!f) continue;
    Tle t;
    t.fetched = f.readStringUntil('\n').toInt();
    t.name = f.readStringUntil('\n');
    t.line1 = f.readStringUntil('\n');
    t.line2 = f.readStringUntil('\n');
    f.close();
    t.name.trim(); t.line1.trim(); t.line2.trim();
    if (t.line1.startsWith("1 ") && t.line2.startsWith("2 ")) {
      writeRecord(t);
      moved++;
    }
    LittleFS.remove(path);
  }
  if (moved) Serial.printf("tle: moved %d TLEs into %s\n", moved, STORE_PATH);
}

void store(const Tle &t) {
  Lock l(mu);
  String c = t.catnr();
  keep(c, t);
  failed.erase(c);
  writeRecord(t);
}

bool cached(const String &catnr, Tle &out) {
  Lock l(mu);
  auto it = ram.find(catnr);
  if (it != ram.end()) {
    out = it->second;
    return true;
  }
  Tle t;
  if (!readRecord(catnr.toInt(), t)) return false;
  keep(catnr, t);
  out = t;
  return true;
}

void remember(const Tle &t) {
  Lock l(mu);
  keep(t.catnr(), t);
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

static bool fetchCatnr(const String &catnr, Tle &out, String &err, const std::vector<String> *also = nullptr) {
  // The data site first. Celestrak directly only if the site is stale or
  // unreachable: an object a fresh site doesn't carry has no public elements
  // (the site has Celestrak's active group, and rechecks the extras itself).
  if (datasite::fresh()) {
    String e;
    if (fromSite(catnr, out, e, also)) return true;
    if (e == "not on the data site") {
      err = "no current TLE for " + catnr + " (not on the data site)";
      return false;
    }
    if (!datasite::shouldFallBack(e)) {
      err = e;
      return false;
    }
    Serial.printf("tle: %s: data site: %s; trying Celestrak\n", catnr.c_str(), e.c_str());
  }
  if (recentlyFailed(catnr)) {
    err = "no TLE for " + catnr + " (Celestrak had none recently)";
    return false;
  }
  String body;
  int code = net::getText(String(CELESTRAK) + "?CATNR=" + catnr + "&FORMAT=TLE", body, err, 1024);
  auto found = code == 200 ? parse(body) : std::vector<Tle>();
  if (found.empty()) {
    if (code == 200) err = "no TLE found for catalog number " + catnr;
    if (code != net::RATE_LIMITED) markFailed(catnr);  // not asked: nothing learnt about catnr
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
    keep(t.catnr(), t);  // RAM only: a broad search can return hundreds
  }
  return out;
}

bool refreshOne(const std::vector<String> &catnrs) {
  for (const String &c : catnrs) {
    if (c.isEmpty()) continue;
    if (recentlyFailed(c)) continue;
    {
      // Not on a fresh data site: skip until the site has new data.
      Lock l(mu);
      auto m = missing.find(c);
      if (m != missing.end() && m->second == datasite::tleUpdated()) continue;
    }
    Tle t;
    if (cached(c, t) && fresh(t)) continue;
    String err;
    if (!fetchCatnr(c, t, err, &catnrs)) {
      Serial.printf("tle: %s: %s\n", c.c_str(), err.c_str());
      Lock l(mu);
      if (err.endsWith("(not on the data site)")) missing[c] = datasite::tleUpdated();
    }
    return true;
  }
  return false;
}

}  // namespace tle

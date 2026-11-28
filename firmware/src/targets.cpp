#include "targets.h"

#include <Sgp4.h>

#include <map>
#include <mutex>

#include "catalog.h"
#include "config.h"
#include "datasite.h"
#include "net.h"
#include "tle.h"

void TargetSpec::toJson(JsonObject o) const {
  o["kind"] = kind;
  o["query"] = query;
  if (identifier.length()) o["identifier"] = identifier; else o["identifier"] = nullptr;
  if (source.length()) o["source"] = source; else o["source"] = nullptr;
}

TargetSpec TargetSpec::fromJson(JsonVariantConst v) {
  TargetSpec s;
  s.kind = v["kind"] | "auto";
  s.query = v["query"] | "";
  s.identifier = v["identifier"] | "";
  s.source = v["source"] | "";
  return s;
}

static void setNumber(JsonObject o, const char *key, double v) {
  if (isnan(v)) o[key] = nullptr; else o[key] = v;
}

void TargetState::toJson(JsonObject o) const {
  o["kind"] = kind;
  o["display_name"] = display_name;
  o["az_deg"] = az_deg;
  o["alt_deg"] = alt_deg;
  setNumber(o, "ra_deg", ra_deg);
  setNumber(o, "dec_deg", dec_deg);
  setNumber(o, "distance", distance);
  if (distance_unit) o["distance_unit"] = distance_unit; else o["distance_unit"] = nullptr;
  o["is_visible"] = is_visible;
}

namespace targets {

astro::Observer observer() {
  astro::Observer o;
  o.lat_deg = config.lat_deg;
  o.lon_deg = config.lon_deg;
  o.elevation_m = config.elevation_m;
  return o;
}

String normalizeName(const String &s) {
  String out;
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (isalnum((unsigned char)c)) out += (char)tolower(c);
  }
  return out;
}

// ---------------------------------------------------------------- targets

namespace {

// Fixed RA/Dec (J2000), precessed to date: stars, constellations, DSOs.
class FixedTarget : public Target {
 public:
  float ra, dec;
  FixedTarget(const String &k, const String &name, float ra_deg, float dec_deg) : ra(ra_deg), dec(dec_deg) {
    kind = k;
    display_name = name;
  }
  bool stateAt(double unix, const astro::Observer &obs, TargetState &out, String &) override {
    double jd = astro::julianDate(unix);
    astro::Equatorial eq = astro::precessFromJ2000(ra, dec, jd);
    astro::Horizontal h = astro::toHorizontal(eq, obs, jd);
    out.kind = kind;
    out.display_name = display_name;
    out.az_deg = h.az_deg;
    out.alt_deg = h.alt_deg;
    out.ra_deg = eq.ra_deg;
    out.dec_deg = eq.dec_deg;
    out.distance = NAN;
    out.distance_unit = nullptr;
    out.is_visible = h.alt_deg > 0;
    return true;
  }
};

class BodyTarget : public Target {
 public:
  astro::Body body;
  BodyTarget(astro::Body b, const String &name) : body(b) {
    kind = "solar-system";
    display_name = name;
  }
  bool stateAt(double unix, const astro::Observer &obs, TargetState &out, String &) override {
    double jd = astro::julianDate(unix);
    astro::Equatorial eq = astro::bodyPosition(body, obs, jd);
    astro::Horizontal h = astro::toHorizontal(eq, obs, jd);
    out.kind = kind;
    out.display_name = display_name;
    out.az_deg = h.az_deg;
    out.alt_deg = h.alt_deg;
    out.ra_deg = eq.ra_deg;
    out.dec_deg = eq.dec_deg;
    // Match opi's units: the Moon in km, everything else in AU.
    if (body == astro::Body::Moon) {
      out.distance = eq.distance * 149597870.7;
      out.distance_unit = "km";
    } else {
      out.distance = eq.distance;
      out.distance_unit = "AU";
    }
    out.is_visible = h.alt_deg > 0;
    return true;
  }
};

class SatelliteTarget : public Target {
 public:
  Sgp4 sgp4;
  Tle tle;
  explicit SatelliteTarget(const Tle &t) : tle(t) {
    kind = "satellite";
    display_name = t.name;
    char l1[130], l2[130];
    strlcpy(l1, t.line1.c_str(), sizeof l1);
    strlcpy(l2, t.line2.c_str(), sizeof l2);
    sgp4.init(t.name.c_str(), l1, l2);
  }
  bool stateAt(double unix, const astro::Observer &obs, TargetState &out, String &err) override {
    sgp4.site(obs.lat_deg, obs.lon_deg, obs.elevation_m);
    sgp4.findsat(astro::julianDate(unix));
    if (isnan(sgp4.satEl) || isnan(sgp4.satAz)) {
      err = "SGP4 failed for " + display_name + " (TLE too old?)";
      return false;
    }
    out.kind = kind;
    out.display_name = display_name;
    out.az_deg = sgp4.satAz;
    out.alt_deg = sgp4.satEl;
    out.ra_deg = NAN;
    out.dec_deg = NAN;
    out.distance = sgp4.satDist;
    out.distance_unit = "km";
    out.is_visible = sgp4.satEl > 0;
    return true;
  }  // A TLE older than the cache TTL: re-resolve, which picks up the fresher
  // copy the background refresh fetched (or fetches one).
  bool needsRefresh(double unix) override { return tle.fetched && unix - tle.fetched > tle::TTL_SECONDS; }
};

// Samples kept from a data-site ephemeris: the next 26 h (refetched when 2 h
// are left, so about daily), at most 200: 27 hourly samples for a distant
// craft, 157 at 10 min, 200 (6.6 h) at 2 min. 16 bytes each. Every cached
// spacecraft holds these, and the classic ESP32's heap is short: at 32 bytes
// and up to 7 days each, a few cached craft left too little for a TLS
// handshake.
constexpr size_t SITE_MAX_SAMPLES = 200;
constexpr double SITE_WINDOW_S = 26 * 3600;

struct EphemSample {
  float t;         // seconds after EphemData::t0 (a float is exact to ~8 ms over a day)
  float lon, lat;  // RA/Dec (geocentric, J2000) or az/alt (Horizons for our site)
  float dist_au;
};
struct EphemData {
  double t0 = 0;  // unix time of the first sample
  std::vector<EphemSample> s;
  void add(double unix, float lon, float lat, float dist) {
    if (s.empty()) t0 = unix;
    s.push_back({(float)(unix - t0), lon, lat, dist});
  }
  double unixAt(size_t i) const { return t0 + s[i].t; }
};

// Interpolated spacecraft ephemeris, from one of two sources:
// - the data site (geocentric): J2000 RA/Dec and distance, which stateAt
//   precesses to date and moves to our site (parallax), then turns to az/alt;
// - Horizons directly (topocentric): az/alt for our site, every 5 minutes
//   over 24 h, as opi does. Used when the data site can't be.
class SpacecraftTarget : public Target {
 public:
  String spkid;
  bool geocentric = false;
  // Read-only once built, and shared by every copy of this target (the cache
  // hands out copies), so a copy doesn't need another few KB of heap.
  std::shared_ptr<const EphemData> data;
  bool stateAt(double unix, const astro::Observer &obs, TargetState &out, String &err) override {
    size_t n = data ? data->s.size() : 0;
    if (n < 2 || unix < data->unixAt(0) || unix > data->unixAt(n - 1)) {
      err = "The ephemeris doesn't cover now; refreshing";
      return false;
    }
    const auto &s = data->s;
    float t = (float)(unix - data->t0);
    size_t i = 1;
    while (i < n - 1 && s[i].t < t) i++;
    const EphemSample &a = s[i - 1], &b = s[i];
    double f = (t - a.t) / (b.t - a.t);
    double lon = astro::wrap360(a.lon + astro::wrap180(b.lon - a.lon) * f);
    double lat = a.lat + (b.lat - a.lat) * f;
    double dist = a.dist_au + (b.dist_au - a.dist_au) * f;
    out.kind = kind;
    out.display_name = display_name;
    if (geocentric) {
      double jd = astro::julianDate(unix);
      astro::Equatorial eq = astro::precessFromJ2000(lon, lat, jd);
      eq.distance = dist;
      eq = astro::topocentric(eq, obs, jd);
      astro::Horizontal h = astro::toHorizontal(eq, obs, jd);
      out.az_deg = h.az_deg;
      out.alt_deg = h.alt_deg;
      out.ra_deg = eq.ra_deg;
      out.dec_deg = eq.dec_deg;
      out.distance = eq.distance;
    } else {  // Horizons az/alt for our site
      out.az_deg = lon;
      out.alt_deg = lat;
      out.ra_deg = NAN;
      out.dec_deg = NAN;
      out.distance = dist;
    }
    out.distance_unit = "AU";
    out.is_visible = out.alt_deg > 0;
    return true;
  }
  bool needsRefresh(double unix) override {
    return !data || data->s.size() < 2 || data->unixAt(data->s.size() - 1) - unix < 2 * 3600;
  }
};

struct BodyName {
  const char *key;
  const char *display;
  astro::Body body;
};
const BodyName BODIES[] = {
    {"sun", "Sun", astro::Body::Sun},           {"moon", "Moon", astro::Body::Moon},
    {"mercury", "Mercury", astro::Body::Mercury}, {"venus", "Venus", astro::Body::Venus},
    {"mars", "Mars", astro::Body::Mars},        {"jupiter", "Jupiter", astro::Body::Jupiter},
    {"saturn", "Saturn", astro::Body::Saturn},  {"uranus", "Uranus", astro::Body::Uranus},
    {"neptune", "Neptune", astro::Body::Neptune}, {"pluto", "Pluto", astro::Body::Pluto},
};

// Spacecraft Horizons resolves but its search index doesn't (from opi).
struct KnownSpacecraft {
  const char *name, *spkid;
};
const KnownSpacecraft KNOWN_SPACECRAFT[] = {{"ESCAPADE-Blue", "-9"}, {"ESCAPADE-Gold", "-10"}};

// Fetched ephemerides by SPK id, so list items and horizon mode can position
// spacecraft without a Horizons query each time. Shared between tasks.
std::map<String, std::shared_ptr<SpacecraftTarget>> spacecraft_cache;
std::mutex spacecraft_mu;

const char *HORIZONS = "https://ssd.jpl.nasa.gov/api/horizons.api";
const char *HORIZONS_LOOKUP = "https://ssd.jpl.nasa.gov/api/horizons_lookup.api";

bool contains(const String &haystack, const String &needle) { return normalizeName(haystack).indexOf(needle) >= 0; }

bool aliasMatch(const char *aliases, const String &needle, bool exact) {
  String all(aliases);
  int start = 0;
  while (start <= (int)all.length()) {
    int end = all.indexOf('|', start);
    if (end < 0) end = all.length();
    String a = normalizeName(all.substring(start, end));
    if (a.length() && (exact ? a == needle : a.indexOf(needle) >= 0)) return true;
    start = end + 1;
  }
  return false;
}

TargetMatch makeMatch(const char *kind, const String &query, const String &name, const String &id,
                      const char *source, const String &description = String()) {
  TargetMatch m;
  m.spec.kind = kind;
  m.spec.query = query;
  m.spec.identifier = id;
  m.spec.source = source;
  m.display_name = name;
  m.description = description;
  return m;
}

void searchSolarSystem(const String &needle, int limit, std::vector<TargetMatch> &out) {
  for (const auto &b : BODIES) {
    if ((int)out.size() >= limit) return;
    if (normalizeName(b.display).indexOf(needle) >= 0 || String(b.key).indexOf(needle) >= 0)
      out.push_back(makeMatch("solar-system", b.display, b.display, b.key, "builtin"));
  }
}

template <typename T, typename Pred, typename Make>
void searchTable(const T *rows, int n, int limit, Pred pred, Make make, std::vector<TargetMatch> &out) {
  std::vector<TargetMatch> found;
  for (int i = 0; i < n; i++)
    if (pred(rows[i])) found.push_back(make(rows[i]));
  std::sort(found.begin(), found.end(),
            [](const TargetMatch &a, const TargetMatch &b) { return a.display_name < b.display_name; });
  for (auto &m : found) {
    if ((int)out.size() >= limit) break;
    out.push_back(m);
  }
}

void searchStars(const String &needle, int limit, std::vector<TargetMatch> &out) {
  int n;
  const StarEntry *rows = catalog::stars(n);
  searchTable(
      rows, n, limit, [&](const StarEntry &s) { return contains(s.name, needle); },
      [](const StarEntry &s) { return makeMatch("star", s.name, s.name, String(s.hip), "hipparcos"); }, out);
}

void searchConstellations(const String &needle, int limit, std::vector<TargetMatch> &out) {
  int n;
  const ConstellationEntry *rows = catalog::constellations(n);
  searchTable(
      rows, n, limit,
      [&](const ConstellationEntry &c) { return contains(c.name, needle) || normalizeName(c.abbr) == needle; },
      [](const ConstellationEntry &c) { return makeMatch("constellation", c.name, c.name, c.abbr, "skyfield"); },
      out);
}

void searchDsos(const String &needle, int limit, std::vector<TargetMatch> &out) {
  int n;
  const DsoEntry *rows = catalog::dsos(n);
  searchTable(
      rows, n, limit, [&](const DsoEntry &d) { return contains(d.name, needle) || aliasMatch(d.aliases, needle, false); },
      [](const DsoEntry &d) {
        String aliases(d.aliases);
        int bar = aliases.indexOf('|');
        String first = bar < 0 ? aliases : aliases.substring(0, bar);
        return makeMatch("dso", d.name, d.name, first.length() ? first : String(d.name), "curated");
      },
      out);
}

String spacecraftNote(datasite::Ephem e) {
  switch (e) {
    case datasite::Ephem::None: return "No current ephemeris (mission over, or not launched).";
    case datasite::Ephem::EarthOrbit: return "In Earth orbit: search for it as a satellite.";
    case datasite::Ephem::Unknown: return "No ephemeris on the data site yet.";
    default: return "";
  }
}

void searchSpacecraftDirect(const String &query, int limit, std::vector<TargetMatch> &out, String &err);

void searchSpacecraft(const String &query, int limit, std::vector<TargetMatch> &out, String &err) {
  if (datasite::fresh()) {
    std::vector<datasite::SpacecraftEntry> found;
    String e;
    if (datasite::searchSpacecraft(query, limit, found, e)) {
      for (auto &s : found) {
        String note = spacecraftNote(s.ephem);
        out.push_back(makeMatch("spacecraft", s.name, s.name, s.id, "data-site",
                                note.length() ? note : s.designation));
      }
      return;
    }
    if (!datasite::shouldFallBack(e)) {
      err = e;
      return;
    }
    Serial.printf("search: data site: %s; trying Horizons\n", e.c_str());
  }
  searchSpacecraftDirect(query, limit, out, err);
}

// horizons_lookup.api returns JSON: {"result": [{"name", "spkid", "pdes", ...}]}
void searchSpacecraftDirect(const String &query, int limit, std::vector<TargetMatch> &out, String &err) {
  String body, e;
  int code = net::getText(String(HORIZONS_LOOKUP) + "?format=json&group=sct&sstr=" + net::urlEncode(query), body, e,
                          16384);
  std::vector<String> seen;
  if (code == 200) {
    JsonDocument doc;
    if (!deserializeJson(doc, body)) {
      for (JsonObject row : doc["result"].as<JsonArray>()) {
        if ((int)out.size() >= limit) break;
        String spkid = row["spkid"].as<String>();
        String name = row["name"] | "";
        String pdes = row["pdes"] | "";
        out.push_back(makeMatch("spacecraft", name, name, spkid, "horizons", pdes));
        seen.push_back(spkid);
      }
    }
  } else {
    err = "Horizons search: " + e;
  }
  String needle = normalizeName(query);
  for (const auto &k : KNOWN_SPACECRAFT) {
    if (std::find(seen.begin(), seen.end(), String(k.spkid)) != seen.end()) continue;
    if (normalizeName(k.name).indexOf(needle) >= 0)
      out.push_back(makeMatch("spacecraft", k.name, k.name, k.spkid, "curated",
                              "Not yet in JPL's spacecraft search index; resolved directly."));
  }
}

bool isDigits(const String &s) {
  if (s.isEmpty()) return false;
  for (size_t i = 0; i < s.length(); i++)
    if (!isdigit((unsigned char)s[i])) return false;
  return true;
}

void searchSatellites(const String &query, int limit, std::vector<TargetMatch> &out, String &err) {
  String q = query;
  q.trim();
  if (isDigits(q)) {
    Tle t;
    String e;
    if (tle::get(String(q.toInt()), t, e))
      out.push_back(makeMatch("satellite", q, t.name, t.catnr(), "celestrak"));
    else if (!e.startsWith("no TLE"))
      err = "Celestrak: " + e;
    return;
  }
  String e;
  if ((int)out.size() >= limit) return;
  if (datasite::fresh()) {
    std::vector<datasite::SatelliteEntry> found;
    if (datasite::searchSatellites(q, limit - (int)out.size(), found, e)) {
      for (auto &s : found) {
        TargetMatch m = makeMatch("satellite", s.name, s.name, s.catnr, "data-site", s.intdes);
        m.launch_date = s.launch_date;
        out.push_back(m);
      }
      // TLEs for the first few results, so search can show where they are:
      // results often share a file (STARLINK-1234, -1235...), so fetch at
      // most three files and keep what's in them in RAM.
      std::vector<String> want;
      for (auto &s : found)
        if (want.size() < 8) want.push_back(s.catnr);
      std::vector<uint32_t> shards;
      for (auto &c : want) {
        Tle t;
        uint32_t shard = c.toInt() / 100;
        if (tle::cached(c, t) || std::find(shards.begin(), shards.end(), shard) != shards.end() || shards.size() >= 3)
          continue;
        shards.push_back(shard);
        String se;
        datasite::tleShard(
            c.toInt(),
            [&](const Tle &t) {
              if (std::find(want.begin(), want.end(), t.catnr()) != want.end()) tle::remember(t);
            },
            se);
      }
      return;
    }
    if (!datasite::shouldFallBack(e)) {
      err = e;
      return;
    }
    Serial.printf("search: data site: %s; trying Celestrak\n", e.c_str());
    e = "";
  }
  auto found = tle::searchName(q, e);
  if (!e.isEmpty()) err = "Celestrak: " + e;
  for (auto &t : found) {
    if ((int)out.size() >= limit) break;
    out.push_back(makeMatch("satellite", t.name, t.name, t.catnr(), "celestrak"));
  }
}

std::shared_ptr<Target> resolveBody(const TargetSpec &spec) {
  String key = normalizeName(spec.identifier.length() ? spec.identifier : spec.query);
  for (const auto &b : BODIES)
    if (key == b.key || key == normalizeName(b.display)) return std::make_shared<BodyTarget>(b.body, b.display);
  return nullptr;
}

std::shared_ptr<Target> resolveStar(const TargetSpec &spec, String &err) {
  int n;
  const StarEntry *rows = catalog::stars(n);
  uint32_t hip = spec.identifier.toInt();
  String needle = normalizeName(spec.query);
  const StarEntry *hit = nullptr;
  int partial = 0;
  for (int i = 0; i < n; i++) {
    if ((hip && rows[i].hip == hip) || normalizeName(rows[i].name) == needle) {
      hit = &rows[i];
      break;
    }
    if (normalizeName(rows[i].name).indexOf(needle) >= 0) {
      partial++;
      if (partial == 1) hit = &rows[i];
    }
  }
  if (!hit || (partial > 1 && normalizeName(hit->name) != needle && !hip)) {
    err = partial > 1 ? "Ambiguous star '" + spec.query + "'." : "No named star matched '" + spec.query + "'.";
    return nullptr;
  }
  return std::make_shared<FixedTarget>("star", hit->name, hit->ra_deg, hit->dec_deg);
}

std::shared_ptr<Target> resolveConstellation(const TargetSpec &spec, String &err) {
  int n;
  const ConstellationEntry *rows = catalog::constellations(n);
  String key = normalizeName(spec.identifier.length() ? spec.identifier : spec.query);
  for (int i = 0; i < n; i++)
    if (key == normalizeName(rows[i].abbr) || key == normalizeName(rows[i].name))
      return std::make_shared<FixedTarget>("constellation", rows[i].name, rows[i].ra_deg, rows[i].dec_deg);
  err = "No constellation matched '" + spec.query + "'.";
  return nullptr;
}

std::shared_ptr<Target> resolveDso(const TargetSpec &spec, String &err) {
  int n;
  const DsoEntry *rows = catalog::dsos(n);
  for (const String &k : {spec.identifier, spec.query}) {
    String key = normalizeName(k);
    if (key.isEmpty()) continue;
    for (int i = 0; i < n; i++)
      if (key == normalizeName(rows[i].name) || aliasMatch(rows[i].aliases, key, true))
        return std::make_shared<FixedTarget>("dso", rows[i].name, rows[i].ra_deg, rows[i].dec_deg);
  }
  err = "No curated deep-sky object matched '" + spec.query + "'.";
  return nullptr;
}

std::shared_ptr<Target> resolveSatellite(const TargetSpec &spec, bool allow_network, String &err) {
  String catnr = spec.identifier;
  if (catnr.isEmpty() && isDigits(spec.query)) catnr = String(spec.query.toInt());
  Tle t;
  if (catnr.length()) {
    bool ok = allow_network ? tle::get(catnr, t, err) : tle::cached(catnr, t);
    if (!ok) {
      if (err.isEmpty()) err = "No TLE cached yet for " + spec.query + " (" + catnr + ")";
      return nullptr;
    }
    if (allow_network) tle::store(t);  // keep the tracked target's TLE on flash
    return std::make_shared<SatelliteTarget>(t);
  }
  if (!allow_network) {
    err = "No catalog number for '" + spec.query + "'";
    return nullptr;
  }
  if (datasite::fresh()) {
    // By name: an exact name match, or the only match.
    std::vector<datasite::SatelliteEntry> found;
    String e;
    if (datasite::searchSatellites(spec.query, 20, found, e)) {
      String needle = normalizeName(spec.query);
      const datasite::SatelliteEntry *pick = nullptr;
      int exact = 0;
      for (auto &f : found)
        if (normalizeName(f.name) == needle) { pick = &f; exact++; }
      if (exact != 1) pick = found.size() == 1 ? &found[0] : nullptr;
      if (!pick) {
        err = found.empty() ? "No satellite matched '" + spec.query + "'."
                            : "Ambiguous satellite '" + spec.query + "': search and pick one.";
        return nullptr;
      }
      if (!tle::get(pick->catnr, t, err)) return nullptr;
      return std::make_shared<SatelliteTarget>(t);
    }
    if (!datasite::shouldFallBack(e)) {
      err = e;
      return nullptr;
    }
    Serial.printf("resolve: data site: %s; trying Celestrak\n", e.c_str());
  }
  auto found = tle::searchName(spec.query, err);
  String needle = normalizeName(spec.query);
  const Tle *pick = nullptr;
  int exact = 0;
  for (auto &f : found)
    if (normalizeName(f.name) == needle) { pick = &f; exact++; }
  if (exact != 1) pick = found.size() == 1 ? &found[0] : nullptr;
  if (!pick) {
    err = found.empty() ? (err.length() ? err : "No TLE found for '" + spec.query + "'.")
                        : "Ambiguous satellite '" + spec.query + "': search and pick one.";
    return nullptr;
  }
  tle::store(*pick);
  return std::make_shared<SatelliteTarget>(*pick);
}

String isoMinute(time_t t) {
  struct tm tm;
  gmtime_r(&t, &tm);
  char buf[24];
  strftime(buf, sizeof buf, "%Y-%m-%d %H:%M", &tm);
  return buf;
}

// Horizons OBSERVER table for our site, CSV, Julian-date timestamps, degrees.
std::shared_ptr<Target> resolveSpacecraft(const TargetSpec &spec, String &err) {
  String id = spec.identifier;
  String name = spec.query;
  if (id.isEmpty()) {
    std::vector<TargetMatch> found;
    searchSpacecraft(spec.query, 20, found, err);
    String needle = normalizeName(spec.query);
    const TargetMatch *pick = nullptr;
    for (auto &m : found)
      if (normalizeName(m.display_name) == needle) pick = &m;
    if (!pick && found.size() == 1) pick = &found[0];
    if (!pick) {
      err = found.empty() ? "No interplanetary spacecraft matched '" + spec.query + "'."
                          : "Ambiguous spacecraft '" + spec.query + "': search and pick one.";
      return nullptr;
    }
    id = pick->spec.identifier;
    name = pick->display_name;
  }
  auto target = std::make_shared<SpacecraftTarget>();
  target->kind = "spacecraft";
  target->display_name = name;
  target->spkid = id;
  auto keep = [&](EphemData &&d) {
    d.s.shrink_to_fit();  // give back what was reserved but not used
    target->data = std::make_shared<const EphemData>(std::move(d));
    std::lock_guard<std::mutex> l(spacecraft_mu);
    spacecraft_cache[id] = std::make_shared<SpacecraftTarget>(*target);  // shares the samples
    return target;
  };
  if (datasite::fresh()) {
    // Reserved before connecting, while the heap isn't yet split up by TLS.
    EphemData d;
    d.s.reserve(SITE_MAX_SAMPLES);
    String e;
    bool ok = datasite::ephemeris(id, SITE_MAX_SAMPLES, [&](const datasite::GeoSample &g) {
      if (d.s.empty() || g.unix - d.t0 <= SITE_WINDOW_S) d.add(g.unix, g.ra_deg, g.dec_deg, g.dist_au);
    }, e);
    if (ok && d.s.size() >= 2) {
      target->geocentric = true;
      return keep(std::move(d));
    }
    if (e == "no ephemeris") {
      // The site checks Horizons daily, so asking it directly won't help.
      datasite::SpacecraftEntry s;
      String fe;
      String note = datasite::findSpacecraft(id, s, fe) ? spacecraftNote(s.ephem) : String();
      err = name + ": " + (note.length() ? note : String("no current ephemeris."));
      return nullptr;
    }
    if (!datasite::shouldFallBack(e)) {
      err = e;
      return nullptr;
    }
    Serial.printf("spacecraft: data site: %s; trying Horizons\n", e.c_str());
  }
  time_t now = time(nullptr);
  time_t start = now - 12 * 3600;
  start -= start % 3600;
  time_t stop = start + 24 * 3600;
  char site[64];
  snprintf(site, sizeof site, "%.6f,%.6f,%.4f", config.lon_deg, config.lat_deg, config.elevation_m / 1000.0);
  String url = String(HORIZONS) + "?format=text&COMMAND=" + net::urlEncode("'" + id + "'") +
               "&OBJ_DATA=NO&MAKE_EPHEM=YES&EPHEM_TYPE=OBSERVER&CENTER=" + net::urlEncode("'coord@399'") +
               "&COORD_TYPE=GEODETIC&SITE_COORD=" + net::urlEncode(String("'") + site + "'") +
               "&START_TIME=" + net::urlEncode("'" + isoMinute(start) + "'") +
               "&STOP_TIME=" + net::urlEncode("'" + isoMinute(stop) + "'") +
               "&STEP_SIZE=" + net::urlEncode("'5 min'") + "&QUANTITIES=" + net::urlEncode("'1,4,20'") +
               "&CSV_FORMAT=YES&ANG_FORMAT=DEG&CAL_FORMAT=JD&EXTRA_PREC=NO";
  EphemData v;
  v.s.reserve(24 * 12 + 1);
  bool in_table = false;
  String e;
  // Rows: JDUT, sun flag, moon flag, RA, DEC, Azi, Elev, delta, deldot,
  int code = net::getLines(
      url,
      [&](const String &line) {
        if (line.startsWith("$$SOE")) { in_table = true; return true; }
        if (line.startsWith("$$EOE")) return false;
        if (!in_table) return true;
        String f[9];
        int col = 0, from = 0;
        while (col < 9) {
          int comma = line.indexOf(',', from);
          if (comma < 0) break;
          f[col] = line.substring(from, comma);
          f[col++].trim();
          from = comma + 1;
        }
        // Az/El are "n.a." when Horizons can't compute them; skip those rows.
        if (col < 8 || f[5] == "n.a." || f[6] == "n.a.") return true;
        double jd = strtod(f[0].c_str(), nullptr);
        v.add((jd - 2440587.5) * 86400.0, f[5].toFloat(), f[6].toFloat(), f[7].toFloat());  // az, alt, AU
        return true;
      },
      e, 30000);
  if (code != 200) {
    err = "Horizons: " + e;
    return nullptr;
  }
  if (v.s.size() < 2) {
    err = "Horizons returned no ephemeris samples for " + name + ".";
    return nullptr;
  }
  return keep(std::move(v));
}

std::shared_ptr<Target> resolveKind(const TargetSpec &spec, bool allow_network, String &err) {
  const String &k = spec.kind;
  if (k == "solar-system") {
    auto t = resolveBody(spec);
    if (!t) err = "No supported solar-system body matched '" + spec.query + "'.";
    return t;
  }
  if (k == "star") return resolveStar(spec, err);
  if (k == "constellation") return resolveConstellation(spec, err);
  if (k == "dso") return resolveDso(spec, err);
  if (k == "satellite") return resolveSatellite(spec, allow_network, err);
  if (k == "spacecraft") {
    if (!allow_network) {
      std::lock_guard<std::mutex> l(spacecraft_mu);
      auto it = spacecraft_cache.find(spec.identifier);
      // A copy: callers set ->spec, and the cached one is shared between tasks.
      if (it != spacecraft_cache.end()) return std::make_shared<SpacecraftTarget>(*it->second);
      err = "Fetching the Horizons ephemeris...";
      return nullptr;
    }
    return resolveSpacecraft(spec, err);
  }
  err = "Unsupported target kind '" + k + "'.";
  return nullptr;
}

const char *KIND_ORDER[] = {"solar-system", "star", "constellation", "dso", "spacecraft", "satellite"};

std::shared_ptr<Target> resolveAny(const TargetSpec &spec, bool allow_network, String &err) {
  if (spec.kind != "auto" && spec.kind.length()) {
    auto t = resolveKind(spec, allow_network, err);
    if (t) t->spec = spec;
    return t;
  }
  for (const char *k : KIND_ORDER) {
    TargetSpec s = spec;
    s.kind = k;
    String e;
    auto t = resolveKind(s, allow_network, e);
    if (t) {
      t->spec = s;
      return t;
    }
    if (e.startsWith("Ambiguous")) {
      err = e;
      return nullptr;
    }
  }
  err = "No supported target matched '" + spec.query + "'.";
  return nullptr;
}

}  // namespace

std::vector<TargetMatch> search(const String &query, const String &kind, int limit, String &err) {
  std::vector<TargetMatch> out;
  String q = query;
  q.trim();
  if (q.isEmpty()) return out;
  String needle = normalizeName(q);
  bool all = kind == "auto" || kind.isEmpty();
  if (all || kind == "solar-system") searchSolarSystem(needle, limit, out);
  if (all || kind == "star") searchStars(needle, limit, out);
  if (all || kind == "constellation") searchConstellations(needle, limit, out);
  if (all || kind == "dso") searchDsos(needle, limit, out);
  if (all || kind == "spacecraft") searchSpacecraft(q, limit, out, err);
  if (all || kind == "satellite") searchSatellites(q, limit, out, err);
  if ((int)out.size() > limit) out.resize(limit);

  // Live position for each match that can be had without another fetch
  // (spacecraft would need a Horizons query each).
  double now = net::nowUnix();
  astro::Observer obs = observer();
  for (auto &m : out) {
    if (m.spec.kind == "spacecraft" || !net::timeValid()) continue;
    String e;
    auto t = resolveKind(m.spec, false, e);
    if (t && t->stateAt(now, obs, m.state, e)) m.has_state = true;
    else if (e.length()) m.state_error = e;
  }
  return out;
}

std::shared_ptr<Target> resolve(const TargetSpec &spec, String &err) { return resolveAny(spec, true, err); }

bool needsFetch(const TargetSpec &spec, double unix) {
  if (spec.kind != "spacecraft" || spec.identifier.isEmpty()) return false;
  std::lock_guard<std::mutex> l(spacecraft_mu);
  auto it = spacecraft_cache.find(spec.identifier);
  return it == spacecraft_cache.end() || it->second->needsRefresh(unix);
}
std::shared_ptr<Target> resolveOffline(const TargetSpec &spec, String &err) { return resolveAny(spec, false, err); }

}  // namespace targets

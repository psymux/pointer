// The data site: TLEs, a satellite name index and spacecraft ephemerides,
// pre-fetched from Celestrak and JPL Horizons by GitHub Actions
// (github.com/psymux/pointer-data; formats in its FORMAT.md).
//
// The pointer reads this one host, with its certificate checked, instead of
// querying Celestrak and Horizons. Callers fall back to those directly when
// the site is unreachable, more than two days old, or turned off (empty URL).
#pragma once
#include <Arduino.h>
#include <ArduinoJson.h>

#include <functional>
#include <vector>

#include "tle.h"

namespace datasite {

bool enabled();  // a URL is configured
// Whether a failed request to a fresh data site should be retried at
// Celestrak or Horizons: no. One failed request (a TLS hiccup, the rate
// limit, a missing file) isn't the site being down, and asking the original
// sources instead is the traffic the site exists to avoid (Celestrak blocked
// this network on 28 Nov 2026). The pointer goes to them only once the site
// itself is stale (fresh() false: no TLEs under two days old). The one
// place this policy is decided; every fallback point asks it.
inline bool shouldFallBack(const String &) { return false; }
// Fetch the manifest when it's due: hourly, every 5 minutes after a failure.
// Call from the background fetch task. Returns true if it fetched.
bool poll();
// The manifest has been read and its TLEs are less than two days old.
bool fresh();
uint32_t tleUpdated();  // when the site's TLEs came from Celestrak (unix), 0 if unknown
void statusJson(JsonObject o);
// Serial "fetchtest N": fetch the manifest N times with the pinned
// certificates, then N times unchecked, and report failures and times.
void fetchTest(int n);

// Every TLE in the site's file that holds catnr.
bool tleShard(uint32_t catnr, const std::function<void(const Tle &)> &onTle, String &err);

struct SatelliteEntry {
  String catnr, name, launch_date, intdes;
};
// Name search, as FORMAT.md describes. No matches is not an error.
bool searchSatellites(const String &query, int limit, std::vector<SatelliteEntry> &out, String &err);

enum class Ephem : uint8_t { Ok, None, EarthOrbit, Unknown };
struct SpacecraftEntry {
  String id, name, designation;
  Ephem ephem;
};
// Spacecraft whose name or designation contains query (normalised).
bool searchSpacecraft(const String &query, int limit, std::vector<SpacecraftEntry> &out, String &err);
bool findSpacecraft(const String &id, SpacecraftEntry &out, String &err);

struct GeoSample {
  double unix;
  float ra_deg, dec_deg, dist_au;  // geocentric astrometric, J2000
};
// The ephemeris from the last sample before now, at most max_samples, each
// handed to onSample as it's read (so the caller can store them without an
// intermediate copy). Returns false with err "no ephemeris" when the site has
// none for id, or "...has run out" with fewer than 2 samples.
bool ephemeris(const String &id, size_t max_samples, const std::function<void(const GeoSample &)> &onSample,
               String &err);

}  // namespace datasite

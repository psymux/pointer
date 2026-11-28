// TLE cache: RAM plus /tle/<catnr>.txt on LittleFS, refreshed from the data
// site (see datasite.h), or from Celestrak when the site can't be used.
#pragma once
#include <Arduino.h>

#include <vector>

struct Tle {
  String name, line1, line2;
  uint32_t fetched = 0;  // unix time it was fetched
  String catnr() const;  // decoded (Alpha-5 aware) catalog number
};

namespace tle {

constexpr uint32_t TTL_SECONDS = 6 * 3600;  // as in opi: re-fetch after 6 h

// Cached TLE (fresh or stale) without touching the network.
bool cached(const String &catnr, Tle &out);
void store(const Tle &t);
void remember(const Tle &t);  // RAM only (e.g. search results)
// Fetch by catalog number unless the cache is fresh. Falls back to a stale
// cached copy if the fetch fails.
bool get(const String &catnr, Tle &out, String &err);
// Celestrak name search (TLE format); fills the cache with every hit.
std::vector<Tle> searchName(const String &name, String &err);
// Parse "name / line1 / line2" triplets.
std::vector<Tle> parse(const String &text);
// One background refresh step for the given catalog numbers: fetches at
// most one stale entry. Returns true if it did a fetch.
bool refreshOne(const std::vector<String> &catnrs);

}  // namespace tle

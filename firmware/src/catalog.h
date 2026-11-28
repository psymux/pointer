// Fixed targets compiled into the firmware (see tools/gen_catalog.py).
#pragma once
#include <stdint.h>

struct StarEntry {
  const char *name;
  uint32_t hip;
  float ra_deg, dec_deg;  // ICRS / J2000
};

struct ConstellationEntry {
  const char *abbr;
  const char *name;
  float ra_deg, dec_deg;  // centroid of the area inside its boundaries
};

struct DsoEntry {
  const char *name;
  const char *aliases;  // '|' separated
  float ra_deg, dec_deg;
};

struct ListSeed {
  const char *name;
  const char *query;
  const char *catnr;
};

namespace catalog {
const StarEntry *stars(int &count);
const ConstellationEntry *constellations(int &count);
const DsoEntry *dsos(int &count);
const ListSeed *electronList(int &count);
}  // namespace catalog

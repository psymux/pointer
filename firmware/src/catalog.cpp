#include "catalog.h"

#include "catalog_data.h"

template <typename T, int N>
static constexpr int countOf(const T (&)[N]) { return N; }

namespace catalog {
const StarEntry *stars(int &count) { count = countOf(STARS); return STARS; }
const ConstellationEntry *constellations(int &count) { count = countOf(CONSTELLATIONS); return CONSTELLATIONS; }
const DsoEntry *dsos(int &count) { count = countOf(DSOS); return DSOS; }
const ListSeed *electronList(int &count) { count = countOf(ELECTRON_LIST); return ELECTRON_LIST; }
}  // namespace catalog

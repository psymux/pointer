// Targets: search, resolve and position, mirroring opi/pointer_targets.py.
//
// Kinds: satellite (Celestrak TLE + SGP4), solar-system, spacecraft (JPL
// Horizons az/el for our site), star, constellation, dso.
// search() and resolve() may do HTTPS fetches (satellite, spacecraft), so
// never call them from the tracking task. stateAt() never touches the network.
#pragma once
#include <Arduino.h>
#include <ArduinoJson.h>

#include <memory>
#include <vector>

#include "astro.h"

struct TargetSpec {
  String kind, query, identifier, source;
  bool empty() const { return query.isEmpty() && identifier.isEmpty(); }
  bool operator==(const TargetSpec &o) const {
    return kind == o.kind && query == o.query && identifier == o.identifier && source == o.source;
  }
  void toJson(JsonObject o) const;
  static TargetSpec fromJson(JsonVariantConst v);
};

struct TargetState {
  String kind, display_name;
  double az_deg = 0, alt_deg = 0, ra_deg = NAN, dec_deg = NAN;
  double distance = NAN;
  const char *distance_unit = nullptr;  // "km" / "AU"
  bool is_visible = false;
  void toJson(JsonObject o) const;
};

class Target {
 public:
  String kind, display_name;
  TargetSpec spec;
  virtual ~Target() = default;
  virtual bool stateAt(double unix, const astro::Observer &obs, TargetState &out, String &err) = 0;
  // True when the target's data should be refetched (e.g. a spacecraft
  // ephemeris window is running out). The refetch is done outside tracking.
  virtual bool needsRefresh(double unix) { return false; }
};

struct TargetMatch {
  TargetSpec spec;
  String display_name, description, launch_date;
  bool has_state = false;
  TargetState state;
  String state_error;
};

namespace targets {

astro::Observer observer();  // from config
// Search one kind (or "auto" for all). Fills err on a network failure but
// still returns whatever the other kinds matched.
std::vector<TargetMatch> search(const String &query, const String &kind, int limit, String &err);
// Resolve a spec to something that can be positioned. nullptr + err if not.
std::shared_ptr<Target> resolve(const TargetSpec &spec, String &err);
// Resolve without any network access: satellites from the TLE cache,
// spacecraft from the ephemeris cache. Used for list items, which are polled.
std::shared_ptr<Target> resolveOffline(const TargetSpec &spec, String &err);

// True for a spacecraft whose ephemeris isn't cached (or is running out):
// the background task fetches it so resolveOffline() can position it.
bool needsFetch(const TargetSpec &spec, double unix);

String normalizeName(const String &s);

}  // namespace targets

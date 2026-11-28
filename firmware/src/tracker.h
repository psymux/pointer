// What the pointer is aimed at, and the task that keeps it aimed.
//
// The tracking task recomputes the active target's position 4 times a second
// and moves the servos when the goal changes. It never does network I/O:
// resolving a target (which may fetch a TLE or a Horizons ephemeris) happens
// in the caller (web handlers, loop()) and the result is handed over here.
#pragma once
#include <Arduino.h>

#include <memory>
#include <vector>

#include "pointer.h"
#include "targets.h"

struct ListItem {
  String name;
  TargetSpec spec;
};

struct TrackerSnapshot {
  bool has_target = false;
  TargetSpec spec;
  bool has_state = false;
  TargetState state;
  String error;
  String horizon_list;  // "" = horizon mode off
  bool manual = false;  // a manual point took over
  bool servo_present = false;
  PointCommand last_command{};
  uint32_t state_millis = 0;
};

namespace tracker {

// Loads the lists; starts the tracking task and the background fetch task
// (TLE refresh, spacecraft ephemerides, horizon-mode picks).
void begin();
TrackerSnapshot snapshot();

// Track this target (already resolved). Clears manual mode.
void setTarget(std::shared_ptr<Target> target);
void clearTarget(const String &error = String());
// Manual point: stop tracking and aim here.
PointCommand manualPoint(float az_deg, float alt_deg);
// Torque off holds all servo commands (any move would switch torque back
// on), so the pointer can be aimed by hand. Torque on first sets each goal to
// where the servo is now, so it doesn't jump to an old goal.
void setTorque(bool on);
bool torqueHeld();  // true while torque is switched off


// Saved lists ("presets", "electron").
bool listExists(const String &id);
std::vector<ListItem> listItems(const String &id);
bool saveCurrent(const String &id, const String &name, String &err);
bool deleteItem(const String &id, const String &name);
bool reorder(const String &id, const std::vector<String> &names, String &err);
bool resetList(const String &id, String &err);
bool activateItem(const String &id, const String &name, String &err);
bool setHorizonMode(const String &id, String &err);  // "" turns it off

// Serialises access to the servo bus between the task and web handlers.
void lock();
void unlock();
struct Guard {
  Guard() { lock(); }
  ~Guard() { unlock(); }
};

}  // namespace tracker

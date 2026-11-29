#include "tracker.h"

#include <ArduinoJson.h>
#include <LittleFS.h>

#include <map>
#include <new>

#include "catalog.h"
#include "datasite.h"
#include "net.h"
#include "tle.h"

namespace tracker {

static SemaphoreHandle_t mutex;
static std::shared_ptr<Target> active;
static TrackerSnapshot snap;
static std::map<String, std::vector<ListItem>> lists;
// One file per list, so changing the presets doesn't rewrite the 128-item
// Electron list. A list with no file is its default.
static const char *HORIZON_PATH = "/horizon.txt";
// The tracked target, so a reboot (power cut, new firmware) carries on with it.
static const char *ACTIVE_PATH = "/active.json";
static bool active_saved = false;  // ACTIVE_PATH exists
static TargetSpec restore_spec;    // loaded at boot, resolved by the fetch task
static const char *LIST_IDS[] = {"presets", "electron"};

void lock() { xSemaphoreTakeRecursive(mutex, portMAX_DELAY); }
void unlock() { xSemaphoreGiveRecursive(mutex); }

// ------------------------------------------------------------------ lists

static std::vector<ListItem> defaultList(const String &id) {
  std::vector<ListItem> out;
  if (id == "electron") {
    int n;
    const ListSeed *seeds = catalog::electronList(n);
    for (int i = 0; i < n; i++) {
      ListItem it;
      it.name = seeds[i].name;
      it.spec.kind = "satellite";
      it.spec.query = seeds[i].query;
      it.spec.identifier = seeds[i].catnr;
      it.spec.source = "celestrak";
      out.push_back(it);
    }
  }
  return out;
}

static String listPath(const String &id) { return "/lists/" + id + ".json"; }

static void saveList(const String &id) {
  JsonDocument doc;
  JsonArray arr = doc.to<JsonArray>();
  for (auto &it : lists[id]) {
    JsonObject o = arr.add<JsonObject>();
    o["name"] = it.name;
    it.spec.toJson(o["spec"].to<JsonObject>());
  }
  String tmp = listPath(id) + ".tmp";
  File f = LittleFS.open(tmp, "w", true);
  if (!f) return;
  serializeJson(doc, f);
  f.close();
  LittleFS.remove(listPath(id));
  LittleFS.rename(tmp, listPath(id));
}

static void saveHorizon() {
  File f = LittleFS.open(HORIZON_PATH, "w");
  if (!f) return;
  f.print(snap.horizon_list);
  f.close();
}

static void saveActive(const TargetSpec *spec) {
  if (!spec) {
    if (active_saved) LittleFS.remove(ACTIVE_PATH);
    active_saved = false;
    return;
  }
  JsonDocument doc;
  spec->toJson(doc.to<JsonObject>());
  File f = LittleFS.open(ACTIVE_PATH, "w");
  if (!f) return;
  serializeJson(doc, f);
  f.close();
  active_saved = true;
}

static void loadActive() {
  File f = LittleFS.open(ACTIVE_PATH, "r");
  if (!f) return;
  JsonDocument doc;
  if (!deserializeJson(doc, f)) restore_spec = TargetSpec::fromJson(doc.as<JsonVariantConst>());
  f.close();
  active_saved = true;
}

static void loadLists() {
  LittleFS.remove("/lists.json");  // the single-file format from before
  for (const char *id : LIST_IDS) {
    lists[id] = defaultList(id);
    File f = LittleFS.open(listPath(id), "r");
    if (!f) continue;
    JsonDocument doc;
    DeserializationError err = deserializeJson(doc, f);
    f.close();
    if (err) {
      Serial.printf("lists: %s unreadable (%s), using the default\n", listPath(id).c_str(), err.c_str());
      continue;
    }
    std::vector<ListItem> items;
    for (JsonObjectConst o : doc.as<JsonArrayConst>()) items.push_back({o["name"] | "", TargetSpec::fromJson(o["spec"])});
    lists[id] = items;
  }
  File f = LittleFS.open(HORIZON_PATH, "r");
  if (f) {
    snap.horizon_list = f.readString();
    snap.horizon_list.trim();
    f.close();
    if (!lists.count(snap.horizon_list)) snap.horizon_list = "";
  }
}

bool listExists(const String &id) { return lists.count(id) > 0; }

std::vector<ListItem> listItems(const String &id) {
  Guard g;
  auto it = lists.find(id);
  return it == lists.end() ? std::vector<ListItem>() : it->second;
}

bool saveCurrent(const String &id, const String &name, String &err) {
  Guard g;
  if (!listExists(id)) { err = "Unknown list '" + id + "'"; return false; }
  if (!snap.has_target) { err = "No active target to save"; return false; }
  auto &items = lists[id];
  for (auto &it : items)
    if (it.name == name) {
      it.spec = snap.spec;
      saveList(id);
      return true;
    }
  items.push_back({name, snap.spec});
  saveList(id);
  return true;
}

bool deleteItem(const String &id, const String &name) {
  Guard g;
  if (!listExists(id)) return false;
  auto &items = lists[id];
  for (size_t i = 0; i < items.size(); i++)
    if (items[i].name == name) {
      items.erase(items.begin() + i);
      saveList(id);
      return true;
    }
  return false;
}

bool reorder(const String &id, const std::vector<String> &names, String &err) {
  Guard g;
  if (!listExists(id)) { err = "Unknown list '" + id + "'"; return false; }
  auto &items = lists[id];
  if (names.size() != items.size()) { err = "Reorder must name every item exactly once"; return false; }
  std::vector<ListItem> out;
  for (auto &n : names) {
    auto it = std::find_if(items.begin(), items.end(), [&](const ListItem &x) { return x.name == n; });
    if (it == items.end()) { err = "Unknown item '" + n + "'"; return false; }
    out.push_back(*it);
  }
  items = out;
  saveList(id);
  return true;
}

bool resetList(const String &id, String &err) {
  Guard g;
  if (!listExists(id)) { err = "Unknown list '" + id + "'"; return false; }
  lists[id] = defaultList(id);
  LittleFS.remove(listPath(id));  // no file = the default
  return true;
}

// ---------------------------------------------------------------- tracking

static bool goals_sent = false;  // last_command has reached the servos
static bool torque_off = false;  // hold: send nothing until torque is back on

static void trackOnce() {
  Guard g;
  if (!active || snap.manual) return;
  if (!net::timeValid()) {
    snap.has_state = false;
    snap.error = "Waiting for the clock (NTP) before tracking.";
    return;
  }
  String err;
  TargetState st;
  if (active->stateAt(net::nowUnix(), targets::observer(), st, err)) {
    snap.state = st;
    snap.has_state = true;
    snap.error = "";
    snap.state_millis = millis();
    // Only send a move when the goal changes by a tick or more, so a slow
    // target doesn't keep the bus busy. Resend every 5 s anyway, in case a
    // servo was power-cycled or had its torque switched off.
    static uint32_t last_send = 0;
    // The first move to a new target may unwind the column (pointer.h).
    PointCommand c = pointer::plan(st.az_deg, st.alt_deg, !goals_sent);
    bool changed = !goals_sent || c.base_goal != snap.last_command.base_goal ||
                   c.alt_goal != snap.last_command.alt_goal;
    if (torque_off) {
      c.sent = false;  // held: positions still update, servos don't move
    } else if (changed || millis() - last_send > 5000) {
      pointer::send(c);
      last_send = millis();
      goals_sent = true;
      snap.servo_present = c.sent;
    } else {
      c.sent = snap.last_command.sent;
    }
    snap.last_command = c;
  } else {
    snap.has_state = false;
    snap.error = err;
  }
}

static void task(void *) {
  for (;;) {
    trackOnce();
    vTaskDelay(pdMS_TO_TICKS(250));
  }
}

static void netTask(void *);

void begin() {
  mutex = xSemaphoreCreateRecursiveMutex();
  loadLists();
  loadActive();
  xTaskCreatePinnedToCore(task, "tracker", 8192, nullptr, 2, nullptr, 1);
  // TLS needs a big stack.
  xTaskCreatePinnedToCore(netTask, "fetch", 12288, nullptr, 1, nullptr, 1);
}

TrackerSnapshot snapshot() {
  Guard g;
  return snap;
}

void setTarget(std::shared_ptr<Target> target) {
  Guard g;
  active = target;
  snap.has_target = (bool)target;
  snap.spec = target ? target->spec : TargetSpec();
  snap.has_state = false;
  snap.error = "";
  snap.manual = false;
  snap.last_command = PointCommand{};
  goals_sent = false;
  restore_spec = TargetSpec();  // a newer choice wins over the one from boot
  if (target) saveActive(&target->spec);
  else saveActive(nullptr);
}

void clearTarget(const String &error) {
  Guard g;
  active.reset();
  snap.has_target = false;
  snap.has_state = false;
  snap.spec = TargetSpec();
  snap.error = error;
  restore_spec = TargetSpec();
  saveActive(nullptr);
}

void setTorque(bool on) {
  Guard g;
  if (on) {
    for (Axis *a : {&azAxis, &elAxis}) {
      // Hold where it is: its position in its own turn count (a goal of the
      // 0-4095 reading could be a whole turn away).
      int pos;
      if (a->readTurns(pos)) a->moveTo(pos, pointer::slewSpeedSteps());  // a move turns torque on
    }
    goals_sent = false;
  } else {
    azAxis.setTorque(false);
    elAxis.setTorque(false);
  }
  torque_off = !on;
}

bool torqueHeld() {
  Guard g;
  return torque_off;
}

PointCommand manualPoint(float az_deg, float alt_deg) {
  Guard g;
  torque_off = false;  // the move turns torque back on
  // Manual control takes over from tracking (and from horizon mode).
  active.reset();
  snap.has_target = false;
  snap.has_state = false;
  snap.spec = TargetSpec();
  snap.manual = true;
  restore_spec = TargetSpec();
  saveActive(nullptr);  // only touches flash the first time
  if (snap.horizon_list.length()) {
    snap.horizon_list = "";
    saveHorizon();
  }
  PointCommand c = pointer::point(az_deg, alt_deg);
  snap.last_command = c;
  snap.servo_present = c.sent;
  return c;
}

bool activateItem(const String &id, const String &name, String &err) {
  std::vector<ListItem> items = listItems(id);
  for (auto &it : items)
    if (it.name == name) {
      auto t = targets::resolve(it.spec, err);
      if (!t) return false;
      t->spec = it.spec;
      setTarget(t);
      return true;
    }
  err = "No item '" + name + "' in '" + id + "'";
  return false;
}

bool setHorizonMode(const String &id, String &err) {
  Guard g;
  if (id.length() && !listExists(id)) { err = "Unknown list '" + id + "'"; return false; }
  bool changed = snap.horizon_list != id;
  snap.horizon_list = id;
  snap.manual = false;
  if (changed) saveHorizon();
  return true;
}

// Horizon mode: the first item of the list that is above the horizon.
static void pickHorizonTarget() {
  String id;
  {
    Guard g;
    id = snap.horizon_list;
  }
  if (id.isEmpty() || !net::timeValid()) return;
  double now = net::nowUnix();
  astro::Observer obs = targets::observer();
  for (auto &it : listItems(id)) {
    String err;
    auto t = targets::resolveOffline(it.spec, err);
    TargetState st;
    if (!t || !t->stateAt(now, obs, st, err) || !st.is_visible) continue;
    {
      Guard g;
      if (snap.has_target && snap.spec == it.spec) return;  // already on it
    }
    t->spec = it.spec;
    setTarget(t);
    Serial.printf("horizon mode: now tracking %s\n", it.name.c_str());
    return;
  }
  Guard g;
  if (snap.has_target) {
    active.reset();
    snap.has_target = false;
    snap.has_state = false;
    snap.spec = TargetSpec();
  }
  snap.error = "Horizon mode (\"" + id + "\") is on; nothing in it is above the horizon.";
}

// Background fetching, on its own task so a slow HTTPS request never stalls
// the web server (loop()) or tracking (the tracker task).
static void serviceNetwork() {
  static uint32_t last_tle = 0, last_horizon = 0, last_refresh_check = 0, last_prefetch = 0;
  uint32_t now_ms = millis();
  bool can_fetch = net::online() && net::timeValid();
  if (can_fetch) datasite::poll();  // hourly manifest check

  // Pick up where we were before the reboot, once a fetch is possible
  // (satellites and spacecraft need one; the rest resolve anyway).
  static uint32_t last_restore = 0;
  TargetSpec want;
  {
    Guard g;
    want = restore_spec;
  }
  if (!want.empty() && can_fetch && now_ms - last_restore > 10000) {
    last_restore = now_ms;
    String err;
    auto t = targets::resolve(want, err);
    Guard g;
    if (t && restore_spec == want) {
      t->spec = want;
      setTarget(t);
      Serial.printf("tracker: resumed %s\n", want.query.c_str());
    } else if (!t) {
      static int failures = 0;
      Serial.printf("tracker: can't resume %s yet: %s\n", want.query.c_str(), err.c_str());
      if (++failures >= 30) {  // ~5 minutes of trying: give up
        restore_spec = TargetSpec();
        snap.error = "Couldn't resume " + want.query + " after the restart: " + err;
      }
    }
  }

  // Spacecraft ephemeris windows run out; satellites' TLEs go stale.
  if (now_ms - last_refresh_check > 30000 && can_fetch) {
    last_refresh_check = now_ms;
    std::shared_ptr<Target> cur;
    {
      Guard g;
      cur = active;
    }
    if (cur && cur->needsRefresh(net::nowUnix())) {
      String err;
      auto fresh = targets::resolve(cur->spec, err);
      Guard g;
      if (fresh && active == cur) {
        fresh->spec = cur->spec;
        active = fresh;
      }
    }
  }

  // Spacecraft in the lists: fetch their ephemerides so the lists and
  // horizon mode can position them. One per 15 s.
  if (now_ms - last_prefetch > 15000 && can_fetch) {
    last_prefetch = now_ms;
    std::vector<TargetSpec> specs;
    {
      Guard g;
      for (auto &kv : lists)
        for (auto &it : kv.second)
          if (targets::needsFetch(it.spec, net::nowUnix())) specs.push_back(it.spec);
    }
    if (!specs.empty()) {
      String err;
      if (!targets::resolve(specs[0], err)) Serial.printf("horizons: %s: %s\n", specs[0].query.c_str(), err.c_str());
    }
  }

  // TLEs for every satellite in the lists. From the data site, one file every
  // 2 s (each holds 100 catalog numbers, so it often refreshes several);
  // from Celestrak, one TLE every 8 s.
  if (now_ms - last_tle > (datasite::fresh() ? 2000u : 8000u) && can_fetch) {
    last_tle = now_ms;
    std::vector<String> catnrs;
    {
      Guard g;
      if (snap.has_target && snap.spec.kind == "satellite") catnrs.push_back(snap.spec.identifier);
      for (auto &kv : lists)
        for (auto &it : kv.second)
          if (it.spec.kind == "satellite") catnrs.push_back(it.spec.identifier);
    }
    tle::refreshOne(catnrs);
  }

  if (now_ms - last_horizon > 5000) {
    last_horizon = now_ms;
    pickHorizonTarget();
  }
}

static void netTask(void *) {
  net::markBackgroundTask();  // its fetches give way to web requests
  for (;;) {
    vTaskDelay(pdMS_TO_TICKS(500));
    // While a web request is fetching, hold off: its TLS session and this
    // task's work (horizon picks over a 128-item list, its own fetches)
    // together ran the heap out.
    if (net::foregroundBusy()) continue;
    try {
      serviceNetwork();
    } catch (const std::bad_alloc &) {
      // Out of memory is transient here (a web request's TLS session):
      // skip this round rather than reboot.
      Serial.printf("tracker: out of memory in the fetch task (%lu bytes free), skipping a round\n",
                    (unsigned long)ESP.getFreeHeap());
      vTaskDelay(pdMS_TO_TICKS(2000));
    }
  }
}

}  // namespace tracker

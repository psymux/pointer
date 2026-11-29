// Pointer firmware: aims a 2-axis STS3215 pointer at satellites, planets,
// spacecraft, stars, constellations and deep-sky objects, with a web UI.
//
// Modules: astro (positions), targets (search/resolve), tle (TLE cache),
// tracker (active target + lists, own task), pointer (calibration), servos,
// net (Wi-Fi/NTP/HTTPS), web (UI + JSON API), display (status screen).
//
// Serial monitor (115200), for bring-up and debugging:
//   status              one line per servo: position, voltage, load, current, status
//   watch               toggle that status line every 300 ms
//   scan                re-detect both servos
//   info                registers that can block a move (mode, torque, limits)
//   regs                raw dump of the azimuth servo's registers 0-79
//   torque 0|1          switch torque off/on (off then on clears an overload alarm)
//   az P / el P         move a servo to raw position P (0-4095), the short way
//                       round from where it is; stops tracking.
//                       az = outer servo (column), el = inner servo: moving
//                       the outer one alone tilts the pointer too
//   rotate              turn the screen 180 degrees (saved; reboots)
//   stop                stop tracking and horizon mode (servos hold)
//   rw az|el ADDR       read a servo register word
//   wb|ww az|el ADDR V  write a servo register byte/word (EEPROM unlocked for ADDR < 40)
//   goal az|el P        send a signed goal in the servo's turn count (multi-turn)
//   wifi SSID PASSWORD  save Wi-Fi credentials and join (PASSWORD may be empty)
//   pos T KIND QUERY    print az/alt of a target at unix time T (or "now"),
//                       e.g. "pos now solar-system mars", "pos 1764300000 star Sirius"
//   data                data site status (URL, freshness, last error)
//   hosts               request log per host: last request, count this hour
//                       against its limit (see ratelimit.h)
//   fetchtest [N]       fetch the data site's manifest N times, pinned and
//                       unchecked, and report failures and times
//   time                show the clock
//   reboot              restart the board

#include <Arduino.h>
#include <LittleFS.h>

#include "board.h"
#include "config.h"
#include "datasite.h"
#include "display.h"
#include "net.h"
#include "pointer.h"
#include "ratelimit.h"
#include "servos.h"
#include "targets.h"
#include "tracker.h"
#include "web.h"

// One-wire UART (RX and TX on the same GPIO) arrived in Arduino-ESP32 3.3.11.
// On an older core the servos would silently never answer, so fail the build.
#if !defined(ESP_ARDUINO_VERSION_VAL) || ESP_ARDUINO_VERSION < ESP_ARDUINO_VERSION_VAL(3, 3, 11)
#error "Arduino-ESP32 core >= 3.3.11 needed for one-wire UART: switch platform in platformio.ini"
#endif

static bool watching = false;

static void printStatus() {
  tracker::Guard g;
  for (Axis *a : {&azAxis, &elAxis}) {
    if (!a->present()) {
      Serial.printf("%s: --            ", a->name);
      continue;
    }
    ServoStatus s = a->readStatus();
    if (!s.present) Serial.printf("%s: no reply      ", a->name);
    else
      Serial.printf("%s: %4d  %.1f V  load %5.1f%%  %4d mA  st 0x%02X   ", a->name, s.position, s.voltage, s.load_pct,
                    s.current_ma, s.status);
  }
  Serial.println();
}

static void printPosition(const String &args) {
  // pos T KIND QUERY
  int s1 = args.indexOf(' ');
  int s2 = s1 < 0 ? -1 : args.indexOf(' ', s1 + 1);
  if (s2 < 0) {
    Serial.println("usage: pos <unix|now> <kind> <query>");
    return;
  }
  String when = args.substring(0, s1);
  TargetSpec spec;
  spec.kind = args.substring(s1 + 1, s2);
  spec.query = args.substring(s2 + 1);
  double t = when == "now" ? net::nowUnix() : strtod(when.c_str(), nullptr);
  String err;
  auto target = targets::resolve(spec, err);
  TargetState st;
  if (!target || !target->stateAt(t, targets::observer(), st, err)) {
    Serial.printf("pos: %s\n", err.c_str());
    return;
  }
  Serial.printf("pos %.0f %s: az %.4f alt %.4f ra %.4f dec %.4f dist %.6f %s\n", t, st.display_name.c_str(), st.az_deg,
                st.alt_deg, st.ra_deg, st.dec_deg, st.distance, st.distance_unit ? st.distance_unit : "");
}

static void handleCommand(String cmd) {
  cmd.trim();
  if (cmd == "status") {
    printStatus();
  } else if (cmd == "watch") {
    watching = !watching;
  } else if (cmd == "scan") {
    tracker::Guard g;
    azAxis.detect();
    elAxis.detect();
  } else if (cmd == "info") {
    tracker::Guard g;
    azAxis.printInfo();
    elAxis.printInfo();
  } else if (cmd == "regs") {
    tracker::Guard g;
    if (!azAxis.present()) { Serial.println("AZ: no servo"); return; }
    for (int row = 0; row < 80; row += 16) {
      Serial.printf("%2d:", row);
      for (int a = row; a < row + 16; a++) Serial.printf(" %3d", azAxis.bus.readByte(azAxis.id, a));
      Serial.println();
    }
  } else if (cmd.startsWith("torque ")) {
    bool on = cmd.substring(7).toInt() != 0;
    tracker::setTorque(on);
    Serial.printf("torque %d\n", on);
  } else if (cmd.startsWith("az ") || cmd.startsWith("el ")) {
    // Raw move for bring-up: take over from tracking first.
    tracker::clearTarget("Raw serial move");
    Axis &a = cmd[0] == 'a' ? azAxis : elAxis;
    tracker::Guard g;
    int pos = constrain(cmd.substring(3).toInt(), 0, 4095), now;
    // Multi-turn: P within the turn nearest where the servo is.
    if (a.readTurns(now)) pos = now + ((pos - now) % 4096 + 6144) % 4096 - 2048;
    bool ack = a.moveTo(pos, 1500);
    Serial.printf("%s: move to %d -> %s, error 0x%02X\n", a.name, pos, ack ? "ack" : "NO ACK", a.bus.Error);
  } else if (cmd.startsWith("wifi ")) {
    String rest = cmd.substring(5);
    int sp = rest.indexOf(' ');
    String ssid = sp < 0 ? rest : rest.substring(0, sp);
    String pass = sp < 0 ? "" : rest.substring(sp + 1);
    net::setCredentials(ssid, pass);
    Serial.printf("wifi: saved \"%s\", joining\n", ssid.c_str());
  } else if (cmd.startsWith("pos ")) {
    printPosition(cmd.substring(4));
  } else if (cmd == "reboot") {
    Serial.println("rebooting");
    Serial.flush();
    ESP.restart();
  } else if (cmd.startsWith("fetchtest")) {
    int n = cmd.length() > 10 ? cmd.substring(10).toInt() : 10;
    datasite::fetchTest(n > 0 ? n : 10);
  } else if (cmd == "hosts") {
    ratelimit::print();
  } else if (cmd == "data") {
    JsonDocument doc;
    datasite::statusJson(doc.to<JsonObject>());
    serializeJson(doc, Serial);
    Serial.println();
  } else if (cmd == "rotate") {
    config.display_rotation = config.display_rotation == 1 ? 3 : 1;
    saveConfig();
    Serial.printf("rotate: screen rotation %d saved, rebooting\n", config.display_rotation);
    delay(200);
    ESP.restart();
  } else if (cmd == "stop") {
    // Stop tracking and horizon mode; the servos hold where they are.
    String err;
    tracker::setHorizonMode("", err);
    tracker::clearTarget("Stopped from serial");
    Serial.println("stopped");
  } else if (cmd.startsWith("wb ") || cmd.startsWith("ww ") || cmd.startsWith("rw ") || cmd.startsWith("goal ")) {
    // Register access for servo experiments: wb|ww az|el ADDR VALUE (EEPROM
    // unlocked around writes below 40), rw az|el ADDR, goal az|el SIGNED_POS.
    int s1 = cmd.indexOf(' '), s2 = cmd.indexOf(' ', s1 + 1), s3 = cmd.indexOf(' ', s2 + 1);
    String op = cmd.substring(0, s1);
    Axis &a = cmd.substring(s1 + 1, s2) == "az" ? azAxis : elAxis;
    long v1 = cmd.substring(s2 + 1, s3 < 0 ? cmd.length() : s3).toInt();
    long v2 = s3 < 0 ? 0 : cmd.substring(s3 + 1).toInt();
    tracker::Guard g;
    if (op == "rw") {
      int raw = a.bus.readWord(a.id, v1);
      Serial.printf("%s: word %ld = %d (0x%04X)\n", a.name, v1, raw, raw & 0xFFFF);
    } else if (op == "goal") {
      int r = a.bus.WritePosEx(a.id, (s16)v1, 300, 20);
      Serial.printf("%s: goal %ld -> %s\n", a.name, v1, r ? "ack" : "NO ACK");
    } else {
      if (v1 < 40) a.bus.unLockEprom(a.id);
      int r = op == "wb" ? a.bus.writeByte(a.id, v1, v2) : a.bus.writeWord(a.id, v1, v2);
      if (v1 < 40) a.bus.LockEprom(a.id);
      Serial.printf("%s: %s %ld = %ld -> %s\n", a.name, op.c_str(), v1, v2, r ? "ack" : "NO ACK");
    }
  } else if (cmd == "time") {
    time_t t = time(nullptr);
    Serial.printf("time: %s (%s)\n", net::timeValid() ? "set" : "NOT set", ctime(&t));
  } else if (cmd.length()) {
    Serial.printf("unknown command '%s'\n", cmd.c_str());
  }
}

void setup() {
  if (board::LCD_POWER >= 0) {
    pinMode(board::LCD_POWER, OUTPUT);
    digitalWrite(board::LCD_POWER, HIGH);
  }
  Serial.begin(115200);
  delay(500);
  Serial.printf("\nPointer firmware, Arduino-ESP32 core %s, built %s %s\n", ESP_ARDUINO_VERSION_STR, __DATE__, __TIME__);

  if (!LittleFS.begin(true)) Serial.println("LittleFS: mount failed");  // true = format if unformatted
  Serial.printf("config: %s\n", loadConfig() ? "loaded" : "defaults (no /config.json yet)");

  servosBegin();
  display::begin();
  tracker::begin();
  net::begin();
  web::begin();
}

void loop() {
  net::loop();
  web::loop();
  display::loop();

  // A servo that wasn't there at boot may be plugged in (or powered) later.
  static uint32_t last_detect = 0;
  if (millis() - last_detect > 10000 && (!azAxis.present() || !elAxis.present())) {
    last_detect = millis();
    tracker::Guard g;
    for (Axis *a : {&azAxis, &elAxis}) {
      if (a->present()) continue;
      for (int id = 0; id <= 20; id++)
        if (a->bus.Ping(id) != -1) {
          a->id = id;
          Serial.printf("%s: servo ID %d appeared on GPIO%d\n", a->name, id, a->pin);
          break;
        }
    }
  }

  static uint32_t last_watch = 0;
  if (watching && millis() - last_watch > 300) {
    last_watch = millis();
    printStatus();
  }

  if (Serial.available()) handleCommand(Serial.readStringUntil('\n'));
  delay(2);
}

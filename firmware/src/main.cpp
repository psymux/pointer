// Pointer – first bring-up: two STS3215s, each on its own one-wire UART.
//
// Each servo gets its own UART and ONE GPIO (RX and TX on the same pin).
// The Arduino-ESP32 core switches that pin to open-drain automatically,
// so no series resistor is needed. Because each servo has its own bus,
// both can stay at the factory ID; the ID is auto-detected at boot.
//
// Wiring, per servo:
//   GPIO ------------+---- servo data pin
//                    |
//   3V3 --[1-2.2 kΩ]-+     pull-up (required by one-wire mode)
//   GND ----------------- servo supply GND
//
//   original T-Display: azimuth GPIO25, elevation GPIO26
//   T-Display-S3:       azimuth GPIO10, elevation GPIO11
//
// Never call pinMode() on a servo pin: it detaches the UART.
//
// On a one-wire bus the UART hears its own transmissions ("echo").
// EchoSTS throws that echo away before reading each reply.
//
// Serial monitor (115200):
//   scan        re-detect both servos
//   info        show the registers that can block a move (mode, torque, limits)
//   torque 0|1  switch torque off/on (off then on clears an overload alarm)
//   az P        move azimuth servo to position P (0–4095)
//   el P        move elevation servo to position P (0–4095)

#include <Arduino.h>
#include <SCServo.h>

// One-wire UART (RX and TX on the same GPIO) arrived in Arduino-ESP32 3.3.11.
// On an older core the servos would silently never answer, so fail the build.
#if !defined(ESP_ARDUINO_VERSION_VAL) || \
    ESP_ARDUINO_VERSION < ESP_ARDUINO_VERSION_VAL(3, 3, 11)
#error "Arduino-ESP32 core >= 3.3.11 needed for one-wire UART: switch platform in platformio.ini"
#endif

#if defined(BOARD_TDISPLAY_ORIGINAL)
constexpr int AZ_PIN = 25;
constexpr int EL_PIN = 26;
constexpr int LCD_POWER = -1;  // not needed on this board
#else
constexpr int AZ_PIN = 10;
constexpr int EL_PIN = 11;
constexpr int LCD_POWER = 15;  // T-Display-S3 peripheral power enable
#endif

constexpr uint32_t SERVO_BAUD = 1000000;  // STS3215 factory default

class EchoSTS : public SMS_STS {
 protected:
  size_t echo = 0;  // bytes sent whose echo hasn't been read back yet

  int writeSCS(unsigned char *d, int n) override {
    echo += n;
    return SMS_STS::writeSCS(d, n);
  }
  int writeSCS(unsigned char b) override {
    echo += 1;
    return SMS_STS::writeSCS(b);
  }
  void dropEcho() {
    if (echo) {
      SMS_STS::readSCS(nullptr, echo);  // read and discard our own bytes
      echo = 0;
    }
  }
  int readSCS(unsigned char *d, int n) override {
    dropEcho();
    return SMS_STS::readSCS(d, n);
  }
  void rFlushSCS() override {
    dropEcho();
    SMS_STS::rFlushSCS();
  }
};

struct Axis {
  const char *name;
  HardwareSerial &port;
  int pin;
  EchoSTS bus;
  int id = -1;  // detected servo ID, -1 = not found

  void begin() {
    port.begin(SERVO_BAUD, SERIAL_8N1, pin, pin);  // same pin -> one-wire mode
    delay(10);
    while (port.read() != -1) {}  // drain any start-up glitches
    bus.pSerial = &port;
    bus.IOTimeOut = 5;  // ms; short so scans are quick
  }

  void detect() {
    id = -1;
    for (int candidate = 0; candidate <= 20; candidate++) {
      if (bus.Ping(candidate) != -1) {
        id = candidate;
        break;
      }
    }
    if (id >= 0) Serial.printf("%s: servo ID %d on GPIO%d\n", name, id, pin);
    else Serial.printf("%s: no servo found on GPIO%d\n", name, pin);
  }

  void moveTo(int pos) {
    if (id < 0) { Serial.printf("%s: no servo\n", name); return; }
    pos = constrain(pos, 0, 4095);
    int ack = bus.WritePosEx(id, pos, 1500, 50);
    Serial.printf("%s: move to %d -> %s, error 0x%02X\n", name, pos,
                  ack ? "ack" : "NO ACK", bus.Error);
  }

  // Dump the registers that can stop a position move.
  void info() {
    if (id < 0) { Serial.printf("%s: no servo\n", name); return; }
    Serial.printf("%s: mode %d, torque %d, torque limit %d, angle %d-%d, "
                  "lock %d, goal %d, moving %d\n", name,
                  bus.readByte(id, SMS_STS_MODE),
                  bus.readByte(id, SMS_STS_TORQUE_ENABLE),
                  bus.readWord(id, SMS_STS_TORQUE_LIMIT_L),
                  bus.readWord(id, SMS_STS_MIN_ANGLE_LIMIT_L),
                  bus.readWord(id, SMS_STS_MAX_ANGLE_LIMIT_L),
                  bus.readByte(id, SMS_STS_LOCK),
                  bus.readWord(id, SMS_STS_GOAL_POSITION_L),
                  bus.readByte(id, SMS_STS_MOVING));
    // Protection settings (EEPROM 13-20) and live status (65).
    Serial.printf("%s: max temp %d C, voltage limits %.1f-%.1f V, unload mask 0x%02X, "
                  "LED alarm mask 0x%02X, status 0x%02X, now %.1f V %d C\n", name,
                  bus.readByte(id, 13),
                  bus.readByte(id, 15) / 10.0, bus.readByte(id, 14) / 10.0,
                  bus.readByte(id, 19), bus.readByte(id, 20),
                  bus.readByte(id, 65),
                  bus.readByte(id, SMS_STS_PRESENT_VOLTAGE) / 10.0,
                  bus.readByte(id, SMS_STS_PRESENT_TEMPERATURE));
  }

  void print() {
    if (id < 0) { Serial.printf("%s: --            ", name); return; }
    int pos = bus.ReadPos(id);
    int v = bus.ReadVoltage(id);  // units of 0.1 V
    int load = bus.ReadLoad(id);  // 0.1 % of max drive, signed
    int ma = bus.ReadCurrent(id) * 6.5;  // 6.5 mA per unit
    int status = bus.readByte(id, 65);
    if (pos == -1) Serial.printf("%s: no reply      ", name);
    else Serial.printf("%s: %4d  %.1f V  load %5.1f%%  %4d mA  st 0x%02X   ", name,
                       pos, v / 10.0, load / 10.0, ma, status);
  }
};

Axis az{"AZ", Serial1, AZ_PIN};
Axis el{"EL", Serial2, EL_PIN};

void setup() {
  if (LCD_POWER >= 0) {
    pinMode(LCD_POWER, OUTPUT);
    digitalWrite(LCD_POWER, HIGH);
  }

  Serial.begin(115200);
  delay(2000);  // give the serial monitor time to attach
#ifdef ESP_ARDUINO_VERSION_STR
  Serial.printf("Arduino-ESP32 core %s\n", ESP_ARDUINO_VERSION_STR);
#endif

  az.begin();
  el.begin();
  az.detect();
  el.detect();
}

void handleCommand(String cmd) {
  cmd.trim();
  if (cmd == "scan") {
    az.detect();
    el.detect();
  } else if (cmd == "info") {
    az.info();
    el.info();
  } else if (cmd == "regs") {
    // Raw dump of the servo's memory table, 16 bytes per row.
    if (az.id < 0) { Serial.println("AZ: no servo"); return; }
    for (int row = 0; row < 80; row += 16) {
      Serial.printf("%2d:", row);
      for (int a = row; a < row + 16; a++) Serial.printf(" %3d", az.bus.readByte(az.id, a));
      Serial.println();
    }
  } else if (cmd.startsWith("torque ")) {
    // torque 0 / torque 1 on both axes; turning torque off then on clears an
    // overload alarm (status bit 5), which otherwise unloads the motor.
    int on = cmd.substring(7).toInt() ? 1 : 0;
    if (az.id >= 0) az.bus.EnableTorque(az.id, on);
    if (el.id >= 0) el.bus.EnableTorque(el.id, on);
    Serial.printf("torque %d\n", on);
  } else if (cmd.startsWith("az ")) {
    az.moveTo(cmd.substring(3).toInt());
  } else if (cmd.startsWith("el ")) {
    el.moveTo(cmd.substring(3).toInt());
  }
}

void loop() {
  if (Serial.available()) handleCommand(Serial.readStringUntil('\n'));
  az.print();
  el.print();
  Serial.println();
  delay(300);
}

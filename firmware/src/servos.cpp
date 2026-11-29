#include "servos.h"

#include "board.h"

static constexpr uint32_t SERVO_BAUD = 1000000;  // STS3215 factory default

int EchoSTS::writeSCS(unsigned char *d, int n) {
  echo += n;
  return SMS_STS::writeSCS(d, n);
}
int EchoSTS::writeSCS(unsigned char b) {
  echo += 1;
  return SMS_STS::writeSCS(b);
}
void EchoSTS::dropEcho() {
  if (echo) {
    SMS_STS::readSCS(nullptr, echo);  // read and discard our own bytes
    echo = 0;
  }
}
int EchoSTS::readSCS(unsigned char *d, int n) {
  dropEcho();
  return SMS_STS::readSCS(d, n);
}
void EchoSTS::rFlushSCS() {
  dropEcho();
  SMS_STS::rFlushSCS();
}

Axis azAxis{"AZ", Serial1, board::AZ_PIN};
Axis elAxis{"EL", Serial2, board::EL_PIN};

void Axis::begin() {
  port.begin(SERVO_BAUD, SERIAL_8N1, pin, pin);  // same pin -> one-wire mode
  delay(10);
  while (port.read() != -1) {}  // drain any start-up glitches
  bus.pSerial = &port;
  bus.IOTimeOut = 5;  // ms; short so scans are quick
}

bool Axis::detect() {
  id = -1;
  for (int candidate = 0; candidate <= 20; candidate++) {
    if (bus.Ping(candidate) != -1) {
      id = candidate;
      break;
    }
  }
  if (id >= 0) Serial.printf("%s: servo ID %d on GPIO%d\n", name, id, pin);
  else Serial.printf("%s: no servo found on GPIO%d\n", name, pin);
  return id >= 0;
}

bool Axis::moveTo(int ticks, int speed_steps_s, int acc) {
  if (id < 0) return false;
  return bus.WritePosEx(id, constrain(ticks, -MAX_GOAL, MAX_GOAL), constrain(speed_steps_s, 1, 3400), acc) != 0;
}

bool Axis::setTorque(bool on) {
  if (id < 0) return false;
  return bus.EnableTorque(id, on ? 1 : 0) != 0;
}

int Axis::readPosition() {
  if (id < 0) return -1;
  int raw = bus.readWord(id, SMS_STS_PRESENT_POSITION_L);
  return raw == -1 ? -1 : raw & 0x0FFF;
}

bool Axis::readGoal(int &ticks) {
  if (id < 0) return false;
  int raw = bus.readWord(id, SMS_STS_GOAL_POSITION_L);
  if (raw == -1) return false;
  ticks = (raw & 0x8000) ? -(raw & 0x7FFF) : raw;  // sign-magnitude
  return true;
}

bool Axis::readTurns(int &ticks) {
  int goal;
  if (!readGoal(goal)) return false;
  int present = bus.readWord(id, SMS_STS_PRESENT_POSITION_L);  // ReadPos() would sign it
  if (present == -1) return false;
  present &= 0x0FFF;
  // The servo is at (or moving towards) its goal: the present reading is
  // the goal's turn plus or minus less than half a turn.
  int d = ((present - goal) % 4096 + 4096) % 4096;
  if (d >= 2048) d -= 4096;
  ticks = goal + d;
  return true;
}

ServoStatus Axis::readStatus() {
  ServoStatus s;
  if (id < 0) return s;
  // One block read of registers 56-70 instead of a round trip per value.
  uint8_t r[15];
  if (bus.Read(id, SMS_STS_PRESENT_POSITION_L, r, sizeof r) != sizeof r) return s;
  auto signed15 = [](int raw) { return (raw & (1 << 15)) ? -(raw & 0x7FFF) : raw; };
  auto reg16 = [&](int addr) { return r[addr - 56] | (r[addr - 55] << 8); };
  s.present = true;
  s.position = reg16(SMS_STS_PRESENT_POSITION_L) & 0x0FFF;
  int load = reg16(SMS_STS_PRESENT_LOAD_L);
  s.load_pct = ((load & (1 << 10)) ? -(load & 0x3FF) : load) / 10.0f;
  s.voltage = r[SMS_STS_PRESENT_VOLTAGE - 56] / 10.0f;
  s.temperature = r[SMS_STS_PRESENT_TEMPERATURE - 56];
  s.status = r[65 - 56];
  s.moving = r[SMS_STS_MOVING - 56] != 0;
  s.current_ma = signed15(reg16(SMS_STS_PRESENT_CURRENT_L)) * 6.5f;
  int torque = bus.readByte(id, SMS_STS_TORQUE_ENABLE);
  s.torque = torque == 1;
  return s;
}

void Axis::printInfo() {
  if (id < 0) { Serial.printf("%s: no servo\n", name); return; }
  Serial.printf("%s: mode %d, torque %d, torque limit %d, angle %d-%d, lock %d, goal %d, moving %d\n", name,
                bus.readByte(id, SMS_STS_MODE), bus.readByte(id, SMS_STS_TORQUE_ENABLE),
                bus.readWord(id, SMS_STS_TORQUE_LIMIT_L), bus.readWord(id, SMS_STS_MIN_ANGLE_LIMIT_L),
                bus.readWord(id, SMS_STS_MAX_ANGLE_LIMIT_L), bus.readByte(id, SMS_STS_LOCK),
                bus.readWord(id, SMS_STS_GOAL_POSITION_L), bus.readByte(id, SMS_STS_MOVING));
  // Protection settings (EEPROM 13-20) and live status (65).
  Serial.printf("%s: max temp %d C, voltage limits %.1f-%.1f V, unload mask 0x%02X, LED alarm mask 0x%02X, "
                "status 0x%02X\n", name, bus.readByte(id, 13), bus.readByte(id, 15) / 10.0,
                bus.readByte(id, 14) / 10.0, bus.readByte(id, 19), bus.readByte(id, 20), bus.readByte(id, 65));
}

void servosBegin() {
  azAxis.begin();
  elAxis.begin();
  azAxis.detect();
  elAxis.detect();
}

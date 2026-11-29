// STS3215 servos, one per one-wire UART (RX and TX on the same GPIO).
//
// Never call pinMode() on a servo pin: it detaches the UART.
// On a one-wire bus the UART hears its own transmissions; EchoSTS throws that
// echo away before reading each reply. Don't use it with an adapter board
// that has no echo: it would swallow the real reply.
#pragma once
#include <Arduino.h>
#include <SCServo.h>

class EchoSTS : public SMS_STS {
 protected:
  size_t echo = 0;  // bytes sent whose echo hasn't been read back yet
  int writeSCS(unsigned char *d, int n) override;
  int writeSCS(unsigned char b) override;
  void dropEcho();
  int readSCS(unsigned char *d, int n) override;
  void rFlushSCS() override;
};

struct ServoStatus {
  bool present = false;
  int position = -1;      // 0-4095
  float voltage = 0;      // V
  int temperature = 0;    // C
  float load_pct = 0;     // signed, % of max drive
  int current_ma = 0;
  int status = 0;         // status byte (0x20 = overload)
  bool torque = false;
  bool moving = false;
};

struct Axis {
  const char *name;
  HardwareSerial &port;
  int pin;
  EchoSTS bus;
  int id = -1;  // detected servo ID, -1 = not found

  Axis(const char *n, HardwareSerial &p, int gpio) : name(n), port(p), pin(gpio) {}

  void begin();
  bool detect();              // scans IDs 0-20
  bool present() const { return id >= 0; }
  // Multi-turn position mode: both angle limits 0 (set at detect). The
  // servo then counts turns: a goal is a signed position in its own turn
  // count (about +-8 turns), and it moves straight there, across 0/4095.
  // Present position (readPosition) still reads 0-4095; the goal register
  // keeps the turn count, so readTurns() recovers the unwrapped position.
  // Torque off/on doesn't reset the count; a servo power cycle does.
  static constexpr int MAX_GOAL = 30000;
  // Move to a position in the servo's turn count at a speed in steps/s
  // (4096 steps/rev).
  bool moveTo(int ticks, int speed_steps_s, int acc = 50);
  bool setTorque(bool on);
  int readPosition();         // 0-4095, -1 on failure
  // Unwrapped position: the goal's turn, plus or minus half a turn. Right
  // when the servo is still (or was moved by hand less than half a turn).
  bool readTurns(int &ticks);
  bool readGoal(int &ticks);  // last goal, in the servo's turn count
  ServoStatus readStatus();
  // Debug helpers for the serial console.
  void printInfo();
};

extern Axis azAxis;
extern Axis elAxis;

void servosBegin();

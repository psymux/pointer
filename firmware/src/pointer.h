// Maps az/alt to servo ticks using the calibration in config.servo, and back.
//
// The STS3215 in position mode covers one turn (0-4095), unlike the Orange Pi
// build's multi-turn Dynamixel base. So azimuth can't wind past the encoder's
// 0/4095 seam: a move across it goes the long way round. Mount the base so the
// seam faces a direction you rarely point (or use az_min/az_max to fence it).
#pragma once
#include <Arduino.h>

#include "servos.h"

struct PointCommand {
  float az_deg, alt_deg;          // requested
  float az_cmd_deg, alt_cmd_deg;  // after trim and limits
  bool az_clamped, alt_clamped;
  int base_goal, alt_goal;        // ticks
  bool sent;                      // at least one servo took the command
};

namespace pointer {
constexpr float TICKS_PER_DEG = 4096.0f / 360.0f;

// Work out the goal ticks for az/alt (trim, limits, calibration); no I/O.
PointCommand plan(float az_deg, float alt_deg);
// Send a planned command to the servos; sets c.sent.
void send(PointCommand &c);
// plan() + send().
PointCommand point(float az_deg, float alt_deg);
float ticksToAz(int ticks);
float ticksToAlt(int ticks);
int slewSpeedSteps();  // config slew rate in servo steps/s
}  // namespace pointer

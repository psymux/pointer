// Maps az/alt to servo ticks for the shaft-in-shaft gimbal, using the
// calibration in config.servo, and back.
//
// The gimbal: the outer servo turns the column (azimuth). The inner servo
// turns a shaft running up inside the column, which drives the pointer's
// horizontal axle through bevel gears (altitude). Altitude therefore follows
// the inner shaft's turn *relative to the column*: turning the column alone
// also tilts the pointer, unless the inner servo turns with it. So:
//
//   outer = outer_ref + base_dir * az_gear * D * (az - az_ref)
//   inner = inner_ref + alt_dir * alt_gear * D * (alt - alt_ref)
//                     + alt_coupling * (outer - outer_ref)
//
// D = ticks per degree, alt_coupling = inner ticks per outer tick that keep
// the pointer still (-1 for one 1:1 spur mesh between a servo and its shaft).
//
// Each STS3215 covers one turn (0-4095) in position mode, so the inner servo
// can't follow the column all the way round: near the outer servo's seam a
// direction may be out of the inner servo's range. The pointer then flips
// over the top (az + 180, alt 180 - alt), as long as alt_max_deg allows it
// (set it to 180 if the pointer can swing past the zenith); otherwise the
// altitude is clamped. Both servos are given speeds in proportion to their
// moves, so they finish together and the pointer doesn't swing about the
// altitude axis on the way.
#pragma once
#include <Arduino.h>

#include "servos.h"

struct PointCommand {
  float az_deg, alt_deg;          // requested
  float az_cmd_deg, alt_cmd_deg;  // the direction actually aimed at (trim, limits)
  bool az_clamped, alt_clamped;
  bool flipped;                   // over the top: joints at az + 180, 180 - alt
  int base_goal, alt_goal;        // ticks: outer (azimuth) and inner (altitude) servo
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
// The direction the pointer aims at for these servo positions (-1 = unknown:
// the other axis is taken as at its reference).
void ticksToAzAlt(int outer, int inner, float &az_deg, float &alt_deg);
int slewSpeedSteps();  // config slew rate in servo steps/s
}  // namespace pointer

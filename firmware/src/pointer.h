// Maps az/alt to servo ticks for the shaft-in-shaft gimbal, using the
// calibration in config.servo, and back.
//
// The gimbal: the outer servo turns the column (azimuth). The inner servo
// turns a shaft running up inside the column, which drives the pointer's
// horizontal axle through bevel gears (altitude). Altitude therefore follows
// the inner shaft's turn *relative to the column*: turning the column alone
// also tilts the pointer, unless the inner servo turns with it. In ticks
// (D = ticks per degree):
//
//   outer           = outer_ref + base_dir * az_gear * D * (az - az_ref)
//   inner - c*outer = (inner_ref - c*outer_ref) + alt_dir * alt_gear * D * (alt - alt_ref)
//
// c = alt_coupling, inner ticks per outer tick that keep the pointer still
// (-1 for one 1:1 spur mesh between a servo and its shaft).
//
// Both servos run multi-turn (servos.h), so neither has a seam: the column
// always takes the short way round, any number of turns, and the inner
// servo follows it. Positions are only known within one turn after a servo
// power cycle, which is all the pointer needs with 1:1 gears: the column's
// angle within a turn is the azimuth, and inner - c*outer within a turn is
// the altitude. So goals are worked out within a turn and placed in each
// servo's turn count nearest where it is now.
//
// Both servos get speeds in proportion to their moves, so they finish
// together and the pointer doesn't tilt on the way.
#pragma once
#include <Arduino.h>

#include "servos.h"

struct PointCommand {
  float az_deg, alt_deg;          // requested
  float az_cmd_deg, alt_cmd_deg;  // after trim and limits
  bool az_clamped, alt_clamped;
  int base_goal, alt_goal;        // outer / inner servo goal, in its turn count
  int base_from, alt_from;        // their previous goals
  bool from_known;                // both previous goals were read
  bool sent;                      // at least one servo took the command
};

namespace pointer {
constexpr float TICKS_PER_DEG = 4096.0f / 360.0f;

// Work out the goal ticks for az/alt (trim, limits, calibration). Reads
// both servos' previous goals, as the new ones depend on which turn they're on.
// The column takes the short way round. With unwind (a new target or a
// manual move: a slew anyway), a column more than a turn from the servo's
// zero goes whichever way heads back towards it, up to a turn further, so
// the turn count stays small without ever interrupting a track.
PointCommand plan(float az_deg, float alt_deg, bool unwind = false);
// Send a planned command to the servos; sets c.sent.
void send(PointCommand &c);
// plan(unwind) + send().
PointCommand point(float az_deg, float alt_deg);
// The direction the pointer aims at for these servo positions (0-4095 or
// any turn; -1 = unknown: that axis is taken as at its reference).
void ticksToAzAlt(int outer, int inner, float &az_deg, float &alt_deg);
int slewSpeedSteps();  // config slew rate in servo steps/s
}  // namespace pointer

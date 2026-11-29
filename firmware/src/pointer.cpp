#include "pointer.h"

#include <math.h>

#include "astro.h"
#include "config.h"

namespace pointer {

// Keep the column within this many turns of the servo's zero, so goals stay
// inside the servo's signed range (about +-8 turns) with room for the inner
// servo, which follows it. Past it, the column unwinds a turn the long way,
// even mid-track; plan(unwind) normally keeps it within a turn or two.
static constexpr float MAX_OUTER_TURNS = 4;

// Same rule as opi/main.py clamp_azimuth: a range of 360+ deg means no limit,
// and a range that crosses north (min > max) is allowed.
static float clampAzimuth(float az, float lo, float hi, bool &clamped) {
  az = astro::wrap360(az);
  clamped = false;
  if (hi - lo >= 360.0f) return az;
  lo = astro::wrap360(lo);
  hi = astro::wrap360(hi);
  if (lo <= hi) {
    float c = constrain(az, lo, hi);
    clamped = fabsf(c - az) > 1e-6f;
    return c;
  }
  if (az >= lo || az <= hi) return az;
  clamped = true;
  return fabs(astro::wrap180(az - lo)) <= fabs(astro::wrap180(az - hi)) ? lo : hi;
}

// x moved by whole periods to within half a period of 0.
static float nearest(float x, float period) { return x - period * roundf(x / period); }

int slewSpeedSteps() { return lroundf(config.servo.slew_deg_per_s * TICKS_PER_DEG); }

// Outer ticks per degree of azimuth, inner-relative ticks per degree of
// altitude, and the ticks in one turn of the column / the pointer's axle.
static float outerPerDeg() { return config.servo.base_dir * config.servo.az_gear * TICKS_PER_DEG; }
static float innerPerDeg() { return config.servo.alt_dir * config.servo.alt_gear * TICKS_PER_DEG; }
static float outerTurn() { return 4096.0f * config.servo.az_gear; }
static float innerTurn() { return 4096.0f * config.servo.alt_gear; }
// inner - c * outer: the inner shaft relative to the column, in ticks.
static float relative(float outer, float inner) { return inner - config.servo.alt_coupling * outer; }

PointCommand plan(float az_deg, float alt_deg, bool unwind) {
  const ServoConfig &s = config.servo;
  PointCommand c{};
  c.az_deg = az_deg;
  c.alt_deg = alt_deg;
  c.az_cmd_deg = clampAzimuth(az_deg + s.az_offset_deg, s.az_min_deg, s.az_max_deg, c.az_clamped);
  float alt_raw = alt_deg + s.alt_offset_deg;
  c.alt_cmd_deg = constrain(alt_raw, s.alt_min_deg, s.alt_max_deg);
  c.alt_clamped = fabsf(c.alt_cmd_deg - alt_raw) > 1e-6f;

  // Where the servos are headed now, in their turn counts: their last goals,
  // which are exact (mid-move, the 0-4095 reading can be over half a turn
  // from the goal, too far to tell which turn it's on). A missing servo is
  // taken as at its reference.
  int from_out = s.base_reference_ticks, from_in = s.alt_reference_ticks;
  bool out_ok = azAxis.readGoal(from_out), in_ok = elAxis.readGoal(from_in);
  c.base_from = from_out;
  c.alt_from = from_in;
  c.from_known = out_ok && in_ok;

  // Outer: the goal within a turn, then the way round that's shortest from
  // here, unless that winds the column too far.
  float target_out = s.base_reference_ticks + outerPerDeg() * astro::wrap180(c.az_cmd_deg - s.base_reference_az_deg);
  float turn = outerTurn();
  float goal_out = from_out + nearest(target_out - from_out, turn);
  // Slewing to something new anyway: if the column is over a turn out and
  // the short way winds it further, go the other way round, back towards zero.
  if (unwind && fabsf(from_out) > turn && (goal_out - from_out) * from_out > 0)
    goal_out += from_out > 0 ? -turn : turn;
  float max_out = MAX_OUTER_TURNS * 4096.0f;
  while (goal_out > max_out) goal_out -= turn;
  while (goal_out < -max_out) goal_out += turn;

  // Inner: the axle's goal relative to the column, the short way from where
  // it is now (the altitude limits span less than a turn, so this keeps it
  // inside them), then add the column's move.
  float target_rel = relative(s.base_reference_ticks, s.alt_reference_ticks) +
                     innerPerDeg() * (c.alt_cmd_deg - s.alt_reference_alt_deg);
  float from_rel = relative(from_out, from_in);
  float goal_rel = from_rel + nearest(target_rel - from_rel, innerTurn());
  float goal_in = goal_rel + s.alt_coupling * goal_out;

  c.base_goal = constrain(lroundf(goal_out), -Axis::MAX_GOAL, Axis::MAX_GOAL);
  c.alt_goal = constrain(lroundf(goal_in), -Axis::MAX_GOAL, Axis::MAX_GOAL);
  c.sent = false;
  return c;
}

void send(PointCommand &c) {
  // Speeds in proportion to each servo's move, so both finish together and
  // the pointer's altitude moves evenly from old to new on the way (with
  // equal speeds the shorter move ends first and the pointer tilts).
  int speed = slewSpeedSteps();
  int sp_out = speed, sp_in = speed, acc_out = 50, acc_in = 50;
  int d_out = abs(c.base_goal - c.base_from), d_in = abs(c.alt_goal - c.alt_from);
  int longest = max(d_out, d_in);
  if (c.from_known && longest > 0) {
    sp_out = max(1L, lroundf((float)speed * d_out / longest));
    sp_in = max(1L, lroundf((float)speed * d_in / longest));
    acc_out = max(1L, lroundf(50.0f * d_out / longest));
    acc_in = max(1L, lroundf(50.0f * d_in / longest));
  }
  bool a = azAxis.moveTo(c.base_goal, sp_out, acc_out);
  bool e = elAxis.moveTo(c.alt_goal, sp_in, acc_in);
  c.sent = a || e;
}

PointCommand point(float az_deg, float alt_deg) {
  PointCommand c = plan(az_deg, alt_deg, true);
  send(c);
  return c;
}

void ticksToAzAlt(int outer, int inner, float &az_deg, float &alt_deg) {
  const ServoConfig &s = config.servo;
  float o = outer >= 0 ? outer : s.base_reference_ticks;
  float i = inner >= 0 ? inner : s.alt_reference_ticks;
  float az = s.base_reference_az_deg + nearest(o - s.base_reference_ticks, outerTurn()) / outerPerDeg();
  float rel = nearest(relative(o, i) - relative(s.base_reference_ticks, s.alt_reference_ticks), innerTurn());
  float alt = astro::wrap180(s.alt_reference_alt_deg + rel / innerPerDeg());
  az_deg = astro::wrap360(az - s.az_offset_deg);
  alt_deg = alt - s.alt_offset_deg;
}

}  // namespace pointer

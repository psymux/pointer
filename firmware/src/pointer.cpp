#include "pointer.h"

#include <math.h>

#include "astro.h"
#include "config.h"

namespace pointer {

static constexpr int MAX_TICK = 4095;
static bool flipped = false;  // the branch last sent: kept while it still reaches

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

int slewSpeedSteps() { return lroundf(config.servo.slew_deg_per_s * TICKS_PER_DEG); }

// Outer ticks for a joint azimuth, the way round that lands in 0-4095
// (several may with az_gear < 1: the one nearest the reference). -1 if none.
static float outerFor(float joint_az) {
  const ServoConfig &s = config.servo;
  float d0 = astro::wrap180(joint_az - s.base_reference_az_deg);
  for (int n : {0, -1, 1, -2, 2}) {
    float t = s.base_reference_ticks + s.base_dir * s.az_gear * (d0 + 360.0f * n) * TICKS_PER_DEG;
    if (t > -0.5f && t < MAX_TICK + 0.5f) return t;
  }
  return -1;
}

// Inner ticks per degree of joint altitude, and the inner ticks at joint
// altitude alt_ref for this outer position.
static float innerPerDeg() { return config.servo.alt_dir * config.servo.alt_gear * TICKS_PER_DEG; }
static float innerBase(float outer) {
  const ServoConfig &s = config.servo;
  return s.alt_reference_ticks + s.alt_coupling * (outer - s.base_reference_ticks);
}

struct Joints {
  bool ok = false;     // both servos in range without clamping altitude
  float outer = -1, inner = -1;
  float alt = 0;       // joint altitude used (clamped if !ok)
};

// Joints for a joint azimuth/altitude; clamps the altitude into what the
// inner servo and the limits allow at that outer position.
static Joints solve(float joint_az, float joint_alt) {
  const ServoConfig &s = config.servo;
  Joints j;
  j.outer = outerFor(joint_az);
  if (j.outer < 0) return j;
  float base = innerBase(j.outer), k = innerPerDeg();
  // Joint altitudes that keep the inner servo in 0-4095, within the limits.
  float a0 = s.alt_reference_alt_deg + (0 - base) / k, a1 = s.alt_reference_alt_deg + (MAX_TICK - base) / k;
  float lo = max(min(a0, a1), s.alt_min_deg), hi = min(max(a0, a1), s.alt_max_deg);
  j.alt = lo <= hi ? constrain(joint_alt, lo, hi) : (joint_alt < lo ? lo : hi);
  j.ok = lo <= hi && fabsf(j.alt - joint_alt) < 1e-4f;
  j.inner = constrain(base + k * (j.alt - s.alt_reference_alt_deg), 0.0f, (float)MAX_TICK);
  return j;
}

PointCommand plan(float az_deg, float alt_deg) {
  const ServoConfig &s = config.servo;
  PointCommand c{};
  c.az_deg = az_deg;
  c.alt_deg = alt_deg;
  float az = clampAzimuth(az_deg + s.az_offset_deg, s.az_min_deg, s.az_max_deg, c.az_clamped);
  float alt = alt_deg + s.alt_offset_deg;

  // Straight, or over the top. Keep the branch last used while it reaches;
  // else take the other one if it reaches; else clamp on the straight one.
  Joints straight = solve(az, alt);
  Joints over = solve(astro::wrap360(az + 180.0f), 180.0f - alt);
  bool use_over = flipped && over.ok ? true : straight.ok ? false : over.ok;
  Joints j = use_over ? over : straight;
  if (j.outer < 0) {  // azimuth beyond the outer servo's turn (az_gear < 1): hold it at the reference
    c.az_clamped = true;
    j = solve(s.base_reference_az_deg, use_over ? 180.0f - alt : alt);
    az = use_over ? astro::wrap360(s.base_reference_az_deg + 180.0f) : s.base_reference_az_deg;
  }
  c.flipped = use_over;
  c.base_goal = lroundf(j.outer);
  c.alt_goal = lroundf(j.inner);
  c.az_cmd_deg = az;
  c.alt_cmd_deg = use_over ? 180.0f - j.alt : j.alt;
  c.alt_clamped = !j.ok;
  c.sent = false;
  return c;
}

void send(PointCommand &c) {
  // Speeds in proportion to each servo's move, so both finish together and
  // the pointer's altitude moves evenly from old to new on the way (with
  // equal speeds the shorter move ends first and the pointer tilts).
  int speed = slewSpeedSteps();
  int from_out = azAxis.readPosition(), from_in = elAxis.readPosition();
  int d_out = from_out >= 0 ? abs(c.base_goal - from_out) : 0;
  int d_in = from_in >= 0 ? abs(c.alt_goal - from_in) : 0;
  int longest = max(d_out, d_in);
  int sp_out = speed, sp_in = speed, acc_out = 50, acc_in = 50;
  if (longest > 0 && from_out >= 0 && from_in >= 0) {
    sp_out = max(1L, lroundf((float)speed * d_out / longest));
    sp_in = max(1L, lroundf((float)speed * d_in / longest));
    acc_out = max(1L, lroundf(50.0f * d_out / longest));
    acc_in = max(1L, lroundf(50.0f * d_in / longest));
  }
  bool a = azAxis.moveTo(c.base_goal, sp_out, acc_out);
  bool e = elAxis.moveTo(c.alt_goal, sp_in, acc_in);
  c.sent = a || e;
  if (c.sent) flipped = c.flipped;
}

PointCommand point(float az_deg, float alt_deg) {
  PointCommand c = plan(az_deg, alt_deg);
  send(c);
  return c;
}

void ticksToAzAlt(int outer, int inner, float &az_deg, float &alt_deg) {
  const ServoConfig &s = config.servo;
  float o = outer >= 0 ? outer : s.base_reference_ticks;
  float joint_az = s.base_reference_az_deg + (o - s.base_reference_ticks) / (s.base_dir * s.az_gear * TICKS_PER_DEG);
  float joint_alt = inner >= 0 ? s.alt_reference_alt_deg + (inner - innerBase(o)) / innerPerDeg()
                               : s.alt_reference_alt_deg;
  joint_alt = astro::wrap180(joint_alt);
  // Past the zenith: aimed the other way round.
  if (joint_alt > 90.0f || joint_alt < -90.0f) {
    joint_az += 180.0f;
    joint_alt = (joint_alt > 0 ? 180.0f : -180.0f) - joint_alt;
  }
  az_deg = astro::wrap360(joint_az) - s.az_offset_deg;
  alt_deg = joint_alt - s.alt_offset_deg;
}

}  // namespace pointer

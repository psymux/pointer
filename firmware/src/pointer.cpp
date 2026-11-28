#include "pointer.h"

#include <math.h>

#include "astro.h"
#include "config.h"

namespace pointer {

static int wrapTicks(long t) {
  t %= 4096;
  return t < 0 ? t + 4096 : t;
}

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

PointCommand plan(float az_deg, float alt_deg) {
  const ServoConfig &s = config.servo;
  PointCommand c{};
  c.az_deg = az_deg;
  c.alt_deg = alt_deg;

  c.az_cmd_deg = clampAzimuth(az_deg + s.az_offset_deg, s.az_min_deg, s.az_max_deg, c.az_clamped);
  float az_delta = astro::wrap180(c.az_cmd_deg - s.base_reference_az_deg);
  c.base_goal = wrapTicks(lroundf(s.base_reference_ticks + s.base_dir * az_delta * TICKS_PER_DEG));

  float alt_raw = alt_deg + s.alt_offset_deg;
  c.alt_cmd_deg = constrain(alt_raw, s.alt_min_deg, s.alt_max_deg);
  c.alt_clamped = fabsf(c.alt_cmd_deg - alt_raw) > 1e-6f;
  float alt_delta = c.alt_cmd_deg - s.alt_reference_alt_deg;
  c.alt_goal = wrapTicks(lroundf(s.alt_reference_ticks + s.alt_dir * alt_delta * TICKS_PER_DEG));
  c.sent = false;
  return c;
}

void send(PointCommand &c) {
  int speed = slewSpeedSteps();
  bool a = azAxis.moveTo(c.base_goal, speed);
  bool e = elAxis.moveTo(c.alt_goal, speed);
  c.sent = a || e;
}

PointCommand point(float az_deg, float alt_deg) {
  PointCommand c = plan(az_deg, alt_deg);
  send(c);
  return c;
}

float ticksToAz(int ticks) {
  const ServoConfig &s = config.servo;
  long d = ticks - s.base_reference_ticks;
  d = wrapTicks(d + 2048) - 2048;  // nearest way round
  return astro::wrap360(s.base_reference_az_deg + s.base_dir * d / TICKS_PER_DEG) - s.az_offset_deg;
}

float ticksToAlt(int ticks) {
  const ServoConfig &s = config.servo;
  long d = ticks - s.alt_reference_ticks;
  d = wrapTicks(d + 2048) - 2048;
  return s.alt_reference_alt_deg + s.alt_dir * d / TICKS_PER_DEG - s.alt_offset_deg;
}

}  // namespace pointer

// Positional astronomy for the pointer: time scales, precession, RA/Dec to
// az/alt, and low-precision Sun, Moon and planet positions.
//
// Planets use Paul Schlyter's orbital elements with the main perturbations
// ("How to compute planetary positions", stjarnhimlen.se), good to about an
// arcminute this century: well inside one servo count (0.088 deg). Results
// are for the equinox of date, which is what az/alt needs.
#pragma once
#include <stdint.h>
#include <time.h>

namespace astro {

struct Observer {
  double lat_deg = 0;
  double lon_deg = 0;   // east positive
  double elevation_m = 0;
};

struct Equatorial {
  double ra_deg;
  double dec_deg;
  double distance;      // AU for solar-system bodies, 0 if not meaningful
};

struct Horizontal {
  double az_deg;        // 0 = north, 90 = east
  double alt_deg;
};

// Julian Date (UT) from a Unix time in seconds (fractional allowed).
double julianDate(double unix_seconds);
// Greenwich mean sidereal time, degrees.
double gmstDeg(double jd);
// Precess J2000 (ICRS) coordinates to the equinox of date.
Equatorial precessFromJ2000(double ra_deg, double dec_deg, double jd);
// Coordinates of date (RA/Dec) to topocentric az/alt (no refraction).
Horizontal toHorizontal(const Equatorial &eq, const Observer &obs, double jd);

enum class Body : uint8_t { Sun, Moon, Mercury, Venus, Mars, Jupiter, Saturn, Uranus, Neptune, Pluto };
// Topocentric RA/Dec of date and distance (AU) of a solar-system body.
// Topocentric matters for the Moon (parallax up to ~1 deg).
Equatorial bodyPosition(Body body, const Observer &obs, double jd);

// Geocentric RA/Dec of date and distance (AU) to topocentric for obs:
// subtracts the observer's position. Matters only for nearby objects.
Equatorial topocentric(const Equatorial &geocentric, const Observer &obs, double jd);

double wrap360(double deg);
double wrap180(double deg);

}  // namespace astro

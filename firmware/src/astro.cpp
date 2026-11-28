#include "astro.h"

#include <math.h>

namespace astro {

static constexpr double DEG = M_PI / 180.0;
static constexpr double EARTH_RADIUS_KM = 6378.137;
static constexpr double AU_KM = 149597870.7;

double wrap360(double deg) {
  deg = fmod(deg, 360.0);
  return deg < 0 ? deg + 360.0 : deg;
}

double wrap180(double deg) {
  deg = wrap360(deg + 180.0);
  return deg - 180.0;
}

static double sind(double d) { return sin(d * DEG); }
static double cosd(double d) { return cos(d * DEG); }

double julianDate(double unix_seconds) { return unix_seconds / 86400.0 + 2440587.5; }

double gmstDeg(double jd) {
  double t = (jd - 2451545.0) / 36525.0;
  return wrap360(280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * t * t -
                 t * t * t / 38710000.0);
}

Equatorial precessFromJ2000(double ra_deg, double dec_deg, double jd) {
  // IAU 1976 precession angles (Meeus, Astronomical Algorithms 21.2).
  double t = (jd - 2451545.0) / 36525.0;
  double zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t * t * t) / 3600.0;
  double z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t * t * t) / 3600.0;
  double theta = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t * t * t) / 3600.0;
  double a = cosd(dec_deg) * sind(ra_deg + zeta);
  double b = cosd(theta) * cosd(dec_deg) * cosd(ra_deg + zeta) - sind(theta) * sind(dec_deg);
  double c = sind(theta) * cosd(dec_deg) * cosd(ra_deg + zeta) + cosd(theta) * sind(dec_deg);
  return {wrap360(atan2(a, b) / DEG + z), asin(c) / DEG, 0};
}

Horizontal toHorizontal(const Equatorial &eq, const Observer &obs, double jd) {
  double lst = gmstDeg(jd) + obs.lon_deg;
  double h = lst - eq.ra_deg;  // hour angle
  double sin_alt = sind(obs.lat_deg) * sind(eq.dec_deg) + cosd(obs.lat_deg) * cosd(eq.dec_deg) * cosd(h);
  double alt = asin(fmax(-1.0, fmin(1.0, sin_alt))) / DEG;
  double az = atan2(-sind(h) * cosd(eq.dec_deg),
                    cosd(obs.lat_deg) * sind(eq.dec_deg) - sind(obs.lat_deg) * cosd(eq.dec_deg) * cosd(h)) /
              DEG;
  return {wrap360(az), alt};
}

namespace {

struct Elements {
  double N, i, w, a, e, M;  // degrees; a in AU (Earth radii for the Moon)
};

struct Vec3 {
  double x, y, z;
};

// Schlyter's day number: days since 2000 Jan 0.0 UT.
double dayNumber(double jd) { return jd - 2451543.5; }

Elements elementsOf(Body body, double d) {
  switch (body) {
    case Body::Sun:
      return {0, 0, 282.9404 + 4.70935e-5 * d, 1.0, 0.016709 - 1.151e-9 * d, 356.0470 + 0.9856002585 * d};
    case Body::Moon:
      return {125.1228 - 0.0529538083 * d, 5.1454, 318.0634 + 0.1643573223 * d, 60.2666, 0.054900,
              115.3654 + 13.0649929509 * d};
    case Body::Mercury:
      return {48.3313 + 3.24587e-5 * d, 7.0047 + 5.00e-8 * d, 29.1241 + 1.01444e-5 * d, 0.387098,
              0.205635 + 5.59e-10 * d, 168.6562 + 4.0923344368 * d};
    case Body::Venus:
      return {76.6799 + 2.46590e-5 * d, 3.3946 + 2.75e-8 * d, 54.8910 + 1.38374e-5 * d, 0.723330,
              0.006773 - 1.302e-9 * d, 48.0052 + 1.6021302244 * d};
    case Body::Mars:
      return {49.5574 + 2.11081e-5 * d, 1.8497 - 1.78e-8 * d, 286.5016 + 2.92961e-5 * d, 1.523688,
              0.093405 + 2.516e-9 * d, 18.6021 + 0.5240207766 * d};
    case Body::Jupiter:
      return {100.4542 + 2.76854e-5 * d, 1.3030 - 1.557e-7 * d, 273.8777 + 1.64505e-5 * d, 5.20256,
              0.048498 + 4.469e-9 * d, 19.8950 + 0.0830853001 * d};
    case Body::Saturn:
      return {113.6634 + 2.38980e-5 * d, 2.4886 - 1.081e-7 * d, 339.3939 + 2.97661e-5 * d, 9.55475,
              0.055546 - 9.499e-9 * d, 316.9670 + 0.0334442282 * d};
    case Body::Uranus:
      return {74.0005 + 1.3978e-5 * d, 0.7733 + 1.9e-8 * d, 96.6612 + 3.0565e-5 * d, 19.18171 - 1.55e-8 * d,
              0.047318 + 7.45e-9 * d, 142.5905 + 0.011725806 * d};
    case Body::Neptune:
    default:
      return {131.7806 + 3.0173e-5 * d, 1.7700 - 2.55e-7 * d, 272.8461 - 6.027e-6 * d, 30.05826 + 3.313e-8 * d,
              0.008606 + 2.15e-9 * d, 260.2471 + 0.005995147 * d};
  }
}

// Solve Kepler's equation; returns true anomaly (deg) and radius (units of a).
void solveOrbit(const Elements &el, double &v, double &r) {
  double M = wrap360(el.M) * DEG;
  double E = M + el.e * sin(M) * (1.0 + el.e * cos(M));
  for (int k = 0; k < 10; k++) {
    double dE = (E - el.e * sin(E) - M) / (1.0 - el.e * cos(E));
    E -= dE;
    if (fabs(dE) < 1e-9) break;
  }
  double xv = el.a * (cos(E) - el.e);
  double yv = el.a * sqrt(1.0 - el.e * el.e) * sin(E);
  v = atan2(yv, xv) / DEG;
  r = sqrt(xv * xv + yv * yv);
}

// Ecliptic longitude/latitude (deg) and radius from elements.
void eclipticOf(const Elements &el, double &lon, double &lat, double &r) {
  double v;
  solveOrbit(el, v, r);
  double vw = v + el.w;
  double x = r * (cosd(el.N) * cosd(vw) - sind(el.N) * sind(vw) * cosd(el.i));
  double y = r * (sind(el.N) * cosd(vw) + cosd(el.N) * sind(vw) * cosd(el.i));
  double z = r * sind(vw) * sind(el.i);
  lon = wrap360(atan2(y, x) / DEG);
  lat = atan2(z, sqrt(x * x + y * y)) / DEG;
}

Vec3 fromSpherical(double lon, double lat, double r) {
  return {r * cosd(lat) * cosd(lon), r * cosd(lat) * sind(lon), r * sind(lat)};
}

// Geocentric ecliptic position of the Sun (AU).
Vec3 sunGeocentric(double d) {
  Elements el = elementsOf(Body::Sun, d);
  double v, r;
  solveOrbit(el, v, r);
  double lon = v + el.w;
  return {r * cosd(lon), r * sind(lon), 0};
}

// Heliocentric ecliptic longitude/latitude/radius of a planet, perturbed.
void planetHeliocentric(Body body, double d, double &lon, double &lat, double &r) {
  if (body == Body::Pluto) {
    double S = 50.03 + 0.033459652 * d, P = 238.95 + 0.003968789 * d;
    lon = 238.9508 + 0.00400703 * d - 19.799 * sind(P) + 19.848 * cosd(P) + 0.897 * sind(2 * P) -
          4.956 * cosd(2 * P) + 0.610 * sind(3 * P) + 1.211 * cosd(3 * P) - 0.341 * sind(4 * P) -
          0.190 * cosd(4 * P) + 0.128 * sind(5 * P) - 0.034 * cosd(5 * P) - 0.038 * sind(6 * P) +
          0.031 * cosd(6 * P) + 0.020 * sind(S - P) - 0.010 * cosd(S - P);
    lat = -3.9082 - 5.453 * sind(P) - 14.975 * cosd(P) + 3.527 * sind(2 * P) + 1.673 * cosd(2 * P) -
          1.051 * sind(3 * P) + 0.328 * cosd(3 * P) + 0.179 * sind(4 * P) - 0.292 * cosd(4 * P) +
          0.019 * sind(5 * P) + 0.100 * cosd(5 * P) - 0.031 * sind(6 * P) - 0.026 * cosd(6 * P) +
          0.011 * cosd(S - P);
    r = 40.72 + 6.68 * sind(P) + 6.90 * cosd(P) - 1.18 * sind(2 * P) - 0.03 * cosd(2 * P) + 0.15 * sind(3 * P) -
        0.14 * cosd(3 * P);
    lon = wrap360(lon);
    return;
  }
  eclipticOf(elementsOf(body, d), lon, lat, r);
  double Mj = elementsOf(Body::Jupiter, d).M, Ms = elementsOf(Body::Saturn, d).M,
         Mu = elementsOf(Body::Uranus, d).M;
  if (body == Body::Jupiter) {
    lon += -0.332 * sind(2 * Mj - 5 * Ms - 67.6) - 0.056 * sind(2 * Mj - 2 * Ms + 21) +
           0.042 * sind(3 * Mj - 5 * Ms + 21) - 0.036 * sind(Mj - 2 * Ms) + 0.022 * cosd(Mj - Ms) +
           0.023 * sind(2 * Mj - 3 * Ms + 52) - 0.016 * sind(Mj - 5 * Ms - 69);
  } else if (body == Body::Saturn) {
    lon += 0.812 * sind(2 * Mj - 5 * Ms - 67.6) - 0.229 * cosd(2 * Mj - 4 * Ms - 2) +
           0.119 * sind(Mj - 2 * Ms - 3) + 0.046 * sind(2 * Mj - 6 * Ms - 69) + 0.014 * sind(Mj - 3 * Ms + 32);
    lat += -0.020 * cosd(2 * Mj - 4 * Ms - 2) + 0.018 * sind(2 * Mj - 6 * Ms - 49);
  } else if (body == Body::Uranus) {
    lon += 0.040 * sind(Ms - 2 * Mu + 6) + 0.035 * sind(Ms - 3 * Mu + 33) - 0.015 * sind(Mj - Mu + 20);
  }
}

// Geocentric ecliptic position of the Moon, in AU.
Vec3 moonGeocentric(double d) {
  Elements el = elementsOf(Body::Moon, d);
  double lon, lat, r;
  eclipticOf(el, lon, lat, r);
  Elements sun = elementsOf(Body::Sun, d);
  double Ms = sun.M, Mm = el.M, Ls = sun.M + sun.w, Lm = el.M + el.w + el.N;
  double D = Lm - Ls, F = Lm - el.N;
  lon += -1.274 * sind(Mm - 2 * D) + 0.658 * sind(2 * D) - 0.186 * sind(Ms) - 0.059 * sind(2 * Mm - 2 * D) -
         0.057 * sind(Mm - 2 * D + Ms) + 0.053 * sind(Mm + 2 * D) + 0.046 * sind(2 * D - Ms) +
         0.041 * sind(Mm - Ms) - 0.035 * sind(D) - 0.031 * sind(Mm + Ms) - 0.015 * sind(2 * F - 2 * D) +
         0.011 * sind(Mm - 4 * D);
  lat += -0.173 * sind(F - 2 * D) - 0.055 * sind(Mm - F - 2 * D) - 0.046 * sind(Mm + F - 2 * D) +
         0.033 * sind(F + 2 * D) + 0.017 * sind(2 * Mm + F);
  r += -0.58 * cosd(Mm - 2 * D) - 0.46 * cosd(2 * D);
  return fromSpherical(lon, lat, r * EARTH_RADIUS_KM / AU_KM);
}

// Geocentric equatorial-of-date vector (AU) to topocentric RA/Dec: subtract
// the observer's position.
Equatorial topocentricVec(Vec3 q, const Observer &obs, double jd) {
  double lst = gmstDeg(jd) + obs.lon_deg;
  double rho = (EARTH_RADIUS_KM + obs.elevation_m / 1000.0) / AU_KM;
  // Geocentric latitude, close enough with the WGS84 flattening.
  double gclat = obs.lat_deg - 0.1924 * sind(2 * obs.lat_deg);
  q.x -= rho * cosd(gclat) * cosd(lst);
  q.y -= rho * cosd(gclat) * sind(lst);
  q.z -= rho * sind(gclat);

  double dist = sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
  return {wrap360(atan2(q.y, q.x) / DEG), asin(q.z / dist) / DEG, dist};
}

}  // namespace

Equatorial bodyPosition(Body body, const Observer &obs, double jd) {
  double d = dayNumber(jd);
  Vec3 g;  // geocentric ecliptic, AU
  if (body == Body::Sun) {
    g = sunGeocentric(d);
  } else if (body == Body::Moon) {
    g = moonGeocentric(d);
  } else {
    double lon, lat, r;
    planetHeliocentric(body, d, lon, lat, r);
    Vec3 h = fromSpherical(lon, lat, r);
    Vec3 s = sunGeocentric(d);
    g = {h.x + s.x, h.y + s.y, h.z + s.z};
  }

  // Ecliptic -> equatorial of date.
  double ecl = 23.4393 - 3.563e-7 * d;
  Vec3 q = {g.x, g.y * cosd(ecl) - g.z * sind(ecl), g.y * sind(ecl) + g.z * cosd(ecl)};
  return topocentricVec(q, obs, jd);
}

Equatorial topocentric(const Equatorial &geo, const Observer &obs, double jd) {
  return topocentricVec(fromSpherical(geo.ra_deg, geo.dec_deg, geo.distance), obs, jd);
}

}  // namespace astro

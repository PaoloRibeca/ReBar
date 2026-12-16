/*
    rterm2.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The diagram R = int d^2z G0(z)^3 [C(z) - C(0)] of the two-loop free
    energy of the one-component theory in d = 2, where G0(z) =
    K0(z)/(2 pi) and C(z) = int d^2x Phi(x) Phi(x + z) is the
    autocorrelation of the instanton:
      rterm2
    writes I2 and R to stdout, on the instanton of inst.hpp with the step
    0.002. C(z) is integrated over the radius by 16-point Gauss-Legendre
    on panels and over the angle by the 96-point trapezoidal rule; R by
    16-point Gauss-Legendre on panels of [0, 20] graded towards z = 0.

    This program was designed and developed by the author(s),
    with the assistance of the following AI tool(s):
      2026 Claude (Anthropic).
    The final logic and implementation were reviewed and verified in
    their entirety by the author(s).

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#include "green.hpp"

// A function of the main grid at r: Lagrange interpolation in s on the eight nearest points.
struct Interp {
  const Grid *g;
  double operator()(const std::vector<double> &f, double r) const {
    double s = r > 30 ? r + std::log1p(-std::exp(-r)) : std::log(std::expm1(r));
    double x = (s - g->smin) / g->ds; int i0 = (int)std::floor(x) - 3; if (i0 < 0) i0 = 0;
    if (i0 > g->N - 7) i0 = g->N - 7;
    double res = 0;
    for (int a = 0; a < 8; a++) {
      double w = 1;
      for (int b = 0; b < 8; b++) if (b != a) w *= (x - (i0 + b)) / (double)(a - b);
      res += w * f[i0 + a];
    }
    return res;
  }
};

int main() {
  Grid g = make_instanton(2, std::log(1e-10), 30.0, 0.002, 2.2062); int N = g.N; Interp I{&g};
  std::vector<double> Ph(N + 1);
  for (int i = 0; i <= N; i++) Ph[i] = g.phif[2 * i];
  auto P = [&](double r) { return r < 1e-9 ? g.Phi0 : I(Ph, r); };
  // The Gauss-Legendre nodes, by Newton's method.
  const int NG = 16; double gx[NG], gw[NG];
  for (int i = 0; i < NG; i++) {
    double x = std::cos(M_PI * (i + 0.75) / (NG + 0.5));
    for (int it = 0; it < 100; it++) {
      double p0 = 1, p1 = x;
      for (int k = 2; k <= NG; k++) {
        double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
        p0 = p1; p1 = p2;
      }
      double dp = NG * (x * p1 - p0) / (x * x - 1); double dx = p1 / dp; x -= dx;
      if (std::fabs(dx) < 1e-16) break;
    }
    double p0 = 1, p1 = x;
    for (int k = 2; k <= NG; k++) {
      double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
      p0 = p1; p1 = p2;
    }
    double dp = NG * (x * p1 - p0) / (x * x - 1); gx[i] = x; gw[i] = 2 / ((1 - x * x) * dp * dp);
  }
  auto integ = [&](std::function<double(double)> f, double lo, double hi, int np) {
    double s = 0, h = (hi - lo) / np;
    for (int p = 0; p < np; p++)
      for (int i = 0; i < NG; i++) s += 0.5 * h * gw[i] * f(lo + (p + 0.5) * h + 0.5 * h * gx[i]);
    return s;
  };
  double I2 = 2 * M_PI * integ([&](double r) { double p = P(r); return r * p * p; }, 0, 28, 112);
  const int NT = 96;
  auto C = [&](double z) {
    return integ([&](double r) {
      double s = 0;
      for (int k = 0; k < NT; k++) {
        double th = 2 * M_PI * k / NT;
        s += P(std::sqrt(std::max(0.0, r * r + z * z + 2 * r * z * std::cos(th))));
      }
      return r * P(r) * s * 2 * M_PI / NT;
    }, 0, 26, 104);
  };
  auto f = [&](double z) {
    double G0 = std::cyl_bessel_k(0.0, z) / (2 * M_PI);
    return 2 * M_PI * z * G0 * G0 * G0 * (C(z) - I2);
  };
  double R = integ(f, 0, 1e-3, 1) + integ(f, 1e-3, 0.05, 4) + integ(f, 0.05, 1, 12)
      + integ(f, 1, 6, 20) + integ(f, 6, 20, 14);
  printf("d=2: I2=%.12f  R=%.10e   (MPR: -7.19815e-3)\n", I2, R);
}

/*
    rterm.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The diagram R = int d^3z G0(z)^3 [C(z) - C(0)] of the two-loop free
    energy of the one-component theory in d = 3, where C(z) = int d^3x
    Phi(x) Phi(x + z) is the autocorrelation of the instanton (equivalent
    to Eq. (83b) of Malatesta, Parisi and Rizzo, Nucl. Phys. B 922 (2017)
    293):
      rterm [DS]
    writes I2 and R to stdout, on the instanton of inst.hpp with the step
    DS (default 0.002). C(z) is a single radial integral of Phi(r) and of
    the primitive W(r) = int r Phi dr; the integrals are 16-point
    Gauss-Legendre on panels, R on [1e-3, 24], plus its leading term
    -(A/2) z on [0, 1e-3].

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

int main(int argc, char **argv) {
  double ds = argc > 1 ? atof(argv[1]) : 0.002;
  Grid g = make_instanton(3, std::log(1e-10), 30.0, ds, 4.3374); int N = g.N; Interp I{&g};
  std::vector<double> Ph(N + 1), a(N + 1);
  for (int i = 0; i <= N; i++) { Ph[i] = g.phif[2 * i]; a[i] = g.rf[2 * i] * Ph[i] * g.rpf[2 * i]; }
  std::vector<double> W = cumint(a, g.ds);
  auto Wf = [&](double rho) { return rho < 1e-9 ? 0.5 * g.Phi0 * rho * rho : I(W, rho); };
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
  double I2 = 4 * M_PI * integ([&](double r) { double p = I(Ph, r); return r * r * p * p; }, 0, 28,
    112);
  auto C = [&](double z) {
    auto f = [&](double r) { return r * I(Ph, r) * (Wf(r + z) - Wf(std::fabs(r - z))); };
    return 2 * M_PI / z * (integ(f, 0, z, std::max(1, (int)std::ceil(z / 0.25)))
        + integ(f, z, z + 28, 112));
  };
  // At small z, C(z) - C(0) ~ -z^2/6 int |grad Phi|^2: the integral is direct for z >= 1e-3.
  double R = 0;
  R += integ([&](double z) { return std::exp(-3 * z) * (C(z) - I2) / z; }, 1e-3, 4, 64);
  R += integ([&](double z) { return std::exp(-3 * z) * (C(z) - I2) / z; }, 4, 24, 40);
  // [0, 1e-3]: the integrand ~ -z (3A)/6 = -(A/2) z, whose integral is -(A/2) (1e-6)/2.
  double A = 4 * M_PI * integ([&](double r) { double p = I(Ph, r); return r * r * p * p * p * p; },
    0, 28, 112) / 4;
  R += -(A / 2) * 0.5e-6;
  R /= 16 * M_PI * M_PI;
  printf("I2=%.12f  R=%.12e   (MPR: -5.45801e-3)\n", I2, R);
}

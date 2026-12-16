/*
    inst.hpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The radial instanton of the two-loop free energy in d = 1, 2 or 3
    dimensions, the solution of (-Delta + 1) Phi - Phi^3 = 0 regular at
    the origin and decaying at infinity, on the grid r(s) = log(1 + e^s)
    with s uniform (logarithmic near r = 0, uniform at large r).
    make_instanton(d, smin, smax, ds, P0guess) brackets Phi(0) by
    bisection on the outcome of shooting from the origin (Phi turning
    negative: too large; Phi' turning positive: too small), then solves
    for Phi(0) and the amplitude C of the tail C k(r) by Newton's method,
    matching at s = 1 the solution integrated outwards from smin with the
    one integrated inwards from its asymptotic form at smax. RK4 in long
    double on the fine grid of step ds/2, on which the Grid keeps r,
    dr/ds, Phi and Phi'.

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

#pragma once
#include <cmath>
#include <cstdio>
#include <vector>
#include <functional>

typedef long double ld;

// The grid r(s) = log(1 + e^s) and dr/ds, in double and in long double.
static inline double rofs(double s) {
  return s > 30 ? s + std::log1p(std::exp(-s)) : std::log1p(std::exp(s));
}

static inline double drds(double s) { return 1.0 / (1.0 + std::exp(-s)); }

static inline ld rofsl(ld s) { return s > 30 ? s + log1pl(expl(-s)) : log1pl(expl(s)); }

static inline ld drdsl(ld s) { return 1.0L / (1.0L + expl(-s)); }

struct Grid {
  int d; double smin, smax, ds; int N; // main grid i = 0..N; fine grid j = 0..2N (step ds/2)
  std::vector<double> sf, rf, rpf, phif, dphif; // on the fine grid
  double Phi0, Cas; // Phi(0), amplitude of the tail
};

// The decaying solution of f'' + (d - 1) f'/r - f = 0 at large r: its value k, its derivative kp.
static void kasym(int d, ld r, ld &k, ld &kp) {
  if (d == 1) { k = expl(-r); kp = -k; return; }
  if (d == 3) { k = expl(-r) / r; kp = -k * (1 + 1 / r); return; }
  // d = 2: the asymptotic series of K0.
  ld a[8] = {1, -1.0L / 8, 9.0L / 128, -225.0L / 3072, 11025.0L / 98304, -893025.0L / 3932160,
    108056025.0L / 188743680, -18261468225.0L / 10569646080};
  ld S = 0, Sp = 0, ri = 1 / r, p = 1;
  for (int n = 0; n < 8; n++) { S += a[n] * p; Sp += -n * a[n] * p * ri; p *= ri; }
  ld pre = sqrtl(M_PIl / (2 * r)) * expl(-r);
  k = pre * S; kp = pre * (Sp - (1 + 0.5L * ri) * S);
}

// The instanton's equation for y = (Phi, p = r^(d-1) dPhi/dr) as a system in s.
static void inst_rhs(int d, ld s, const ld *y, ld *f) {
  ld r = rofsl(s), rp = drdsl(s), rd1 = powl(r, d - 1);
  f[0] = rp * y[1] / rd1; f[1] = rp * rd1 * (y[0] - y[0] * y[0] * y[0]);
}

// Integrates y by RK4 in s from s0 to s1 in n steps, passing every point to store if there is one.
static void inst_int(int d, ld s0, ld s1, long n, ld *y,
    std::function<void(long, const ld *)> store = nullptr) {
  ld h = (s1 - s0) / n, k1[2], k2[2], k3[2], k4[2], t[2];
  if (store) store(0, y);
  for (long i = 0; i < n; i++) {
    ld s = s0 + i * h;
    inst_rhs(d, s, y, k1); for (int c = 0; c < 2; c++) t[c] = y[c] + 0.5L * h * k1[c];
    inst_rhs(d, s + 0.5L * h, t, k2); for (int c = 0; c < 2; c++) t[c] = y[c] + 0.5L * h * k2[c];
    inst_rhs(d, s + 0.5L * h, t, k3); for (int c = 0; c < 2; c++) t[c] = y[c] + h * k3[c];
    inst_rhs(d, s + h, t, k4);
    for (int c = 0; c < 2; c++) y[c] += h / 6 * (k1[c] + 2 * k2[c] + 2 * k3[c] + k4[c]);
    if (store) store(i + 1, y);
  }
}

// The regular solution near the origin, Phi = P0 + a r^2 + b r^4.
static void inner_init(int d, ld s, ld P0, ld *y) {
  ld r = rofsl(s), a = (P0 - P0 * P0 * P0) / (2 * d);
  // The coefficient of r^2 in Phi - Phi^3 is a (1 - 3 P0^2).
  ld b = a * (1 - 3 * P0 * P0) / (4 * (d + 2));
  y[0] = P0 + a * r * r + b * r * r * r * r;
  y[1] = powl(r, d - 1) * (2 * a * r + 4 * b * r * r * r);
}

// The decaying solution at large r, C k(r).
static void outer_init(int d, ld s, ld C, ld *y) {
  ld r = rofsl(s), k, kp;
  kasym(d, r, k, kp); y[0] = C * k; y[1] = powl(r, d - 1) * C * kp;
}

static Grid make_instanton(int d, double smin, double smax, double ds, double P0guess) {
  Grid g;
  g.d = d; g.smin = smin; g.smax = smax; g.ds = ds; g.N = (int)llround((smax - smin) / ds);
  int Nf = 2 * g.N; ld hf = (ld)ds / 2;
  ld sm = 1.0L; long nin = llroundl((sm - smin) / hf); sm = smin + nin * hf; long nout = Nf - nin;
  // Bisection on P0, shooting from the origin to r = 9 (the sign of Phi).
  ld lo = P0guess * 0.9L, hi = P0guess * 1.1L;
  auto shoot = [&](ld P0) {
    ld y[2];
    inner_init(d, smin, P0, y);
    ld se = smin + llroundl((9.0L - smin) / hf) * hf;
    long n = llroundl((se - smin) / hf); bool neg = false;
    // Integrated step by step, to detect the crossing.
    ld h = hf, k1[2], k2[2], k3[2], k4[2], t[2];
    for (long i = 0; i < n; i++) {
      ld s = smin + i * h;
      inst_rhs(d, s, y, k1); for (int c = 0; c < 2; c++) t[c] = y[c] + 0.5L * h * k1[c];
      inst_rhs(d, s + 0.5L * h, t, k2);
      for (int c = 0; c < 2; c++) t[c] = y[c] + 0.5L * h * k2[c];
      inst_rhs(d, s + 0.5L * h, t, k3); for (int c = 0; c < 2; c++) t[c] = y[c] + h * k3[c];
      inst_rhs(d, s + h, t, k4);
      for (int c = 0; c < 2; c++) y[c] += h / 6 * (k1[c] + 2 * k2[c] + 2 * k3[c] + k4[c]);
      if (y[0] < 0) { neg = true; break; }
      if (y[1] > 0) { break; }
    }
    // neg: P0 too large (overshoot).
    return neg;
  };
  for (int it = 0; it < 80; it++) { ld m = 0.5L * (lo + hi); if (shoot(m)) hi = m; else lo = m; }
  ld P0 = 0.5L * (lo + hi);
  // C estimated at r = 6.
  ld C;
  {
    ld y[2];
    inner_init(d, smin, P0, y);
    ld s6 = logl(expl(6.0L) - 1); long n = llroundl((s6 - smin) / hf);
    inst_int(d, smin, smin + n * hf, n, y);
    ld k, kp;
    kasym(d, rofsl(smin + n * hf), k, kp); C = y[0] / k;
  }
  // Newton's method on (P0, C), matching at sm.
  auto resid = [&](ld P, ld Cc, ld *R) {
    ld a[2], b[2];
    inner_init(d, smin, P, a); inst_int(d, smin, sm, nin, a);
    outer_init(d, smin + Nf * hf, Cc, b); inst_int(d, smin + Nf * hf, sm, nout, b);
    R[0] = a[0] - b[0]; R[1] = a[1] - b[1];
  };
  for (int it = 0; it < 12; it++) {
    ld R[2], Rp[2], Rc[2];
    resid(P0, C, R);
    ld eP = 1e-7L * P0, eC = 1e-7L * C;
    resid(P0 + eP, C, Rp); resid(P0, C + eC, Rc);
    ld J00 = (Rp[0] - R[0]) / eP, J10 = (Rp[1] - R[1]) / eP, J01 = (Rc[0] - R[0]) / eC,
        J11 = (Rc[1] - R[1]) / eC;
    ld det = J00 * J11 - J01 * J10;
    ld dP = (R[0] * J11 - R[1] * J01) / det, dC = (J00 * R[1] - J10 * R[0]) / det;
    P0 -= dP; C -= dC;
    if (fabsl(dP) < 1e-17L * P0 && fabsl(dC) < 1e-17L * fabsl(C)) break;
  }
  g.Phi0 = (double)P0; g.Cas = (double)C;
  g.sf.resize(Nf + 1); g.rf.resize(Nf + 1); g.rpf.resize(Nf + 1); g.phif.resize(Nf + 1);
  g.dphif.resize(Nf + 1);
  for (int j = 0; j <= Nf; j++) {
    ld s = smin + j * hf;
    g.sf[j] = (double)s; g.rf[j] = (double)rofsl(s); g.rpf[j] = (double)drdsl(s);
  }
  {
    ld a[2];
    inner_init(d, smin, P0, a);
    inst_int(d, smin, sm, nin, a, [&](long i, const ld *y) {
      g.phif[i] = (double)y[0]; g.dphif[i] = (double)(y[1] / powl(rofsl(smin + i * hf), d - 1));
    });
    ld b[2];
    outer_init(d, smin + Nf * hf, C, b);
    inst_int(d, smin + Nf * hf, sm, nout, b, [&](long i, const ld *y) {
      long j = Nf - i;
      if (j >= nin) {
        g.phif[j] = (double)y[0]; g.dphif[j] = (double)(y[1] / powl(rofsl(smin + j * hf), d - 1));
      }
    });
  }
  return g;
}

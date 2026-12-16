/*
    kern.hpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The propagators L and L_T of the d = 3 instanton at arbitrary pairs of
    points for the sampler: the free part, the singular part in closed form
    and the smooth remainder interpolated from a table of its partial-wave
    sums (built by table.cpp).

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

/* L is the longitudinal propagator (M = -Lap + 1 - 3 Phi^2), L_T the transverse one (M_T = -Lap + 1 -
   Phi^2).  The split (the instanton library, Fluct::combine with the singular part subtracted per partial
   wave):
     L_orth(x, y) = G0(rho) + W(r, r') g0sq(rho) + R(r, r', theta),   W = cv (Phi(r)^2 + Phi(r')^2)/2,
     G0 = e^-rho/(4 pi rho), g0sq = e^-rho/(8 pi) (kernel of M0^-2) in d = 3; e^-rho/2, (1 + rho) e^-rho/4 in d = 1;
     R = sum_l kappa_l P_l(cos theta) [h_l - W e_l](r, r') is C^2 at coincidence (terms ~ l^-4 there) and analytic
     elsewhere.  In d = 3 the degree-3 non-analytic part of H = L - G0 at coincidence is removed in closed form,
     from G0 V G0 (V Taylor-expanded about the midpoint m = (x + y)/2 to second order: int G0 G0 u_i u_j =
     delta_ij K3 + 2 d_i d_j K4) and G0 V G0 V G0 (V(m)^2 K3), K_n = the kernel of M0^-n (K2 = e^-rho/(8 pi),
     K3 = (1 + rho) e^-rho/(32 pi), K4 = (rho^2 + 3 rho + 3) e^-rho/(192 pi)):
       Hs = V(m) K2 + (1 + rho) e^-rho [V(m)^2/(32 pi) + Lap V(m)/(96 pi)] + e^-rho rho_i rho_j d_i d_j V(m)/(192 pi);
     the degree-3 coefficients do not change if every term but W K2 is built with a mass mu instead of 1, which
     localises them: Hs = W K2 + e^-(mu rho) {[V(m) - W]/(8 pi mu) + (1 + mu rho)/mu^3 [V(m)^2/(32 pi) +
     Lap V(m)/(96 pi)] + rho_i rho_j d_i d_j V(m)/(192 pi mu)},
     and R2 = H - Hs (degree-5 non-analytic, C^4) is tabulated on the (r, r', theta) grid and interpolated by
     tricubic Lagrange stencils (theta reflected at 0 and pi, where it is even; one-sided stencils at r = 0 and
     r = Rmax; 0 beyond Rmax); L_orth = G0 + Hs + R2.  (d = 1: R itself is tabulated.)
     orth = the exact inverse of M + sum |chi><chi| (MPR's Gaussian translation gauge, L = L_perp + sum_mu
     d_mu Phi d_mu Phi / A^2); perp = the pseudo-inverse (delta gauge) = orth - rank, rank = z Phi'(r) Phi'(r') / A^2
     for L, Phi(r) Phi(r') / I2^2 for L_T.
   d = 1: theta in {0, pi} (z = sign(x y)), the table is (r, r', z) with bicubic interpolation; or the closed-form
   Poeschl-Teller kernels (as eval2_d1.cpp's), Phi = sqrt2 sech x. */

#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static inline void lag4(double s, double *w) {
  w[0] = -s * (s - 1) * (s - 2) / 6;
  w[1] = (s + 1) * (s - 1) * (s - 2) / 2;
  w[2] = -(s + 1) * s * (s - 2) / 2;
  w[3] = (s + 1) * s * (s - 1) / 6;
}

// R(r, r', theta) on the grid r_i = s_i + s_i^2/(2 c) (s_i = i h, i < nr; c = 0: r_i = s_i) and, in
// the angle, svar = 1: sigma_k = sin(theta_k/2) = k dth (dth = 1/(nth - 1); R is even in sigma at 0
// and smooth at sigma = 1, and sigma = |x/r - y/r'|/2 needs no atan2), svar = 0: theta_k = k dth
// (dth = pi/(nth - 1));
// d = 1: nth = 2 (k = 0: z = +1, k = 1: z = -1).
struct Table {
  int d = 3, nr = 0, nth = 0, lmax = 0, hsub = 0, svar = 0;
  double h = 0, dth = 0, c = 0, mu = 1;
  std::vector<double> v; // ((i * nr + j) * nth + k)
  double r_of(double s) const { return c > 0 ? s + s * s / (2 * c) : s; }
  double s_of(double r) const { return c > 0 ? c * (std::sqrt(1 + 2 * r / c) - 1) : r; }
  double rmax() const { return r_of((nr - 1) * h); }
  double at(int i, int j, int k) const { return v[((size_t)i * nr + j) * nth + k]; }
  double eval(double r, double rp, double th) const {
    double rm = rmax();
    if (r >= rm || rp >= rm) return 0;
    double tr = s_of(r) / h, tp = s_of(rp) / h;
    int i = std::max(1, std::min(nr - 3, (int)tr)), j = std::max(1, std::min(nr - 3, (int)tp));
    double wi[4], wj[4];
    lag4(tr - i, wi);
    lag4(tp - j, wj);
    if (d == 1) {
      int k = th > 1.5 ? 1 : 0;
      double s = 0;
      for (int a = 0; a < 4; ++a) {
        const double *row = &v[((size_t)(i - 1 + a) * nr + (j - 1)) * nth + k];
        double t = 0;
        for (int b = 0; b < 4; ++b) t += wj[b] * row[b * nth];
        s += wi[a] * t;
      }
      return s;
    }
    double tt = th / dth;
    int k = std::max(0, std::min(svar ? nth - 3 : nth - 1, (int)tt));
    double wk[4];
    lag4(tt - k, wk);
    int kk[4];
    for (int c = 0; c < 4; ++c) {
      int q = k - 1 + c;
      if (q < 0) q = -q;
      if (q > nth - 1) q = 2 * (nth - 1) - q;
      kk[c] = q;
    }
    double s = 0;
    for (int a = 0; a < 4; ++a) {
      double ta = 0;
      for (int b = 0; b < 4; ++b) {
        const double *cell = &v[((size_t)(i - 1 + a) * nr + (j - 1 + b)) * nth];
        ta += wj[b] * (wk[0] * cell[kk[0]] + wk[1] * cell[kk[1]] + wk[2] * cell[kk[2]] + wk[3] * cell[kk[3]]);
      }
      s += wi[a] * ta;
    }
    return s;
  }
};

// Phi and Phi' on a fine uniform grid (cubic Lagrange), tail C k0(r) beyond.
struct Radial {
  int d = 3, n = 0;
  double h = 0, cinf = 0;
  std::vector<double> f, fp;
  double rmax() const { return (n - 1) * h; }
  void eval(double r, double &phi, double &dphi) const {
    if (r >= rmax()) {
      double e = std::exp(-r);
      if (d == 3) {
        phi = cinf * e / r;
        dphi = -cinf * e * (1 / r + 1 / (r * r));
      } else {
        phi = cinf * e;
        dphi = -cinf * e;
      }
      return;
    }
    double t = r / h;
    int i = std::max(1, std::min(n - 3, (int)t));
    double w[4];
    lag4(t - i, w);
    phi = w[0] * f[i - 1] + w[1] * f[i] + w[2] * f[i + 1] + w[3] * f[i + 2];
    dphi = w[0] * fp[i - 1] + w[1] * fp[i] + w[2] * fp[i + 1] + w[3] * fp[i + 2];
  }
};

// Everything the integrands need.
struct Kern {
  int d = 3;
  bool closed = false; // d = 1 closed-form Poeschl-Teller kernels
  double A = 0, I2 = 0;
  Table tl, tt; // R of L (cv = 3) and of L_T (cv = 1), orth treatment
  Radial rad;
  void phi(double r, double &f, double &fp) const {
    if (closed) {
      double s = 2 * std::exp(-r) / (1 + std::exp(-2 * r));
      f = std::sqrt(2.) * s;
      fp = -std::sqrt(2.) * s * std::tanh(r);
      return;
    }
    rad.eval(r, f, fp);
  }
  double g0(double rho) const {
    return d == 3 ? std::exp(-rho) / (4 * M_PI * rho) : std::exp(-rho) / 2;
  }
  double g0sq(double rho) const {
    return d == 3 ? std::exp(-rho) / (8 * M_PI) : (1 + rho) * std::exp(-rho) / 4;
  }
  bool save(const std::string &fn) const {
    FILE *f = fopen(fn.c_str(), "wb");
    if (!f) return false;
    int hdr[6] = {d, tl.nr, tl.nth, tl.lmax, tl.hsub, tl.svar};
    double dh[8] = {tl.h, tl.dth, A, I2, rad.h, rad.cinf, tl.c, tl.mu};
    fwrite(hdr, sizeof(int), 6, f);
    fwrite(dh, sizeof(double), 8, f);
    fwrite(&rad.n, sizeof(int), 1, f);
    fwrite(rad.f.data(), sizeof(double), rad.n, f);
    fwrite(rad.fp.data(), sizeof(double), rad.n, f);
    fwrite(tl.v.data(), sizeof(double), tl.v.size(), f);
    fwrite(tt.v.data(), sizeof(double), tt.v.size(), f);
    fclose(f);
    return true;
  }
  bool load(const std::string &fn) {
    FILE *f = fopen(fn.c_str(), "rb");
    if (!f) return false;
    int hdr[6];
    double dh[8];
    if (fread(hdr, sizeof(int), 6, f) != 6 || fread(dh, sizeof(double), 8, f) != 8) return false;
    d = hdr[0];
    for (Table *t : {&tl, &tt}) {
      t->d = d;
      t->nr = hdr[1];
      t->nth = hdr[2];
      t->lmax = hdr[3];
      t->hsub = hdr[4];
      t->svar = hdr[5];
      t->h = dh[0];
      t->dth = dh[1];
      t->c = dh[6];
      t->mu = dh[7];
      t->v.resize((size_t)t->nr * t->nr * t->nth);
    }
    A = dh[2];
    I2 = dh[3];
    rad.d = d;
    rad.h = dh[4];
    rad.cinf = dh[5];
    if (fread(&rad.n, sizeof(int), 1, f) != 1) return false;
    rad.f.resize(rad.n);
    rad.fp.resize(rad.n);
    size_t ok = fread(rad.f.data(), sizeof(double), rad.n, f);
    ok += fread(rad.fp.data(), sizeof(double), rad.n, f);
    ok += fread(tl.v.data(), sizeof(double), tl.v.size(), f);
    ok += fread(tt.v.data(), sizeof(double), tt.v.size(), f);
    fclose(f);
    return ok == 2 * (size_t)rad.n + tl.v.size() + tt.v.size();
  }
  // The kernels between the points x (radius r, Phi f, Phi' fp) and y (rp, g, gp), with rho = |x -
  // y| and theta the angle between them (d = 1: 0 or pi); in d = 1 also the signed positions xs, ys
  // (closed form only). kl: L_perp (delta translation gauge) and L_orth (MPR's Gaussian gauge); kt:
  // L_T perp (delta rotation gauge).
  void kl(double r, double f, double fp, double rp, double g, double gp, double rho, double th, double xs, double ys,
      double &lperp, double &lorth) const {
    if (closed) {
      double x = std::min(xs, ys), y = std::max(xs, ys), a = std::tanh(x), b = std::tanh(y);
      double P = 3 * a * (a - 1), Pp = 2 - 3 * a, Q = 3 * b * (b + 1), Qp = 2 + 3 * b;
      lperp = -std::exp(-(y - x)) * (Pp * Q + P * Qp - (y - x + 1. / 3) * P * Q) / 12;
      double ax = std::fabs(x), ay = std::fabs(y);
      double sx = 2 * std::exp(-ax) / (1 + std::exp(-2 * ax)), sy = 2 * std::exp(-ay) / (1 + std::exp(-2 * ay));
      double dpx = -std::sqrt(2.) * sx * std::tanh(x), dpy = -std::sqrt(2.) * sy * std::tanh(y);
      lorth = lperp + dpx * dpy / (A * A);
      return;
    }
    double z = d == 3 ? std::cos(th) : (th > 1.5 ? -1. : 1.);
    lorth = g0(rho) + 1.5 * (f * f + g * g) * g0sq(rho) + (tl.hsub ? hsing(3, r, rp, z, rho, f, g, tl.mu) : 0) +
        tl.eval(r, rp, th);
    lperp = lorth - z * fp * gp / (A * A);
  }
  double kt(double r, double f, double rp, double g, double rho, double th, double xs, double ys) const {
    if (closed) {
      // overflow-safe: e^x sech y = 2 e^(x - |y|)/(1 + e^-2|y|) etc. (x < y)
      double x = std::min(xs, ys), y = std::max(xs, ys), ax = std::fabs(x), ay = std::fabs(y);
      double sx = 2 * std::exp(-ax) / (1 + std::exp(-2 * ax)), sy = 2 * std::exp(-ay) / (1 + std::exp(-2 * ay));
      return (2 * std::exp(x - ay) / (1 + std::exp(-2 * ay)) + 2 * std::exp(-y - ax) / (1 + std::exp(-2 * ax)) -
                 (y - x + 1) * sx * sy) / 4;
    }
    double z = d == 3 ? std::cos(th) : (th > 1.5 ? -1. : 1.);
    return g0(rho) + 0.5 * (f * f + g * g) * g0sq(rho) + (tt.hsub ? hsing(1, r, rp, z, rho, f, g, tt.mu) : 0) +
        tt.eval(r, rp, th) - f * g / (I2 * I2);
  }
  // Hs - W K2 of the header (d = 3), V = cv Phi^2; f, g = Phi(r), Phi(r')
  double hsing(double cv, double r, double rp, double z, double rho, double f, double g, double mu) const {
    double m = 0.5 * std::sqrt(std::max(0., r * r + rp * rp + 2 * r * rp * z)), F, Fp;
    phi(m, F, Fp);
    double Fpp = m > 1e-6 ? -2 * Fp / m + F - F * F * F : (F - F * F * F) / 3;
    double V = cv * F * F, V1 = 2 * cv * F * Fp, V2 = 2 * cv * (Fp * Fp + F * Fpp), lap, rr;
    if (m > 1e-6) {
      double rm = (r * r - rp * rp) / (2 * m);
      lap = V2 + 2 * V1 / m;
      rr = V2 * rm * rm + V1 / m * (rho * rho - rm * rm);
    } else {
      lap = 3 * V2;
      rr = V2 * rho * rho;
    }
    double e = std::exp(-mu * rho), W = cv * 0.5 * (f * f + g * g);
    return e * ((V - W) / (8 * M_PI * mu) + (1 + mu * rho) / (mu * mu * mu) * (V * V / (32 * M_PI) + lap / (96 * M_PI)) +
                   rr / (192 * M_PI * mu));
  }
  // Fast path (d = 3, tables): every kernel of the pair at once, from the precomputed z = cos theta
  // and e1 = e^-rho; the midpoint data of Hs are shared by L and L_T (V = cv Phi^2: Hs - W K2 =
  // e^-mu rho (cv a1 + cv^2 a2)).
  void pair(double r, double f, double fp, double rp, double g, double gp, double rho, double th, double z, double e1,
      bool needl, bool needt, double &lperp, double &lorth, double &ltperp) const {
    double G = e1 / (4 * M_PI * rho), S = e1 / (8 * M_PI), f2 = 0.5 * (f * f + g * g), hs1 = 0, hs3 = 0;
    if (tl.hsub) {
      double mu = tl.mu, m = 0.5 * std::sqrt(std::max(0., r * r + rp * rp + 2 * r * rp * z)), F, Fp;
      phi(m, F, Fp);
      double Fpp = m > 1e-6 ? -2 * Fp / m + F - F * F * F : (F - F * F * F) / 3;
      double V = F * F, V1 = 2 * F * Fp, V2 = 2 * (Fp * Fp + F * Fpp), lap, rr;
      if (m > 1e-6) {
        double rm = (r * r - rp * rp) / (2 * m);
        lap = V2 + 2 * V1 / m;
        rr = V2 * rm * rm + V1 / m * (rho * rho - rm * rm);
      } else {
        lap = 3 * V2;
        rr = V2 * rho * rho;
      }
      double emu = mu == 4 ? (e1 * e1) * (e1 * e1) : std::exp(-mu * rho), c3 = (1 + mu * rho) / (mu * mu * mu);
      double a1 = (V - f2) / (8 * M_PI * mu) + c3 * lap / (96 * M_PI) + rr / (192 * M_PI * mu);
      double a2 = c3 * V * V / (32 * M_PI);
      hs1 = emu * (a1 + a2);
      hs3 = emu * (3 * a1 + 9 * a2);
    }
    if (needl) {
      lorth = G + 3 * f2 * S + hs3 + tl.eval(r, rp, th);
      lperp = lorth - z * fp * gp / (A * A);
    }
    if (needt) ltperp = G + f2 * S + hs1 + tt.eval(r, rp, th) - f * g / (I2 * I2);
  }
  // R = H - W g0sq at (r, r', theta) from the table (for the tests)
  double rfull(int which, double r, double rp, double th) const {
    const Table &t = which == 0 ? tl : tt;
    double cv = which == 0 ? 3 : 1, f, fp, g, gp;
    double v = t.eval(r, rp, t.svar ? std::sin(th / 2) : th);
    if (!t.hsub) return v;
    phi(r, f, fp);
    phi(rp, g, gp);
    double z = std::cos(th), rho = std::sqrt(std::max(0., r * r + rp * rp - 2 * r * rp * z));
    return v + hsing(cv, r, rp, z, rho, f, g, t.mu);
  }
};

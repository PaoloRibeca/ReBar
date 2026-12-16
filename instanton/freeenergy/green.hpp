/*
    green.hpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The radial Green functions G_l(r, r') of M_l = -d^2/dr^2 - (d - 1)/r
    d/dr + l (l + d - 2)/r^2 + Q(r), Q = 1 + eps - 3 Phi^2 (or 1 + eps,
    the free operator), normalized so that G(x, y) = sum_l N_l G_l(r, r')
    C_l(cos theta) and M_l G_l = delta(r - r')/r^(d-1). lin_solve
    integrates by RK4 in s the regular solution u outwards and the
    decaying one v inwards, with r^(d-1) times their derivatives, and
    their Wronskian K, so that G_l = u(r<) v(r>)/K; ric_solve gives the
    same in Riccati form (eta = r u'/u, zeta = r v'/v and Lam = log v up
    to a constant), stable at large l. cumint and totint are the
    cumulative and total integrals in s on the main grid, of fourth
    order; dbl_lin is the double integral of f(r) G_l(r, r') g(r') with
    the measure r^(d-1) r'^(d-1).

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
#include "inst.hpp"
#include <algorithm>

struct Lin { std::vector<double> u, pu, v, pv; double K; }; // linear solutions on the main grid

struct Ric { std::vector<double> eta, zeta, Lam; }; // Riccati form on the main grid

static inline double Qf(const Grid &g, int j, double eps, bool free_) {
  double p = g.phif[j];
  return 1 + eps - (free_ ? 0.0 : 3 * p * p);
}

// [[maybe_unused]] on the functions that some of the programs do not call (-Wunused-function).
[[maybe_unused]] static Lin lin_solve(const Grid &g, int l, double eps, bool free_) {
  int d = g.d, N = g.N; double h = g.ds, cl = l * (l + d - 2.0);
  Lin L;
  L.u.resize(N + 1); L.pu.resize(N + 1); L.v.resize(N + 1); L.pv.resize(N + 1);
  auto rhs = [&](int j, const double *y, double *f) {
    double r = g.rf[j], rp = g.rpf[j], rd1 = std::pow(r, d - 1);
    f[0] = rp * y[1] / rd1; f[1] = rp * rd1 * (cl / (r * r) + Qf(g, j, eps, free_)) * y[0];
  };
  // u, forwards.
  {
    double r = g.rf[0], b = Qf(g, 0, eps, free_) / (2 * (2 * l + d)); double y[2];
    y[0] = std::pow(r, l) * (1 + b * r * r);
    y[1] = std::pow(r, d - 1) * (l * std::pow(r, l - 1) + (l + 2) * b * std::pow(r, l + 1));
    if (l == 0) y[1] = std::pow(r, d - 1) * (2 * b * r);
    L.u[0] = y[0]; L.pu[0] = y[1];
    for (int i = 0; i < N; i++) {
      double k1[2], k2[2], k3[2], k4[2], t[2];
      rhs(2 * i, y, k1); for (int c = 0; c < 2; c++) t[c] = y[c] + 0.5 * h * k1[c];
      rhs(2 * i + 1, t, k2); for (int c = 0; c < 2; c++) t[c] = y[c] + 0.5 * h * k2[c];
      rhs(2 * i + 1, t, k3); for (int c = 0; c < 2; c++) t[c] = y[c] + h * k3[c];
      rhs(2 * i + 2, t, k4);
      for (int c = 0; c < 2; c++) y[c] += h / 6 * (k1[c] + 2 * k2[c] + 2 * k3[c] + k4[c]);
      L.u[i + 1] = y[0]; L.pu[i + 1] = y[1];
    }
  }
  // v, backwards.
  {
    double R = g.rf[2 * N], Qi = 1 + eps, nu = cl + (d - 1.0) * (d - 3.0) / 4;
    double z = -(d - 1) / (2 * R) - std::sqrt(Qi + nu / (R * R));
    double y[2] = {1e-300 * 0 + 1.0, std::pow(R, d - 1) * z};
    L.v[N] = y[0]; L.pv[N] = y[1]; double hh = -h;
    for (int i = N; i > 0; i--) {
      double k1[2], k2[2], k3[2], k4[2], t[2];
      rhs(2 * i, y, k1); for (int c = 0; c < 2; c++) t[c] = y[c] + 0.5 * hh * k1[c];
      rhs(2 * i - 1, t, k2); for (int c = 0; c < 2; c++) t[c] = y[c] + 0.5 * hh * k2[c];
      rhs(2 * i - 1, t, k3); for (int c = 0; c < 2; c++) t[c] = y[c] + hh * k3[c];
      rhs(2 * i - 2, t, k4);
      for (int c = 0; c < 2; c++) y[c] += hh / 6 * (k1[c] + 2 * k2[c] + 2 * k3[c] + k4[c]);
      L.v[i - 1] = y[0]; L.pv[i - 1] = y[1];
    }
  }
  // The Wronskian at r ~ 2 (constant up to the discretization).
  int im = 0;
  while (g.rf[2 * im] < 2.0) im++;
  L.K = L.pu[im] * L.v[im] - L.u[im] * L.pv[im];
  return L;
}

[[maybe_unused]] static Ric ric_solve(const Grid &g, int l, double eps, bool free_) {
  int d = g.d, N = g.N; double h = g.ds, cl = l * (l + d - 2.0);
  Ric R;
  R.eta.resize(N + 1); R.zeta.resize(N + 1); R.Lam.resize(N + 1);
  auto f1 = [&](int j, double e) {
    double r = g.rf[j], rp = g.rpf[j];
    return rp / r * (cl - (d - 2) * e - e * e + Qf(g, j, eps, free_) * r * r);
  };
  {
    double r = g.rf[0], b = Qf(g, 0, eps, free_) / (2 * (2 * l + d)); double e = l + 2 * b * r * r;
    R.eta[0] = e;
    for (int i = 0; i < N; i++) {
      double k1 = f1(2 * i, e), k2 = f1(2 * i + 1, e + 0.5 * h * k1),
          k3 = f1(2 * i + 1, e + 0.5 * h * k2), k4 = f1(2 * i + 2, e + h * k3);
      e += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); R.eta[i + 1] = e;
    }
  }
  {
    double Rr = g.rf[2 * N], Qi = 1 + eps, nu = cl + (d - 1.0) * (d - 3.0) / 4;
    double z = Rr * (-(d - 1) / (2 * Rr) - std::sqrt(Qi + nu / (Rr * Rr)));
    double Lm = 0; R.zeta[N] = z; R.Lam[N] = 0; double hh = -h;
    auto f2 = [&](int j, double zz) { return g.rpf[j] / g.rf[j] * zz; };
    for (int i = N; i > 0; i--) {
      double k1 = f1(2 * i, z), q1 = f2(2 * i, z);
      double z2 = z + 0.5 * hh * k1, k2 = f1(2 * i - 1, z2), q2 = f2(2 * i - 1, z2);
      double z3 = z + 0.5 * hh * k2, k3 = f1(2 * i - 1, z3), q3 = f2(2 * i - 1, z3);
      double z4 = z + hh * k3, k4 = f1(2 * i - 2, z4), q4 = f2(2 * i - 2, z4);
      z += hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4); Lm += hh / 6 * (q1 + 2 * q2 + 2 * q3 + q4);
      R.zeta[i - 1] = z; R.Lam[i - 1] = Lm;
    }
  }
  return R;
}

// The cumulative integral F_i = int_{s_0}^{s_i} f ds on the main grid, of fourth order.
static std::vector<double> cumint(const std::vector<double> &f, double h) {
  int N = f.size() - 1; std::vector<double> F(N + 1, 0.0);
  for (int i = 0; i < N; i++) {
    double seg;
    if (i == 0) seg = h / 24 * (9 * f[0] + 19 * f[1] - 5 * f[2] + f[3]);
    else if (i == N - 1) seg = h / 24 * (9 * f[N] + 19 * f[N - 1] - 5 * f[N - 2] + f[N - 3]);
    else seg = h / 24 * (-f[i - 1] + 13 * f[i] + 13 * f[i + 1] - f[i + 2]);
    F[i + 1] = F[i] + seg;
  }
  return F;
}

static double totint(const std::vector<double> &f, double h) { return cumint(f, h).back(); }

// The double integral int int dr dr' r^(d-1) r'^(d-1) f(r) G(r, r') g(r') with G = u(r<) v(r>)/K, a
// linear channel.
[[maybe_unused]] static double dbl_lin(const Grid &gr, const Lin &L, const std::vector<double> &f,
    const std::vector<double> &g) {
  int N = gr.N, d = gr.d; std::vector<double> a(N + 1), b(N + 1);
  for (int i = 0; i <= N; i++) {
    double w = std::pow(gr.rf[2 * i], d - 1) * gr.rpf[2 * i];
    a[i] = w * f[i] * L.u[i]; b[i] = w * f[i] * L.v[i];
  }
  auto U = cumint(a, gr.ds), V = cumint(b, gr.ds); double Vt = V[N];
  std::vector<double> c(N + 1);
  for (int i = 0; i <= N; i++) {
    double w = std::pow(gr.rf[2 * i], d - 1) * gr.rpf[2 * i];
    c[i] = w * g[i] * (L.v[i] * U[i] + L.u[i] * (Vt - V[i]));
  }
  return totint(c, gr.ds) / L.K;
}

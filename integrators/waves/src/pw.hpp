/*
    pw.hpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    A deterministic integrator in partial waves for the multi-point
    integrals of the instanton.  Every kernel is invariant under a common
    rotation,
      K(x, y) = sum_l (2 l + 1)/(4 pi) K_l(r, r') P_l(x_hat . y_hat),
    and the radial kernels of the instanton's library
    (instanton/numerics, inst.hpp: Fluct) are semiseparable, K_l(r, r') =
    g0_l(r<, r>) sum_t c_t a_t(r<) b_t(r>), with g0_l = i_l(r<) k_l(r>)
    and smooth ratio functions a_t, b_t at the nodes of the radial grid.
    A ring of n points with radial weights w_p,
      I = sum_l (2 l + 1) int prod_p r_p^2 w_p(r_p) dr_p
          prod_j K_j,l(r_j, r_j+1),
    splits into the n! orderings of the radii; in each, every kernel
    factorizes, and the nested integral is a chain of cumulative
    integrals scaled by powers of i_l, S' + c (i_l'/i_l) S = F, solved
    panel by panel by spectral integration (the solver of inst.cpp's
    solve_first, with its LU factors kept per partial wave), so that i_l
    and k_l are never formed and every integrand is smooth inside every
    panel.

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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

namespace pw {
using namespace inst;

// The Chebyshev reference data of inst.cpp (first-kind nodes; values -> coefficients; the matrix
// of integration from x = -1, values at the nodes -> values at the nodes; the quadrature weights
// on [-1, 1]), rebuilt here because inst.cpp keeps its own static.
struct Cheb {
  int n = 0;
  std::vector<double> xi, v2c, j1, j1b, wq; // j1: from x = -1; j1b: from x = +1
  static double eval(const double *c, int m, double x) {
    double b1 = 0, b2 = 0;
    for (int k = m - 1; k >= 1; --k) {
      double b0 = c[k] + 2 * x * b1 - b2;
      b2 = b1;
      b1 = b0;
    }
    return c[0] + x * b1 - b2;
  }
  static void integ(const double *c, int m, double *F, double x0) {
    auto cc = [&](int k) { return k < m ? c[k] : 0.; };
    for (int k = 0; k <= m; ++k) F[k] = 0;
    if (m >= 1) F[1] = cc(0) - cc(2) / 2;
    for (int k = 2; k <= m; ++k) F[k] = (cc(k - 1) - cc(k + 1)) / (2 * k);
    double s = 0, t = 1;
    for (int k = 1; k <= m; ++k) {
      t = (k == 1) ? x0 : t * x0;
      s += F[k] * t;
    }
    F[0] = -s;
  }
  void build(int n_) {
    n = n_;
    xi.resize(n);
    v2c.assign(n * n, 0);
    for (int j = 0; j < n; ++j) xi[j] = -std::cos(M_PI * (2 * j + 1) / (2. * n));
    for (int k = 0; k < n; ++k)
      for (int j = 0; j < n; ++j) {
        double th = M_PI - M_PI * (2 * j + 1) / (2. * n);
        v2c[k * n + j] = (k == 0 ? 1. : 2.) / n * std::cos(k * th);
      }
    wq.assign(n, 0);
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < n; k += 2) wq[j] += v2c[k * n + j] * 2. / (1. - k * k);
    j1.assign(n * n, 0);
    j1b.assign(n * n, 0);
    std::vector<double> c(n), F(n + 1);
    for (int j = 0; j < n; ++j) {
      for (int k = 0; k < n; ++k) c[k] = v2c[k * n + j];
      integ(c.data(), n, F.data(), -1.);
      for (int i = 0; i < n; ++i) j1[i * n + j] = eval(F.data(), n + 1, xi[i]);
      integ(c.data(), n, F.data(), 1.);
      for (int i = 0; i < n; ++i) j1b[i * n + j] = eval(F.data(), n + 1, xi[i]);
    }
  }
};

// The partial-wave setup: the grid, the instanton, the operators M (cv = 3, zero modes in l = 1)
// and M_T (cv = 1, zero mode in l = 0) to l = L, and at the grid nodes x_i: Phi, Phi', the free
// functions per l (ln i_l, ln k_l, i_l'/i_l, e_l = i_l k_l; l-major) and the ratio functions of
// both operators; QW, the quadrature weights of the nodes.
struct Setup {
  Grid g;
  std::unique_ptr<Instanton> I;
  std::unique_ptr<Fluct> FL, FT;
  Cheb ch;
  int nn = 0, L = 0;
  double A = 0, I2 = 0;
  std::vector<double> x, phi, dphi, QW, one;
  std::vector<double> li, lk, yu, yw, e;
  std::vector<std::vector<double>> funL, funT;
  void build(double R, int n, double h, int L_) {
    g = Grid::make(R, n, h);
    L = L_;
    I.reset(new Instanton(3, g));
    FL.reset(new Fluct(*I, 3, 1, L));
    FT.reset(new Fluct(*I, 1, 0, L));
    ch.build(g.n);
    nn = g.nn();
    x = g.nodes();
    A = I->moment(4) / 4;
    I2 = I->moment(2);
    phi.resize(nn);
    dphi.resize(nn);
    QW.resize(nn);
    one.assign(nn, 1.);
    for (int i = 0; i < nn; ++i) {
      phi[i] = (*I)(x[i]);
      dphi[i] = I->d1(x[i]);
    }
    for (int p = 0; p < g.np(); ++p) {
      double hh = (g.edges[p + 1] - g.edges[p]) / 2;
      for (int j = 0; j < g.n; ++j) QW[p * g.n + j] = hh * ch.wq[j];
    }
    size_t m = L + 1;
    std::vector<double> a(m), b(m), c(m), d(m);
    li.resize(m * nn);
    lk.resize(m * nn);
    yu.resize(m * nn);
    yw.resize(m * nn);
    e.resize(m * nn);
    for (int i = 0; i < nn; ++i) {
      free_logs(3, x[i], L, a.data(), b.data(), c.data(), d.data());
      for (int l = 0; l <= L; ++l) {
        size_t k = (size_t)l * nn + i;
        li[k] = a[l];
        lk[k] = b[l];
        yu[k] = c[l];
        yw[k] = d[l];
        e[k] = std::exp(a[l] + b[l]);
      }
    }
    for (auto &f : FL->funs) funL.push_back(f.at_nodes());
    for (auto &f : FT->funs) funT.push_back(f.at_nodes());
  }
};

// A term of a radial kernel: c a(r<) b(r>) g0_l(r<, r>), a and b at the nodes.
struct KTerm {
  double c;
  const double *a, *b;
};
// The kinds of lines: L in the delta gauge (L_perp, dd), L in the Gaussian gauge (L_orth, gd),
// L_T in the delta gauge (both), the free G0; hsub: K - G0.
enum Kind { KLP = 0, KLO = 1, KT = 2, KG0 = 3 };
inline void kterms(const Setup &S, int kind, int l, bool hsub, std::vector<KTerm> &out) {
  out.clear();
  if (kind != KG0) {
    const Fluct &F = kind == KT ? *S.FT : *S.FL;
    const std::vector<std::vector<double>> &fn = kind == KT ? S.funT : S.funL;
    Zm zm = kind == KLO ? Zm::orth : Zm::perp;
    for (const Term &t : F.terms(l, zm)) out.push_back({t.coef, fn[t.ia].data(), fn[t.ib].data()});
  }
  if (kind == KG0 || hsub) out.push_back({hsub ? -1. : 1., S.one.data(), S.one.data()});
}

// The scaled cumulative integral of one partial wave and one power c: S(r) = i_l(r)^-c int_0^r
// i_l^c F, i.e. S' + c (i_l'/i_l) S = F, S(0) = 0, panel by panel (inst.cpp's solve_first), with
// the LU factors of every panel computed once.  dir < 0: S(r) = k_l(r)^-c int_r^R k_l^c F, i.e. S'
// + c (k_l'/k_l) S = -F, S(R) = 0, panel by panel inwards (the homogeneous solutions k_l^-c decay
// inwards as i_l^-c do outwards).
struct Scaled {
  const Setup *S = nullptr;
  int n = 0, np = 0, dir = 1;
  std::vector<double> lu, P;
  std::vector<int> piv;
  void build(const Setup &S_, int l, double c, int dir_ = 1) {
    S = &S_;
    dir = dir_;
    n = S->g.n;
    np = S->g.np();
    lu.assign((size_t)np * n * n, 0);
    piv.assign((size_t)np * n, 0);
    P.resize(S->nn);
    const std::vector<double> &y = dir > 0 ? S->yu : S->yw;
    const std::vector<double> &J = dir > 0 ? S->ch.j1 : S->ch.j1b;
    for (int i = 0; i < S->nn; ++i) P[i] = c * y[(size_t)l * S->nn + i];
    for (int p = 0; p < np; ++p) {
      double h = (S->g.edges[p + 1] - S->g.edges[p]) / 2;
      double *A = &lu[(size_t)p * n * n];
      int *pv = &piv[(size_t)p * n];
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) A[i * n + j] = (i == j) + h * J[i * n + j] * P[p * n + j];
      for (int k = 0; k < n; ++k) {
        int q = k;
        for (int i = k + 1; i < n; ++i)
          if (std::fabs(A[i * n + k]) > std::fabs(A[q * n + k])) q = i;
        pv[k] = q;
        if (q != k)
          for (int j = 0; j < n; ++j) std::swap(A[k * n + j], A[q * n + j]);
        for (int i = k + 1; i < n; ++i) {
          double f = A[i * n + k] /= A[k * n + k];
          for (int j = k + 1; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
        }
      }
    }
  }
  // F at the nodes -> S at the nodes; returns S(R).
  double solve(const double *F, double *out) const {
    double ys = 0;
    std::vector<double> b(n);
    const std::vector<double> &J1 = dir > 0 ? S->ch.j1 : S->ch.j1b, &wq = S->ch.wq;
    for (int pp = 0; pp < np; ++pp) {
      int p = dir > 0 ? pp : np - 1 - pp;
      double h = (S->g.edges[p + 1] - S->g.edges[p]) / 2;
      const double *Fp = F + p * n, *Pp = &P[p * n], *A = &lu[(size_t)p * n * n];
      const int *pv = &piv[(size_t)p * n];
      for (int i = 0; i < n; ++i) {
        double t = 0;
        for (int j = 0; j < n; ++j) t += J1[i * n + j] * Fp[j];
        b[i] = ys + (dir > 0 ? h : -h) * t;
      }
      for (int k = 0; k < n; ++k)
        if (pv[k] != k) std::swap(b[k], b[pv[k]]);
      for (int i = 1; i < n; ++i) {
        double t = b[i];
        for (int j = 0; j < i; ++j) t -= A[i * n + j] * b[j];
        b[i] = t;
      }
      for (int i = n - 1; i >= 0; --i) {
        double t = b[i];
        for (int j = i + 1; j < n; ++j) t -= A[i * n + j] * b[j];
        b[i] = t / A[i * n + i];
      }
      double q = 0;
      if (dir > 0)
        for (int j = 0; j < n; ++j) q += wq[j] * (Fp[j] - Pp[j] * b[j]);
      else
        for (int j = 0; j < n; ++j) q += wq[j] * (Fp[j] + Pp[j] * b[j]);
      ys += h * q;
      for (int j = 0; j < n; ++j) out[p * n + j] = b[j];
    }
    return ys;
  }
};

// A radial kernel applied to a function, (K_l f)(r) = int_0^R s^2 K_l(r, s) f(s) ds, at any l:
// sum_t c_t e_l(r) [b_t(r) A_t(r) + a_t(r) B_t(r)], with the scaled integrals A_t = i_l^-1 int_0^r
// i_l a_t f s^2 (fw: c = 1, dir > 0) and B_t = k_l^-1 int_r^R k_l b_t f s^2 (bw: c = 1, dir < 0).
inline void kapply(const Setup &S, int l, const std::vector<KTerm> &kt, const Scaled &fw,
    const Scaled &bw, const double *f, double *out) {
  int nn = S.nn;
  const double *e = &S.e[(size_t)l * nn];
  std::vector<double> F(nn), A(nn), B(nn);
  std::fill(out, out + nn, 0.);
  for (const KTerm &t : kt) {
    for (int i = 0; i < nn; ++i) F[i] = S.x[i] * S.x[i] * t.a[i] * f[i];
    fw.solve(F.data(), A.data());
    for (int i = 0; i < nn; ++i) F[i] = S.x[i] * S.x[i] * t.b[i] * f[i];
    bw.solve(F.data(), B.data());
    for (int i = 0; i < nn; ++i) out[i] += t.c * e[i] * (t.b[i] * A[i] + t.a[i] * B[i]);
  }
}

// One partial wave of a ring of n points: weights w[p] (at the nodes, without r^2), kernel j
// between points j and j + 1 (mod n) with terms kt[j]; sc[c] the scaled integrators of the powers
// c = 2, 4, ... (index c / 2 - 1).  Returns sum over the orderings of the radii of the nested
// integrals (without the factor 2 l + 1).
inline double ring_l(const Setup &S, int l, int n, const std::vector<const double *> &w,
    const std::vector<std::vector<KTerm>> &kt, const std::vector<const Scaled *> &sc) {
  int nn = S.nn;
  const double *e = &S.e[(size_t)l * nn];
  std::vector<int> perm(n), pos(n);
  for (int p = 0; p < n; ++p) perm[p] = p;
  std::vector<double> F(nn), Sv(nn), gp(nn);
  std::vector<int> nt(n), tc(n);
  for (int j = 0; j < n; ++j) nt[j] = (int)kt[j].size();
  double total = 0;
  do {
    for (int k = 0; k < n; ++k) pos[perm[k]] = k;
    std::fill(tc.begin(), tc.end(), 0);
    while (true) {
      double coef = 1;
      for (int j = 0; j < n; ++j) coef *= kt[j][tc[j]].c;
      int cur = 0;
      double val = 0;
      for (int k = 0; k < n; ++k) {
        int p = perm[k], jm = (p + n - 1) % n, jp = p;
        // kernel jp joins p and p + 1, kernel jm joins p - 1 and p
        int qa = (p + 1) % n, qb = (p + n - 1) % n;
        bool lowp = pos[p] < pos[qa], lowm = pos[p] < pos[qb];
        const KTerm &tp = kt[jp][tc[jp]], &tm = kt[jm][tc[jm]];
        const double *fp = lowp ? tp.a : tp.b, *fm = lowm ? tm.a : tm.b;
        int alpha = (int)lowp + (int)lowm, beta = 2 - alpha;
        for (int i = 0; i < nn; ++i) {
          double v = S.x[i] * S.x[i] * w[p][i] * fp[i] * fm[i];
          if (beta == 1) v *= e[i];
          else if (beta == 2) v *= e[i] * e[i];
          F[i] = k == 0 ? v : v * Sv[i];
        }
        cur += alpha - beta;
        if (k < n - 1) {
          sc[cur / 2 - 1]->solve(F.data(), Sv.data());
        } else {
          for (int i = 0; i < nn; ++i) val += S.QW[i] * F[i];
        }
      }
      total += coef * val;
      int j = 0;
      while (j < n && ++tc[j] == nt[j]) tc[j++] = 0;
      if (j == n) break;
    }
  } while (std::next_permutation(perm.begin(), perm.end()));
  return total;
}

// Hurwitz zeta function and least-squares fit of powers (inst.hpp), here for the tails in l.
// The terms T_l on [lo, hi] fitted by sum_j c_j nu^-p_j (nu = l + 1/2; least squares in the
// scaled powers (nu / nu_hi)^-p_j, normal equations, k <= 6), summed beyond hi with inst's hzeta.
inline double tail_sum(const std::vector<double> &T, int lo, int hi,
    const std::vector<double> &pw) {
  int k = (int)pw.size();
  double nh = hi + 0.5;
  std::vector<double> A(k * k, 0), b(k, 0);
  for (int l = lo; l <= hi; ++l) {
    double nu = (l + 0.5) / nh;
    for (int a = 0; a < k; ++a) {
      double pa = std::pow(nu, -pw[a]);
      b[a] += pa * T[l];
      for (int c = 0; c < k; ++c) A[a * k + c] += pa * std::pow(nu, -pw[c]);
    }
  }
  // Gaussian elimination with partial pivoting
  for (int c = 0; c < k; ++c) {
    int q = c;
    for (int i = c + 1; i < k; ++i)
      if (std::fabs(A[i * k + c]) > std::fabs(A[q * k + c])) q = i;
    if (q != c) {
      for (int j = 0; j < k; ++j) std::swap(A[c * k + j], A[q * k + j]);
      std::swap(b[c], b[q]);
    }
    for (int i = c + 1; i < k; ++i) {
      double f = A[i * k + c] / A[c * k + c];
      for (int j = c; j < k; ++j) A[i * k + j] -= f * A[c * k + j];
      b[i] -= f * b[c];
    }
  }
  for (int i = k - 1; i >= 0; --i) {
    double t = b[i];
    for (int j = i + 1; j < k; ++j) t -= A[i * k + j] * b[j];
    b[i] = t / A[i * k + i];
  }
  double s = 0;
  for (int j = 0; j < k; ++j) s += b[j] * std::pow(nh, pw[j]) * hzeta(pw[j], hi + 1.5);
  return s;
}
// The l sum of the terms T_0..T_L with its tail: v = S(L) + tail{4,6,8} on [L/2, L], and the
// largest change of v over the variants {4,6,8,10} on [L/2, L], {4,6,8} on [L/4, L], and S(L/2) +
// tail{4,6,8} on [L/4, L/2] (its error estimate).
inline double lsum(const std::vector<double> &T, int L, double &err, double &tail) {
  double S = 0, S2 = 0;
  for (int l = 0; l <= L; ++l) {
    S += T[l];
    if (l <= L / 2) S2 += T[l];
  }
  tail = tail_sum(T, L / 2, L, {4, 6, 8});
  double v = S + tail;
  double a = S + tail_sum(T, L / 2, L, {4, 6, 8, 10});
  double b = S + tail_sum(T, L / 4, L, {4, 6, 8});
  double c = S2 + tail_sum(T, L / 4, L / 2, {4, 6, 8});
  err = std::max(std::fabs(a - v), std::max(std::fabs(b - v), std::fabs(c - v)));
  return v;
}
} // namespace pw

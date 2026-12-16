/*
    evalsub_d1.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The exact evaluator of the d = 1 instanton integrals, by a dynamic
    programme over the subsets of the points instead of a sum over their
    orderings: the same integrals, specs, propagators, weights, gauges,
    grids and output as eval2_d1, at a cost of order 2^n instead of n!.

      evalsub_d1 SPECS OUT [--quad|--dd] [--full] [--strip1] [--g0]
          [--gauges i,j,..] [--plan] [n h X]
    computes the integrals of SPECS (export3.py's specs.txt format) in the
    gauges asked (default all four; the others are written as nan) on
    panels of n nodes and width at most h on [-X, X] (default 16 0.5 60),
    in long double with the subtracted perturbative-vacuum (subG0)
    integrals in __float128 (as eval2_d1), or everything in __float128
    with --quad, or everything in double-double (about 106 bits, tables in
    __float128) with --dd; --full sweeps the whole line instead of half
    of it, --strip1 integrates first only eval2_d1's leaves (one edge),
    so that both compute the same discrete sum on any grid; the time, the
    size of the programme and its memory for every integral go to stderr.
    With --plan only the sizes are written, nothing is computed.

    The kernels are eval2_d1's, written for x < y as semi-separable
    kernels K(x, y) = sum_k p_k(x) q_k(y), with one change: the translation
    gauge term s_t Phi'(x) Phi'(y) of L is folded into q_2, since
    Phi' = (sqrt2/3) p_2, so that L has rank 2 in every gauge (3 in
    eval2_d1's gauges with Gaussian translations, 1 and 3). Parallel edges of a pair of points are
    multiplied into one kernel, whose rank is the product of theirs,
    reduced to multisets of indices (with multinomial weights) for copies
    of the same kernel. Points with one neighbour are integrated first,
    recursively, as in eval2_d1. For the remaining points, in any ordering
    the kernels factorise, and the integral is a chain of cumulative
    integrals; for a subset S of the points, F_S(t), the integral over the
    points of S below t, carries one index per edge between S and the
    others, does not depend on the ordering inside S, and obeys
      F_S(t) = int_{-X}^t dy sum_{v in S} w_v(y) [F_{S-v}(y) . q(y)] p(y)
    (closing the edges between v and S-v, opening those between v and
    the rest). The programme sweeps the line panel by panel, all subsets
    at once in order of size, with eval2_d1's composite Gauss-Legendre
    cumulative quadrature: in exact arithmetic it is the sum over all
    orderings that eval2_d1 computes, on the same grid; it keeps only the
    current panel, so its memory is that of the states, times n + 1.
    Every kernel is even under x -> -x and its reflected q's are fixed
    combinations of its p's, q_k(-x) = sum_l A_kl p_l(x); so the sweep
    stops at 0, and the integral is
      sum_S (-1)^(odd points not in S) <F_S(0), (x_e A_e) F_{V-S}(0)>
    (eval2_d1 likewise sums half of the orderings).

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

#include <quadmath.h>
#include <pmmintrin.h>
#include <xmmintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef long double R;
typedef __float128 Q;
typedef std::chrono::steady_clock Clock;

// --full: sweep the whole line instead of half of it and its reflection.
static bool g_half = true;
// --strip1: integrate first only eval2_d1's leaves (one edge, not (x-y)^2), for exact comparisons.
static bool g_strip1 = false;

// Double-double numbers (about 106 bits; Dekker, Knuth, the QD library's accurate addition): only
// what the programme needs, + and *; the tables are computed in __float128 and rounded to them.
struct DD {
  double hi, lo;
  DD() : hi(0), lo(0) {}
  DD(int a) : hi(a), lo(0) {}
  DD(double a) : hi(a), lo(0) {}
  DD(double h, double l) : hi(h), lo(l) {}
};

static inline DD dd_of(Q a) {
  const double h = (double)a;
  return DD(h, (double)(a - (Q)h));
}

static inline Q q_of(DD a) { return (Q)a.hi + (Q)a.lo; }

static inline DD quick_two_sum(double a, double b) {
  const double s = a + b;
  return DD(s, b - (s - a));
}

static inline DD two_sum(double a, double b) {
  const double s = a + b, bb = s - a;
  return DD(s, (a - (s - bb)) + (b - bb));
}

static inline DD operator+(DD a, DD b) {
  DD s = two_sum(a.hi, b.hi), t = two_sum(a.lo, b.lo);
  s.lo += t.hi;
  s = quick_two_sum(s.hi, s.lo);
  s.lo += t.lo;
  return quick_two_sum(s.hi, s.lo);
}

// The exact product by Dekker's splitting (no hardware fma is assumed).
static inline void split(double a, double &h, double &l) {
  const double t = 134217729.0 * a;
  h = t - (t - a);
  l = a - h;
}

static inline DD operator*(DD a, DD b) {
  const double p = a.hi * b.hi;
  double ah, al, bh, bl;
  split(a.hi, ah, al);
  split(b.hi, bh, bl);
  double e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
  e += a.hi * b.lo + a.lo * b.hi;
  return quick_two_sum(p, e);
}

static inline DD operator-(DD a) { return DD(-a.hi, -a.lo); }
static inline DD operator-(DD a, DD b) { return a + (-b); }
static inline DD &operator+=(DD &a, DD b) { return a = a + b; }
static inline DD &operator*=(DD &a, DD b) { return a = a * b; }

static inline R fexp(R x) { return expl(x); }
static inline R ftanh(R x) { return tanhl(x); }
static inline R fcosh(R x) { return coshl(x); }
static inline R fsqrt(R x) { return sqrtl(x); }
static inline R fabs_(R x) { return fabsl(x); }
static inline R fcos(R x) { return cosl(x); }
static inline Q fexp(Q x) { return expq(x); }
static inline Q ftanh(Q x) { return tanhq(x); }
static inline Q fcosh(Q x) { return coshq(x); }
static inline Q fsqrt(Q x) { return sqrtq(x); }
static inline Q fabs_(Q x) { return fabsq(x); }
static inline Q fcos(Q x) { return cosq(x); }

template <typename T> static inline T s2() { return fsqrt((T)2); }
template <typename T> static inline T tpi();
template <> inline R tpi<R>() { return 3.141592653589793238462643383279502884L; }
template <> inline Q tpi<Q>() { return M_PIq; }
template <typename T> static inline T teps();
template <> inline R teps<R>() { return 1e-19L; }
template <> inline Q teps<Q>() { return 1e-33Q; }

// The gauges: 0 delta-delta (s_t = 0, s_r = 0), 1 gaussian-delta (9/16, 0), 2 delta-gaussian1
// (0, 1/16), 3 gaussian2-gaussian2 (9/64, 1/64).
static const int NG = 4;
static const int ST_NUM[NG] = {0, 9, 0, 9}, ST_DEN[NG] = {1, 16, 1, 64};
static const int SR_NUM[NG] = {0, 0, 1, 1}, SR_DEN[NG] = {1, 1, 16, 64};

// Quadrature (as eval2_d1).
template <typename T> static void gauss_legendre(int n, std::vector<T> &x, std::vector<T> &w) {
  x.resize(n);
  w.resize(n);
  for (int i = 0; i < (n + 1) / 2; i++) {
    T z = fcos(tpi<T>() * (i + (T)0.75) / (n + (T)0.5)), pp = 0;
    for (int it = 0; it < 200; it++) {
      T p1 = 1, p2 = 0;
      for (int j = 1; j <= n; j++) {
        const T p3 = p2;
        p2 = p1;
        p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1);
      const T z1 = z;
      z = z1 - p1 / pp;
      if (fabs_(z - z1) < teps<T>()) break;
    }
    // One more evaluation for the derivative at the converged root.
    {
      T p1 = 1, p2 = 0;
      for (int j = 1; j <= n; j++) {
        const T p3 = p2;
        p2 = p1;
        p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1);
    }
    x[i] = -z;
    x[n - 1 - i] = z;
    w[i] = w[n - 1 - i] = 2 / ((1 - z * z) * pp * pp);
  }
}

template <typename T> static void legendre_all(int kmax, T t, std::vector<T> &P) {
  P.assign(kmax + 1, 0);
  P[0] = 1;
  if (kmax >= 1) P[1] = t;
  for (int k = 2; k <= kmax; k++) P[k] = ((2 * k - 1) * t * P[k - 1] - (k - 1) * P[k - 2]) / k;
}

// Composite Gauss-Legendre panels on [-X, X]: nodes, weights, and the n x n cumulative matrix of
// one panel, C[i][j] = int_{-1}^{t_i} l_j(t) dt h/2 with l_j the Lagrange basis on the nodes.
template <typename T> struct Grid {
  int n, np, M;
  T h, X;
  std::vector<T> x, w, C;
  // A grid rounded from a __float128 one (the double-double grid), with its exact nodes.
  std::vector<Q> xq;
  Grid(const Grid<Q> &g, bool) : n(g.n), np(g.np), M(g.M), h(dd_of(g.h)), X(dd_of(g.X)), xq(g.x) {
    for (const Q &v : g.x) x.push_back(dd_of(v));
    for (const Q &v : g.w) w.push_back(dd_of(v));
    for (const Q &v : g.C) C.push_back(dd_of(v));
  }
  Grid(int n_, T h0, T X_) : n(n_), X(X_) {
    np = (int)ceil((double)(2 * X / h0) - 1e-9);
    h = 2 * X / np;
    M = np * n;
    std::vector<T> t, wt;
    gauss_legendre(n, t, wt);
    for (int p = 0; p < np; p++) {
      const T lo = -X + p * h;
      for (int i = 0; i < n; i++) {
        x.push_back(lo + h * (t[i] + 1) / 2);
        w.push_back(h * wt[i] / 2);
      }
    }
    C.assign(n * n, 0);
    std::vector<T> Pi, Pj;
    for (int i = 0; i < n; i++) {
      legendre_all(n, t[i], Pi);
      for (int j = 0; j < n; j++) {
        legendre_all(n, t[j], Pj);
        T s = (t[i] + 1) / 2;
        for (int k = 1; k <= n - 1; k++) s += (Pi[k + 1] - Pi[k - 1]) * Pj[k] / 2;
        C[i * n + j] = wt[j] * s * h / 2;
      }
    }
  }
  // out = cumulative integral of G from -X; out_back = cumulative integral of G to X.
  void cumulative(const std::vector<T> &G, std::vector<T> &out) const {
    out.assign(M, 0);
    T base = 0;
    for (int p = 0; p < np; p++) {
      const int o = p * n;
      for (int i = 0; i < n; i++) {
        T s = base;
        for (int j = 0; j < n; j++) s += C[i * n + j] * G[o + j];
        out[o + i] = s;
      }
      for (int j = 0; j < n; j++) base += w[o + j] * G[o + j];
    }
  }
  void cumulative_back(const std::vector<T> &G, std::vector<T> &out) const {
    out.assign(M, 0);
    T base = 0;
    for (int p = np - 1; p >= 0; p--) {
      const int o = p * n;
      for (int i = 0; i < n; i++) {
        T s = base;
        for (int j = 0; j < n; j++) s += (w[o + j] - C[i * n + j]) * G[o + j];
        out[o + i] = s;
      }
      for (int j = 0; j < n; j++) base += w[o + j] * G[o + j];
    }
  }
};

// Kernel tables on a grid: p[node * r + k], q[node * r + k], d[node] = K(x, x).
// GL(x,y) = -e^-(y-x) [P'Q + PQ' - (y-x+1/3) PQ]/12, P = 3a(a-1), P' = 2-3a, Q = 3b(b+1),
// Q' = 2+3b, a = tanh x, b = tanh y: p1 = e^x (P' + x P), q1 = -e^-y Q/12; p2 = e^x P,
// q2 = -e^-y (Q' - (y+1/3) Q)/12 + s_t (sqrt2/3) Phi'(y), since L = GL + s_t Phi'(x) Phi'(y) and
// Phi' = (sqrt2/3) e^x P.
// GT(x,y) = [e^x sech y + e^-y sech x - (y-x+1) sech x sech y]/4: p1 = e^x + x sech x,
// q1 = sech y/4; p2 = sech x, q2 = (e^-y - (y+1) sech y)/4 + 2 s_r sech y (L_T = GT + s_r Phi Phi).
// G0(x,y) = e^x e^-y/2; (x-y)^2 = x^2 1 - 2x y + 1 y^2.
// A is the reflection: q_k(-x) = sum_l A[k * r + l] p_l(x), exactly (see make_tables).
template <typename T> struct KTab {
  int r;
  std::vector<T> p, q, d, A;
};

enum { KL = 0, KLT = 1, KG0 = 2, KR2 = 3, NK = 4 };

template <typename T> static void make_tables(const Grid<T> &g, int gauge, KTab<T> kt[NK]) {
  const int M = g.M;
  const T st = (T)ST_NUM[gauge] / ST_DEN[gauge], sr = (T)SR_NUM[gauge] / SR_DEN[gauge];
  const T S2 = s2<T>();
  kt[KL].r = 2;
  kt[KLT].r = 2;
  kt[KG0].r = 1;
  kt[KR2].r = 3;
  for (int k = 0; k < NK; k++) {
    kt[k].p.assign((size_t)M * kt[k].r, 0);
    kt[k].q.assign((size_t)M * kt[k].r, 0);
    kt[k].d.assign(M, 0);
  }
  for (int j = 0; j < M; j++) {
    const T x = g.x[j];
    const T th = ftanh(x), sh = 1 / fcosh(x), ex = fexp(x), emx = fexp(-x);
    const T omt = 2 / (1 + fexp(2 * x)), opt = 2 / (1 + fexp(-2 * x));
    const T dphi = -S2 * th * sh;
    const T P = -3 * th * omt, Pk = 2 - 3 * th, Qq = 3 * th * opt, Qk = 2 + 3 * th;
    {
      KTab<T> &K = kt[KL];
      K.p[j * 2 + 0] = ex * (Pk + x * P);
      K.q[j * 2 + 0] = -emx * Qq / 12;
      K.p[j * 2 + 1] = ex * P;
      K.q[j * 2 + 1] = -emx * (Qk - (x + (T)1 / 3) * Qq) / 12 + st * S2 / 3 * dphi;
      K.d[j] = -(Pk * Qq + P * Qk - P * Qq / 3) / 12 + st * dphi * dphi;
    }
    {
      KTab<T> &K = kt[KLT];
      K.p[j * 2 + 0] = ex + x * sh;
      K.q[j * 2 + 0] = sh / 4;
      K.p[j * 2 + 1] = sh;
      K.q[j * 2 + 1] = (emx - (x + 1) * sh) / 4 + 2 * sr * sh;
      K.d[j] = (2 - sh * sh) / 4 + 2 * sr * sh * sh;
    }
    {
      KTab<T> &K = kt[KG0];
      K.p[j] = ex;
      K.q[j] = emx / 2;
      K.d[j] = (T)1 / 2;
    }
    {
      KTab<T> &K = kt[KR2];
      K.p[j * 3 + 0] = x * x;
      K.q[j * 3 + 0] = 1;
      K.p[j * 3 + 1] = -2 * x;
      K.q[j * 3 + 1] = x;
      K.p[j * 3 + 2] = 1;
      K.q[j * 3 + 2] = x * x;
      K.d[j] = 0;
    }
  }
  // The reflections, from P(-x) = Q(x), P'(-x) = Q'(x), Phi' = (sqrt2/3) p_2 (odd):
  // L: q_1(-x) = -p_2/12, q_2(-x) = -p_1/12 + (1/36 - 2 s_t/9) p_2; LT: q_1(-x) = p_2/4,
  // q_2(-x) = p_1/4 + (2 s_r - 1/4) p_2; G0: q(-x) = p/2; (x-y)^2: q_1, q_2, q_3 = p_3, p_2/2, p_1.
  const T one = 1;
  kt[KL].A = {0, -one / 12, -one / 12, one / 36 - 2 * st / 9};
  kt[KLT].A = {0, one / 4, one / 4, 2 * sr - one / 4};
  kt[KG0].A = {one / 2};
  kt[KR2].A = {0, 0, 1, 0, one / 2, 0, 1, 0, 0};
}

// The largest relative deviation of q_k(-x) from sum_l A_kl p_l(x) on the (symmetric) grid.
template <typename T> static double check_reflection(const Grid<T> &g, const KTab<T> &K) {
  double worst = 0;
  for (int j = 0; j < g.M; j++)
    for (int k = 0; k < K.r; k++) {
      T s = 0, a = 0;
      for (int l = 0; l < K.r; l++) {
        const T t = K.A[k * K.r + l] * K.p[(size_t)j * K.r + l];
        s += t;
        a += t < 0 ? -t : t;
      }
      const T qm = K.q[(size_t)(g.M - 1 - j) * K.r + k];
      const T d = s - qm, m = (qm < 0 ? -qm : qm) + a;
      if (m > 0) worst = std::max(worst, (double)((d < 0 ? -d : d) / m));
    }
  return worst;
}

static void round_tables(const KTab<Q> in[NK], KTab<DD> out[NK]) {
  for (int k = 0; k < NK; k++) {
    out[k].r = in[k].r;
    out[k].p.clear();
    out[k].q.clear();
    out[k].d.clear();
    for (const Q &v : in[k].p) out[k].p.push_back(dd_of(v));
    for (const Q &v : in[k].q) out[k].q.push_back(dd_of(v));
    for (const Q &v : in[k].d) out[k].d.push_back(dd_of(v));
    for (const Q &v : in[k].A) out[k].A.push_back(dd_of(v));
  }
}

// Weights (as eval2_d1).
template <typename T> static T factor(const std::string &f, T x) {
  const T S2 = s2<T>();
  const T th = ftanh(x), sh = 1 / fcosh(x);
  const T phi = S2 * sh, dphi = -S2 * th * sh, ddphi = S2 * (sh - 2 * sh * sh * sh);
  if (f == "1") return 1;
  if (f == "Phi") return phi;
  if (f.size() > 3 && f.compare(0, 3, "Phi") == 0 && isdigit(f[3])) {
    T v = 1;
    for (int k = atoi(f.c_str() + 3); k > 0; k--) v *= phi;
    return v;
  }
  if (f == "LapPhi" || f == "ddPhi") return ddphi;
  if (f == "dPhi") return dphi;
  if (f == "x2") return x * x;
  if (f == "xdPhi" || f == "xxdPhi") return x * dphi;
  if (f == "xPhi") return x * phi;
  if (f == "gradPhi2") return dphi * dphi;
  if (f == "x") return x;
  fprintf(stderr, "evalsub_d1: unknown factor %s\n", f.c_str());
  exit(1);
}

template <typename T> static T weight(const std::string &w, T x) {
  T v = 1;
  std::stringstream ss(w);
  std::string f;
  while (std::getline(ss, f, '*')) v *= factor(f, x);
  return v;
}

// The weights on a grid, computed once per grid and weight (on a double-double grid, in
// __float128).
static inline void weight_at(const std::string &w, const Grid<R> &g, int j, R &v) {
  v = weight(w, g.x[j]);
}

static inline void weight_at(const std::string &w, const Grid<Q> &g, int j, Q &v) {
  v = weight(w, g.x[j]);
}

static inline void weight_at(const std::string &w, const Grid<DD> &g, int j, DD &v) {
  v = dd_of(weight(w, g.xq[j]));
}

template <typename T> static const std::vector<T> &weight_table(const std::string &w,
    const Grid<T> &g) {
  static std::map<std::pair<const void *, std::string>, std::vector<T>> cache;
  std::vector<T> &v = cache[{(const void *)&g, w}];
  if (v.empty()) {
    v.resize(g.M);
    for (int j = 0; j < g.M; j++) weight_at(w, g, j, v[j]);
  }
  return v;
}

struct Edge {
  int a, b, t;
};

struct Spec {
  int id, n;
  std::vector<std::string> w;
  // The r2 weights are edges of type KR2.
  std::vector<Edge> e;
  bool sub;
};

static bool odd_factor(const std::string &f) { return f == "dPhi" || f == "xPhi" || f == "x"; }

static int parity(const Spec &s) {
  int par = 0;
  for (const std::string &w : s.w) {
    std::stringstream ss(w);
    std::string f;
    while (std::getline(ss, f, '*')) par ^= odd_factor(f) ? 1 : 0;
  }
  return par;
}

// Composite kernels: the product of the parallel edges of a pair, as one semi-separable kernel.
// Copies of one kernel are reduced to the multisets of their indices, with multinomial weights
// (folded into q).
template <typename T> struct CEdge {
  int a, b, r;
  std::vector<T> p, q, A;
};

static void multisets(int r, int m, std::vector<std::vector<int>> &out, std::vector<double> &coef) {
  out.clear();
  coef.clear();
  std::vector<int> k(m, 0);
  for (;;) {
    std::vector<int> cnt(r, 0);
    for (int x : k) cnt[x]++;
    double c = 1;
    for (int i = 2; i <= m; i++) c *= i;
    for (int x = 0; x < r; x++)
      for (int i = 2; i <= cnt[x]; i++) c /= i;
    out.push_back(k);
    coef.push_back(c);
    int i = m - 1;
    while (i >= 0 && k[i] == r - 1) i--;
    if (i < 0) break;
    k[i]++;
    for (int j = i + 1; j < m; j++) k[j] = k[i];
  }
}

template <typename T> static void composite(int a, int b, std::vector<int> types, int M,
    const KTab<T> kt[NK], CEdge<T> &ce) {
  std::sort(types.begin(), types.end());
  ce.a = a;
  ce.b = b;
  // Factors: per group of equal types, the list of its index multisets.
  std::vector<int> gt;
  std::vector<std::vector<std::vector<int>>> gm;
  std::vector<std::vector<double>> gc;
  for (size_t i = 0; i < types.size();) {
    size_t j = i;
    while (j < types.size() && types[j] == types[i]) j++;
    gt.push_back(types[i]);
    gm.emplace_back();
    gc.emplace_back();
    multisets(kt[types[i]].r, (int)(j - i), gm.back(), gc.back());
    i = j;
  }
  int r = 1;
  for (auto &v : gm) r *= (int)v.size();
  ce.r = r;
  ce.p.assign((size_t)M * r, 1);
  ce.q.assign((size_t)M * r, 1);
  for (int K = 0; K < r; K++) {
    int rem = K;
    for (int gi = (int)gm.size() - 1; gi >= 0; gi--) {
      const int sz = (int)gm[gi].size(), idx = rem % sz;
      rem /= sz;
      const KTab<T> &kk = kt[gt[gi]];
      const std::vector<int> &ms = gm[gi][idx];
      const T c = (T)gc[gi][idx];
      for (int j = 0; j < M; j++) {
        T pp = 1, qq = c;
        for (int x : ms) {
          pp *= kk.p[(size_t)j * kk.r + x];
          qq *= kk.q[(size_t)j * kk.r + x];
        }
        ce.p[(size_t)j * r + K] *= pp;
        ce.q[(size_t)j * r + K] *= qq;
      }
    }
  }
  // The reflection: q_K(-x) = c_K prod_i sum_l A_{k_i l} p_l(x), collected on the multisets of the
  // l's, group by group.
  std::vector<std::vector<T>> ga(gm.size());
  for (size_t gi = 0; gi < gm.size(); gi++) {
    const KTab<T> &kk = kt[gt[gi]];
    const int sz = (int)gm[gi].size(), m = (int)gm[gi][0].size(), rt = kk.r;
    std::map<std::vector<int>, int> pos;
    for (int x = 0; x < sz; x++) pos[gm[gi][x]] = x;
    ga[gi].assign((size_t)sz * sz, 0);
    int ntup = 1;
    for (int i = 0; i < m; i++) ntup *= rt;
    std::vector<int> l(m);
    for (int K = 0; K < sz; K++)
      for (int t = 0; t < ntup; t++) {
        int rem = t;
        T pr = (T)gc[gi][K];
        for (int i = m - 1; i >= 0; i--) {
          l[i] = rem % rt;
          rem /= rt;
          pr *= kk.A[gm[gi][K][i] * rt + l[i]];
        }
        std::vector<int> ls(l);
        std::sort(ls.begin(), ls.end());
        ga[gi][(size_t)K * sz + pos[ls]] += pr;
      }
  }
  ce.A.assign((size_t)r * r, 1);
  for (int K = 0; K < r; K++)
    for (int L = 0; L < r; L++) {
      int rk = K, rl = L;
      for (int gi = (int)gm.size() - 1; gi >= 0; gi--) {
        const int sz = (int)gm[gi].size();
        ce.A[(size_t)K * r + L] *= ga[gi][(size_t)(rk % sz) * sz + rl % sz];
        rk /= sz;
        rl /= sz;
      }
    }
}

// The programme over subsets. For S (a bitmask of the core points), cut[S] lists the composite
// edges with one end in S, in increasing order; a state index is the mixed-radix number of their
// indices, the first edge most significant. A step (S, v) adds the contribution of v as the last
// point of S: from F_{S-v}, whose index splits into the persisting edges (to points outside S)
// and the closing ones (to v), to F_S, whose index splits into the persisting and the opening ones
// (from v to points outside S).
struct Step {
  int v, T, dimP, dimC, dimO;
  std::vector<int> cl, op;
  std::vector<int> tp, tc, sp, so;
};

struct Plan {
  int nv;
  std::vector<int> dim;
  std::vector<std::vector<int>> cut;
  std::vector<std::vector<Step>> steps;
  std::vector<std::vector<int>> levels;
  size_t states, maps;
  int dimmax;
};

static void mixed(const std::vector<int> &cut, const std::vector<int> &rank, int idx,
    std::vector<int> &dig) {
  dig.assign(cut.size(), 0);
  for (int k = (int)cut.size() - 1; k >= 0; k--) {
    const int r = rank[cut[k]];
    dig[k] = idx % r;
    idx /= r;
  }
}

static int sub_index(const std::vector<int> &cut, const std::vector<int> &dig,
    const std::vector<int> &sel, const std::vector<int> &rank) {
  int x = 0;
  for (size_t k = 0; k < cut.size(); k++)
    if (std::binary_search(sel.begin(), sel.end(), cut[k])) x = x * rank[cut[k]] + dig[k];
  return x;
}

static bool make_plan(int nv, const std::vector<int> &ea, const std::vector<int> &eb,
    const std::vector<int> &rank, bool maps, double dimcap, Plan &pl) {
  const int ns = 1 << nv, ne = (int)ea.size();
  pl.nv = nv;
  pl.dim.assign(ns, 1);
  pl.steps.assign(ns, {});
  pl.levels.assign(nv + 1, {});
  pl.states = 0;
  pl.maps = 0;
  pl.dimmax = 1;
  std::vector<std::vector<int>> cut(ns);
  for (int S = 0; S < ns; S++) {
    double d = 1;
    for (int e = 0; e < ne; e++)
      if (((S >> ea[e]) & 1) != ((S >> eb[e]) & 1)) {
        cut[S].push_back(e);
        d *= rank[e];
      }
    if (d > dimcap) return false;
    pl.dim[S] = (int)d;
    pl.dimmax = std::max(pl.dimmax, pl.dim[S]);
    pl.levels[__builtin_popcount(S)].push_back(S);
    if (S && S != ns - 1) pl.states += (size_t)d;
  }
  pl.cut = cut;
  for (int S = 1; S < ns; S++) {
    for (int v = 0; v < nv; v++) {
      if (!((S >> v) & 1)) continue;
      Step st;
      st.v = v;
      st.T = S ^ (1 << v);
      std::vector<int> P;
      for (int e : cut[st.T])
        if (ea[e] == v || eb[e] == v) st.cl.push_back(e);
        else P.push_back(e);
      for (int e : cut[S])
        if (ea[e] == v || eb[e] == v) st.op.push_back(e);
      st.dimP = st.dimC = st.dimO = 1;
      for (int e : P) st.dimP *= rank[e];
      for (int e : st.cl) st.dimC *= rank[e];
      for (int e : st.op) st.dimO *= rank[e];
      if (maps) {
        std::vector<int> dig;
        const int dT = pl.dim[st.T], dS = pl.dim[S];
        st.tp.resize(dT);
        st.tc.resize(dT);
        for (int f = 0; f < dT; f++) {
          mixed(cut[st.T], rank, f, dig);
          st.tp[f] = sub_index(cut[st.T], dig, P, rank);
          st.tc[f] = sub_index(cut[st.T], dig, st.cl, rank);
        }
        st.sp.resize(dS);
        st.so.resize(dS);
        for (int s = 0; s < dS; s++) {
          mixed(cut[S], rank, s, dig);
          st.sp[s] = sub_index(cut[S], dig, P, rank);
          st.so[s] = sub_index(cut[S], dig, st.op, rank);
        }
        pl.maps += 2 * (size_t)(dT + dS);
      }
      pl.steps[S].push_back(std::move(st));
    }
  }
  return true;
}

// Per-thread scratch of the sweep.
template <typename T> struct Scratch {
  std::vector<T> H, Qc, Po, sp, tmp;
};

// Tensor products, node by node: out[(c * r + k) * n + i] = in[c * n + i] * f[(o + i) * r + k] for
// the edges of a list, starting from w (or 1).
template <typename T> static void products(const std::vector<int> &edges,
    const std::vector<CEdge<T>> &ce, bool use_q, const T *w, int o, int n, std::vector<T> &out,
    std::vector<T> &tmp) {
  out.resize(n);
  for (int i = 0; i < n; i++) out[i] = w ? w[o + i] : (T)1;
  int len = 1;
  for (int e : edges) {
    const int r = ce[e].r;
    const std::vector<T> &f = use_q ? ce[e].q : ce[e].p;
    tmp.resize((size_t)len * r * n);
    for (int c = 0; c < len; c++)
      for (int k = 0; k < r; k++) {
        T *dst = &tmp[(size_t)(c * r + k) * n];
        const T *src = &out[(size_t)c * n];
        for (int i = 0; i < n; i++) dst[i] = src[i] * f[(size_t)(o + i) * r + k];
      }
    out.swap(tmp);
    len *= r;
  }
}

// The sweep: panel by panel, the subsets in order of size; F[S] holds F_S at the n nodes of the
// current panel ([entry * n + node]), base[S] its value at the left end of the panel. With half
// (and an even number of panels), the sweep stops at 0, and the points above 0 are those below 0
// reflected: with odd the mask of the odd points (the parity of their weights),
//   I = sum_S (-1)^|odd - S| <F_S(0), (x_e A_e) F_{V-S}(0)>.
template <typename T> static T sweep(const Plan &pl, const Grid<T> &g,
    const std::vector<std::vector<T>> &wv, const std::vector<CEdge<T>> &ce, bool half, int odd) {
  const int nv = pl.nv, ns = 1 << nv, n = g.n, full = ns - 1;
  half = half && g.np % 2 == 0;
  std::vector<std::vector<T>> F(ns), base(ns);
  F[0].assign(n, 1);
  for (int S = 1; S < ns; S++) {
    if (S != full) F[S].assign((size_t)n * pl.dim[S], 0);
    base[S].assign(pl.dim[S], 0);
  }
  int nth = 1;
#ifdef _OPENMP
  nth = omp_get_max_threads();
#endif
  std::vector<Scratch<T>> scr(nth);
  for (int p = 0; p < (half ? g.np / 2 : g.np); p++) {
    const int o = p * n;
    for (int lev = 1; lev <= nv; lev++) {
      const std::vector<int> &L = pl.levels[lev];
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if (nth > 1 && L.size() > 1)
#endif
      for (size_t li = 0; li < L.size(); li++) {
        const int S = L[li];
        int th = 0;
#ifdef _OPENMP
        th = omp_get_thread_num();
#endif
        Scratch<T> &sc = scr[th];
        const int dS = pl.dim[S];
        sc.H.assign((size_t)n * dS, 0);
        for (const Step &st : pl.steps[S]) {
          const int dT = pl.dim[st.T];
          const T *FT = &F[st.T][0];
          // Qc: the q's of the closing edges at v; Po: w_v times the p's of the opening ones.
          products(st.cl, ce, true, (const T *)nullptr, o, n, sc.Qc, sc.tmp);
          products(st.op, ce, false, &wv[st.v][0], o, n, sc.Po, sc.tmp);
          T *H = &sc.H[0];
          if (st.T == 0) {
            for (int s = 0; s < dS; s++)
              for (int i = 0; i < n; i++) H[s * n + i] += sc.Po[s * n + i];
          } else if (st.dimO == 1 && st.dimC == 1) {
            // Only rank-1 edges close or open: the state passes through.
            for (int i = 0; i < n; i++) sc.Po[i] *= sc.Qc[i];
            for (int s = 0; s < dS; s++)
              for (int i = 0; i < n; i++) H[s * n + i] += FT[s * n + i] * sc.Po[i];
          } else {
            sc.sp.assign((size_t)st.dimP * n, 0);
            T *sp = &sc.sp[0];
            const T *Qc = &sc.Qc[0], *Po = &sc.Po[0];
            for (int f = 0; f < dT; f++) {
              T *d = &sp[st.tp[f] * n];
              const T *a = &FT[f * n], *b = &Qc[st.tc[f] * n];
              for (int i = 0; i < n; i++) d[i] += a[i] * b[i];
            }
            for (int s = 0; s < dS; s++) {
              T *d = &H[s * n];
              const T *a = &sp[st.sp[s] * n], *b = &Po[st.so[s] * n];
              for (int i = 0; i < n; i++) d[i] += a[i] * b[i];
            }
          }
        }
        // Cumulative integration over the panel.
        T *bS = &base[S][0];
        const T *H = &sc.H[0];
        if (S != full) {
          T *FS = &F[S][0];
          for (int s = 0; s < dS; s++) {
            const T *Hs = &H[s * n];
            for (int i = 0; i < n; i++) {
              const T *Ci = &g.C[i * n];
              T x = bS[s];
              for (int k = 0; k < n; k++) x += Ci[k] * Hs[k];
              FS[s * n + i] = x;
            }
          }
        }
        for (int s = 0; s < dS; s++) {
          const T *Hs = &H[s * n];
          T x = bS[s];
          for (int k = 0; k < n; k++) x += g.w[o + k] * Hs[k];
          bS[s] = x;
        }
      }
    }
  }
  if (!half) return base[full][0];
  T tot = 0;
  std::vector<T> x, y;
  for (int S = 0; S < ns; S++) {
    const int Tc = full ^ S;
    const std::vector<int> &cut = pl.cut[S];
    x = Tc ? base[Tc] : std::vector<T>(1, (T)1);
    // Along every cut edge, the reflection of its q's into its p's.
    int inner = (int)x.size();
    for (size_t k = 0; k < cut.size(); k++) {
      const CEdge<T> &e = ce[cut[k]];
      const int r = e.r, outer = (int)x.size() / inner;
      inner /= r;
      y.assign(x.size(), 0);
      for (int a = 0; a < outer; a++)
        for (int K = 0; K < r; K++)
          for (int L = 0; L < r; L++) {
            const T c = e.A[K * r + L];
            const T *src = &x[((size_t)a * r + L) * inner];
            T *dst = &y[((size_t)a * r + K) * inner];
            for (int i = 0; i < inner; i++) dst[i] += c * src[i];
          }
      x.swap(y);
    }
    T dot = 0;
    if (S == 0) dot = x[0];
    else
      for (size_t k = 0; k < x.size(); k++) dot += base[S][k] * x[k];
    tot += __builtin_popcount(Tc & odd) % 2 ? -dot : dot;
  }
  return tot;
}

// The core of a spec after the self-loops and the points with one neighbour are integrated.
// odd: the mask of the points whose weight (leaves included) is odd under x -> -x.
template <typename T> struct Core {
  int nv, odd;
  std::vector<std::vector<T>> wv;
  std::vector<CEdge<T>> ce;
};

template <typename T> static void make_core(const Spec &s, const Grid<T> &g, const KTab<T> kt[NK],
    bool g0, Core<T> &cr) {
  const int M = g.M;
  std::vector<std::vector<T>> wv(s.n);
  std::vector<int> par(s.n, 0);
  for (int v = 0; v < s.n; v++) {
    wv[v] = weight_table(s.w[v], g);
    std::stringstream ss(s.w[v]);
    std::string f;
    while (std::getline(ss, f, '*')) par[v] ^= odd_factor(f) ? 1 : 0;
  }
  std::map<std::pair<int, int>, std::vector<int>> pairs;
  for (const Edge &e : s.e) {
    int t = e.t;
    if (g0 && (t == KL || t == KLT)) t = KG0;
    if (e.a == e.b) {
      for (int j = 0; j < M; j++) wv[e.a][j] *= kt[t].d[j];
    } else pairs[{std::min(e.a, e.b), std::max(e.a, e.b)}].push_back(t);
  }
  std::vector<CEdge<T>> ce;
  // single: the composite edges that are one edge of a kernel other than (x-y)^2.
  std::vector<char> single;
  for (auto &pr : pairs) {
    ce.emplace_back();
    composite(pr.first.first, pr.first.second, pr.second, M, kt, ce.back());
    single.push_back(pr.second.size() == 1 && pr.second[0] != KR2);
  }
  std::vector<char> alive(s.n, 1), dead(ce.size(), 0);
  int nalive = s.n;
  std::vector<T> G1, Fw, Bw, f;
  while (nalive > 1) {
    int leaf = -1, edge = -1;
    for (int v = 0; v < s.n && leaf < 0; v++) {
      if (!alive[v]) continue;
      int deg = 0, last = -1;
      for (size_t k = 0; k < ce.size(); k++)
        if (!dead[k] && (ce[k].a == v || ce[k].b == v)) {
          deg++;
          last = (int)k;
        }
      if (deg == 1 && (!g_strip1 || single[last])) {
        leaf = v;
        edge = last;
      }
    }
    if (leaf < 0) break;
    // f(y) = sum_k [q_k(y) int_{-X}^y p_k W + p_k(y) int_y^X q_k W].
    const CEdge<T> &K = ce[edge];
    const int u = K.a == leaf ? K.b : K.a;
    f.assign(M, 0);
    G1.assign(M, 0);
    for (int k = 0; k < K.r; k++) {
      for (int j = 0; j < M; j++) G1[j] = K.p[(size_t)j * K.r + k] * wv[leaf][j];
      g.cumulative(G1, Fw);
      for (int j = 0; j < M; j++) G1[j] = K.q[(size_t)j * K.r + k] * wv[leaf][j];
      g.cumulative_back(G1, Bw);
      for (int j = 0; j < M; j++)
        f[j] += K.q[(size_t)j * K.r + k] * Fw[j] + K.p[(size_t)j * K.r + k] * Bw[j];
    }
    for (int j = 0; j < M; j++) wv[u][j] *= f[j];
    par[u] ^= par[leaf];
    dead[edge] = 1;
    alive[leaf] = 0;
    nalive--;
  }
  std::vector<int> lab(s.n, -1);
  int n = 0;
  for (int v = 0; v < s.n; v++)
    if (alive[v]) lab[v] = n++;
  cr.nv = n;
  cr.odd = 0;
  for (int v = 0; v < s.n; v++)
    if (alive[v] && par[v]) cr.odd |= 1 << lab[v];
  cr.wv.assign(n, {});
  for (int v = 0; v < s.n; v++)
    if (alive[v]) cr.wv[lab[v]] = std::move(wv[v]);
  cr.ce.clear();
  for (size_t k = 0; k < ce.size(); k++)
    if (!dead[k]) {
      ce[k].a = lab[ce[k].a];
      ce[k].b = lab[ce[k].b];
      cr.ce.push_back(std::move(ce[k]));
    }
}

struct Stats {
  int nv, ne, dimmax;
  size_t states, maps;
  double bytes;
};

template <typename T> static T integrate(const Spec &s, const Grid<T> &g, const KTab<T> kt[NK],
    bool g0, Stats &stt) {
  if (parity(s)) return 0;
  Core<T> cr;
  make_core(s, g, kt, g0, cr);
  stt.nv = cr.nv;
  stt.ne = (int)cr.ce.size();
  stt.dimmax = 1;
  stt.states = stt.maps = 0;
  stt.bytes = 0;
  if (cr.nv == 1) {
    T t = 0;
    for (int j = 0; j < g.M; j++) t += g.w[j] * cr.wv[0][j];
    return t;
  }
  std::vector<int> ea, eb, rank;
  for (const CEdge<T> &e : cr.ce) {
    ea.push_back(e.a);
    eb.push_back(e.b);
    rank.push_back(e.r);
  }
  Plan pl;
  if (!make_plan(cr.nv, ea, eb, rank, true, 1e8, pl)) {
    fprintf(stderr, "evalsub_d1: spec %d: a state of more than 1e8 entries\n", s.id);
    exit(1);
  }
  stt.dimmax = pl.dimmax;
  stt.states = pl.states;
  stt.maps = pl.maps;
  stt.bytes = (double)pl.states * (g.n + 1) * sizeof(T) + (double)pl.maps * sizeof(int);
  return sweep(pl, g, cr.wv, cr.ce, g_half, cr.odd);
}

// --plan: the core and the size of its programme, without the integration (rank 2 for L, LT).
static void plan_only(const Spec &s, bool g0, int n, FILE *fo) {
  if (parity(s)) {
    fprintf(fo, "%d odd\n", s.id);
    return;
  }
  // A one-node grid is enough to find the core: the tables are only used for their ranks.
  static const Grid<R> g(1, (R)1, (R)1);
  KTab<R> kt[NK];
  make_tables(g, 0, kt);
  Core<R> cr;
  make_core(s, g, kt, g0, cr);
  std::vector<int> ea, eb, rank;
  for (const CEdge<R> &e : cr.ce) {
    ea.push_back(e.a);
    eb.push_back(e.b);
    rank.push_back(e.r);
  }
  Plan pl;
  if (cr.nv == 1) {
    fprintf(fo, "%d core 1 edges 0 states 0 dimmax 1 work 0\n", s.id);
    return;
  }
  if (!make_plan(cr.nv, ea, eb, rank, false, 1e12, pl)) {
    fprintf(fo, "%d core %d edges %d too-large\n", s.id, cr.nv, (int)ea.size());
    return;
  }
  // work: entries touched per grid node (cumulative n per state entry, plus the steps)
  double work = 0;
  for (int S = 1; S < (1 << cr.nv); S++) {
    work += (double)pl.dim[S] * n;
    for (const Step &st : pl.steps[S]) work += pl.dim[st.T] + 2.0 * pl.dim[S];
  }
  fprintf(fo, "%d core %d edges %d states %zu dimmax %d work %.0f\n", s.id, cr.nv, (int)ea.size(),
    pl.states, pl.dimmax, work);
}

static std::vector<Spec> read_specs(const char *path) {
  std::vector<Spec> out;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ss(line);
    Spec s;
    ss >> s.id >> s.n;
    s.w.resize(s.n);
    for (int k = 0; k < s.n; k++) ss >> s.w[k];
    int ne;
    ss >> ne;
    for (int k = 0; k < ne; k++) {
      Edge E;
      std::string t;
      ss >> E.a >> E.b >> t;
      E.t = t == "L" ? KL : t == "LT" ? KLT : t == "G0" ? KG0 : -1;
      if (E.t < 0) {
        fprintf(stderr, "evalsub_d1: bad edge type %s\n", t.c_str());
        exit(1);
      }
      s.e.push_back(E);
    }
    int nr;
    ss >> nr;
    for (int k = 0; k < nr; k++) {
      Edge E;
      ss >> E.a >> E.b;
      E.t = KR2;
      s.e.push_back(E);
    }
    int sub;
    ss >> sub;
    s.sub = sub != 0;
    if (!ss) {
      fprintf(stderr, "evalsub_d1: bad line %s\n", line.c_str());
      exit(1);
    }
    out.push_back(s);
  }
  return out;
}

static std::string qstr(Q v) {
  char buf[80];
  quadmath_snprintf(buf, sizeof buf, "%.33Qe", v);
  return buf;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr,
      "usage: evalsub_d1 SPECS OUT [--quad|--dd] [--full] [--strip1] [--g0] [--gauges i,j,..] "
      "[--plan] [n h X]\n");
    return 1;
  }
  int a = 3;
  bool quad = false, dd = false, plan = false;
  // --g0: the delta-delta gauge only; --gauges: a list.
  bool on[NG] = {true, true, true, true};
  bool sel = false;
  for (;;) {
    if (argc > a && !strcmp(argv[a], "--quad")) {
      quad = true;
      a++;
    } else if (argc > a && !strcmp(argv[a], "--strip1")) {
      g_strip1 = true;
      a++;
    } else if (argc > a && !strcmp(argv[a], "--full")) {
      g_half = false;
      a++;
    } else if (argc > a && !strcmp(argv[a], "--dd")) {
      dd = true;
      a++;
    } else if (argc > a && !strcmp(argv[a], "--plan")) {
      plan = true;
      a++;
    } else if (argc > a && !strcmp(argv[a], "--g0")) {
      for (int g = 1; g < NG; g++) on[g] = false;
      sel = true;
      a++;
    } else if (argc > a + 1 && !strcmp(argv[a], "--gauges")) {
      for (int g = 0; g < NG; g++) on[g] = false;
      for (const char *p = argv[a + 1]; *p; p++)
        if (*p >= '0' && *p < '0' + NG) on[*p - '0'] = true;
      sel = true;
      a += 2;
    } else break;
  }
  // Denormal doubles only arise in the double-double low parts, far below the precision kept, and
  // are slow: flush them to zero.
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
  const int n = argc > a ? atoi(argv[a]) : 16;
  const double h = argc > a + 1 ? atof(argv[a + 1]) : 0.5;
  const double X = argc > a + 2 ? atof(argv[a + 2]) : 60;
  std::vector<Spec> specs = read_specs(argv[1]);
  FILE *fo = fopen(argv[2], "w");
  if (!fo) {
    fprintf(stderr, "evalsub_d1: cannot write %s\n", argv[2]);
    return 1;
  }
  if (plan) {
    for (const Spec &s : specs) plan_only(s, false, n, fo);
    fclose(fo);
    return 0;
  }
  const Grid<R> gl(n, (R)h, (R)X);
  const Grid<Q> gq(n, (Q)h, (Q)X);
  KTab<R> tl[NG][NK];
  KTab<Q> tq[NG][NK];
  for (int g = 0; g < NG; g++) {
    make_tables(gl, g, tl[g]);
    make_tables(gq, g, tq[g]);
  }
  for (int g = 0; g < NG; g++)
    for (int k = 0; k < NK; k++) {
      const double el = check_reflection(gl, tl[g][k]), eq = check_reflection(gq, tq[g][k]);
      if (el > 1e-15 || eq > 1e-30) {
        fprintf(stderr, "evalsub_d1: reflection of kernel %d in gauge %d off by %.1e, %.1e\n", k, g,
          el, eq);
        return 1;
      }
    }
  const Grid<DD> gd(gq, true);
  KTab<DD> td[NG][NK];
  if (dd)
    for (int g = 0; g < NG; g++) round_tables(tq[g], td[g]);
  fprintf(fo, "# evalsub_d1: n %d, h %.4f, X %.1f, %d nodes; %s\n", n, (double)gl.h, X, gl.M,
    dd ? "all in double-double"
      : quad ? "all in __float128" : "subG0 in __float128, the rest in long double");
  for (const Spec &s : specs) {
    Q v[NG] = {0, 0, 0, 0};
    Stats st = {0, 0, 0, 0, 0, 0};
    const auto t0 = Clock::now();
    const clock_t c0 = clock();
    if (dd) {
      const DD z = s.sub ? integrate(s, gd, td[0], true, st) : DD(0);
      for (int g = 0; g < NG; g++)
        if (on[g]) v[g] = q_of(integrate(s, gd, td[g], false, st) - z);
    } else if (s.sub) {
      const Q z = integrate(s, gq, tq[0], true, st);
      for (int g = 0; g < NG; g++)
        if (on[g]) v[g] = integrate(s, gq, tq[g], false, st) - z;
    } else if (quad) {
      for (int g = 0; g < NG; g++)
        if (on[g]) v[g] = integrate(s, gq, tq[g], false, st);
    } else {
      for (int g = 0; g < NG; g++)
        if (on[g]) v[g] = (Q)integrate(s, gl, tl[g], false, st);
    }
    fprintf(fo, "%d", s.id);
    for (int g = 0; g < NG; g++)
      fprintf(fo, " %s", on[g] ? qstr(v[g]).c_str() : (sel ? "nan" : "0"));
    fprintf(fo, "\n");
    fflush(fo);
    const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
    fprintf(stderr, "time %d %.3f wall %.3f core %d edges %d states %zu dimmax %d bytes %.0f\n",
      s.id, (double)(clock() - c0) / CLOCKS_PER_SEC, wall, st.nv, st.ne, st.states, st.dimmax,
      st.bytes);
  }
  fclose(fo);
  return 0;
}

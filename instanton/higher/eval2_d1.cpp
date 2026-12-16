/*
    eval2_d1.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The exact evaluator of the d = 1 instanton integrals of the expansion
    to O(t^3): every integral of the term lists, with the closed-form
    Poeschl-Teller propagators written as semi-separable kernels, as a sum
    over the orderings of its points of chained cumulative integrals
    (composite Gauss-Legendre panels), in long double (the subtracted
    perturbative-vacuum terms in __float128), in four gauges.

      eval2_d1 SPECS OUT [--quad] [--g0] [--gauges i,j,..] [n h X]
    computes the integrals of SPECS (export3.py's specs.txt format) in the
    gauges asked (default all four; the others are written as nan) on
    panels of n nodes and width at most h on [-X, X] (default 16 0.5 60);
    the time of every integral goes to stderr.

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

/* The method.  Instanton Phi = sqrt2 sech x; closed-form Poeschl-Teller Green functions (as
   ../exact/integrals_d1.cpp), for x < y written as semi-separable kernels
     K(x, y) = sum_k p_k(x) q_k(y):
     GL(x,y) = -e^-(y-x) [P'Q + PQ' - (y-x+1/3) PQ]/12, P = 3a(a-1), P' = 2-3a, Q = 3b(b+1), Q' = 2+3b,
               a = tanh x, b = tanh y:  p1 = e^x (P' + x P), q1 = -e^-y Q/12; p2 = e^x P,
               q2 = -e^-y (Q' - (y+1/3) Q)/12;  L = GL + s_t Phi'(x) Phi'(y) (rank 3 if s_t != 0)
     GT(x,y) = [e^x sech y + e^-y sech x - (y-x+1) sech x sech y]/4:  p1 = e^x + x sech x, q1 = sech y/4;
               p2 = sech x, q2 = (e^-y - (y+1) sech y)/4 + 2 s_r sech y   (L_T = GT + s_r Phi Phi)
     G0(x,y) = e^x e^-y/2;  (x-y)^2 = x^2 1 - 2x y + 1 y^2.
   The leaves (points with one propagator and no (x - y)^2 weight) are integrated first,
   recursively, into functions of their neighbours.  An integral over the n remaining points is the
   sum over the n! orderings of its points (any n), of which half are computed: the integrand is
   even under x -> -x for all the points at once, and an odd one integrates to zero.  In each
   ordering x_s1 < ... < x_sn every kernel factorises and the integrand is smooth (analytic), and
   the simplex integral is a chain of cumulative integrals: a tensor contraction along the line,
   whose state is a function of the position with one index per 'open' edge (an edge with one end
   already integrated).  Cumulative integrals:
   composite Gauss-Legendre panels (n nodes, width <= h) with the exact polynomial integration
   matrix of each panel.  Domain [-X, X].  The subG0 integrals (prod L - prod G0, weight-1 vertices
   only) are the difference of the two box integrals, both extensive (~X, ~X^3 with an (x-y)^2
   weight): they are computed in __float128 (kernels included), the others in long double (or
   everything in __float128 with --quad).
   SPECS: lines "id n w_0 .. w_n-1 ne (i j T)^ne nr (i j)^nr sub" (export3.py's specs.txt).  OUT:
   a header line, then lines "id v_0 v_1 v_2 v_3", the values in the four gauges 0 delta-delta
   (s_t = 0, s_r = 0), 1 gaussian-delta (9/16, 0), 2 delta-gaussian1 (0, 1/16), 3
   gaussian2-gaussian2 (9/64, 1/64); those not asked (--g0: gauge 0 only; --gauges) are written
   as nan.  The time of every spec goes to stderr as 'time id seconds'. */

#include <quadmath.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

typedef long double R;
typedef __float128 Q;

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

static const int NG = 4;
static const int ST_NUM[NG] = {0, 9, 0, 9}, ST_DEN[NG] = {1, 16, 1, 64};
static const int SR_NUM[NG] = {0, 0, 1, 1}, SR_DEN[NG] = {1, 1, 16, 64};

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
    // one more Newton step for the derivative at the converged root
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

template <typename T> struct Grid {
  int n, np, M;
  T h, X;
  std::vector<T> x, w, C; // nodes, weights, n x n cumulative matrix of one panel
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
    // C[i][j] = int_{-1}^{t_i} l_j(t) dt * h/2, l_j the Lagrange basis on the nodes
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
  // out = backward cumulative integral to X of G (dim 1)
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
  // out = cumulative integral from -X of G (M x dim, row-major)
  void cumulative(const std::vector<T> &G, int dim, std::vector<T> &out) const {
    out.assign((size_t)M * dim, 0);
    std::vector<T> base(dim, 0);
    for (int p = 0; p < np; p++) {
      const int o = p * n;
      for (int i = 0; i < n; i++) {
        T *dst = &out[(size_t)(o + i) * dim];
        for (int c = 0; c < dim; c++) dst[c] = base[c];
        for (int j = 0; j < n; j++) {
          const T cij = C[i * n + j];
          const T *src = &G[(size_t)(o + j) * dim];
          for (int c = 0; c < dim; c++) dst[c] += cij * src[c];
        }
      }
      for (int j = 0; j < n; j++) {
        const T wj = w[o + j];
        const T *src = &G[(size_t)(o + j) * dim];
        for (int c = 0; c < dim; c++) base[c] += wj * src[c];
      }
    }
  }
};

// kernel tables on a grid: p[node*r + k], q[node*r + k], d[node] = K(x, x)
template <typename T> struct KTab {
  int r;
  std::vector<T> p, q, d;
};

enum { KL = 0, KLT = 1, KG0 = 2, KR2 = 3, NK = 4 };

template <typename T> static void make_tables(const Grid<T> &g, int gauge, KTab<T> kt[NK]) {
  const int M = g.M;
  const T st = (T)ST_NUM[gauge] / ST_DEN[gauge], sr = (T)SR_NUM[gauge] / SR_DEN[gauge];
  const T S2 = s2<T>();
  kt[KL].r = ST_NUM[gauge] != 0 ? 3 : 2;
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
      const int r = K.r;
      K.p[j * r + 0] = ex * (Pk + x * P);
      K.q[j * r + 0] = -emx * Qq / 12;
      K.p[j * r + 1] = ex * P;
      K.q[j * r + 1] = -emx * (Qk - (x + (T)1 / 3) * Qq) / 12;
      if (r == 3) {
        K.p[j * r + 2] = dphi;
        K.q[j * r + 2] = st * dphi;
      }
      K.d[j] = -(Pk * Qq + P * Qk - P * Qq / 3) / 12 + st * dphi * dphi;
    }
    {
      KTab<T> &K = kt[KLT];
      K.p[j * 2 + 0] = ex + x * sh;
      K.q[j * 2 + 0] = sh / 4;
      K.p[j * 2 + 1] = sh;
      K.q[j * 2 + 1] = (emx - (x + 1) * sh) / 4 + 2 * sr * sh;
      K.d[j] = (2 - sh * sh) / 4 + 2 * sr * sh * sh; // (e^x sech x + e^-x sech x - sech^2 x)/4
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
}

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
  fprintf(stderr, "eval2_d1: unknown factor %s\n", f.c_str());
  exit(1);
}

template <typename T> static T weight(const std::string &w, T x) {
  T v = 1;
  std::stringstream ss(w);
  std::string f;
  while (std::getline(ss, f, '*')) v *= factor(f, x);
  return v;
}

struct Edge {
  int a, b, t;
};
struct Spec {
  int id, n;
  std::vector<std::string> w;
  std::vector<Edge> e; // includes the r2 weights as type KR2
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

// the integral of a spec on grid g with the kernel tables kt; g0: replace L, LT by G0. The leaves
// (points with one propagator and no r2 weight) are integrated first, recursively, into functions
// of their neighbours: f(y) = sum_k [q_k(y) int_{-X}^y p_k W + p_k(y) int_y^X q_k W];
// the remaining points by the sum over their orderings, of which only half are computed (the
// integrand is even under x -> -x for all points at once; an odd one integrates to zero).
template <typename T> static T integrate(const Spec &s, const Grid<T> &g, const KTab<T> kt[NK], bool g0) {
  const int M = g.M;
  if (parity(s)) return 0;
  std::vector<std::vector<T>> wv(s.n, std::vector<T>(M));
  for (int v = 0; v < s.n; v++)
    for (int j = 0; j < M; j++) wv[v][j] = weight(s.w[v], g.x[j]);
  struct E {
    int a, b, t;
  };
  std::vector<E> es;
  for (const Edge &e : s.e) {
    int t = e.t;
    if (g0 && (t == KL || t == KLT)) t = KG0;
    if (e.a == e.b) {
      for (int j = 0; j < M; j++) wv[e.a][j] *= kt[t].d[j];
    } else es.push_back({e.a, e.b, t});
  }
  std::vector<char> alive(s.n, 1);
  int nalive = s.n;
  std::vector<T> G1, Fw, Bw;
  for (;;) {
    if (nalive <= 1) break;
    int leaf = -1, edge = -1;
    for (int v = 0; v < s.n && leaf < 0; v++) {
      if (!alive[v]) continue;
      int deg = 0, last = -1;
      bool r2 = false;
      for (size_t k = 0; k < es.size(); k++)
        if (es[k].a == v || es[k].b == v) {
          deg++;
          last = k;
          if (es[k].t == KR2) r2 = true;
        }
      if (deg == 1 && !r2) {
        leaf = v;
        edge = last;
      }
    }
    if (leaf < 0) break;
    const E e = es[edge];
    const int u = e.a == leaf ? e.b : e.a;
    const KTab<T> &K = kt[e.t];
    std::vector<T> f(M, 0);
    G1.assign(M, 0);
    for (int k = 0; k < K.r; k++) {
      for (int j = 0; j < M; j++) G1[j] = K.p[(size_t)j * K.r + k] * wv[leaf][j];
      g.cumulative(G1, 1, Fw);
      for (int j = 0; j < M; j++) G1[j] = K.q[(size_t)j * K.r + k] * wv[leaf][j];
      g.cumulative_back(G1, Bw);
      for (int j = 0; j < M; j++)
        f[j] += K.q[(size_t)j * K.r + k] * Fw[j] + K.p[(size_t)j * K.r + k] * Bw[j];
    }
    for (int j = 0; j < M; j++) wv[u][j] *= f[j];
    es.erase(es.begin() + edge);
    alive[leaf] = 0;
    nalive--;
  }
  // compact
  std::vector<int> lab(s.n, -1);
  int n = 0;
  for (int v = 0; v < s.n; v++)
    if (alive[v]) lab[v] = n++;
  std::vector<std::vector<T>> w2(n);
  for (int v = 0; v < s.n; v++)
    if (alive[v]) w2[lab[v]] = wv[v];
  std::vector<Edge> ed;
  for (const E &e : es) ed.push_back({lab[e.a], lab[e.b], e.t});
  std::vector<int> et(ed.size());
  for (size_t k = 0; k < ed.size(); k++) et[k] = ed[k].t;
  std::vector<int> perm(n), pos(n);
  for (int v = 0; v < n; v++) perm[v] = v;
  T total = 0;
  std::vector<T> F, G;
  do {
    if (n >= 2 && perm[0] > perm[n - 1]) continue;
    for (int m = 0; m < n; m++) pos[perm[m]] = m;
    std::vector<int> open;
    F.assign(M, 1);
    int dimOld = 1;
    for (int m = 0; m < n; m++) {
      const int v = perm[m];
      std::vector<int> closing, persisting, opening;
      for (int e : open) {
        if (ed[e].a == v || ed[e].b == v) closing.push_back(e);
        else persisting.push_back(e);
      }
      for (size_t e = 0; e < ed.size(); e++) {
        const Edge &Ee = ed[e];
        if (Ee.a == v || Ee.b == v) {
          const int u = Ee.a == v ? Ee.b : Ee.a;
          if (pos[u] > m) opening.push_back(e);
        }
      }
      const int no = open.size();
      std::vector<int> rk(no);
      for (int k = 0; k < no; k++) rk[k] = kt[et[open[k]]].r;
      std::vector<int> fpi(dimOld), fc(dimOld);
      std::vector<char> isc(no);
      for (int k = 0; k < no; k++)
        isc[k] = std::find(closing.begin(), closing.end(), open[k]) != closing.end();
      int dimP = 1, dimC = 1, dimO = 1;
      for (int e : persisting) dimP *= kt[et[e]].r;
      for (int e : closing) dimC *= kt[et[e]].r;
      for (int e : opening) dimO *= kt[et[e]].r;
      for (int f = 0; f < dimOld; f++) {
        std::vector<int> kk(no);
        int rem = f;
        for (int k = no - 1; k >= 0; k--) {
          kk[k] = rem % rk[k];
          rem /= rk[k];
        }
        int pi = 0, c = 0;
        for (int k = 0; k < no; k++) {
          if (isc[k]) c = c * rk[k] + kk[k];
          else pi = pi * rk[k] + kk[k];
        }
        fpi[f] = pi;
        fc[f] = c;
      }
      const int dimNew = dimP * dimO;
      G.assign((size_t)M * dimNew, 0);
      std::vector<T> Qc(dimC), Po(dimO), sp(dimP);
      for (int j = 0; j < M; j++) {
        const T wj = w2[v][j];
        for (int c = 0; c < dimC; c++) {
          int rem = c;
          T pr = 1;
          for (int k = (int)closing.size() - 1; k >= 0; k--) {
            const KTab<T> &K = kt[et[closing[k]]];
            pr *= K.q[(size_t)j * K.r + rem % K.r];
            rem /= K.r;
          }
          Qc[c] = pr;
        }
        for (int o = 0; o < dimO; o++) {
          int rem = o;
          T pr = 1;
          for (int k = (int)opening.size() - 1; k >= 0; k--) {
            const KTab<T> &K = kt[et[opening[k]]];
            pr *= K.p[(size_t)j * K.r + rem % K.r];
            rem /= K.r;
          }
          Po[o] = pr;
        }
        std::fill(sp.begin(), sp.end(), (T)0);
        const T *Fj = &F[(size_t)j * dimOld];
        for (int f = 0; f < dimOld; f++) sp[fpi[f]] += Fj[f] * Qc[fc[f]];
        T *Gj = &G[(size_t)j * dimNew];
        for (int pi = 0; pi < dimP; pi++) {
          const T a = wj * sp[pi];
          for (int o = 0; o < dimO; o++) Gj[pi * dimO + o] = a * Po[o];
        }
      }
      if (m == n - 1) {
        if (dimNew != 1) {
          fprintf(stderr, "eval2_d1: open edges at the end (spec %d)\n", s.id);
          exit(1);
        }
        T t = 0;
        for (int j = 0; j < M; j++) t += g.w[j] * G[j];
        total += n >= 2 ? 2 * t : t;
      } else {
        g.cumulative(G, dimNew, F);
        open = persisting;
        open.insert(open.end(), opening.begin(), opening.end());
        dimOld = dimNew;
      }
    }
  } while (std::next_permutation(perm.begin(), perm.end()));
  return total;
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
        fprintf(stderr, "eval2_d1: bad edge type %s\n", t.c_str());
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
      fprintf(stderr, "eval2_d1: bad line %s\n", line.c_str());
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
    fprintf(stderr, "usage: eval2_d1 SPECS OUT [--quad] [--g0] [--gauges i,j,..] [n h X]\n");
    return 1;
  }
  int a = 3;
  bool quad = false;
  bool on[NG] = {true, true, true, true}; // --g0: the delta-delta gauge only; --gauges: a list
  bool sel = false;
  for (;;) {
    if (argc > a && !strcmp(argv[a], "--quad")) {
      quad = true;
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
  const int n = argc > a ? atoi(argv[a]) : 16;
  const double h = argc > a + 1 ? atof(argv[a + 1]) : 0.5;
  const double X = argc > a + 2 ? atof(argv[a + 2]) : 60;
  std::vector<Spec> specs = read_specs(argv[1]);
  const Grid<R> gl(n, (R)h, (R)X);
  const Grid<Q> gq(n, (Q)h, (Q)X);
  KTab<R> tl[NG][NK];
  KTab<Q> tq[NG][NK];
  for (int g = 0; g < NG; g++) {
    make_tables(gl, g, tl[g]);
    make_tables(gq, g, tq[g]);
  }
  FILE *fo = fopen(argv[2], "w");
  fprintf(fo, "# eval2_d1: n %d, h %.4f, X %.1f, %d nodes; %s\n", n, (double)gl.h, X, gl.M,
    quad ? "all in __float128" : "subG0 in __float128, the rest in long double");
  for (const Spec &s : specs) {
    Q v[NG] = {0, 0, 0, 0};
    const clock_t t0 = clock();
    if (s.sub) {
      const Q z = integrate(s, gq, tq[0], true);
      for (int g = 0; g < NG; g++)
        if (on[g]) v[g] = integrate(s, gq, tq[g], false) - z;
    } else if (quad) {
      for (int g = 0; g < NG; g++)
        if (on[g]) v[g] = integrate(s, gq, tq[g], false);
    } else {
      for (int g = 0; g < NG; g++)
        if (on[g]) v[g] = (Q)integrate(s, gl, tl[g], false);
    }
    fprintf(fo, "%d", s.id);
    for (int g = 0; g < NG; g++) fprintf(fo, " %s", on[g] ? qstr(v[g]).c_str() : (sel ? "nan" : "0"));
    fprintf(fo, "\n");
    fflush(fo);
    fprintf(stderr, "time %d %.3f\n", s.id, (double)(clock() - t0) / CLOCKS_PER_SEC);
  }
  fclose(fo);
  return 0;
}

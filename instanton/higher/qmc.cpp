/*
    qmc.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The three- and four-point integrals of the vacuum part of the second
    correction d2 in d = 3 (triangles, rings and tetrahedra of the
    propagators L and L_T of the instanton), by randomised rank-1 lattice
    rules with a multi-channel change of variables and VEGAS maps, in both
    translation gauges on the same points; also in d = 1, as a test.  The
    propagators are those of the tropical sampler
    (../tropical/src/kern.hpp, with its table of partial-wave sums,
    ../tropical/build/s3-h025.bin):
      qmc TABLE.bin|closed1 KEY [options]
    prints the estimates of both gauges with the standard errors over the
    random shifts, and the gauge difference with the standard error of its
    own per-shift values.  The options are listed below.
    Build: g++ -O2 -std=c++17 -pthread -I../tropical/src qmc.cpp.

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

/* The method: n-point
   integrals (n <= 4) of products of the propagators L, L_T with background weights, in d = 3 (and,
   as the validation, d = 1), by randomised rank-1 lattice rules with a multi-channel change of
   variables that removes the coincident singularities.
   Integral: I = int d^dx_0 .. d^dx_(n-1) prod_k w_k(x_k) [prod_edges K_e(x_i, x_j) (- prod_edges G0
   if sub)], w_k = Phi^p_k, K_e = L (perp: delta translation gauge; orth: MPR's Gaussian gauge, both
   computed) or L_T (perp, delta rotation gauge).
   Channels: every spanning tree of the skeleton (the distinct point pairs joined by lines), rooted
   at the point ROOT. In channel c the root sits on the z axis at r ~ p_R (density k_R a e^-ar (1 -
   e^-ar)^(k_R-1), k_R = d), and every tree edge (parent -> child) is x_child = x_parent + rho n, n
   uniform on the sphere (d = 1: +-1), rho ~ q_m(rho) = k b_m e^-b_m rho (1 - e^-b_m rho)^(k-1), k =
   d - sigma_m: in full space p_c = p_R/(Omega r^(d-1)) prod q_m/(Omega rho^(d-1)) ~ rho^-sigma_m at
   coincidence (m = the number of lines of the pair; sigma_m chosen so that sum sigma over the tree
   edges inside any cluster of points is at least the degree of divergence-like power of the
   integrand there, so that F/p_mix is bounded). Rotations: the root direction and the azimuth of
   the first edge are fixed (F/p_mix is rotation invariant): 3n - 3 coordinates in d = 3, n in d =
   1.
   Estimator: I = sum_c (1/C) E_c[F/p_mix], p_mix = (1/C) sum_c p_c (every channel's density at the
   same point). Each E_c by a rank-1 Korobov lattice (N prime, generator a chosen by the P_2
   criterion among random candidates), tent-transformed (u -> 1 - |2u - 1|), with S independent
   random shifts; the S estimates of I give the mean and its standard error (both gauges from the
   same points).
   The setting of the stored runs (--forests --aiter 4 --alloc --vbins 30): the channels are all the FORESTS of
   the skeleton (every subset of pairs without cycles, the empty one included): each component's
   root is drawn from a radial core density with a power-law tail (--rpl R0: r = R0
   (u/(1-u))^(1/3)), its other points by hops along the forest edges as above; this covers both the
   bulk of the core (independent points, where L is dominated by its smooth part H) and every
   coincident sub-cluster.  The channel weights are adapted (Kleiss-Pittau, alpha_c <- alpha_c
   sqrt(E_c[(F/p_mix)^2])), the lattice sizes allocated as N_c ~ alpha_c, and each channel gets a
   separable VEGAS map trained on pseudo-random points; the trained maps and weights are then frozen
   and only the randomly shifted lattice points enter the estimate (unbiased).
   usage: qmc TABLE.bin|closed1 KEY [options]
     KEY: n|w_0;..;w_(n-1)|i-jT,..||sub  (w = 1, Phi, Phi2, Phi3, Phi4; T = L
       or LT)
     --n N         lattice points per channel and shift (rounded to a prime; default 65537)
     --s S         random shifts (default 8)
     --root K      root point (default: the first point with a Phi weight)
     --allroots    every tree rooted at every point with a Phi weight
     --aiter K --atrain T --amin A   adapt the channel weights (Kleiss-Pittau, K iterations of T points
                   per channel; floor A/C); --alloc: lattice sizes N_c ~ alpha_c C N (min --nmin, default 1009)
     --tab2 T2     after the training on TABLE, integrate F(T2) - F(TABLE) at the same points (table error)
     --smooth      smooth maps x = s0 u/(1-u) for roots (s0 = --rpl) and hops (s0 = 1/b_m)
     --forests     channels = every forest of the skeleton (components rooted at the core density, the
                   forest edges as hops); --wclass w0,w1,..: the weights of the classes by number of hops
                   (default 1)
     --a A         root decay (default 1.5)
     --bx X        every tree channel also with the edge decays multiplied by X (two scales)
     --rpl R0      root radial density with a power-law tail instead, r = R0 (u/(1-u))^(1/d)
     --b1 B --b2 B --b3 B   edge decays for pairs with 1, 2, 3 lines (default 1, 2, 3)
     --s1 S --s2 S --s3 S   edge exponents sigma (default d = 3: 1.5, 2.5, 2.5; d = 1: 0)
     --seed X      random seed (default 1)
     --threads T   (default 2)
     --kcache F    cache the generators of the lattices in the file F
     --ind W       add the channel of independent points with weight W (the trees share 1 - W; radial
                   scale --aind R0, default 3: r = R0 (u/(1-u))^(1/d))
     --mc          plain pseudo-random points instead of the lattice
     --vbins M --viter I --vtrain T   VEGAS maps per channel: M bins per coordinate (default 50; 1 = none),
                   I training iterations of T pseudo-random points per channel (default 8, 20000) */
#include "kern.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <random>
#include <sstream>
#include <functional>
#include <thread>

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Graph {
  int n = 0;
  bool sub = false;
  std::vector<int> pw; // power of Phi at each point
  std::vector<std::array<int, 3>> e; // i, j, type (0 = L, 1 = LT)
  std::vector<std::array<int, 2>> pr; // skeleton pairs
  std::vector<int> mult, hasL, hasT; // per pair
  std::vector<int> epair; // per edge: its pair
};

static std::vector<std::string> split(const std::string &s, char c) {
  std::vector<std::string> v;
  std::string t;
  std::stringstream ss(s);
  while (std::getline(ss, t, c)) v.push_back(t);
  if (!s.empty() && s.back() == c) v.push_back("");
  return v;
}

static Graph parse(const std::string &key) {
  Graph g;
  std::vector<std::string> f = split(key, '|');
  if (f.size() != 5) {
    fprintf(stderr, "bad key %s\n", key.c_str());
    exit(1);
  }
  g.n = atoi(f[0].c_str());
  for (const std::string &w : split(f[1], ';')) {
    int p = 0;
    for (const std::string &x : split(w, '*')) {
      if (x == "1" || x.empty()) continue;
      if (x == "Phi")
        p += 1;
      else if (x.compare(0, 3, "Phi") == 0 && x.size() > 3 && isdigit(x[3]))
        p += atoi(x.c_str() + 3);
      else {
        fprintf(stderr, "unsupported weight %s\n", x.c_str());
        exit(1);
      }
    }
    g.pw.push_back(p);
  }
  for (const std::string &e : split(f[2], ',')) {
    if (e.empty()) continue;
    int i, j;
    char t[8];
    if (sscanf(e.c_str(), "%d-%d%7s", &i, &j, t) != 3 || i == j) {
      fprintf(stderr, "bad edge %s\n", e.c_str());
      exit(1);
    }
    g.e.push_back({std::min(i, j), std::max(i, j), std::string(t) == "LT" ? 1 : 0});
  }
  if (!f[3].empty()) {
    fprintf(stderr, "r2 weights not supported\n");
    exit(1);
  }
  g.sub = f[4] == "1";
  std::map<std::pair<int, int>, int> pi;
  for (auto &e : g.e) {
    auto k = std::make_pair(e[0], e[1]);
    if (!pi.count(k)) {
      pi[k] = (int)g.pr.size();
      g.pr.push_back({e[0], e[1]});
      g.mult.push_back(0);
      g.hasL.push_back(0);
      g.hasT.push_back(0);
    }
    int p = pi[k];
    g.epair.push_back(p);
    g.mult[p]++;
    (e[2] ? g.hasT : g.hasL)[p] = 1;
  }
  return g;
}

struct Channel {
  int root;
  std::vector<int> child, parent, pair; // BFS order of the tree edges
  bool indep = false; // the points independently around the origin (no tree)
  int scale = 0; // edge decays b_m * bmul[scale]
  double alpha = 1; // channel weight in p_mix
  // Unified form: the points in sampling order; par = -1 for a root (radial core density), else the
  // parent of a hop
  // along the pair pp
  std::vector<int> order, par, pp;
  int nhops = 0;
};

// the unified form of a tree channel / of the independent channel
static void unify(Channel &c, int n) {
  c.order.clear();
  c.par.clear();
  c.pp.clear();
  if (c.indep) {
    for (int i = 0; i < n; ++i) {
      c.order.push_back(i);
      c.par.push_back(-1);
      c.pp.push_back(-1);
    }
    c.nhops = 0;
    return;
  }
  c.order.push_back(c.root);
  c.par.push_back(-1);
  c.pp.push_back(-1);
  for (size_t e = 0; e < c.child.size(); ++e) {
    c.order.push_back(c.child[e]);
    c.par.push_back(c.parent[e]);
    c.pp.push_back(c.pair[e]);
  }
  c.nhops = (int)c.child.size();
}

// Every forest of the skeleton (subsets of pairs without cycles); in each component the root is its
// first point
// with a Phi weight (else its first point), the hops in BFS order
static std::vector<Channel> forests(const Graph &g) {
  std::vector<Channel> out;
  int np = (int)g.pr.size(), n = g.n;
  for (int mask = 0; mask < (1 << np); ++mask) {
    // union-find for cycles
    std::vector<int> uf(n);
    for (int i = 0; i < n; ++i) uf[i] = i;
    std::function<int(int)> find = [&](int x) { return uf[x] == x ? x : uf[x] = find(uf[x]); };
    bool cyc = false;
    for (int p = 0; p < np && !cyc; ++p)
      if (mask >> p & 1) {
        int a = find(g.pr[p][0]), b = find(g.pr[p][1]);
        if (a == b)
          cyc = true;
        else
          uf[a] = b;
      }
    if (cyc) continue;
    Channel c;
    c.root = -1;
    std::vector<int> seen(n, 0);
    for (int start = 0; start < n; ++start) {
      if (seen[start]) continue;
      int comp = find(start), rt = -1;
      for (int i = 0; i < n && rt < 0; ++i)
        if (find(i) == comp && g.pw[i] > 0) rt = i;
      if (rt < 0) rt = start;
      seen[rt] = 1;
      c.order.push_back(rt);
      c.par.push_back(-1);
      c.pp.push_back(-1);
      for (size_t q = c.order.size() - 1; q < c.order.size(); ++q) {
        int v = c.order[q];
        for (int p = 0; p < np; ++p) {
          if (!(mask >> p & 1)) continue;
          int a = g.pr[p][0], b = g.pr[p][1], w = a == v ? b : b == v ? a : -1;
          if (w < 0 || seen[w]) continue;
          seen[w] = 1;
          c.order.push_back(w);
          c.par.push_back(v);
          c.pp.push_back(p);
          c.nhops++;
        }
      }
    }
    out.push_back(c);
  }
  return out;
}

static std::vector<Channel> channels(const Graph &g, int root) {
  std::vector<Channel> out;
  int np = (int)g.pr.size(), n = g.n;
  for (int mask = 0; mask < (1 << np); ++mask) {
    if (__builtin_popcount(mask) != n - 1) continue;
    // connected?
    std::vector<int> seen(n, 0);
    Channel c;
    c.root = root;
    seen[root] = 1;
    std::vector<int> queue = {root};
    for (size_t q = 0; q < queue.size(); ++q) {
      int v = queue[q];
      for (int p = 0; p < np; ++p) {
        if (!(mask >> p & 1)) continue;
        int a = g.pr[p][0], b = g.pr[p][1], w = a == v ? b : b == v ? a : -1;
        if (w < 0 || seen[w]) continue;
        seen[w] = 1;
        queue.push_back(w);
        c.child.push_back(w);
        c.parent.push_back(v);
        c.pair.push_back(p);
      }
    }
    if ((int)queue.size() == n) out.push_back(c);
  }
  return out;
}

struct Params {
  int d = 3;
  double a = 1.5, b[4] = {0, 1, 2, 3}, sig[4] = {0, 1.5, 2.5, 2.5}, aind = 3, rpl = 0,
    bmul[2] = {1, 1};
  bool smooth = false;
};

// Density factor q/(Omega rho^(d-1)) and the inverse map u -> rho of the family k b e^-b rho (1 -
// e^-b rho)^(k-1).
// x^k for the exponents used here.
static inline double powk(double x, double k) {
  if (k == 1) return x;
  if (k == 0) return 1;
  if (k == 2) return x * x;
  if (k == 0.5) return std::sqrt(x);
  if (k == -0.5) return 1 / std::sqrt(x);
  if (k == 1.5) return x * std::sqrt(x);
  if (k == 3) return x * x * x;
  return std::pow(x, k);
}
static inline double qdens(double rho, double k, double b, int d) {
  double om = d == 3 ? 4 * M_PI : 2.;
  double e = std::exp(-b * rho), x = -std::expm1(-b * rho);
  double v = k * b * e * powk(x, k - 1);
  return d == 3 ? v / (om * rho * rho) : v / om;
}
// the same with e1 = e^-rho, x1 = 1 - e^-rho given (integer b: no transcendental functions)
static inline double qdens1(double rho, double e1, double x1, double k, double b, int d) {
  double e, x;
  int ib = (int)b;
  if (ib == b && ib >= 1 && ib <= 4) {
    e = e1;
    double sum = 1, p = 1;
    for (int j = 1; j < ib; ++j) {
      e *= e1;
      p *= e1;
      sum += p;
    }
    x = x1 * sum;
  } else {
    e = std::exp(-b * rho);
    x = -std::expm1(-b * rho);
  }
  double om = d == 3 ? 4 * M_PI : 2.;
  double v = k * b * e * powk(x, k - 1);
  return d == 3 ? v / (om * rho * rho) : v / om;
}
static inline double qinv(double u, double k, double b) {
  u = std::min(u, 1 - 1e-16);
  double v = k == 1 ? u : k == 0.5 ? u * u : k == 3 ? std::cbrt(u) : k == 1.5 ? std::cbrt(u * u)
      : std::pow(u, 1 / k);
  return -std::log1p(-v) / b;
}

// Radial density with a power-law tail for the independent channel: r = r0 (u/(1-u))^(1/d),
// full-space density
// d/(Omega r0^d (1 + (r/r0)^d)^2) (F/p stays bounded however the cluster moves away)
static inline double rinv_pl(double u, double r0, int d) {
  u = std::min(u, 1 - 1e-16);
  double t = u / (1 - u);
  return r0 * (d == 3 ? std::cbrt(t) : t);
}
static inline double rdens_pl(double r, double r0, int d) {
  double om = d == 3 ? 4 * M_PI : 2., t = r / r0, td = d == 3 ? t * t * t : t;
  return d / (om * (d == 3 ? r0 * r0 * r0 : r0) * (1 + td) * (1 + td));
}

// Smooth map x = s0 u/(1 - u) (linear at u = 0, power-law tail): full-space density s0/((s0 +
// x)^2 Omega x^(d-1))
static inline double sinv(double u, double s0) {
  u = std::min(u, 1 - 1e-16);
  return s0 * u / (1 - u);
}
static inline double sdens(double x, double s0, int d) {
  double om = d == 3 ? 4 * M_PI : 2., v = s0 / ((s0 + x) * (s0 + x));
  return d == 3 ? v / (om * x * x) : v / om;
}

// primes and the Korobov generator
static bool isprime(uint64_t n) {
  if (n < 2) return false;
  for (uint64_t p = 2; p * p <= n; ++p)
    if (n % p == 0) return false;
  return true;
}

static double p2crit(uint64_t N, uint64_t a, int dim, double gam) {
  std::vector<uint64_t> z(dim);
  z[0] = 1;
  for (int j = 1; j < dim; ++j) z[j] = (z[j - 1] * a) % N;
  long double s = 0;
  for (uint64_t k = 0; k < N; ++k) {
    double p = 1;
    for (int j = 0; j < dim; ++j) {
      double x = (double)((k * z[j]) % N) / N;
      p *= 1 + gam * 2 * M_PI * M_PI * (x * x - x + 1. / 6);
    }
    s += p;
  }
  return (double)(s / N) - 1;
}

// --kcache FILE: the cache of the generators of the lattices.
static const char *g_kcache = nullptr;

static uint64_t korobov(uint64_t N, int dim, int ncand, int nth) {
  // Cached in the file of --kcache, if given (the search is deterministic: the cache saves time).
  const char *fn = g_kcache;
  FILE *f = fn ? fopen(fn, "r") : nullptr;
  if (f) {
    unsigned long long n0, a0;
    int d0, c0;
    while (fscanf(f, "%llu %d %d %llu", &n0, &d0, &c0, &a0) == 4)
      if (n0 == N && d0 == dim && c0 >= ncand) {
        fclose(f);
        return a0;
      }
    fclose(f);
  }
  std::mt19937_64 rng(N * 31 + dim);
  std::vector<uint64_t> cand;
  while ((int)cand.size() < ncand) {
    uint64_t a = 2 + rng() % (N - 3);
    cand.push_back(a);
  }
  std::vector<double> crit(ncand);
  auto work = [&](int t) {
    for (int c = t; c < ncand; c += nth) crit[c] = p2crit(N, cand[c], dim, 0.5);
  };
  std::vector<std::thread> th;
  for (int t = 1; t < nth; ++t) th.emplace_back(work, t);
  work(0);
  for (auto &x : th) x.join();
  int best = 0;
  for (int c = 1; c < ncand; ++c)
    if (crit[c] < crit[best]) best = c;
  f = fn ? fopen(fn, "a") : nullptr;
  if (f) {
    fprintf(f, "%llu %d %d %llu %.6e\n", (unsigned long long)N, dim, ncand,
      (unsigned long long)cand[best], crit[best]);
    fclose(f);
  }
  return cand[best];
}

struct Eval {
  const Kern *K;
  const Graph *g;
  const std::vector<Channel> *ch;
  Params P;
  int dim;
  int rootset[4], nscale = 1;
  const Kern *K2 = nullptr;
  bool diff = false;
  double dump = 0;
  // F/p_mix in both gauges at the point u of channel c
  void operator()(int c, const double *u, double &vdd, double &vgd, double &vabs) const {
    const Graph &G = *g;
    const Channel &C = (*ch)[c];
    int n = G.n, d = P.d;
    double x[4][3] = {{0}};
    double kr = d;
    for (size_t k = 0; k < C.order.size(); ++k) {
      int v = C.order[k], pa = C.par[k];
      const double *uk = u + (k == 0 ? 0 : d == 3 ? (k == 1 ? 1 : 3 * k - 3) : k);
      if (d == 3) {
        double len;
        if (pa < 0)
          len = P.smooth ? sinv(uk[0], P.rpl) : P.rpl > 0 ? rinv_pl(uk[0], P.rpl, d)
              : qinv(uk[0], kr, P.a);
        else {
          int m = std::min(G.mult[C.pp[k]], 3);
          len = P.smooth ? sinv(uk[0], 1 / (P.b[m] * P.bmul[C.scale]))
                         : qinv(uk[0], d - P.sig[m], P.b[m] * P.bmul[C.scale]);
        }
        double ct = k == 0 ? 1 : 2 * uk[1] - 1, st = std::sqrt(std::max(0., 1 - ct * ct));
        double ph = k <= 1 ? 0 : 2 * M_PI * uk[2];
        double o0 = pa < 0 ? 0 : x[pa][0], o1 = pa < 0 ? 0 : x[pa][1], o2 = pa < 0 ? 0 : x[pa][2];
        x[v][0] = o0 + len * st * std::cos(ph);
        x[v][1] = o1 + len * st * std::sin(ph);
        x[v][2] = o2 + len * ct;
      } else {
        double w = uk[0], sg = 1;
        if (k > 0) {
          sg = w < 0.5 ? -1 : 1;
          w = w < 0.5 ? 2 * w : 2 * w - 1;
        }
        double len;
        if (pa < 0)
          len = P.smooth ? sinv(w, P.rpl) : P.rpl > 0 ? rinv_pl(w, P.rpl, d) : qinv(w, kr, P.a);
        else {
          int m = std::min(G.mult[C.pp[k]], 3);
          len = P.smooth ? sinv(w, 1 / (P.b[m] * P.bmul[C.scale]))
              : qinv(w, d - P.sig[m], P.b[m] * P.bmul[C.scale]);
        }
        x[v][0] = (pa < 0 ? 0 : x[pa][0]) + sg * len;
      }
    }
    // points
    double r[4], f[4], fp[4];
    for (int i = 0; i < n; ++i) {
      r[i] = std::sqrt(x[i][0] * x[i][0] + x[i][1] * x[i][1] + x[i][2] * x[i][2]);
      K->phi(r[i], f[i], fp[i]);
    }
    double w = 1;
    for (int i = 0; i < n; ++i)
      for (int p = 0; p < G.pw[i]; ++p) w *= f[i];
    // pairs
    int np = (int)G.pr.size();
    double rho[6], e1[6], x1[6];
    auto prod = [&](const Kern *KK, double &Fd, double &Fg) {
      double lp[6], lo[6], lt[6], g0[6];
      for (int p = 0; p < np; ++p) {
        int i = G.pr[p][0], j = G.pr[p][1];
        double dx = x[i][0] - x[j][0], dy = x[i][1] - x[j][1], dz = x[i][2] - x[j][2];
        rho[p] = std::sqrt(dx * dx + dy * dy + dz * dz);
        e1[p] = std::exp(-rho[p]);
        x1[p] = rho[p] < 0.1 ? -std::expm1(-rho[p]) : 1 - e1[p];
        if (d == 3) {
          double cx = x[i][1] * x[j][2] - x[i][2] * x[j][1],
            cy = x[i][2] * x[j][0] - x[i][0] * x[j][2], cz = x[i][0] * x[j][1] - x[i][1] * x[j][0];
          double dot = x[i][0] * x[j][0] + x[i][1] * x[j][1] + x[i][2] * x[j][2];
          double z = 1, th = 0;
          if (r[i] > 0 && r[j] > 0) {
            z = dot / (r[i] * r[j]);
            if (KK->tl.svar) {
              double ai = 1 / r[i], aj = 1 / r[j], ux = x[i][0] * ai - x[j][0] * aj,
                     uy = x[i][1] * ai - x[j][1] * aj, uz = x[i][2] * ai - x[j][2] * aj;
              th = std::min(1., 0.5 * std::sqrt(ux * ux + uy * uy + uz * uz));
            } else
              th = std::atan2(std::sqrt(cx * cx + cy * cy + cz * cz), dot);
          }
          if (!KK->closed)
            KK->pair(r[i], f[i], fp[i], r[j], f[j], fp[j], rho[p], th, z, e1[p], G.hasL[p],
              G.hasT[p], lp[p], lo[p], lt[p]);
          g0[p] = e1[p] / (4 * M_PI * rho[p]);
        } else {
          double th = x[i][0] * x[j][0] < 0 ? M_PI : 0;
          if (G.hasL[p])
            KK->kl(r[i], f[i], fp[i], r[j], f[j], fp[j], rho[p], th, x[i][0], x[j][0], lp[p],
              lo[p]);
          if (G.hasT[p]) lt[p] = KK->kt(r[i], f[i], r[j], f[j], rho[p], th, x[i][0], x[j][0]);
          g0[p] = KK->g0(rho[p]);
        }
      }
      Fd = w;
      Fg = w;
      double F0 = w;
      for (size_t e = 0; e < G.e.size(); ++e) {
        int p = G.epair[e];
        if (G.e[e][2]) {
          Fd *= lt[p];
          Fg *= lt[p];
        } else {
          Fd *= lp[p];
          Fg *= lo[p];
        }
        F0 *= g0[p];
      }
      if (G.sub) {
        Fd -= F0;
        Fg -= F0;
      }
    };
    double Fd, Fg;
    prod(K, Fd, Fg);
    // mixture density
    double qp[2][6];
    for (int sc = 0; sc < nscale; ++sc)
      for (int p = 0; p < np; ++p) {
        int m = std::min(G.mult[p], 3);
        qp[sc][p] = P.smooth ? sdens(rho[p], 1 / (P.b[m] * P.bmul[sc]), d)
                             : qdens1(rho[p], e1[p], x1[p], d - P.sig[m], P.b[m] * P.bmul[sc], d);
      }
    double pm = 0, qr[4];
    for (int i = 0; i < n; ++i)
      qr[i] = P.smooth ? sdens(r[i], P.rpl, d) : P.rpl > 0 ? rdens_pl(r[i], P.rpl, d)
          : qdens(r[i], kr, P.a, d);
    for (const Channel &D : *ch) {
      double v = 1;
      for (size_t k = 0; k < D.order.size(); ++k)
        v *= D.par[k] < 0 ? qr[D.order[k]] : qp[D.scale][D.pp[k]];
      pm += D.alpha * v;
    }
    vdd = Fd / pm;
    vgd = Fg / pm;
    vabs = std::fabs(Fd) / pm;
    // The change with the second table at the same point.
    if (diff && K2) {
      double F2d, F2g;
      prod(K2, F2d, F2g);
      vdd = (F2d - Fd) / pm;
      vgd = (F2g - Fg) / pm;
    }
    if (!std::isfinite(vdd) || !std::isfinite(vgd)) {
      // only at (numerically) coincident points (a hop length underflowing to 0: inf/inf) or
      // underflowing densities, where F/p_mix -> 0 or stays bounded on a set of measure zero: the
      // sample counts as 0
      vdd = vgd = vabs = 0;
      static int nbad = 0;
      if (nbad++ < 5) {
        fprintf(stderr, "nonfinite ch %d Fd %.3e Fg %.3e pm %.3e w %.3e r", c, Fd, Fg, pm, w);
        for (int i = 0; i < n; ++i) fprintf(stderr, " %.6g", r[i]);
        fprintf(stderr, " rho");
        for (int p = 0; p < np; ++p) fprintf(stderr, " %.6g", rho[p]);
        fprintf(stderr, " u");
        for (int j = 0; j < dim; ++j) fprintf(stderr, " %.3g", u[j]);
        fprintf(stderr, "\n");
      }
    }
    if (dump > 0 && vabs > dump) {
      fprintf(stderr, "big %.3e ch %d F %.3e pm %.3e r", vabs, c, Fd, pm);
      for (int i = 0; i < n; ++i) fprintf(stderr, " %.3f", r[i]);
      fprintf(stderr, " rho");
      for (int p = 0; p < np; ++p) fprintf(stderr, " %.3f", rho[p]);
      fprintf(stderr, "\n");
    }
  }
};

// VEGAS map: per dimension, M bins of the unit interval; u -> y piecewise linear, Jacobian prod_j M
// (y_(i+1) - y_i)
struct VMap {
  int dim = 0, M = 1;
  std::vector<double> y;
  void init(int d, int m) {
    dim = d;
    M = std::max(1, m);
    y.resize((size_t)d * (M + 1));
    for (int j = 0; j < d; ++j)
      for (int i = 0; i <= M; ++i) y[(size_t)j * (M + 1) + i] = (double)i / M;
  }
  double apply(double *u, int *bins) const {
    double J = 1;
    for (int j = 0; j < dim; ++j) {
      double t = u[j] * M;
      int i = std::min((int)t, M - 1);
      const double *e = &y[(size_t)j * (M + 1) + i];
      u[j] = std::max(e[0] + (t - i) * (e[1] - e[0]), 1e-300);
      J *= M * (e[1] - e[0]);
      bins[j] = i;
    }
    return J;
  }
  // Lepage's refinement from the per-bin sums d of (f J)^2
  void refine(const std::vector<double> &d, double alpha) {
    if (M < 2) return;
    for (int j = 0; j < dim; ++j) {
      std::vector<double> s(M), w(M);
      const double *dj = &d[(size_t)j * M];
      for (int i = 0; i < M; ++i) {
        double a = i > 0 ? dj[i - 1] : dj[i], b = i < M - 1 ? dj[i + 1] : dj[i];
        s[i] = (a + 2 * dj[i] + b) / 4;
      }
      double tot = 0;
      for (int i = 0; i < M; ++i) tot += s[i];
      if (!(tot > 0)) continue;
      double wt = 0;
      for (int i = 0; i < M; ++i) {
        double x = s[i] / tot;
        w[i] = x > 0 ? (x < 1 ? std::pow((x - 1) / std::log(x), alpha) : 1) : 0;
        w[i] = std::max(w[i], 1e-30);
        wt += w[i];
      }
      std::vector<double> ny(M + 1);
      double *yj = &y[(size_t)j * (M + 1)];
      ny[0] = 0;
      ny[M] = 1;
      double per = wt / M, accw = 0;
      int i = 0;
      for (int k = 1; k < M; ++k) {
        double target = k * per;
        while (i < M - 1 && accw + w[i] < target) accw += w[i++];
        double frac = w[i] > 0 ? (target - accw) / w[i] : 0;
        frac = std::max(0., std::min(1., frac));
        ny[k] = yj[i] + frac * (yj[i + 1] - yj[i]);
      }
      for (int k = 0; k <= M; ++k) yj[k] = ny[k];
    }
  }
};

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: qmc TABLE.bin|closed1 KEY [options]\n");
    return 1;
  }
  Kern K;
  std::string tab = argv[1];
  if (tab == "closed1") {
    K.d = 1;
    K.closed = true;
    K.A = 4. / 3;
    K.I2 = 4;
  } else if (!K.load(tab)) {
    fprintf(stderr, "cannot read %s\n", tab.c_str());
    return 1;
  }
  Graph G = parse(argv[2]);
  Params P;
  P.d = K.d;
  if (P.d == 1) P.sig[1] = P.sig[2] = P.sig[3] = 0;
  uint64_t N = 65537;
  int S = 8, root = -1, nth = 2;
  uint64_t seed = 1;
  bool mc = false;
  double dumpv = 0;
  int vbins = 50, viter = 8, vtrain = 20000;
  double wind = 0;
  bool allroots = false, useforests = false;
  std::vector<double> wclass(8, 1.);
  int aiter = 0, atrain = 4000, nmin = 1009;
  bool alloc = false;
  double amin = 0.05;
  std::string tab2;
  for (int a = 3; a < argc; ++a) {
    std::string o = argv[a];
    auto nx = [&]() { return a + 1 < argc ? argv[++a] : (char *)"0"; };
    if (o == "--n")
      N = strtoull(nx(), 0, 10);
    else if (o == "--s")
      S = atoi(nx());
    else if (o == "--root")
      root = atoi(nx());
    else if (o == "--a")
      P.a = atof(nx());
    else if (o == "--allroots")
      allroots = true;
    else if (o == "--smooth")
      P.smooth = true;
    else if (o == "--forests")
      useforests = true;
    else if (o == "--aiter")
      aiter = atoi(nx());
    else if (o == "--atrain")
      atrain = atoi(nx());
    else if (o == "--amin")
      amin = atof(nx());
    else if (o == "--alloc")
      alloc = true;
    else if (o == "--tab2")
      tab2 = nx();
    else if (o == "--nmin")
      nmin = atoi(nx());
    else if (o == "--wclass") {
      std::vector<std::string> w = split(nx(), ',');
      for (size_t k = 0; k < w.size() && k < 8; ++k) wclass[k] = atof(w[k].c_str());
    }
    else if (o == "--bx")
      P.bmul[1] = atof(nx());
    else if (o == "--rpl")
      P.rpl = atof(nx());
    else if (o == "--ind")
      wind = atof(nx());
    else if (o == "--aind")
      P.aind = atof(nx());
    else if (o == "--b1")
      P.b[1] = atof(nx());
    else if (o == "--b2")
      P.b[2] = atof(nx());
    else if (o == "--b3")
      P.b[3] = atof(nx());
    else if (o == "--s1")
      P.sig[1] = atof(nx());
    else if (o == "--s2")
      P.sig[2] = atof(nx());
    else if (o == "--s3")
      P.sig[3] = atof(nx());
    else if (o == "--seed")
      seed = strtoull(nx(), 0, 10);
    else if (o == "--threads")
      nth = atoi(nx());
    else if (o == "--kcache")
      g_kcache = nx();
    else if (o == "--mc")
      mc = true;
    else if (o == "--dump")
      dumpv = atof(nx());
    else if (o == "--vbins")
      vbins = atoi(nx());
    else if (o == "--viter")
      viter = atoi(nx());
    else if (o == "--vtrain")
      vtrain = atoi(nx());
    else {
      fprintf(stderr, "unknown option %s\n", o.c_str());
      return 1;
    }
  }
  if (root < 0)
    for (int i = 0; i < G.n && root < 0; ++i)
      if (G.pw[i] > 0) root = i;
  if (root < 0) root = 0;
  while (!isprime(N)) ++N;
  std::vector<Channel> ch;
  if (allroots) {
    for (int i = 0; i < G.n; ++i)
      if (G.pw[i] > 0)
        for (const Channel &c : channels(G, i)) ch.push_back(c);
  } else
    ch = channels(G, root);
  if (P.bmul[1] != 1) {
    size_t n0 = ch.size();
    for (size_t i = 0; i < n0; ++i) {
      Channel c = ch[i];
      c.scale = 1;
      ch.push_back(c);
    }
  }
  for (Channel &c : ch) c.alpha = (wind > 0 ? 1 - wind : 1.) / ch.size();
  if (wind > 0) {
    Channel c;
    c.root = root;
    c.indep = true;
    c.alpha = wind;
    ch.push_back(c);
  }
  for (Channel &c : ch) unify(c, G.n);
  if (useforests) {
    ch = forests(G);
    if (P.bmul[1] != 1) {
      size_t n0 = ch.size();
      for (size_t i = 0; i < n0; ++i) {
        Channel c = ch[i];
        c.scale = 1;
        ch.push_back(c);
      }
    }
    // class weights by the number of hops
    std::vector<int> cnt(8, 0);
    for (Channel &c : ch) cnt[c.nhops]++;
    double tw = 0;
    for (int k = 0; k < 8; ++k)
      if (cnt[k]) tw += wclass[k];
    for (Channel &c : ch) c.alpha = wclass[c.nhops] / tw / cnt[c.nhops];
  }
  int dim = K.d == 3 ? 3 * G.n - 3 : G.n;
  Eval E{&K, &G, &ch, P, dim, {0, 0, 0, 0}};
  for (const Channel &c : ch)
    if (c.root >= 0) E.rootset[c.root] = 1;
  E.nscale = P.bmul[1] != 1 ? 2 : 1;
  E.dump = 0;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> U(0, 1);
  size_t C = ch.size();
  // Channel weights (Kleiss-Pittau): alpha_c <- alpha_c sqrt(W_c), W_c = E_c[(F/p_mix)^2], plain
  // pseudo-random points
  double ta0 = now();
  for (int it = 0; it < aiter; ++it) {
    std::vector<double> W(C, 0.);
    for (size_t c = 0; c < C; ++c) {
      uint64_t mseed = rng();
      std::vector<double> acc(nth, 0.);
      auto work = [&](int t) {
        std::mt19937_64 r2(mseed + 104729 * t);
        std::uniform_real_distribution<double> U2(0, 1);
        std::vector<double> u(dim);
        double sq = 0;
        for (int k = t; k < atrain; k += nth) {
          for (int j = 0; j < dim; ++j) u[j] = std::max(U2(r2), 1e-300);
          double vd, vg, va;
          E((int)c, u.data(), vd, vg, va);
          sq += 0.5 * (vd * vd + vg * vg);
        }
        acc[t] = sq;
      };
      std::vector<std::thread> th;
      for (int t = 1; t < nth; ++t) th.emplace_back(work, t);
      work(0);
      for (auto &x : th) x.join();
      for (int t = 0; t < nth; ++t) W[c] += acc[t] / atrain;
    }
    double sum = 0;
    for (size_t c = 0; c < C; ++c) {
      ch[c].alpha *= W[c] > 0 ? std::sqrt(W[c]) : 1;
      sum += ch[c].alpha;
    }
    for (size_t c = 0; c < C; ++c) ch[c].alpha = std::max(ch[c].alpha / sum, amin / C);
    sum = 0;
    for (size_t c = 0; c < C; ++c) sum += ch[c].alpha;
    for (size_t c = 0; c < C; ++c) ch[c].alpha /= sum;
  }
  double tadapt = now() - ta0;
  // Lattice sizes: N_c ~ alpha_c C N (total C N per shift) on a ladder of ratio sqrt2, then the
  // next prime
  std::vector<uint64_t> Nc(C);
  for (size_t c = 0; c < C; ++c) {
    double want = alloc ? std::max((double)nmin, ch[c].alpha * C * (double)N) : (double)N;
    double lad = std::pow(2., std::round(2 * std::log2(want)) / 2);
    uint64_t m = (uint64_t)std::llround(lad);
    while (!isprime(m)) ++m;
    Nc[c] = m;
  }
  double t0 = now();
  std::map<uint64_t, std::vector<uint64_t>> gen;
  for (size_t c = 0; c < C; ++c)
    if (!gen.count(Nc[c])) {
      uint64_t a = mc ? 1 : korobov(Nc[c], dim, Nc[c] > 5000000 ? 24 : 48, nth);
      std::vector<uint64_t> z(dim);
      z[0] = 1;
      for (int j = 1; j < dim; ++j) z[j] = (z[j - 1] * a) % Nc[c];
      gen[Nc[c]] = z;
    }
  double t1 = now();
  uint64_t a = 0, Ntot = 0;
  for (size_t c = 0; c < C; ++c) Ntot += Nc[c];
  // VEGAS training of one separable map per channel (plain pseudo-random points)
  std::vector<VMap> maps(C);
  for (auto &m : maps) m.init(dim, vbins);
  double ttr0 = now();
  for (int it = 0; it < (vbins > 1 ? viter : 0); ++it)
    for (size_t c = 0; c < C; ++c) {
      uint64_t mseed = rng();
      std::vector<std::vector<double>> acc(nth, std::vector<double>((size_t)dim * vbins, 0.));
      auto work = [&](int t) {
        std::mt19937_64 r2(mseed + 7919 * t);
        std::uniform_real_distribution<double> U2(0, 1);
        std::vector<double> u(dim);
        std::vector<int> bins(dim);
        for (int k = t; k < vtrain; k += nth) {
          for (int j = 0; j < dim; ++j) u[j] = std::max(U2(r2), 1e-300);
          double J = maps[c].apply(u.data(), bins.data()), vd, vg, va;
          E((int)c, u.data(), vd, vg, va);
          double f = 0.5 * (std::fabs(vd) + std::fabs(vg)) * J;
          for (int j = 0; j < dim; ++j) acc[t][(size_t)j * vbins + bins[j]] += f * f;
        }
      };
      std::vector<std::thread> th;
      for (int t = 1; t < nth; ++t) th.emplace_back(work, t);
      work(0);
      for (auto &x : th) x.join();
      for (int t = 1; t < nth; ++t)
        for (size_t q = 0; q < acc[0].size(); ++q) acc[0][q] += acc[t][q];
      maps[c].refine(acc[0], 1.5);
    }
  double ttr = now() - ttr0 + tadapt;
  E.dump = dumpv;
  Kern Kb;
  if (!tab2.empty()) {
    if (!Kb.load(tab2)) {
      fprintf(stderr, "cannot read %s\n", tab2.c_str());
      return 1;
    }
    E.K2 = &Kb;
    E.diff = true;
  }
  std::vector<double> Idd(S), Igd(S);
  double var = 0;
  long double tabs = 0;
  for (int s = 0; s < S; ++s) {
    long double tdd = 0, tgd = 0, tsq = 0;
    for (size_t c = 0; c < C; ++c) {
      uint64_t Nn = Nc[c];
      const std::vector<uint64_t> &z = gen[Nn];
      std::vector<double> sh(dim);
      for (int j = 0; j < dim; ++j) sh[j] = U(rng);
      uint64_t mseed = rng();
      std::vector<long double> add(nth), agd(nth), asq(nth), aab(nth);
      auto work = [&](int t) {
        std::mt19937_64 r2(mseed + t);
        std::uniform_real_distribution<double> U2(0, 1);
        std::vector<double> u(dim);
        std::vector<int> bins(dim);
        long double sd = 0, sg = 0, sq = 0, sa = 0;
        for (uint64_t k = t; k < Nn; k += nth) {
          for (int j = 0; j < dim; ++j) {
            double x = mc ? U2(r2) : (double)((k * z[j]) % Nn) / Nn + sh[j];
            if (!mc) {
              x -= std::floor(x);
              x = 1 - std::fabs(2 * x - 1);
            }
            u[j] = std::max(x, 1e-300);
          }
          double J = maps[c].apply(u.data(), bins.data()), vd, vg, va;
          E((int)c, u.data(), vd, vg, va);
          vd *= J;
          vg *= J;
          sa += va * J;
          sd += vd;
          sg += vg;
          sq += vd * vd;
        }
        add[t] = sd;
        agd[t] = sg;
        asq[t] = sq;
        aab[t] = sa;
      };
      std::vector<std::thread> th;
      for (int t = 1; t < nth; ++t) th.emplace_back(work, t);
      work(0);
      for (auto &x : th) x.join();
      long double sd = 0, sg = 0, sq = 0;
      for (int t = 0; t < nth; ++t)
        sd += add[t], sg += agd[t], sq += asq[t], tabs += ch[c].alpha * aab[t] / Nn;
      double al = ch[c].alpha;
      tdd += al * sd / Nn;
      tgd += al * sg / Nn;
      tsq += al * al * (sq / Nn - (sd / Nn) * (sd / Nn)) / Nn;
    }
    Idd[s] = (double)tdd;
    Igd[s] = (double)tgd;
    var += (double)tsq;
  }
  double t2 = now();
  auto stat = [&](const std::vector<double> &v, double &m, double &e) {
    m = 0;
    for (double x : v) m += x;
    m /= v.size();
    double q = 0;
    for (double x : v) q += (x - m) * (x - m);
    e = v.size() > 1 ? std::sqrt(q / (v.size() - 1) / v.size()) : 0;
  };
  double md, ed, mg, eg;
  stat(Idd, md, ed);
  stat(Igd, mg, eg);
  double mcerr = std::sqrt(var / S / S);
  printf("key %s d %d dim %d channels %zu root %d Ntot %llu S %d a %llu | a %.3g b %.3g %.3g %.3g "
    "sig %.3g %.3g %.3g\n", argv[2], K.d, dim, ch.size(), root, (unsigned long long)Ntot, S,
    (unsigned long long)a, P.a, P.b[1], P.b[2], P.b[3], P.sig[1], P.sig[2], P.sig[3]);
  printf("int |F_dd| %.6e\n", (double)(tabs / S));
  printf("dd %.12e %.3e gd %.12e %.3e  (MC-equivalent err %.3e; rel dd %.2e) time %.1f s (lattice "
    "%.1f s, VEGAS %.1f s)\n", md, ed, mg, eg, mcerr, ed / std::fabs(md), t2 - t1 - ttr, t1 - t0,
    ttr);
  // The gauge difference on the same points, with the error of its own per-shift values.
  std::vector<double> Idg(Idd.size());
  for (size_t s = 0; s < Idd.size(); ++s) Idg[s] = Idd[s] - Igd[s];
  double mdg, edg;
  stat(Idg, mdg, edg);
  printf("gauge difference dd - gd %.12e %.3e\n", mdg, edg);
  return 0;
}

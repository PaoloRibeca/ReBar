/*
    integrals.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The d = 3 instanton integrals of the expansion to two loops (the 21
    integrals of d_1), in the normalization and with the mass
    counterterm of Malatesta, Parisi and Rizzo, built on inst.hpp:
      integrals full [-t THREADS] [-c CONSTANTS] [-i INDEPENDENT]
        [-o FILE]
    computes the 21 integrals in the four gauges (translations Gaussian or
    delta, rotations delta or Gaussian) and writes them, with their error
    estimates, in the schema of ../data/integrals-d3.json (to stdout, or
    to FILE). The value is that of the central variant (grid 36/24/0.25,
    partial waves to L = 320, tail c4, c6, c8); the error of a one-point
    integral is its largest deviation over seven variants (three grids,
    L = 160, 320, 640, three models of the tail in l), that of a two-point
    integral the sum of the change of the Richardson extrapolation in L,
    of the quadrature resolution and of the grid. CONSTANTS and
    INDEPENDENT are JSON objects (from instanton_arb and independent)
    copied into the output as its "constants" and "independent", and s_r
    = 1/I2^2 is computed from the I2 of CONSTANTS; without CONSTANTS the
    constants are those of the double-precision instanton. About 8
    minutes on two threads.
      integrals quick [-t THREADS] [-o FILE]
    does the same with two grids, L = 80 and 160 and two tail models, and
    the two-point integrals at low resolution with L up to 80: about 20
    seconds, for the quick check.
      integrals identities [-o FILE]
    checks the exact identities of the identities of the propagators and of the zero-mode
    sectors, the partial waves against the Gel'fand-Yaglom determinants,
    the transverse l = 0 sector against a reduction of order, the
    resummed coincident kernels against the plain sums, the kernels
    applied at l >= 2 near the origin against a direct quadrature, and
    evaluates the renormalized determinants and the same one-point
    integrals in d = 1; prints them, writes them as JSON to FILE, and
    exits with status 1 if an identity fails its tolerance.
      integrals mpr [-s] [-t THREADS] [-o FILE]
    computes the diagrams (104), (107a), (107b) and (107c) of Malatesta,
    Parisi and Rizzo, with their propagator of Eq. (67) and with the one
    their eigenfunction representation converges to, the norm
    ||Phi x.grad Phi|| of the Cauchy-Schwarz bound and, with -s, the
    sunset S of both (1 min 30 s on two threads); writes JSON.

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

#include "inst.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

using namespace inst;

typedef std::function<double(double)> Fn;
typedef std::map<std::string, double> Vals;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The 78-digit values of Giorgini et al., PRD 110, 036003 (2024), against which the
// double-precision instanton is reported.
static const double GJ_PHI0 = 4.33738767997699435652210917384176146574;
static const double GJ_A = 18.8972513025461905052972479937632277638;
static const double GJ_I3 = 31.6915218383234864515919072571202701704;

// Output.
struct Out {
  FILE *f = stdout;
  bool open(const std::string &path) {
    if (path.empty()) return true;
    f = fopen(path.c_str(), "w");
    if (!f) fprintf(stderr, "integrals: cannot write %s\n", path.c_str());
    return f != nullptr;
  }
  void close() {
    if (f != stdout) fclose(f);
  }
};

// The text of a file (a JSON object written by instanton_arb or independent), trailing blanks
// removed; empty if it cannot be read.
static std::string slurp(const std::string &path) {
  FILE *f = fopen(path.c_str(), "r");
  if (!f) return "";
  std::string s;
  char buf[4096];
  size_t n;
  while ((n = fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
  fclose(f);
  while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
  return s;
}

// Tail beyond R of Omega_d int r^(d-1+p) f, with f(r) = fR shape(r) / shape(R) for r > R.
static double tail(const Instanton &I, double p, double fR, const Fn &shape) {
  int d = I.d;
  double R = I.g->rmax(), s = 0;
  std::vector<double> x, w;
  composite_gl({R, R + 5, R + 15, R + 40}, 30, x, w);
  for (size_t i = 0; i < x.size(); ++i) s += w[i] * std::pow(x[i], d - 1 + p) * shape(x[i]);
  return solid_angle(d) * fR * s / shape(R);
}

// Largest |f - g| sampled on [a, b] (relative to the largest |g| if rel).
static double maxdiff(const Fn &f, const Fn &g, double a, double b, bool rel = false) {
  double m = 0, s = 0;
  for (double r = a; r <= b; r += (b - a) / 997) {
    m = std::max(m, std::fabs(f(r) - g(r)));
    s = std::max(s, std::fabs(g(r)));
  }
  return rel ? m / s : m;
}

// One-point integrals.
// The radial integrals of d_1 for one numerical variant (operators, cutoff L, tail model pw),
// out[0] with the translations in the Gaussian gauge (L = (M + sum |chi><chi|)^-1), out[1] in the
// delta gauge (L - sum |chi><chi| / A^2), on which only H and the l = 1 inverse depend.
// Longitudinal keys DH H2 KP uPH F2 PH sH X2u ZLf Q2; transverse keys DHT DTT PT KT HHT HT2 uPHT
// F2T sT X2uT ZT Q2T, suffixed _p for the rotations in the delta gauge (L_T = G_T^perp) and _o in
// the Gaussian gauge (L_T = G_T^perp + |Phi><Phi| / I2^2).
static void onepoint(const Fluct &F, const Fluct &T, int L, const std::vector<double> &pw,
    Vals out[2]) {
  const Instanton &I = *F.in;
  const Grid &g = *F.g;
  int d = I.d;
  double A = I.a(), I1 = I.moment(1), I2 = T.afull, R = g.rmax();
  auto rad = [&](const Fn &f) { return radint(g, d, f); };
  auto P = [&](const Fn &f) { return PFun::from(g, f); };
  // Shapes of the tails beyond R: l = 0 (Phi) and l = 1 (Phi').
  Fn sh0 = [&](double r) { return I(r); }, sh1 = [&](double r) { return I.d1(r); };
  PFun Ho = F.hcoinc_pfun(Zm::orth, L, pw);
  PFun HTo = T.hcoinc_pfun(Zm::orth, L, pw);
  PFun HTp = P([&](double r) { return HTo(r) - T.rank_full(r, r, 1); });
  PFun v = F.apply(0, P([&](double r) { return 3 * I(r) * I(r); }), Zm::orth);
  PFun zT = T.apply(1, P([&](double r) { return r * I(r) * I(r); }), Zm::orth);
  double ZT = rad([&](double r) { return r * zT(r); }) + tail(I, 1, zT(R), sh1);
  double F2 = rad([&](double r) { return v(r); }) + tail(I, 0, v(R), sh0);
  double X2u = rad([&](double r) { return r * r * v(r); }) + tail(I, 2, v(R), sh0);
  // The transverse kernels and the integrals that do not involve H, in both rotation gauges.
  PFun phiHT[2], tauT[2];
  Vals tr;
  for (int gg = 0; gg < 2; ++gg) {
    Zm zm = gg ? Zm::orth : Zm::perp;
    std::string s = gg ? "_o" : "_p";
    const PFun &HT = gg ? HTo : HTp;
    phiHT[gg] = P([&](double r) { return I(r) * HT(r); });
    tauT[gg] = F.apply(0, phiHT[gg], Zm::orth);
    const PFun &pT = phiHT[gg], &tT = tauT[gg];
    // u_T - 1 = L_T Phi^2 - (I1 / I2) Phi in both gauges (from (M_T + s |Phi><Phi|) 1 = 1 - Phi^2 +
    // s I1 Phi); beyond R it is Phi (a + b (r - R)), b = -I1 / (2 I2).
    PFun lp2 = T.apply(0, P([&](double r) { return I(r) * I(r); }), zm);
    PFun uT = P([&](double r) { return lp2(r) - I1 / I2 * I(r); });
    double a = uT(R) / I(R), b = -I1 / (2 * I2);
    Fn shu = [&](double r) { return I(r) * (a + b * (r - R)) / a; };
    tr["DTT" + s] = rad([&](double r) { return pT(r) * tT(r); });
    tr["PT" + s] = rad([&](double r) { return I(r) * pT(r); });
    tr["KT" + s] = rad([&](double r) { return r * I.d1(r) * pT(r); });
    tr["HT2" + s] = rad([&](double r) { return HT(r) * HT(r); });
    tr["uPHT" + s] = rad([&](double r) { return (1 + v(r)) * pT(r); });
    tr["F2T" + s] = rad([&](double r) { return uT(r); }) + tail(I, 0, uT(R), shu);
    tr["sT" + s] = rad([&](double r) { return r * r * tT(r); }) + tail(I, 2, tT(R), sh0);
    // Q2T = 2 int x^2 (u_T - 1) - 2 int r zT, from (L_T - G0) x_mu = L_T(Phi^2 x_mu).
    tr["X2uT" + s] = rad([&](double r) { return r * r * uT(r); }) + tail(I, 2, uT(R), shu);
    tr["ZT" + s] = ZT;
    tr["Q2T" + s] = 2 * tr["X2uT" + s] - 2 * ZT;
  }
  for (int t = 0; t < 2; ++t) {
    Zm zmL = t ? Zm::perp : Zm::orth;
    Vals &o = out[t];
    o = tr;
    PFun H = t ? P([&](double r) { return Ho(r) - F.rank_full(r, r, 1); }) : Ho;
    PFun phiH = P([&](double r) { return I(r) * H(r); });
    PFun tauH = F.apply(0, phiH, Zm::orth);
    PFun z = F.apply(1, P([&](double r) { return r * I(r) * I(r); }), zmL);
    o["DH"] = rad([&](double r) { return phiH(r) * tauH(r); });
    o["H2"] = rad([&](double r) { return H(r) * H(r); });
    o["KP"] = rad([&](double r) { return r * I.d1(r) * phiH(r); });
    o["uPH"] = rad([&](double r) { return (1 + v(r)) * phiH(r); });
    o["F2"] = F2;
    o["PH"] = rad([&](double r) { return I(r) * phiH(r); });
    o["sH"] = rad([&](double r) { return r * r * tauH(r); }) + tail(I, 2, tauH(R), sh0);
    // Q2 = 2 int x^2 (u - 1) - 6 int r z + 2 d I1^2 / A, from (L - G0) x_mu = 3 L(Phi^2 x_mu) +
    // (I1 / A) chi_mu (in both translation gauges).
    o["X2u"] = X2u;
    o["ZLf"] = rad([&](double r) { return r * z(r); }) + tail(I, 1, z(R), sh1);
    o["Q2"] = 2 * X2u - 6 * o["ZLf"] + 2 * d * I1 * I1 / A;
    for (int gg = 0; gg < 2; ++gg) {
      std::string s = gg ? "_o" : "_p";
      const PFun &HT = gg ? HTo : HTp;
      const PFun &tT = tauT[gg];
      o["DHT" + s] = rad([&](double r) { return phiH(r) * tT(r); });
      o["HHT" + s] = rad([&](double r) { return H(r) * HT(r); });
    }
  }
}

// R = int_p Phi~(p)^2 [K(p) - K(0)], with np Gauss points per momentum panel.
static double r_integral(const Instanton &I, int np) {
  PFun phi = PFun::from(*I.g, [&](double r) { return I(r); });
  std::vector<double> px, pw;
  composite_gl({0, 0.5, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 34, 44}, np, px, pw);
  double R = 0;
  for (size_t i = 0; i < px.size(); ++i) {
    double ft = fourier3(phi, px[i], I.cinf);
    R += pw[i] * px[i] * px[i] * ft * ft * kdiff(px[i]);
  }
  return R / (2 * M_PI * M_PI);
}

// Two-point integrals.
// The sunsets SL = int int Phi Phi [L^3 - G0^3] and ST = int int Phi Phi [L L_T^2 - G0^3] at every
// cutoff, written with H = L - G0, H_T = L_T - G0 off the diagonal as
//   SL = int int Phi Phi [3 G0^2 H + 3 G0 H^2 + H^3],
//   ST = int int Phi Phi [G0^2 (H + 2 H_T) + G0 (2 H H_T + H_T^2) + H H_T^2],
// in the four gauges: the translations Gaussian (SL, ST_p, ST_o) or delta (SL_d, ST_dp, ST_do), the
// rotations delta (_p) or Gaussian (_o). Also <Phi|G0|Phi> and sum_mu <d_mu Phi|G0|d_mu Phi>, to
// check the quadrature against radial integrals.
enum { K_SL, K_STP, K_STO, K_SLD, K_STDP, K_STDO, NK };
static const char *k_names[NK] = {"SL", "ST_p", "ST_o", "SL_d", "ST_dp", "ST_do"};

struct TwoPoint {
  std::vector<int> Ls;
  std::vector<double> v; // v[j * NK + k]
  double g0 = 0, dg0 = 0, secs = 0;
  size_t npts = 0;
  double at(size_t j, int k) const { return v[j * NK + k]; }
};

static TwoPoint twopoint(const Fluct &F, const Fluct &T, const std::vector<XYPoint> &pts,
    const std::vector<int> &Ls, int nth) {
  const Instanton &I = *F.in;
  size_t nl = Ls.size();
  double t0 = now();
  XYMulti f = [&](const XYPoint &q, double G, const double *const *h, double *acc) {
    double ff = q.w * I(q.r) * I(q.rp), rT = T.rank_full(q.r, q.rp, q.z);
    double rL = F.rank_full(q.r, q.rp, q.z);
    auto sl = [&](double H) { return ff * (3 * G * G * H + 3 * G * H * H + H * H * H); };
    auto st = [&](double H, double HT) {
      return ff * (G * G * (H + 2 * HT) + G * (2 * H * HT + HT * HT) + H * HT * HT);
    };
    for (size_t j = 0; j < nl; ++j) {
      double H = h[0][j], Hd = H - rL, HTo = h[1][j], HTp = HTo - rT, *a = acc + j * NK;
      a[K_SL] += sl(H);
      a[K_STP] += st(H, HTp);
      a[K_STO] += st(H, HTo);
      a[K_SLD] += sl(Hd);
      a[K_STDP] += st(Hd, HTp);
      a[K_STDO] += st(Hd, HTo);
    }
    acc[nl * NK] += ff * G;
    acc[nl * NK + 1] += q.w * I.d1(q.r) * I.d1(q.rp) * q.z * G;
  };
  std::vector<double> s = xy_multi({&F, &T}, pts, Ls, true, (int)nl * NK + 2, f, nth);
  TwoPoint r;
  r.Ls = Ls;
  r.v.assign(s.begin(), s.begin() + nl * NK);
  r.g0 = s[nl * NK];
  r.dg0 = s[nl * NK + 1];
  r.npts = pts.size();
  r.secs = now() - t0;
  return r;
}

// The points of the x-y quadrature in d = 3 (nr, nrho, nr' Gauss points per panel).
static std::vector<XYPoint> d3_points(int nr, int nh, int nrp) {
  std::vector<double> re = {0, 0.5, 1, 1.5, 2, 3, 4, 6, 9, 13, 20};
  std::vector<double> he = {0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 9, 13, 20, 28};
  std::vector<double> rpb = {0.5, 1, 1.5, 2, 3, 4, 6, 9, 13, 20, 28};
  return xy_points(re, nr, he, nh, rpb, nrp);
}

// The x-y quadrature against the radial <Phi|G0|Phi> and sum_mu <d_mu Phi|G0|d_mu Phi>.
static void report_quadrature(const Fluct &F, const TwoPoint &t, const char *tag) {
  const Instanton &I = *F.in;
  const Grid &g = *F.g;
  PFun phi = PFun::from(g, [&](double r) { return I(r); });
  PFun dphi = PFun::from(g, [&](double r) { return I.d1(r); });
  PFun a0 = F.apply_free(0, phi), a1 = F.apply_free(1, dphi);
  double g0 = radint(g, 3, [&](double r) { return I(r) * a0(r); });
  double dg0 = radint(g, 3, [&](double r) { return I.d1(r) * a1(r); });
  fprintf(stderr, "  %s: %zu points, %.0f s; quadrature - radial: <Phi|G0|Phi> %.1e, sum <dPhi|G0|"
    "dPhi> %.1e\n", tag, t.npts, t.secs, t.g0 - g0, t.dg0 - dg0);
  for (int k = 0; k < NK; ++k) {
    fprintf(stderr, "    %-6s", k_names[k]);
    for (size_t j = 0; j < t.Ls.size(); ++j) fprintf(stderr, " L=%d %.13f", t.Ls[j], t.at(j, k));
    fprintf(stderr, "\n");
  }
}

// Setup.
// The grids of the variants: 36/20/0.5, 36/24/0.25 (the central one) and 40/28/0.25 with six
// geometric panels; the quick mode has the first two only.
struct Setup {
  std::vector<Grid> grids;
  std::vector<Instanton> insts;
  std::vector<Fluct> F, T;
  void make(bool quick, const std::vector<int> &lmax) {
    grids = {Grid::make(36, 20, 0.5), Grid::make(36, 24, 0.25)};
    if (!quick) grids.push_back(Grid::make(40, 28, 0.25, 6));
    insts.reserve(grids.size());
    F.reserve(grids.size());
    T.reserve(grids.size());
    for (const Grid &g : grids) insts.emplace_back(3, g);
    for (size_t k = 0; k < grids.size(); ++k) {
      F.emplace_back(insts[k], 3, 1, lmax[k]);
      T.emplace_back(insts[k], 1, 0, lmax[k]);
    }
  }
};
static const char *g_grid_names[3] = {"36/20/0.5", "36/24/0.25", "40/28/0.25"};

// Mode full or quick.
static const char *INTEGRALS[] = {"DH", "SL", "R", "H2", "KP", "uPH", "F2", "PH", "sH", "Q2", "DHT",
  "DTT", "PT", "KT", "HHT", "HT2", "uPHT", "F2T", "sT", "Q2T", "ST"};
static const char *GAUGES[] = {"gaussian-delta", "gaussian-gaussian", "delta-delta",
  "delta-gaussian"};

struct VE {
  double v = 0, e = 0;
};

static int mode_integrals(bool quick, int nth, const std::string &constants,
    const std::string &independent, const std::string &out) {
  double t0 = now();
  fprintf(stderr, "integrals %s: the d = 3 integrals in four gauges (%d threads)\n",
    quick ? "quick" : "full", nth);
  Setup S;
  if (quick)
    S.make(true, {160, 160});
  else
    S.make(false, {320, 640, 320});
  for (size_t k = 0; k < S.grids.size(); ++k)
    fprintf(stderr, "  grid %-11s Phi(0) - GJ %.1e, A - GJ %.1e, I1 - GJ %.1e\n", g_grid_names[k],
      S.insts[k].phi0 - GJ_PHI0, S.insts[k].a() - GJ_A, S.insts[k].moment(1) - GJ_I3);
  // One-point integrals: the central variant first, the others give the errors.
  struct Var {
    int g, L;
    std::vector<double> pw;
    const char *tag;
  };
  std::vector<Var> vars = {{1, 160, {4, 6, 8}, "grid 36/24/0.25, L = 160, tail 4,6,8"},
    {0, 160, {4, 6, 8}, "grid 1"}, {1, 80, {4, 6, 8}, "L = 80"}, {1, 160, {4, 6}, "tail 4,6"}};
  if (!quick)
    vars = {{1, 320, {4, 6, 8}, "grid 36/24/0.25, L = 320, tail 4,6,8"},
      {0, 320, {4, 6, 8}, "grid 1"}, {2, 320, {4, 6, 8}, "grid 3"}, {1, 160, {4, 6, 8}, "L = 160"},
      {1, 320, {4, 6, 8, 10}, "tail 4,6,8,10"}, {1, 320, {4, 6}, "tail 4,6"},
      {1, 640, {4, 6, 8}, "L = 640"}};
  int ic = vars[0].g;
  std::map<std::string, VE> res[2]; // Translations Gaussian, delta
  std::vector<std::vector<Vals>> vs(vars.size(), std::vector<Vals>(2));
  for (size_t k = 0; k < vars.size(); ++k)
    onepoint(S.F[vars[k].g], S.T[vars[k].g], vars[k].L, vars[k].pw, vs[k].data());
  for (int t = 0; t < 2; ++t)
    for (auto &kv : vs[0][t]) {
      VE x;
      x.v = kv.second;
      for (size_t k = 0; k < vars.size(); ++k)
        x.e = std::max(x.e, std::fabs(vs[k][t].at(kv.first) - x.v));
      res[t][kv.first] = x;
    }
  fprintf(stderr, "  one-point integrals: %zu variants, %.0f s\n", vars.size(), now() - t0);
  for (size_t k = 1; k < vars.size(); ++k) {
    double dmax = 0;
    std::string kmax;
    for (int t = 0; t < 2; ++t)
      for (auto &kv : vs[0][t]) {
        double dv = std::fabs(vs[k][t].at(kv.first) - kv.second);
        dv /= std::max(1., std::fabs(kv.second));
        if (dv > dmax) {
          dmax = dv;
          kmax = kv.first;
        }
      }
    fprintf(stderr, "    %-16s largest deviation from the central value %.1e (%s)\n", vars[k].tag,
      dmax, kmax.c_str());
  }
  // R, in momentum space (independent of the gauges).
  VE R;
  R.v = r_integral(S.insts[ic], 24);
  R.e = std::fabs(R.v - r_integral(S.insts[ic], 32));
  if (!quick) R.e = std::max(R.e, std::fabs(R.v - r_integral(S.insts[0], 24)));
  // Two-point integrals: Richardson in L^-4 on the best resolution, with the error described in the
  // header.
  struct Run {
    int g, nr, nh, nrp;
    const char *tag;
  };
  std::vector<Run> runs = {{0, 6, 6, 6, "grid 36/20/0.5, 6/6/6"},
    {0, 8, 8, 8, "grid 36/20/0.5, 8/8/8"}};
  std::vector<int> Ls = {20, 40, 80};
  if (!quick) {
    runs[0] = {0, 12, 12, 12, "grid 36/20/0.5, 12/12/12"};
    runs[1] = {0, 16, 16, 14, "grid 36/20/0.5, 16/16/14"};
    runs.push_back({1, 12, 12, 12, "grid 36/24/0.25, 12/12/12"});
    Ls = {40, 80, 160, 320};
  }
  std::vector<TwoPoint> tp;
  for (const Run &r : runs) {
    tp.push_back(twopoint(S.F[r.g], S.T[r.g], d3_points(r.nr, r.nh, r.nrp), Ls, nth));
    report_quadrature(S.F[r.g], tp.back(), r.tag);
  }
  size_t nl = Ls.size(), ib = 1;
  VE two[NK];
  for (int k = 0; k < NK; ++k) {
    auto last = [&](const TwoPoint &t) { return richardson(t.at(nl - 2, k), t.at(nl - 1, k), 4); };
    auto prev = [&](const TwoPoint &t) { return richardson(t.at(nl - 3, k), t.at(nl - 2, k), 4); };
    double v = last(tp[ib]);
    double e = std::fabs(v - tp[ib].at(nl - 1, k)) + std::fabs(v - prev(tp[ib]));
    e += std::fabs(last(tp[0]) - v);
    if (tp.size() > 2) e += std::fabs(last(tp[2]) - last(tp[0]));
    two[k] = {v, e};
    fprintf(stderr, "  %-6s %.15f +- %.1e\n", k_names[k], v, e);
  }
  // Output.
  const Instanton &I = S.insts[ic];
  double I2 = I.moment(2);
  Out o;
  if (!o.open(out)) return 1;
  fprintf(o.f, "{\n  \"_comment\": \"Reference values of the d = 3 instanton integrals of "
    "the expansion to two loops (the 21 integrals of d_1), in the normalization of Malatesta, "
    "Parisi and Rizzo (g phi^4/4, mu = 1) with their mass counterterm. 'gauges' maps "
    "'<translations>-<rotations>' to {name: [value, error]}: translations in the Gaussian gauge (L "
    "= (M + sum |chi><chi|)^-1) or the delta gauge, rotations in the delta gauge (L_T on the "
    "complement of Phi) or the Gaussian gauge with s_r = 1/I2^2 (plus the coset term). "
    "'independent': the same integrals from a second, independently written code "
    "(instanton/numerics/independent; gaussian-delta gauge; SL, ST and R not recomputed). Written "
    "by instanton/numerics/integrals %s.\",\n", quick ? "quick (coarse: not a reference)" : "full");
  std::string cs = constants.empty() ? "" : slurp(constants);
  if (!constants.empty() && cs.empty()) {
    fprintf(stderr, "integrals: cannot read %s\n", constants.c_str());
    return 1;
  }
  if (cs.empty()) {
    double v[8] = {I.phi0, I.moment(1), I2, I.a(), I.moment(4), I.moment(6), I.moment(1, 2),
      I.moment(3, 2)};
    const char *n[8] = {"Phi0", "I1", "I2", "A", "I4", "I6", "J1", "H3"};
    fprintf(o.f, "  \"constants\": {");
    for (int k = 0; k < 8; ++k) fprintf(o.f, "%s\"%s\": \"%.16g\"", k ? ", " : "", n[k], v[k]);
    fprintf(o.f, "},\n");
  } else {
    fprintf(o.f, "  \"constants\": %s,\n", cs.c_str());
    // s_r from the I2 of the constants, when they are more precise than the double instanton.
    size_t p = cs.find("\"I2\": \"");
    if (p != std::string::npos) I2 = strtod(cs.c_str() + p + 7, nullptr);
  }
  fprintf(o.f, "  \"s_r\": %.17g,\n  \"default\": \"gaussian-delta\",\n  \"gauges\": {\n",
    1 / (I2 * I2));
  for (int gi = 0; gi < 4; ++gi) {
    int t = gi >= 2;
    std::string sfx = gi % 2 ? "_o" : "_p";
    fprintf(o.f, "    \"%s\": {\n", GAUGES[gi]);
    for (int k = 0; k < 21; ++k) {
      std::string n = INTEGRALS[k];
      VE x;
      if (n == "R")
        x = R;
      else if (n == "SL")
        x = two[t ? K_SLD : K_SL];
      else if (n == "ST")
        x = two[t ? (gi % 2 ? K_STDO : K_STDP) : (gi % 2 ? K_STO : K_STP)];
      else if (res[t].count(n))
        x = res[t].at(n);
      else
        x = res[t].at(n + sfx);
      fprintf(o.f, "      \"%s\": [%.17g, %.3g]%s\n", n.c_str(), x.v, x.e, k < 20 ? "," : "");
    }
    fprintf(o.f, "    }%s\n", gi < 3 ? "," : "");
  }
  fprintf(o.f, "  }");
  if (!independent.empty()) {
    std::string is = slurp(independent);
    if (is.empty()) {
      fprintf(stderr, "integrals: cannot read %s\n", independent.c_str());
      return 1;
    }
    fprintf(o.f, ",\n  \"independent\": %s", is.c_str());
  }
  fprintf(o.f, "\n}\n");
  o.close();
  fprintf(stderr, "  total %.0f s\n", now() - t0);
  return 0;
}

// Mode identities.
// A named deviation from an exact identity and its tolerance.
struct Ident {
  std::string name, what;
  double dev, tol;
};

// Derivatives at mu = 1 of D(mu) by central differences (steps h, h/2, h/4), Richardson twice.
static void dmu(const Fn &D, double h, double &d1, double &d2) {
  double D0 = D(1), a[3], b[3];
  for (int k = 0; k < 3; ++k) {
    double s = h / (1 << k), p = D(1 + s), m = D(1 - s);
    a[k] = (p - m) / (2 * s);
    b[k] = (p + m - 2 * D0) / (s * s);
  }
  auto r2 = [](const double *x) {
    double y0 = (4 * x[1] - x[0]) / 3, y1 = (4 * x[2] - x[1]) / 3;
    return (16 * y1 - y0) / 15;
  };
  d1 = r2(a);
  d2 = r2(b);
}

// ln |Omega_R| with the tail beyond L fitted on L/2..L.
static double omega_ln(int d, const Gy &G, int L, const std::vector<double> &pw) {
  double S = 0;
  for (int l = 0; l <= L && l < (int)G.lnd.size(); ++l)
    S += degeneracy(d, l) * (G.lnd[l] + G.trq[l]);
  if (d == 1) return S;
  std::vector<double> nu, y;
  for (int l = L / 2; l <= L; ++l) {
    nu.push_back(l + 0.5);
    y.push_back(degeneracy(d, l) * (G.lnd[l] + G.trq[l]));
  }
  std::vector<double> c = fit_powers(nu, y, pw);
  for (size_t j = 0; j < pw.size(); ++j) S += c[j] * hzeta(pw[j], L + 1.5);
  return S;
}

static int mode_identities(const std::string &out) {
  double t0 = now();
  Grid g = Grid::make(36, 24, 0.25), g1 = Grid::make(36, 20, 0.5);
  Instanton I(3, g), Ia(3, g1);
  Fluct F(I, 3, 1, 640), T(I, 1, 0, 640);
  double A = I.a(), I1 = I.moment(1), I2 = I.moment(2), K2 = I.moment(2, 2);
  std::vector<Ident> id;
  auto add = [&](const std::string &n, const std::string &w, double dev, double tol) {
    id.push_back({n, w, dev, tol});
  };
  printf("integrals identities: grid 36/24/0.25, partial waves to L = 640\n\n");
  printf("Instanton: Phi(0) - GJ %.1e, A - GJ %.1e, I1 - GJ %.1e, I2 - A %.1e, I1 - I3 %.1e\n",
    I.phi0 - GJ_PHI0, A - GJ_A, I1 - GJ_I3, I2 - A, I1 - I.moment(3));
  add("Phi0", "Phi(0) - Giorgini et al.", I.phi0 - GJ_PHI0, 1e-14);
  add("A", "A - Giorgini et al.", A - GJ_A, 1e-13);
  add("I1", "I1 - I3 of Giorgini et al. (I1 = I3)", I1 - GJ_I3, 1e-13);
  add("I2_A", "I2 - I4/4 (the virial identity)", I2 - A, 1e-13);
  add("H3", "H3 - (J1 - 2 d I1) (an identity of the instanton)", I.moment(3, 2) - (I.moment(1, 2) - 6 * I1), 1e-12);
  add("T_afull", "norm of the transverse zero mode - I2", T.afull - I2, 1e-13);
  add("F_afull", "norm of the longitudinal zero modes - A", F.afull - A, 1e-13);
  PFun phi = PFun::from(g, [&](double r) { return I(r); });
  PFun dphi = PFun::from(g, [&](double r) { return I.d1(r); });
  PFun lap = PFun::from(g, [&](double r) { return I.lap(r); });
  auto P = [&](const Fn &f) { return PFun::from(g, f); };
  auto rad = [&](const Fn &f) { return radint(g, 3, f); };
  // The one-point value int x.grad Phi = -d I1 of the regrouping (higher/reduce.py), through which
  // the vertex of the rotation Jacobian gives the factors (1 - d) of the lists of d3 and d4: on the
  // grid and beyond R with the tail of Phi, as I.moment (I1 includes the tail).
  double xd = rad([&](double r) { return r * I.d1(r); });
  {
    std::vector<double> x, w, te = {g.rmax(), g.rmax() + 5, g.rmax() + 15, g.rmax() + 40};
    composite_gl(te, 30, x, w);
    for (size_t i = 0; i < x.size(); ++i)
      xd += solid_angle(3) * w[i] * std::pow(x[i], 3) * I.d1(x[i]);
  }
  add("xdPhi", "int x.grad Phi + d I1 (higher/reduce.py)", xd + 3 * I1, 4e-13);
  // The identities: L Phi, L Phi^3, L Lap Phi, L d_mu d_nu Phi (its l = 2 part; the l = 0 part is L Lap
  // Phi / 3) and L_T d_mu Phi, the maximum deviation over 0.01 <= r <= 25.
  PFun lp = F.apply(0, phi, Zm::orth), ll = F.apply(0, lap, Zm::orth);
  PFun l3 = F.apply(0, P([&](double r) { return std::pow(I(r), 3); }), Zm::orth);
  PFun f2 = P([&](double r) { return I.d2(r) - I.d1(r) / r; });
  PFun l2 = F.apply(2, f2, Zm::orth), lt = T.apply(1, dphi, Zm::orth);
  add("L_Phi", "L Phi + (Phi + x.grad Phi)/2", maxdiff([&](double r) { return lp(r); },
    [&](double r) { return -(I(r) + r * I.d1(r)) / 2; }, 0.01, 25), 4e-13);
  add("L_Phi3", "L Phi^3 + Phi/2", maxdiff([&](double r) { return l3(r); },
    [&](double r) { return -I(r) / 2; }, 0.01, 25), 4e-13);
  add("L_LapPhi", "L Lap Phi + x.grad Phi/2", maxdiff([&](double r) { return ll(r); },
    [&](double r) { return -r * I.d1(r) / 2; }, 0.01, 25), 4e-13);
  add("L_ddPhi", "L d_mu d_nu Phi + x_mu d_nu Phi/2 (l = 2)",
    maxdiff([&](double r) { return l2(r); }, [&](double r) { return -r * I.d1(r) / 2; }, 0.01, 25),
    4e-13);
  add("LT_dPhi", "L_T d_mu Phi + x_mu Phi/2", maxdiff([&](double r) { return lt(r); },
    [&](double r) { return -r * I(r) / 2; }, 0.01, 25), 3e-14);
  // The kernels applied at l >= 2 near the origin, where k_l s^2 ~ s^(1-l) (Fluct::apply integrates
  // in scaled form there): L (orth), L_T (orth) and G0 applied to f = Phi^2 cos(1.7 r) against a
  // direct quadrature of int_0^R s^2 K_l(r, s) f(s) ds (Gauss-Legendre on [0, r] and on geometric
  // panels of [r, R]) at the nodes of 0.001 <= r < 0.05 (f does not vanish as r^l at the origin,
  // where K_2 f behaves as r^2 ln r): the largest deviation relative to the largest value there.
  {
    PFun f = P([&](double r) { return I(r) * I(r) * std::cos(1.7 * r); });
    std::vector<double> xn = g.nodes();
    for (int l : {2, 3, 5, 8}) {
      double dev = 0;
      for (int kind = 0; kind < 3; ++kind) {
        std::vector<double> ap = kind == 2 ? F.apply_free(l, f).at_nodes()
            : (kind == 0 ? F : T).apply(l, f, Zm::orth).at_nodes();
        double em = 0, sc = 0;
        for (size_t i = 0; i < xn.size() && xn[i] < 0.05; ++i) {
          if (xn[i] < 0.001) continue;
          double r = xn[i], q = 0;
          std::vector<double> ed = {0, r}, xs, ws;
          for (double e = 1.5 * r; e < g.rmax(); e = 1.5 * e + 0.01) ed.push_back(e);
          ed.push_back(g.rmax());
          composite_gl(ed, 40, xs, ws);
          for (size_t j = 0; j < xs.size(); ++j) {
            double s = xs[j];
            double k = kind == 2 ? F.g0pw(l, r, s) : (kind == 0 ? F : T).ell(l, r, s, Zm::orth);
            q += ws[j] * s * s * k * f(s);
          }
          em = std::max(em, std::fabs(ap[i] - q));
          sc = std::max(sc, std::fabs(q));
        }
        dev = std::max(dev, em / sc);
      }
      add("apply_l" + std::to_string(l), "K_l f near the origin against a direct quadrature, l = "
        + std::to_string(l), dev, 1e-8);
    }
  }
  // The integral identities: int int Lap Phi L Lap Phi = -d(d-2)A/4, <d_1 Phi|L_T|d_1 Phi> = I2/4, and <B B>,
  // whose l = 0 and l = 2 radial parts J0 = int Lap Phi L Lap Phi, K2 = 4 pi int r^2 f2 L_2 f2 give
  // <B_mn B_rs> = a d_mn d_rs + b (d_mr d_ns + d_ms d_nr), a = J0/9 - 2 K2/45, b = K2/15, exactly
  // a = -A/4, b = A/4, and <e2(B)> = 3 (a - b) = -d(d-1)A/4.
  double J0 = rad([&](double r) { return I.lap(r) * ll(r); });
  double K2r = rad([&](double r) { return f2(r) * l2(r); });
  double aB = J0 / 9 - 2 * K2r / 45, bB = K2r / 15;
  double ctc = rad([&](double r) { return I.d1(r) * lt(r); }) / 3;
  add("LapLLap", "int int Lap Phi L Lap Phi + 3A/4", J0 + 0.75 * A, 4e-13);
  add("cTc", "<d_1 Phi|L_T|d_1 Phi> - I2/4", ctc - I2 / 4, 3e-14);
  add("BB_a", "<B_mn B_rs>: a + A/4", aB + A / 4, 4e-13);
  add("BB_b", "<B_mn B_rs>: b - A/4", bB - A / 4, 4e-13);
  add("e2B", "<e2(B)> + d(d-1)A/4", 3 * (aB - bB) + 1.5 * A, 1e-12);
  // The zero-mode sectors: L chi = chi/A (Gaussian), L_perp chi = 0 (delta); G_T^perp Phi = 0, (M_T
  // + |Phi><Phi|)^-1 Phi = Phi/I2, M_T Phi = 0 (residual of the grid Phi), M_T(x^2 Phi) = -2(d Phi
  // + 2 x.grad Phi) => G_T^perp (3 Phi + 2 x.grad Phi) = -x^2 Phi/2 + (K2/(2 I2)) Phi, symmetry of
  // G_T^perp.
  PFun lc = F.apply(1, dphi, Zm::orth), lcp = F.apply(1, dphi, Zm::perp);
  PFun gp = T.apply(0, phi, Zm::perp), go = T.apply(0, phi, Zm::orth);
  PFun gs = T.apply(0, P([&](double r) { return 3 * I(r) + 2 * r * I.d1(r); }), Zm::perp);
  auto zero = [](double) { return 0.; };
  add("L_chi", "L chi - chi/A", maxdiff([&](double r) { return lc(r); },
    [&](double r) { return I.d1(r) / A; }, 0.01, 25), 1e-13);
  add("Lperp_chi", "L_perp chi", maxdiff([&](double r) { return lcp(r); }, zero, 0.01, 25), 1e-13);
  add("GTperp_Phi", "G_T^perp Phi", maxdiff([&](double r) { return gp(r); }, zero, 0.01, 25),
    1e-13);
  add("GTo_Phi", "(M_T + |Phi><Phi|)^-1 Phi - Phi/I2", maxdiff([&](double r) { return go(r); },
    [&](double r) { return I(r) / I2; }, 0.01, 25), 1e-13);
  double e = 0;
  for (double r = 0.01; r < 25; r += 0.0173)
    e = std::max(e, std::fabs(-I.phi.d2(r) - 2 * I.phi.d1(r) / r + (1 - I(r) * I(r)) * I(r)));
  add("MT_Phi", "M_T Phi (spectral derivatives of the grid Phi)", e, 1e-12);
  add("GTperp_x2Phi", "G_T^perp (3 Phi + 2 x.grad Phi) + x^2 Phi/2 - (K2/(2 I2)) Phi",
    maxdiff([&](double r) { return gs(r); },
    [&](double r) { return -r * r * I(r) / 2 + K2 / (2 * I2) * I(r); }, 0.01, 25), 1e-13);
  PFun s1 = P([&](double r) { return I(r) * I(r); });
  PFun s2 = P([](double r) { return std::exp(-r * r); });
  PFun gs1 = T.apply(0, s1, Zm::perp), gs2 = T.apply(0, s2, Zm::perp);
  add("GTperp_sym", "<e^-r^2|G_T^perp|Phi^2> - <Phi^2|G_T^perp|e^-r^2>",
    rad([&](double r) { return s2(r) * gs1(r); }) - rad([&](double r) { return s1(r) * gs2(r); }),
    1e-14);
  // u = L 1 = 1 + L(3 Phi^2): int (u - 1) Phi = 0 (from L Phi), int u Lap Phi = 3 I1/2,
  // F2 = int (u - 1) = 3 int u Phi^2 (up to the tail beyond R).
  PFun v = F.apply(0, P([&](double r) { return 3 * I(r) * I(r); }), Zm::orth);
  add("u_Phi", "int (u - 1) Phi", rad([&](double r) { return v(r) * I(r); }), 4e-13);
  add("u_Lap", "int u Lap Phi - 3 I1/2", rad([&](double r) { return (1 + v(r)) * I.lap(r); })
    - 1.5 * I1, 4e-13);
  add("F2_twoways", "int (u - 1) - 3 int u Phi^2", rad([&](double r) { return v(r); })
    - 3 * rad([&](double r) { return (1 + v(r)) * I(r) * I(r); }), 4e-13);
  // The partial waves against Gel'fand-Yaglom: int r^2 V h_l(r, r) dr = -d/dmu ln D_l(mu)|_1 -
  // Tr_l Q, D_l from gy_mu (independent of the Green functions); in the zero-mode sector the zero
  // mode is divided out, -d/dmu ln(D/lambda_0) = -D''/(2 D') + l2/(2 l1), lambda_0' = l1 =
  // -<chi|V|chi> / <chi|chi>, lambda_0'' = l2 = -2 <V chi|G_perp|V chi> / <chi|chi>.
  for (int cv : {1, 3}) {
    const Fluct &FF = cv == 1 ? T : F;
    int lzm = cv == 1 ? 0 : 1;
    std::vector<int> ls = {0, 1, 2, 3, 5};
    if (cv == 1) ls = {0, 1, 2, 3, 5, 10, 20};
    for (int l : ls) {
      Zm zm = l == lzm ? Zm::perp : Zm::orth;
      Fn V = [&](double r) { return cv * I(r) * I(r); };
      double lhs = P([&](double r) { return r * r * V(r) * FF.hpw(l, r, r, zm); }).integral();
      double trq = P([&](double r) { return r * r * V(r) * FF.g0pw(l, r, r); }).integral();
      double D1, D2, rhs;
      dmu([&](double mu) { return gy_mu(I, cv, l, mu); }, 0.04, D1, D2);
      if (l != lzm) {
        rhs = -D1 / gy_mu(I, cv, l, 1) - trq;
      } else {
        Fn chi = [&](double r) { return cv == 1 ? I(r) : I.d1(r); };
        PFun vchi = P([&](double r) { return V(r) * chi(r); });
        PFun gv = FF.apply(l, vchi, Zm::perp);
        double nc = P([&](double r) { return r * r * chi(r) * chi(r); }).integral();
        double a1 = -P([&](double r) { return r * r * chi(r) * vchi(r); }).integral() / nc;
        double a2 = -2 * P([&](double r) { return r * r * vchi(r) * gv(r); }).integral() / nc;
        rhs = -D2 / (2 * D1) + a2 / (2 * a1) - trq;
      }
      std::string n = std::string(cv == 1 ? "sumrule_T" : "sumrule_L") + std::to_string(l);
      add(n, std::string(cv == 1 ? "transverse" : "longitudinal") + " l = " + std::to_string(l)
        + (l == lzm ? " (zero mode)" : "") + ": int r^2 V h_l - GY", lhs - rhs, 1e-11);
    }
  }
  // The transverse l = 0 sector by reduction of order on its zero mode (pinv0_ro), against the
  // separable pseudo-inverse, for several sources.
  PFun HTp = T.hcoinc_pfun(Zm::perp, 320, {4, 6, 8});
  std::vector<std::pair<std::string, Fn>> srcs = {{"Phi^2", [&](double r) { return I(r) * I(r); }},
    {"Phi^3", [&](double r) { return std::pow(I(r), 3); }},
    {"exp(-r^2)", [](double r) { return std::exp(-r * r); }},
    {"3 Phi + 2 r Phi'", [&](double r) { return 3 * I(r) + 2 * r * I.d1(r); }},
    {"Phi^2 H_T", [&](double r) { return I(r) * I(r) * HTp(r); }}};
  double ero = 0;
  for (auto &s : srcs) {
    double yR, ypi;
    PFun a = T.apply(0, P(s.second), Zm::perp), b = pinv0_ro(I, s.second, 0, yR, ypi);
    ero = std::max(ero, maxdiff([&](double r) { return a(r); }, [&](double r) { return b(r); },
      0.001, 30));
  }
  add("GTperp_ro", "G_T^perp (5 sources) - reduction of order, max over r", ero, 1e-13);
  // The resummed coincident kernels (L = 320, tail 4,6,8) against the plain sums (L = 640, no
  // subtraction, tail 2,4,6), r >= 0.1 (the integrals carry r^2).
  double eh = 0, eht = 0;
  for (double r : {0.1, 0.3, 0.6, 1., 1.5, 2., 3., 4., 6., 8., 12.}) {
    eh = std::max(eh, std::fabs(F.hcoinc(r, 320, Zm::orth, {4, 6, 8})
      - F.hcoinc(r, 640, Zm::orth, {2, 4, 6}, false)));
    eht = std::max(eht, std::fabs(T.hcoinc(r, 320, Zm::perp, {4, 6, 8})
      - T.hcoinc(r, 640, Zm::perp, {2, 4, 6}, false)));
  }
  add("H_resummed", "H(x, x): resummed - plain sum, r >= 0.1", eh, 5e-11);
  add("HT_resummed", "H_T(x, x): resummed - plain sum, r >= 0.1", eht, 5e-11);
  // Report.
  bool ok = true;
  printf("\n  %-14s %-66s %10s %8s\n", "name", "identity", "deviation", "tol");
  for (const Ident &x : id) {
    bool good = std::fabs(x.dev) <= x.tol;
    ok = ok && good;
    printf("  %-14s %-66s %10.1e %8.0e %s\n", x.name.c_str(), x.what.c_str(), x.dev, x.tol,
      good ? "" : "FAILED");
  }
  // Renormalized determinants (Gel'fand-Yaglom; two grids, tails at L/4, L/2, two models).
  double omega[2], oerr[2];
  for (int k = 0; k < 2; ++k) {
    double cv = k ? 3 : 1;
    int lzm = k ? 1 : 0;
    std::vector<double> vals;
    for (const Instanton *J : {&Ia, &I}) {
      Gy G = gelfand_yaglom(*J, cv, lzm, 320);
      for (int LL : {80, 160})
        for (auto pw : {std::vector<double>{2, 4, 6}, std::vector<double>{2, 4, 6, 8}})
          vals.push_back(G.sign * std::exp(omega_ln(3, G, LL, pw)));
    }
    omega[k] = vals[0];
    oerr[k] = 0;
    for (double x : vals) oerr[k] = std::max(oerr[k], std::fabs(x - vals[0]));
  }
  printf("\nRenormalized determinants: Omega_R transverse %.12f +- %.1e, longitudinal %.12f +- %.1e"
    "\n", omega[0], oerr[0], omega[1], oerr[1]);
  // The same one-point integrals in d = 1 (Phi = sqrt2 sech x), for ../data/integrals-d1.json.
  Grid gd1 = Grid::make(36, 20, 0.5);
  Instanton I1d(1, gd1);
  Fluct F1(I1d, 3, 1, 1), T1(I1d, 1, 0, 1);
  Vals d1[2];
  onepoint(F1, T1, 1, {}, d1);
  printf("d = 1: Phi(0) - sqrt2 %.1e; the one-point integrals are in the JSON output\n",
    I1d.phi0 - std::sqrt(2.));
  printf("\n%s: %zu identities, %.0f s\n", ok ? "all hold" : "SOME FAIL", id.size(), now() - t0);
  Out o;
  if (!out.empty()) {
    if (!o.open(out)) return 1;
    fprintf(o.f, "{\n  \"identities\": {");
    for (size_t k = 0; k < id.size(); ++k)
      fprintf(o.f, "%s\n    \"%s\": [%.3e, %.0e]", k ? "," : "", id[k].name.c_str(), id[k].dev,
        id[k].tol);
    fprintf(o.f, "\n  },\n  \"determinants\": {\"OmegaR_T\": [%.15g, %.2g], \"OmegaR_L\": [%.15g, "
      "%.2g]},\n  \"d1\": {", omega[0], oerr[0], omega[1], oerr[1]);
    const char *gn[4] = {"gaussian-delta", "gaussian-gaussian1", "delta-delta", "delta-gaussian1"};
    for (int gi = 0; gi < 4; ++gi) {
      const Vals &w = d1[gi / 2];
      std::string sfx = gi % 2 ? "_o" : "_p";
      fprintf(o.f, "%s\n    \"%s\": {", gi ? "," : "", gn[gi]);
      bool first = true;
      for (auto &kv : w) {
        std::string k = kv.first;
        if (k.size() > 2 && k[k.size() - 2] == '_') {
          if (k.substr(k.size() - 2) != sfx) continue;
          k = k.substr(0, k.size() - 2);
        }
        fprintf(o.f, "%s\"%s\": %.17g", first ? "" : ", ", k.c_str(), kv.second);
        first = false;
      }
      fprintf(o.f, "}");
    }
    fprintf(o.f, "\n  }\n}\n");
    o.close();
  }
  return ok ? 0 : 1;
}

// Mode mpr.
// The diagrams of Malatesta, Parisi and Rizzo, Eqs. (104) and (107a)-(107c), with H(x, x) and D_H
// for their propagator L67 (Zm::orth) and for L76 (Zm::mpr), and the sunset S of both with -s.
static int mode_mpr(bool with_s, int nth, const std::string &out) {
  double t0 = now();
  Grid g = Grid::make(36, 24, 0.25);
  Instanton I(3, g);
  Fluct F(I, 3, 1, 320);
  double A = I.a();
  auto rad = [&](const Fn &f) { return radint(g, 3, f); };
  PFun lap = PFun::from(g, [&](double r) { return I.lap(r); });
  PFun ll = F.apply(0, lap, Zm::orth);
  double c107 = rad([&](double r) { return I.lap(r) * ll(r); });
  double norm2 = rad([&](double r) { return std::pow(r * I(r) * I.d1(r), 2); });
  Vals v[2];
  for (int k = 0; k < 2; ++k) {
    Zm zm = k ? Zm::mpr : Zm::orth;
    PFun H = F.hcoinc_pfun(zm, 320, {4, 6, 8});
    PFun phiH = PFun::from(g, [&](double r) { return I(r) * H(r); });
    PFun tau = F.apply(0, phiH, Zm::orth);
    v[k]["104"] = rad([&](double r) { return H(r) * H(r); });
    v[k]["107a"] = rad([&](double r) { return phiH(r) * tau(r); });
    v[k]["107b"] = -0.5 * rad([&](double r) { return r * I.d1(r) * phiH(r); });
    v[k]["107c"] = c107;
    if (with_s) {
      std::vector<int> Ls = {80, 160};
      XYMulti f = [&](const XYPoint &q, double G, const double *const *h, double *acc) {
        double ff = q.w * I(q.r) * I(q.rp);
        for (int j = 0; j < 2; ++j) {
          double Hv = h[0][j];
          acc[j] += ff * (3 * G * G * Hv + 3 * G * Hv * Hv + Hv * Hv * Hv);
        }
      };
      std::vector<double> s = xy_multi({&F}, d3_points(12, 12, 12), Ls, true, 2, f, nth, zm);
      v[k]["S"] = richardson(s[0], s[1], 4);
      v[k]["S_err"] = std::fabs(v[k]["S"] - s[1]);
    }
  }
  Out o;
  if (!o.open(out)) return 1;
  fprintf(o.f, "{\n  \"A\": %.17g,\n  \"norm2_Phi_xgradPhi\": %.17g", A, norm2);
  const char *names[2] = {"L67", "L76"};
  for (int k = 0; k < 2; ++k) {
    fprintf(o.f, ",\n  \"%s\": {", names[k]);
    bool first = true;
    for (auto &kv : v[k]) {
      fprintf(o.f, "%s\"%s\": %.17g", first ? "" : ", ", kv.first.c_str(), kv.second);
      first = false;
    }
    fprintf(o.f, "}");
  }
  fprintf(o.f, "\n}\n");
  o.close();
  fprintf(stderr, "integrals mpr: %.0f s\n", now() - t0);
  return 0;
}

static int usage() {
  fprintf(stderr, "usage: integrals full [-t THREADS] [-c CONSTANTS] [-i INDEPENDENT] [-o FILE]\n"
    "       integrals quick [-t THREADS] [-o FILE]\n"
    "       integrals identities [-o FILE]\n"
    "       integrals mpr [-s] [-t THREADS] [-o FILE]\n");
  return 2;
}

int main(int argc, char **argv) {
  if (argc < 2) return usage();
  std::string mode = argv[1], out, constants, independent;
  int nth = 2;
  bool with_s = false;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-s") {
      with_s = true;
    } else if (i + 1 < argc && (a == "-t" || a == "-o" || a == "-c" || a == "-i")) {
      std::string v = argv[++i];
      if (a == "-t") nth = std::max(1, atoi(v.c_str()));
      if (a == "-o") out = v;
      if (a == "-c") constants = v;
      if (a == "-i") independent = v;
    } else {
      fprintf(stderr, "integrals: unknown option %s\n", a.c_str());
      return usage();
    }
  }
  if (mode == "full" || mode == "quick")
    return mode_integrals(mode == "quick", nth, constants, independent, out);
  if (mode == "identities") return mode_identities(out);
  if (mode == "mpr") return mode_mpr(with_s, nth, out);
  fprintf(stderr, "integrals: unknown mode %s\n", mode.c_str());
  return usage();
}

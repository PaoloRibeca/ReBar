/*
    integrals_d1.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The d = 1 instanton integrals of the two-loop formulas, in four gauges, from the closed-form Poeschl-Teller Green
    functions. The instanton is Phi = sqrt(2) sech x, the solution of
    -Phi'' + Phi - Phi^3 = 0 (quartic coupling g phi^4/4, mass 1); the
    longitudinal operator M = -d^2 + 1 - 6 sech^2 has the zero mode Phi'
    (A = |Phi'|^2 = 4/3), the transverse one M_T = -d^2 + 1 - 2 sech^2
    the zero mode Phi (I2 = |Phi|^2 = 4). The propagators are
      L(x,y) = GL(x,y) + s_t Phi'(x) Phi'(y),
      L_T(x,y) = GT(x,y) + s_r Phi(x) Phi(y),
    with the Green functions on the complement of the zero modes (for s
    < t, a = tanh s, b = tanh t)
      GT(s,t) = [e^s sech t + e^-t sech s - (t-s+1) sech s sech t]/4,
      GL(s,t) = -e^-(t-s) [P'Q + PQ' - (t-s+1/3) PQ]/12,
      P = 3a(a-1), P' = 2-3a, Q = 3b(b+1), Q' = 2+3b,
    and G0(x) = exp(-|x|)/2. The gauges, '<translations>-<rotations>':
      delta-delta          s_t = 0,     s_r = 0     (delta gauges)
      gaussian-delta       s_t = 9/16,  s_r = 0     (Gaussian, 1/A^2)
      delta-gaussian1      s_t = 0,     s_r = 1/16  (kappa = 1, 1/I2^2)
      gaussian2-gaussian2  s_t = 9/64,  s_r = 1/64  (kappa = 2 for both)
    The integrals (names as in the formulas of instanton/: the Gaussian
    two-point pieces F2, F2T, the vacuum diagrams VLL ... HT2, the
    one-point pieces uA ... uD, the x^2 moments for eta x2A ... Q2T, ...)
    are computed in long double with composite Gauss-Legendre rules on
    [-50, 50], the kink x = y on a panel edge: a 16-point rule on panels
    <= 1 and a 22-point rule on panels <= 0.7 (the values), whose largest
    difference is printed; also the exact identities L Phi = -(Phi + x
    Phi')/2, L Phi'' = -x Phi'/2, L_T Phi' = -x Phi/2, L_T Phi = s_r I2
    Phi, and exact values of some integrals (g_PP = -1, cTc = I2/4, ...,
    MPR's d = 1 diagrams 13/168, -71/2016, -319/420 in the delta gauge).
    The four gauges share every transcendental function of a pair (x, y),
    which is computed once.

    usage:
      integrals_d1 [--quick] [--json FILE]
    prints, for every gauge, "# ..." comments and "name value" lines; with
    --json writes them as instanton/data/integrals-d1.json; --quick: only
    the 16-point rule (to about 1e-16 of the values). About 30 s, quick
    5 s.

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

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

typedef long double R;
static const R PI = 3.141592653589793238462643383279502884L;
static const R S2 = 1.414213562373095048801688724209698079L;
static const R A = 4.0L / 3, I1 = S2 * PI, I2 = 4;
static const R J1 = S2 * PI * PI * PI / 4;
static const R XR = 50;
static const int NG = 4;
static const char *const GAUGE_NAMES[NG] = {"delta-delta", "gaussian-delta", "delta-gaussian1",
  "gaussian2-gaussian2"};
static const R ST[NG] = {0, 9.0L / 16, 0, 9.0L / 64}, SR[NG] = {0, 0, 1.0L / 16, 1.0L / 64};
static const char *const NAMES[] = {"VLL", "VLT", "VTT", "EL", "ET", "g_aa", "g_ab", "g_ba", "g_bb",
  "g_aP", "g_bP", "g_aD", "g_bD", "g_PP", "g_PD", "g_DD", "SunL", "SunT", "Sun0", "cTc", "PTP",
  "uA", "uB", "uP", "uD", "F2", "F2T", "x2A", "x2B", "x2P", "x2D", "Q2", "Q2T", "PH", "KP", "PT",
  "KT", "H2", "HHT", "HT2", "ZLf", "ZT", "X2u", "X2uT", "P2uT", "PuT"};
static const int NV = sizeof(NAMES) / sizeof(NAMES[0]);

static void gauss_legendre(int n, std::vector<R> &x, std::vector<R> &w) {
  x.resize(n);
  w.resize(n);
  for (int i = 0; i < (n + 1) / 2; i++) {
    R z = cosl(PI * (i + 0.75L) / (n + 0.5L)), pp = 0;
    for (int it = 0; it < 100; it++) {
      R p1 = 1, p2 = 0;
      for (int j = 1; j <= n; j++) {
        const R p3 = p2;
        p2 = p1;
        p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1);
      const R z1 = z;
      z = z1 - p1 / pp;
      if (fabsl(z - z1) < 1e-19L) break;
    }
    x[i] = -z;
    x[n - 1 - i] = z;
    w[i] = w[n - 1 - i] = 2 / ((1 - z * z) * pp * pp);
  }
}

// A composite rule: n points on each of the equal panels <= h of [a, b].
struct Rule {
  int n;
  R h;
  std::vector<R> t, w;
  Rule(int n_, R h_) : n(n_), h(h_) { gauss_legendre(n, t, w); }
  void nodes(R a, R b, std::vector<R> &x, std::vector<R> &wt) const {
    x.clear();
    wt.clear();
    if (b <= a) return;
    const int np = (int)ceill((b - a) / h);
    const R d = (b - a) / np;
    for (int p = 0; p < np; p++) {
      const R lo = a + p * d;
      for (int i = 0; i < n; i++) {
        x.push_back(lo + 0.5L * d * (t[i] + 1));
        wt.push_back(0.5L * d * w[i]);
      }
    }
  }
};

// The functions of one point that the Green functions and the integrands need.
struct Point {
  R x, th, sh, ex, emx, omt, opt, phi, dphi, ddphi;
  explicit Point(R x_) : x(x_) {
    th = tanhl(x);
    sh = 1 / coshl(x);
    ex = expl(x);
    emx = expl(-x);
    omt = 2 / (1 + expl(2 * x)); // 1 - tanh x
    opt = 2 / (1 + expl(-2 * x)); // 1 + tanh x
    phi = S2 * sh;
    dphi = -S2 * th * sh;
    ddphi = S2 * (sh - 2 * sh * sh * sh);
  }
};

// GL and GT for lo.x <= hi.x, with emd = exp(-(hi.x - lo.x)).
static R gl_perp(const Point &lo, const Point &hi, R emd) {
  const R a = lo.th, b = hi.th, d = hi.x - lo.x;
  const R p = -3 * a * lo.omt, pk = 2 - 3 * a, q = 3 * b * hi.opt, qk = 2 + 3 * b;
  return -emd * (pk * q + p * qk - (d + 1.0L / 3) * p * q) / 12;
}
static R gt_perp(const Point &lo, const Point &hi) {
  return 0.25L * (lo.ex * hi.sh + hi.emx * lo.sh - (hi.x - lo.x + 1) * lo.sh * hi.sh);
}

// The inner integrals, as functions of the outer point x.
enum { U, UT, LA, LB, LP, LD, SL, STT, S0, LX2, Q, QT, LTD1, LTP, ZL, ZTT, NI };

struct Pass {
  std::vector<R> val[NG];
  R err[NG][4];
  std::string head;
};

static Pass run_pass(int pass) {
  Pass out;
  const Rule rule(pass == 0 ? 16 : 22, pass == 0 ? 1.0L : 0.7L);
  std::vector<R> xs, ws;
  rule.nodes(-XR, XR, xs, ws);
  const int n = xs.size();
  std::vector<Point> px;
  for (int i = 0; i < n; i++) px.emplace_back(xs[i]);
  // L(x,x), L_T(x,x)
  std::vector<R> ld[NG], ltd[NG];
  for (int i = 0; i < n; i++) {
    const R e0 = expl(-(px[i].x - px[i].x)), gl = gl_perp(px[i], px[i], e0),
      gt = gt_perp(px[i], px[i]);
    for (int g = 0; g < NG; g++) {
      ld[g].push_back(gl + ST[g] * px[i].dphi * px[i].dphi);
      ltd[g].push_back(gt + SR[g] * px[i].phi * px[i].phi);
    }
  }
  std::vector<std::vector<R>> f[NG];
  for (int g = 0; g < NG; g++) f[g].assign(NI, std::vector<R>(n, 0));
  std::vector<R> ys, vs;
  for (int i = 0; i < n; i++) {
    const Point &p = px[i];
    const R x = p.x;
    R a[NG][NI] = {{0}};
    for (int side = 0; side < 2; side++) {
      if (side == 0) rule.nodes(-XR, x, ys, vs); else rule.nodes(x, XR, ys, vs);
      for (size_t j = 0; j < ys.size(); j++) {
        const Point q(ys[j]);
        const R y = q.x, v = vs[j];
        const Point &lo = y < x ? q : p, &hi = y < x ? p : q;
        const R emd = expl(-(hi.x - lo.x)), gl = gl_perp(lo, hi, emd), gt = gt_perp(lo, hi),
          g0 = 0.5L * emd;
        const R e0 = expl(-(y - y)), gly = gl_perp(q, q, e0), gty = gt_perp(q, q), ph = q.phi;
        for (int g = 0; g < NG; g++) {
          const R l = gl + ST[g] * p.dphi * q.dphi, lt = gt + SR[g] * p.phi * q.phi;
          const R ldy = gly + ST[g] * q.dphi * q.dphi, ltdy = gty + SR[g] * q.phi * q.phi;
          R *s = a[g];
          s[U] += v * (l - g0);
          s[UT] += v * (lt - g0);
          s[LA] += v * l * ph * ldy;
          s[LB] += v * l * ph * ltdy;
          s[LP] += v * l * ph;
          s[LD] += v * l * q.ddphi;
          s[SL] += v * l * l * l * ph;
          s[STT] += v * l * lt * lt * ph;
          s[S0] += v * g0 * g0 * g0 * ph;
          s[LX2] += v * l * y * y;
          s[Q] += v * (x - y) * (x - y) * (l - g0);
          s[QT] += v * (x - y) * (x - y) * (lt - g0);
          s[LTD1] += v * lt * q.dphi;
          s[LTP] += v * lt * ph;
          s[ZL] += v * l * ph * ph * y;
          s[ZTT] += v * lt * ph * ph * y;
        }
      }
    }
    // u = L 1 = 1 + int (L - G0): the free part integrates to exactly 1 over the real line, and
    // L - G0 decays in both arguments, so that its part outside [-XR, XR] is negligible
    for (int g = 0; g < NG; g++) {
      for (int k = 0; k < NI; k++) f[g][k][i] = a[g][k];
      f[g][U][i] += 1;
      f[g][UT][i] += 1;
    }
  }
  char buf[256];
  snprintf(buf, sizeof buf,
    "pass %d: %d-point Gauss-Legendre, panels <= %.2Lf, range [-%.0Lf, %.0Lf], %d outer nodes",
    pass, rule.n, rule.h, XR, XR, n);
  out.head = buf;
  for (int g = 0; g < NG; g++) {
    const std::vector<std::vector<R>> &F = f[g];
    R e1 = 0, e2 = 0, e3 = 0, e4 = 0;
    for (int i = 0; i < n; i++) {
      const R x = px[i].x;
      if (fabsl(x) < 10) {
        e1 = fmaxl(e1, fabsl(F[LP][i] + 0.5L * (px[i].phi + x * px[i].dphi)));
        e2 = fmaxl(e2, fabsl(F[LD][i] + 0.5L * x * px[i].dphi));
        e3 = fmaxl(e3, fabsl(F[LTD1][i] + 0.5L * x * px[i].phi));
        e4 = fmaxl(e4, fabsl(F[LTP][i] - SR[g] * I2 * px[i].phi));
      }
    }
    out.err[g][0] = e1;
    out.err[g][1] = e2;
    out.err[g][2] = e3;
    out.err[g][3] = e4;
    std::vector<R> s(NV, 0);
    for (int i = 0; i < n; i++) {
      const R x = px[i].x, w = ws[i], ph = px[i].phi, dp = px[i].dphi, dd = px[i].ddphi;
      const R lx = ld[g][i], ltx = ltd[g][i], aa = ph * lx, bb = ph * ltx;
      const R h = lx - 0.5L, ht = ltx - 0.5L, u = F[U][i], ut = F[UT][i];
      const R vals[] = {lx * lx - 0.25L, lx * ltx - 0.25L, ltx * ltx - 0.25L, h, ht, aa * F[LA][i],
        aa * F[LB][i], bb * F[LA][i], bb * F[LB][i], aa * F[LP][i], bb * F[LP][i], aa * F[LD][i],
        bb * F[LD][i], ph * F[LP][i], ph * F[LD][i], dd * F[LD][i], ph * F[SL][i], ph * F[STT][i],
        ph * F[S0][i], dp * F[LTD1][i], ph * F[LTP][i], u * aa, u * bb, u * ph, u * dd, u - 1,
        ut - 1, F[LX2][i] * aa, F[LX2][i] * bb, F[LX2][i] * ph, F[LX2][i] * dd, F[Q][i], F[QT][i],
        ph * ph * h, ph * x * dp * h, ph * ph * ht, ph * x * dp * ht, h * h, h * ht, ht * ht,
        x * F[ZL][i], x * F[ZTT][i], x * x * (u - 1), x * x * (ut - 1), ph * ph * ut, ph * ut};
      for (int k = 0; k < NV; k++) s[k] += w * vals[k];
    }
    out.val[g] = s;
  }
  return out;
}

static std::string fmt(const char *f, R a) {
  char buf[64];
  snprintf(buf, sizeof buf, f, a);
  return buf;
}

int main(int argc, char **argv) {
  bool quick = false;
  std::string json;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--quick")) quick = true;
    else if (!strcmp(argv[i], "--json") && i + 1 < argc) json = argv[++i];
    else {
      fprintf(stderr, "usage: integrals_d1 [--quick] [--json FILE]\n");
      return 1;
    }
  }
  std::vector<Pass> passes;
  for (int pass = 0; pass < (quick ? 1 : 2); pass++) passes.push_back(run_pass(pass));
  const Pass &last = passes.back();
  // Per gauge: the comments (log) and the values.
  std::vector<std::string> log[NG], key[NG], val[NG];
  for (int g = 0; g < NG; g++) {
    for (const Pass &ps : passes) {
      log[g].push_back(ps.head);
      log[g].push_back("identities (|x| < 10): max|L Phi + (Phi + x Phi')/2| = "
        + fmt("%.1Le", ps.err[g][0]) + ", max|L Phi'' + x Phi'/2| = " + fmt("%.1Le", ps.err[g][1])
        + ", max|L_T Phi' + x Phi/2| = " + fmt("%.1Le", ps.err[g][2])
        + ", max|L_T Phi - s_r I2 Phi| = " + fmt("%.1Le", ps.err[g][3]));
    }
    const char *const ckey[] = {"s_t", "s_r", "A", "I1", "I2", "J1", "H3"};
    const R cval[] = {ST[g], SR[g], A, I1, I2, J1, J1 - 2 * I1};
    for (int k = 0; k < 7; k++) {
      key[g].push_back(ckey[k]);
      val[g].push_back(fmt("%.21Le", cval[k]));
    }
    const std::vector<R> &v = last.val[g];
    for (int k = 0; k < NV; k++) {
      key[g].push_back(NAMES[k]);
      val[g].push_back(fmt("%.21Le", v[k]));
    }
    if (!quick) {
      R maxd = 0;
      for (int k = 0; k < NV; k++) maxd = fmaxl(maxd, fabsl(v[k] - passes[0].val[g][k]));
      log[g].push_back("max |fine - coarse| over all integrals: " + fmt("%.2Le", maxd));
    }
    log[g].push_back("exact: g_PP + 1 = " + fmt("%.1Le", v[13] + 1) + ", g_PD - 1 = "
      + fmt("%.1Le", v[14] - 1) + ", g_DD - A/4 = " + fmt("%.1Le", v[15] - A / 4)
      + ", cTc - I2/4 = " + fmt("%.1Le", v[19] - I2 / 4) + ", uP = " + fmt("%.1Le", v[23])
      + ", uD - I1/2 = " + fmt("%.1Le", v[24] - I1 / 2) + ", x2P - J1 = " + fmt("%.1Le", v[29] - J1)
      + ", x2D - 3 J1/2 = " + fmt("%.1Le", v[30] - 1.5L * J1) + ", g_ab - g_ba = "
      + fmt("%.1Le", v[6] - v[7]));
    log[g].push_back("MPR d = 1 (s_t = 0): g_aa - 13/168 = " + fmt("%.1Le", v[5] - 13.0L / 168)
      + ", SunL + 71/2016 = " + fmt("%.1Le", v[16] + 71.0L / 2016) + ", VLL + 319/420 = "
      + fmt("%.1Le", v[0] + 319.0L / 420));
    printf("gauge %s\n", GAUGE_NAMES[g]);
    for (const auto &l : log[g]) printf("# %s\n", l.c_str());
    for (size_t k = 0; k < key[g].size(); k++)
      printf("%s %s\n", key[g][k].c_str(), val[g][k].c_str());
  }
  if (json.empty()) return 0;
  FILE *fj = fopen(json.c_str(), "w");
  if (!fj) {
    fprintf(stderr, "integrals_d1: cannot write %s\n", json.c_str());
    return 1;
  }
  fprintf(fj, "{\n \"_comment\": \"The d = 1 instanton integrals (Phi = sqrt2 sech t; closed-form "
    "Poeschl-Teller Green functions, composite Gauss-Legendre in long double), in four gauges: "
    "'<translations>-<rotations>', where 'gaussian' is MPR's (s_t = 9/16), 'gaussian2' kappa = 2 "
    "(s_t = 9/64, s_r = 1/64), 'gaussian1' kappa = 1 for the rotations (s_r = 1/16), 'delta' the "
    "delta gauge.  Keys as in instanton/formula (P of formula.unreduced/reduced).  Written by "
    "instanton/exact/integrals_d1%s.\",\n \"gauges\": {\n",
    quick ? " --quick" : "");
  for (int g = 0; g < NG; g++) {
    fprintf(fj, "  \"%s\": {\n   \"values\": {\n", GAUGE_NAMES[g]);
    for (size_t k = 0; k < key[g].size(); k++)
      fprintf(fj, "    \"%s\": \"%s\"%s\n", key[g][k].c_str(), val[g][k].c_str(),
        k + 1 < key[g].size() ? "," : "");
    fprintf(fj, "   },\n   \"log\": [\n");
    for (size_t k = 0; k < log[g].size(); k++)
      fprintf(fj, "    \"%s\"%s\n", log[g][k].c_str(), k + 1 < log[g].size() ? "," : "");
    fprintf(fj, "   ]\n  }%s\n", g + 1 < NG ? "," : "");
  }
  fprintf(fj, " }\n}\n");
  if (fclose(fj)) {
    fprintf(stderr, "integrals_d1: error writing %s\n", json.c_str());
    return 1;
  }
  return 0;
}

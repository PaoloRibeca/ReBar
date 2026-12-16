/*
    check.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The foundations of the integrator in partial waves against known
    answers.
      rebar-integrate.waves-check free LMAX
    the free functions ln i_l, ln k_l, i_l'/i_l, k_l'/k_l of inst.cpp's
    free_logs against an independent computation in __float128 (the power
    series of i_l and the finite sum of k_l, both of positive terms), and
    G0 = sum_l kappa_l P_l g0_l;
      rebar-integrate.waves-check kern L NPAIRS TABLE
    L_l, L_T,l: D_l against Gel'fand-Yaglom, and H = L - G0 at NPAIRS
    pairs (generic and near coincidence) against the propagator table
    TABLE (instanton/tropical's build/s3-h025.bin), both gauges; H(x, x)
    against inst's hcoinc and the table, and H2, HT2, HHT against
    instanton/data/integrals-d3.json;
      rebar-integrate.waves-check grid L
    the radial kernels on the grids 36/24/0.25 and 40/28/0.25;
      rebar-integrate.waves-check brute L
    one partial wave of a ring of three points by the scaled cumulative
    integrals against a brute-force quadrature;
      rebar-integrate.waves-check apply L
    the scaled apply K_l f against a direct quadrature with the free
    logarithms, and against inst's Fluct::apply.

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

#include "pw.hpp"
#include "kern.hpp"

#include <chrono>
#include <quadmath.h>
#include <random>
#include <string>

using namespace pw;
typedef __float128 Q;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ln i_l(r) by its power series (positive terms): i_l = r^l / (2l+1)!! sum_k (r^2/2)^k / (k!
// prod_j=1..k (2l+2j+1)).
static Q ln_i(int l, Q r) {
  Q s = 1, t = 1, x = r * r / 2;
  for (int k = 1; k < 100000; ++k) {
    t *= x / ((Q)k * (2 * l + 2 * k + 1));
    s += t;
    if (t < s * (Q)1e-36) break;
  }
  Q lf = 0;
  for (int j = 0; j <= l; ++j) lf += logq((Q)(2 * j + 1));
  return l * logq(r) - lf + logq(s);
}
// ln k_l(r) by the finite sum k_l = e^-r / r sum_j=0..l (l+j)! / (j! (l-j)! (2r)^j).
static Q ln_k(int l, Q r) {
  std::vector<Q> lt(l + 1);
  Q mx = (Q)-1e300;
  for (int j = 0; j <= l; ++j) {
    lt[j] = lgammaq((Q)(l + j + 1)) - lgammaq((Q)(j + 1)) - lgammaq((Q)(l - j + 1))
        - j * logq(2 * r);
    mx = std::max(mx, lt[j]);
  }
  Q s = 0;
  for (int j = 0; j <= l; ++j) s += expq(lt[j] - mx);
  return -r - logq(r) + mx + logq(s);
}

static int free_test(int Lmax) {
  std::vector<int> ls = {0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 320, 640, 1000, 1500, 2000};
  std::vector<double> rs = {1e-5, 1e-4, 1e-3, 0.01, 0.03, 0.1, 0.3, 1, 2, 3, 5, 8, 12, 16, 20, 25,
    30, 36};
  printf("# free functions against __float128: max over r in [1e-5, 36] of |d ln i|, |d ln k|,"
         " |d yu / yu|, |d yw / yw|\n# l dlni dlnk dyu dyw\n");
  std::vector<double> li(Lmax + 2), lk(Lmax + 2), yu(Lmax + 2), yw(Lmax + 2);
  double gmax[4] = {0, 0, 0, 0};
  for (int l : ls) {
    if (l > Lmax) break;
    double m[4] = {0, 0, 0, 0};
    for (double r : rs) {
      free_logs(3, r, l + 1, li.data(), lk.data(), yu.data(), yw.data());
      Q a = ln_i(l, r), a1 = ln_i(l + 1, r), b = ln_k(l, r), b1 = ln_k(l + 1, r);
      Q yur = expq(a1 - a) + (Q)l / r, ywr = (Q)l / r - expq(b1 - b);
      double d[4] = {std::fabs(li[l] - (double)a), std::fabs(lk[l] - (double)b),
        std::fabs(yu[l] / (double)yur - 1), std::fabs(yw[l] / (double)ywr - 1)};
      for (int k = 0; k < 4; ++k) m[k] = std::max(m[k], d[k]), gmax[k] = std::max(gmax[k], d[k]);
    }
    printf("%d %.2e %.2e %.2e %.2e\n", l, m[0], m[1], m[2], m[3]);
  }
  printf("# all: %.2e %.2e %.2e %.2e\n", gmax[0], gmax[1], gmax[2], gmax[3]);
  // closed forms of l = 0, 1
  double e0 = 0, e1 = 0;
  for (double r : {0.01, 0.5, 2., 7.})
    for (double rp : {0.02, 1., 3., 9.}) {
      double rl = std::min(r, rp), rg = std::max(r, rp);
      double g0 = std::sinh(rl) * std::exp(-rg) / (rl * rg);
      double g1 = (rl * std::cosh(rl) - std::sinh(rl)) / (rl * rl) * std::exp(-rg) * (1 + rg) /
          (rg * rg);
      free_logs(3, rl, 1, li.data(), lk.data(), yu.data(), yw.data());
      double a0 = li[0], a1 = li[1];
      free_logs(3, rg, 1, li.data(), lk.data(), yu.data(), yw.data());
      e0 = std::max(e0, std::fabs(std::exp(a0 + lk[0]) / g0 - 1));
      e1 = std::max(e1, std::fabs(std::exp(a1 + lk[1]) / g1 - 1));
    }
  printf("# g0_0, g0_1 against sinh(r<) e^-r> / (r r'), (r< cosh r< - sinh r<) e^-r> (1 + r>) / "
         "(r<^2 r>^2): %.2e %.2e\n", e0, e1);
  // G0 = sum_l kappa_l P_l(z) g0_l
  std::mt19937_64 rng(119);
  std::uniform_real_distribution<double> U(0, 1);
  // binned by delta = ln(r> / r<): the terms fall like e^(-l delta) l^(-1/2) (P_l), so that the
  // pointwise sum converges geometrically away from r = r' and only like l^(-1/2) at r = r'
  std::vector<double> rhob = {0, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1, 3};
  std::vector<int> cuts = {40, 80, 160, 320, 640, 1000, 2000};
  printf("# G0 = sum_l kappa_l P_l g0_l: max abs error x 4 pi sqrt(r r') (the size of the terms) "
    "per bin of delta = ln(r>/r<) (r, r' in (0.1, 10), any angle) at the cutoffs");
  for (int c : cuts) printf(" %d", c);
  printf("\n");
  for (size_t b = 0; b + 1 < rhob.size(); ++b) {
    std::vector<double> err(cuts.size(), 0);
    int nd = 0;
    while (nd < 50) {
      double r = 0.1 + 9.9 * U(rng), z = 2 * U(rng) - 1;
      double dl = b == 0 ? 1e-3 * U(rng)
          : rhob[b] * std::exp(std::log(rhob[b + 1] / rhob[b]) * U(rng));
      double rp = U(rng) < 0.5 ? r * std::exp(dl) : r * std::exp(-dl);
      double rho = std::sqrt(std::max(0., r * r + rp * rp - 2 * r * rp * z));
      if (rho < 1e-3) continue;
      double rl = std::min(r, rp), rg = std::max(r, rp);
      std::vector<double> a(2001), bb(2001), c(2001), d(2001), a2(2001), b2(2001);
      free_logs(3, rl, 2000, a.data(), bb.data(), c.data(), d.data());
      free_logs(3, rg, 2000, a2.data(), b2.data(), c.data(), d.data());
      double ex = std::exp(-rho) / (4 * M_PI * rho), s = 0, p0 = 1, p1 = z;
      size_t ci = 0;
      for (int l = 0; l <= 2000; ++l) {
        double pl = l == 0 ? 1 : l == 1 ? z : ((2 * l - 1) * z * p1 - (l - 1) * p0) / l;
        if (l >= 2) {
          p0 = p1;
          p1 = pl;
        }
        s += kappa(3, l) * pl * std::exp(a[l] + b2[l]);
        if (ci < cuts.size() && l == cuts[ci]) {
          err[ci] = std::max(err[ci], std::fabs(s - ex) * 4 * M_PI * std::sqrt(r * rp));
          ++ci;
        }
      }
      ++nd;
    }
    printf("delta [%g, %g)", rhob[b], rhob[b + 1]);
    for (double v : err) printf(" %.1e", v);
    printf("\n");
  }
  return 0;
}

// Per-l h_l - W e_l (kappa-less) of a Fluct between two radii, in the treatment zm, from its terms
// (Fluct::combine for orth, here for any treatment).
static void hsub_terms(const Fluct &F, const Fluct::Cache &cl, const Fluct::Cache &cg, int L, Zm zm,
    double *h) {
  double w = F.wsub(cl.r, cg.r);
  for (int l = 0; l <= L; ++l) {
    double g0 = std::exp(cl.li[l] + cg.lk[l]), s = 0;
    for (const Term &t : F.terms(l, zm)) s += t.coef * cl.f[t.ia] * cg.f[t.ib];
    double e = -0.5 * g0 * (1 + cl.r * cl.yu[l] + cg.r * cg.yw[l]);
    h[l] = g0 * (s - 1) - w * e;
  }
}
// R = H - W g0sq at (r, r', z) by the partial-wave sum to L, plus (tail) nothing: returns the
// partial sums at the cutoffs.
static void rsum(const Fluct &F, double r, double rp, double z, Zm zm, const std::vector<int> &cuts,
    std::vector<double> &out) {
  int L = cuts.back();
  Fluct::Cache a, b;
  F.fill(std::min(r, rp), L, a);
  F.fill(std::max(r, rp), L, b);
  std::vector<double> h(L + 1);
  hsub_terms(F, a, b, L, zm, h.data());
  double s = 0, p0 = 1, p1 = z;
  size_t ci = 0;
  out.assign(cuts.size(), 0);
  for (int l = 0; l <= L; ++l) {
    double pl = l == 0 ? 1 : l == 1 ? z : ((2 * l - 1) * z * p1 - (l - 1) * p0) / l;
    if (l >= 2) {
      p0 = p1;
      p1 = pl;
    }
    s += kappa(3, l) * pl * h[l];
    if (ci < cuts.size() && l == cuts[ci]) out[ci++] = s;
  }
}
// H(x, x) by the subtracted coincident sum to L and the tail c4 nu^-4 + c6 nu^-6 + c8 nu^-8 fitted
// on L/2..L, in the treatment zm (perp: also minus the rank term).
static double hxx(const Fluct &F, double r, int L, Zm zm, const std::vector<double> &pw) {
  Fluct::Cache c;
  F.fill(r, L, c);
  std::vector<double> h(L + 1);
  hsub_terms(F, c, c, L, zm, h.data());
  double s = F.wsub(c.r, c.r) / (8 * M_PI);
  for (int l = 0; l <= L; ++l) h[l] *= kappa(3, l), s += h[l];
  if (!pw.empty()) s += tail_sum(h, L / 2, L, pw);
  return s;
}

static int kern_test(int L, int npairs, const std::string &tab) {
  double t0 = now();
  Setup S;
  S.build(36, 24, 0.25, L);
  printf("# grid 36/24/0.25 (%d nodes), L = %d: setup %.1f s; Phi(0) %.15g, A %.15g, I2 %.15g\n",
      S.nn, L, now() - t0, S.I->phi0, S.A, S.I2);
  // D_l against Gel'fand-Yaglom
  for (int which = 0; which < 2; ++which) {
    const Fluct &F = which ? *S.FT : *S.FL;
    double cv = which ? 1 : 3, mx = 0;
    int lmx = 0;
    for (int l = 0; l <= L; l += (l < 20 ? 1 : l < 200 ? 10 : 50)) {
      if (l == F.lzm) continue;
      double gy = gy_mu(*S.I, cv, l, 1.0), d = std::fabs(F.dl[l] / gy - 1);
      if (d > mx) mx = d, lmx = l;
    }
    printf("# %s: D_l against Gel'fand-Yaglom (gy_mu): max relative difference %.2e (l = %d)\n",
        which ? "M_T" : "M", mx, lmx);
  }
  // the table
  Kern K;
  if (!K.load(tab)) {
    fprintf(stderr, "cannot load %s\n", tab.c_str());
    return 1;
  }
  printf("# table %s: LMAX %d, NR %d, h %g, c %g, rmax %g, NTH %d, hsub %d, mu %g; A %.15g, I2 "
         "%.15g\n", tab.c_str(), K.tl.lmax, K.tl.nr, K.tl.h, K.tl.c, K.tl.rmax(), K.tl.nth,
      K.tl.hsub, K.tl.mu, K.A, K.I2);
  std::vector<int> cuts = {80, 160, 320, 640};
  while (cuts.back() > L) cuts.pop_back();
  if (cuts.back() != L) cuts.push_back(L);
  std::mt19937_64 rng(1190);
  std::uniform_real_distribution<double> U(0, 1);
  // per class (generic, near), per line (L orth, L perp, LT perp): max |table - sum| / max(|H|,
  // 1e-3)
  const char *cls[2] = {"generic", "near"};
  for (int c = 0; c < 2; ++c) {
    std::vector<std::vector<double>> dev(3, std::vector<double>(cuts.size(), 0));
    std::vector<double> dperp(2, 0), hmax(3, 0);
    double rmax = std::min(8., K.tl.rmax());
    for (int k = 0; k < npairs; ++k) {
      double r = rmax * U(rng), rp, th;
      if (c == 0) {
        rp = rmax * U(rng);
        th = M_PI * U(rng);
      } else {
        double rho = std::exp(std::log(1e-3) + std::log(300.) * U(rng));
        rp = std::max(1e-4, r + rho * (2 * U(rng) - 1));
        double s2 = std::max(0., rho * rho - (rp - r) * (rp - r));
        th = 2 * std::asin(std::min(1., std::sqrt(s2 / (4 * r * rp))));
      }
      double z = std::cos(th);
      for (int which = 0; which < 3; ++which) {
        const Fluct &F = which == 2 ? *S.FT : *S.FL;
        Zm zm = which == 1 ? Zm::perp : Zm::orth;
        std::vector<double> ps;
        rsum(F, r, rp, z, zm, cuts, ps);
        double tb = K.rfull(which == 2 ? 1 : 0, r, rp, th), f, fp, g, gp;
        K.phi(r, f, fp);
        K.phi(rp, g, gp);
        if (which == 1) tb -= z * fp * gp / (K.A * K.A);
        double sc = std::max(std::fabs(tb), 1e-3);
        hmax[which] = std::max(hmax[which], std::fabs(tb));
        for (size_t ci = 0; ci < cuts.size(); ++ci)
          dev[which][ci] = std::max(dev[which][ci], std::fabs(ps[ci] - tb) / sc);
        if (which == 1) { // perp from its own terms against orth - rank
          std::vector<double> po;
          rsum(F, r, rp, z, Zm::orth, {cuts.back()}, po);
          double rank = z * F.in->d1(r) * F.in->d1(rp) / (F.afull * F.afull);
          dperp[0] = std::max(dperp[0], std::fabs(po[0] - rank - ps.back()));
        }
      }
    }
    printf("# R = H - W g0sq, %d %s pairs (r, r' < %g%s): max |sum_l^Lc - table| / max(|R|, 1e-3) "
           "at Lc =", npairs, cls[c], rmax, c ? ", rho in [1e-3, 0.3]" : "");
    for (int cc : cuts) printf(" %d", cc);
    printf("\n");
    const char *nm[3] = {"L orth", "L perp", "LT perp"};
    for (int w = 0; w < 3; ++w) {
      printf("%s %s (max |R| %.3g):", cls[c], nm[w], hmax[w]);
      for (double v : dev[w]) printf(" %.2e", v);
      printf("\n");
    }
    printf("# %s: L perp from its own terms against L orth - rank: max abs %.2e\n", cls[c],
      dperp[0]);
  }
  // H(x, x): sum to L with the tail, against hcoinc(320) and the table
  std::vector<double> pw4 = {4, 6, 8};
  printf("# H(x, x): the sum to L = %d (tail c4 c6 c8 on L/2..L) against inst's hcoinc (L = 320, same "
         "tail) and the table\n# r  H_orth  d(hcoinc)  d(table)  H_perp  d(hcoinc)  HT  d(hcoinc)  "
         "d(table)\n", L);
  for (double r : {1e-3, 0.1, 0.5, 1., 2., 3., 5., 8., 12.}) {
    double ho = hxx(*S.FL, r, L, Zm::orth, pw4), hp = hxx(*S.FL, r, L, Zm::perp, pw4);
    double ht = hxx(*S.FT, r, L, Zm::perp, pw4);
    double co = S.FL->hcoinc(r, 320, Zm::orth, pw4), cp = S.FL->hcoinc(r, 320, Zm::perp, pw4);
    double ct = S.FT->hcoinc(r, 320, Zm::perp, pw4);
    double f, fp;
    K.phi(r, f, fp);
    // rfull = H - W g0sq; at coincidence W g0sq = cv Phi^2 / (8 pi)
    double tlo = K.rfull(0, r, r, 0) + 3 * f * f / (8 * M_PI);
    double tto = K.rfull(1, r, r, 0) + f * f / (8 * M_PI) - f * f / (K.I2 * K.I2);
    printf("%g %.15g %.1e %.1e %.15g %.1e %.15g %.1e %.1e\n", r, ho, co - ho, tlo - ho, hp, cp - hp,
      ht, ct - ht, tto - ht);
  }
  // H2, HT2, HHT on the grid
  std::vector<double> Ho(S.nn), Hp(S.nn), Ht(S.nn);
  for (int i = 0; i < S.nn; ++i) {
    Ho[i] = hxx(*S.FL, S.x[i], L, Zm::orth, pw4);
    Hp[i] = hxx(*S.FL, S.x[i], L, Zm::perp, pw4);
    Ht[i] = hxx(*S.FT, S.x[i], L, Zm::perp, pw4);
  }
  auto rad = [&](const std::vector<double> &a, const std::vector<double> &b) {
    double s = 0;
    for (int i = 0; i < S.nn; ++i) s += S.QW[i] * S.x[i] * S.x[i] * a[i] * b[i];
    return 4 * M_PI * s;
  };
  printf("# H2, HHT, HT2 (no tail beyond R = 36) against instanton/data/integrals-d3.json\n");
  printf("H2 gaussian %.15g stored 0.10614191598097555 +- 6.93e-13: diff %.1e\n", rad(Ho, Ho),
      rad(Ho, Ho) - 0.10614191598097555);
  printf("H2 delta    %.15g stored 0.068258333229064369 +- 5.94e-13: diff %.1e\n", rad(Hp, Hp),
      rad(Hp, Hp) - 0.068258333229064369);
  printf("HHT gaussian-delta %.15g stored 0.041180522386365229 +- 2.88e-13: diff %.1e\n",
      rad(Ho, Ht), rad(Ho, Ht) - 0.041180522386365229);
  printf("HHT delta-delta    %.15g stored 0.033336913972438251 +- 2.7e-13: diff %.1e\n",
      rad(Hp, Ht), rad(Hp, Ht) - 0.033336913972438251);
  printf("HT2 delta %.15g stored 0.017706512859106589 +- 1.15e-13: diff %.1e\n", rad(Ht, Ht),
      rad(Ht, Ht) - 0.017706512859106589);
  printf("# total %.1f s\n", now() - t0);
  return 0;
}

static int grid_test(int L) {
  Setup A, B;
  A.build(36, 24, 0.25, L);
  B.build(40, 28, 0.25, L);
  printf("# radial kernels ell_l(r, r') on the grids 36/24/0.25 and 40/28/0.25: max relative "
         "difference over r, r' in {0.01, 0.1, 0.5, 1, 2, 4, 8, 16}\n# l  L_orth  L_perp  "
         "LT_perp\n");
  std::vector<double> rr = {0.01, 0.1, 0.5, 1, 2, 4, 8, 16};
  for (int l : {0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 320, 500, 640, 800, 1000}) {
    if (l > L) break;
    double m[3] = {0, 0, 0};
    for (double r : rr)
      for (double rp : rr)
        for (int w = 0; w < 3; ++w) {
          const Fluct &FA = w == 2 ? *A.FT : *A.FL, &FB = w == 2 ? *B.FT : *B.FL;
          Zm zm = w == 0 ? Zm::orth : Zm::perp;
          double a = FA.ell(l, r, rp, zm), b = FB.ell(l, r, rp, zm);
          m[w] = std::max(m[w], std::fabs(a - b) / std::max(std::fabs(a), 1e-300));
        }
    printf("%d %.2e %.2e %.2e\n", l, m[0], m[1], m[2]);
  }
  return 0;
}

// One partial wave of the ring Phi^2 -- L -- Phi -- L_T -- Phi^1 x^2 -- L -- (back), by the scaled
// cumulative integrals and by brute-force Gauss-Legendre over the six ordered simplices.
static int brute_test(int L) {
  Setup S;
  S.build(36, 24, 0.25, std::max(L, 4));
  std::vector<double> w0(S.nn), w1(S.nn), w2(S.nn);
  for (int i = 0; i < S.nn; ++i) {
    w0[i] = S.phi[i] * S.phi[i];
    w1[i] = S.phi[i];
    w2[i] = S.phi[i] * S.x[i] * S.x[i];
  }
  auto wf = [&](int p, double r) {
    double f = (*S.I)(r);
    return p == 0 ? f * f : p == 1 ? f : f * r * r;
  };
  int kinds[3] = {KLO, KT, KLP};
  printf("# one partial wave of a ring of three points (Phi^2, Phi, Phi x^2; L orth, L_T, L perp):"
    " scaled cumulative integrals against brute force (composite Gauss-Legendre on the ordered "
    "simplices, r < 12, panels of 0.25 to r = 4 and of 1 beyond, NG nodes each)\n# l  scaled  "
    "brute(NG=8)  brute(NG=12)  rel.diff\n");
  for (int l : {0, 1, 2, 5, 12}) {
    if (l > L) break;
    std::vector<Scaled> sc(1);
    sc[0].build(S, l, 2);
    std::vector<const Scaled *> scp = {&sc[0]};
    std::vector<std::vector<KTerm>> kt(3);
    for (int j = 0; j < 3; ++j) kterms(S, kinds[j], l, false, kt[j]);
    double v = ring_l(S, l, 3, {w0.data(), w1.data(), w2.data()}, kt, scp);
    double bv[2];
    for (int q = 0; q < 2; ++q) {
      int ng = q ? 12 : 8;
      // nodes on [0, 12], panels of width 0.25 to r = 4, then 1, ng Gauss points each
      std::vector<double> edges;
      for (double r = 0; r <= 12 + 1e-9; r += (r < 4 - 1e-9 ? 0.25 : 1)) edges.push_back(r);
      std::vector<double> gx, gw;
      gauss_legendre(ng, gx, gw);
      // ordered simplex: s1 < s2 < s3, recursive panel splitting at the upper limit
      auto ker = [&](int j, double a, double b) {
        Zm zm = kinds[j] == KLO ? Zm::orth : Zm::perp;
        const Fluct &F = kinds[j] == KT ? *S.FT : *S.FL;
        return F.ell(l, a, b, zm);
      };
      double tot = 0;
      int perm[3] = {0, 1, 2};
      do {
        // points perm[0] < perm[1] < perm[2] in radius
        double s = 0;
        for (size_t p3 = 0; p3 + 1 < edges.size(); ++p3)
          for (int i3 = 0; i3 < ng; ++i3) {
            double a3 = edges[p3], b3 = edges[p3 + 1];
            double s3 = (a3 + b3) / 2 + (b3 - a3) / 2 * gx[i3], ws3 = (b3 - a3) / 2 * gw[i3];
            double in2 = 0;
            for (size_t p2 = 0; p2 + 1 < edges.size() && edges[p2] < s3; ++p2)
              for (int i2 = 0; i2 < ng; ++i2) {
                double a2 = edges[p2], b2 = std::min(edges[p2 + 1], s3);
                double s2 = (a2 + b2) / 2 + (b2 - a2) / 2 * gx[i2], ws2 = (b2 - a2) / 2 * gw[i2];
                double in1 = 0;
                for (size_t p1 = 0; p1 + 1 < edges.size() && edges[p1] < s2; ++p1)
                  for (int i1 = 0; i1 < ng; ++i1) {
                    double a1 = edges[p1], b1 = std::min(edges[p1 + 1], s2);
                    double s1 = (a1 + b1) / 2 + (b1 - a1) / 2 * gx[i1],
                        ws1 = (b1 - a1) / 2 * gw[i1];
                    double rr[3];
                    rr[perm[0]] = s1;
                    rr[perm[1]] = s2;
                    rr[perm[2]] = s3;
                    double f = 1;
                    for (int p = 0; p < 3; ++p) f *= rr[p] * rr[p] * wf(p, rr[p]);
                    f *= ker(0, rr[0], rr[1]) * ker(1, rr[1], rr[2]) * ker(2, rr[2], rr[0]);
                    in1 += ws1 * f;
                  }
                in2 += ws2 * in1;
              }
            s += ws3 * in2;
          }
        tot += s;
      } while (std::next_permutation(perm, perm + 3));
      bv[q] = tot;
    }
    printf("%d %.15g %.15g %.15g %.1e\n", l, v, bv[0], bv[1], std::fabs(v / bv[1] - 1));
  }
  return 0;
}

// The scaled apply (pw.hpp's kapply: forward and backward scaled integrals) against inst's
// Fluct::apply (unscaled i_l, k_l, safe for small l), per l and kind of line.
static int apply_test(int L) {
  Setup S;
  S.build(36, 24, 0.25, std::max(L, 12));
  int nn = S.nn;
  std::vector<double> f(nn), o(nn);
  for (int i = 0; i < nn; ++i) f[i] = S.phi[i] * S.phi[i] * std::cos(1.7 * S.x[i]);
  PFun pf = PFun::from_nodes(S.g, f);
  printf("# kapply against Fluct::apply: max |diff| / max |Fluct::apply| per l; kinds L perp, L "
    "orth, L_T perp, G0\n");
  std::vector<KTerm> kt;
  for (int l : {0, 1, 2, 3, 5, 8, 12}) {
    if (l > L) break;
    Scaled fw, bw;
    fw.build(S, l, 1, 1);
    bw.build(S, l, 1, -1);
    printf("%d", l);
    for (int kind : {KLP, KLO, KT, KG0}) {
      kterms(S, kind, l, false, kt);
      kapply(S, l, kt, fw, bw, f.data(), o.data());
      std::vector<double> r = kind == KG0 ? S.FL->apply_free(l, pf).at_nodes()
          : (kind == KT ? *S.FT : *S.FL).apply(l, pf, kind == KLO ? Zm::orth : Zm::perp).at_nodes();
      double sc = 0, em = 0;
      int im = 0;
      for (int i = 0; i < nn; ++i) sc = std::max(sc, std::fabs(r[i]));
      for (int i = 0; i < nn; ++i)
        if (std::fabs(o[i] - r[i]) > em) em = std::fabs(o[i] - r[i]), im = i;
      printf(" %.1e(r=%.3g)", em / sc, S.x[im]);
      if (kind == KG0) {
        // direct quadrature of int s^2 g0_l(r, s) f(s) ds at the worst node, f by its PFun, g0_l
        // from free_logs: Gauss-Legendre on [0, r] and on panels of [r, 36]
        double rr = S.x[im], q = 0;
        std::vector<double> gx, gw, a(l + 1), b(l + 1), c(l + 1), d(l + 1);
        gauss_legendre(64, gx, gw);
        free_logs(3, rr, l, a.data(), b.data(), c.data(), d.data());
        double lir = a[l], lkr = b[l];
        std::vector<double> ed = {0, rr};
        for (double e = 2 * rr; e < 36; e = std::min(36., e * 1.5 + 0.01)) ed.push_back(e);
        ed.push_back(36);
        for (size_t k = 0; k + 1 < ed.size(); ++k)
          for (int j = 0; j < 64; ++j) {
            double s = (ed[k] + ed[k + 1]) / 2 + (ed[k + 1] - ed[k]) / 2 * gx[j],
                w = (ed[k + 1] - ed[k]) / 2 * gw[j];
            free_logs(3, s, l, a.data(), b.data(), c.data(), d.data());
            double g = s < rr ? std::exp(a[l] + lkr) : std::exp(lir + b[l]);
            q += w * s * s * g * pf(s);
          }
        printf(" [direct %.10e kapply %.10e apply_free %.10e]", q, o[im], r[im]);
      }
    }
    printf("\n");
  }
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: rebar-integrate.waves-check free LMAX | kern L NPAIRS TABLE | grid L | "
      "brute L | apply L\n");
    return 1;
  }
  std::string m = argv[1];
  if (m == "free") return free_test(atoi(argv[2]));
  if (m == "kern") {
    if (argc < 5) {
      fprintf(stderr, "usage: rebar-integrate.waves-check kern L NPAIRS TABLE\n");
      return 1;
    }
    return kern_test(atoi(argv[2]), atoi(argv[3]), argv[4]);
  }
  if (m == "grid") return grid_test(atoi(argv[2]));
  if (m == "brute") return brute_test(atoi(argv[2]));
  if (m == "apply") return apply_test(atoi(argv[2]));
  fprintf(stderr, "unknown mode %s\n", m.c_str());
  return 1;
}

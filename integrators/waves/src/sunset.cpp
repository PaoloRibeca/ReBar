/*
    sunset.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The line dressed with the sunset at coincidence, D(x) = (K R K)(x, x),
    for K = L_perp (dd), L_orth (gd) and L_T (perp), R the
    translation-invariant distribution with R(p) = K(p) - K(0) (inst's
    kdiff), and the integrals int d^3x w(x) D(x) of the triangles with a
    sunset.  With the plane-wave responses U_l(r, p) = (K_l j_l(p .))(r),
      D(r) = 1/(2 pi^2) int_0^inf p^2 dp R(p) sum_l (2 l + 1) U_l(r, p)^2,
    and U = [j_l - chi <chi, j_l> / nchi (zero-mode sector only) + K_l(V
    j_l)] / (p^2 + 1) (from K (M0 - V) = 1 - Pi in the delta gauge and K
    (M + P) = 1 in the Gaussian one), so that only localized sources are
    ever integrated.  D = D0 + D1 + Drest:
      D0 = int d^3p/(2 pi)^3 R(p)/(p^2+1)^2 = -ln(4/3)/(128 pi^3);
      D1 = 2 (G0 R G0 V G0)(x, x) = 2 int d^3y M(|x-y|) G0(|x-y|) V(y),
           the first order in V, in position space, with M the transform
           of R(p)/(p^2+1)^2 from the spectral form of the sunset, R(p) =
           -1/(16 pi^2) int_9^inf ds sigma(s) p^2/(s (s + p^2)), sigma =
           (sqrt s - 3)/(2 sqrt s), whose transform is a sum of Yukawa
           functions;
      Drest: the p integral of the rest, sum_l (2l+1) [2 j_l (w -
           w1)/(p^2+1) + w^2] with w = U - j_l/(p^2+1) and w1 = G0_l(V
           j_l)/(p^2+1), which falls like p^-8 (times ln p).
      rebar-integrate.waves-sunset OUT [-P PMAX] [-d DP] [-q NQ] [-f LF]
          [-G R,N,H] [-H LH] [-t THREADS] [-j JOBS RES]
    writes to OUT, D0 in its header, per node r D1(T) (D1(L) = 3 D1(T))
    and Drest(Lperp, Lorth, T) at PMAX, at PMAX/2 and 3 PMAX/4, the part of
    l > 6 p + 40, and D1(T) by the p integral of the first order (a check
    of the p quadrature): the p
    integral on panels of DP (default 0.25) with NQ Gauss nodes (default
    8) to PMAX (default 60), at each p the partial waves l <= LF p + 40
    (default LF 8).  JOBS (tools/waves-jobs.py): T lines (tables), D lines
    'D tag weight selfloops line sub' (line L or LT; sub 1: D - D0), E
    lines (a ring of two points with the dressed line and one more line)
    and Q lines (two points tied by R alone); RES: per job and gauge 'tag
    g value err 0 value', the error that of the p integral, |v(PMAX) -
    v(3 PMAX/4)|.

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

#include "jobs.hpp"

#include <chrono>
#include <fstream>
#include <thread>

using namespace pw;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Spherical Bessel functions j_0..j_L at x: upwards from j_0, j_1 when x > L + 20 (stable for l <
// x), else downwards from N = max(L, x) + 40 + 4 x^(1/3) and normalized to the exact j_0 or j_1.
static void sphj(double x, int L, double *j) {
  if (x < 1e-8) {
    j[0] = 1;
    for (int l = 1; l <= L; ++l) j[l] = 0;
    return;
  }
  double s = std::sin(x), c = std::cos(x), j0 = s / x, j1 = s / (x * x) - c / x;
  if (x > L + 20) {
    j[0] = j0;
    if (L >= 1) j[1] = j1;
    for (int l = 1; l < L; ++l) j[l + 1] = (2 * l + 1) / x * j[l] - j[l - 1];
    return;
  }
  int N = std::max(L, (int)x) + 40 + (int)(4 * std::cbrt(x));
  double a = 0, b = 1e-30; // j_{l+1}, j_l
  std::vector<double> t(L + 1);
  double sc = 1;
  for (int l = N; l >= 1; --l) {
    double c2 = (2 * l + 1) / x * b - a; // j_{l-1}
    a = b;
    b = c2;
    if (l - 1 <= L) t[l - 1] = b;
    if (std::fabs(b) > 1e200) { // rescale
      a *= 1e-200;
      b *= 1e-200;
      for (int k = l - 1; k <= L; ++k) t[k] *= 1e-200;
    }
  }
  (void)sc;
  double f = std::fabs(t[0]) > 1e-3 * std::fabs(L >= 1 ? t[1] : t[0]) || L == 0 ? j0 / t[0]
      : j1 / t[1];
  for (int l = 0; l <= L; ++l) j[l] = t[l] * f;
}

// The spectral form of the sunset: R(p) = -1/(16 pi^2) int_3^inf 2 m dm sigma(m) p^2/(m^2 (m^2 +
// p^2)), sigma = (m - 3)/(2 m); M(rho) = -1/(16 pi^2) int 2 m dm (sigma/m^2) [alpha (e^-m rho -
// e^-rho)/(4 pi rho) + gamma e^-rho/(8 pi)], alpha = -m^2/(m^2-1)^2, gamma = -1/(m^2-1); m = 3/t,
// t in (0, 1], Gauss-Legendre.
struct Spectral {
  std::vector<double> tm, tw; // m nodes, weights (including 2 m dm)
  void build(int nq) {
    std::vector<double> x, w;
    gauss_legendre(nq, x, w);
    for (int half = 0; half < 4; ++half) {
      double a = half * 0.25, b = a + 0.25;
      for (int k = 0; k < nq; ++k) {
        double t = (a + b) / 2 + (b - a) / 2 * x[k], wt = (b - a) / 2 * w[k];
        double m = 3 / t;
        tm.push_back(m);
        tw.push_back(wt * 3 / (t * t) * 2 * m);
      }
    }
  }
  double R(double p) const {
    double s = 0;
    for (size_t k = 0; k < tm.size(); ++k) {
      double m = tm[k], sig = (m - 3) / (2 * m);
      s += tw[k] * sig * p * p / (m * m * (m * m + p * p));
    }
    return -s / (16 * M_PI * M_PI);
  }
  double M(double rho) const {
    double s = 0;
    for (size_t k = 0; k < tm.size(); ++k) {
      double m = tm[k], sig = (m - 3) / (2 * m), m2 = m * m;
      double al = -m2 / ((m2 - 1) * (m2 - 1)), ga = -1 / (m2 - 1);
      double y = rho > 1e-12 ? std::exp(-rho) * std::expm1(-(m - 1) * rho) / (4 * M_PI * rho)
                             : (1 - m) / (4 * M_PI);
      s += tw[k] * sig / m2 * (al * y + ga * std::exp(-rho) / (8 * M_PI));
    }
    return -s / (16 * M_PI * M_PI);
  }
};

int main(int argc, char **argv) {
  if (argc < 2)
    die("usage: rebar-integrate.waves-sunset OUT [-P PMAX] [-d DP] [-q NQ] [-f LF] [-G R,N,H] [-H "
      "LH] [-t THREADS] [-j JOBS RES]");
  std::string out = argv[1], jobs, res;
  double P = 60, dp = 0.25, lf = 8, gR = 36, gh = 0.25;
  int nq = 8, gn = 24, LH = 320, nth = 1;
  for (int a = 2; a < argc; ++a) {
    std::string o = argv[a];
    if (o == "-j" && a + 2 < argc) {
      jobs = argv[++a];
      res = argv[++a];
      continue;
    }
    if (a + 1 >= argc) die("option without value " + o);
    if (o == "-P") P = atof(argv[++a]);
    else if (o == "-d") dp = atof(argv[++a]);
    else if (o == "-q") nq = atoi(argv[++a]);
    else if (o == "-f") lf = atof(argv[++a]);
    else if (o == "-H") LH = atoi(argv[++a]);
    else if (o == "-t") nth = atoi(argv[++a]);
    else if (o == "-G") {
      std::vector<std::string> f = split(argv[++a], ',');
      gR = atof(f[0].c_str());
      gn = atoi(f[1].c_str());
      gh = atof(f[2].c_str());
    } else die("unknown option " + o);
  }
  double t0 = now();
  int LD = (int)(lf * P) + 40;
  Setup S;
  S.build(gR, gn, gh, std::max(LD, LH));
  int nn = S.nn;
  double D0 = -std::log(4. / 3) / (128 * M_PI * M_PI * M_PI);
  Spectral sp;
  sp.build(48);
  // self-tests: R(p) against kdiff; M(0) against D0
  double eR = 0;
  for (double p : {0.1, 0.5, 1., 3., 10., 30., 100.})
    eR = std::max(eR, std::fabs(sp.R(p) / kdiff(p) - 1));
  fprintf(stderr, "sunset: spectral form: max |R/kdiff - 1| %.1e over p in [0.1, 100]; M(0) = "
    "%.15e, D0 = %.15e (rel. diff %.1e)\n", eR, sp.M(0), D0, sp.M(0) / D0 - 1);
  // kapply against Fluct::apply at small l
  {
    std::vector<double> f(nn);
    for (int i = 0; i < nn; ++i) f[i] = S.phi[i] * S.phi[i] * std::cos(1.7 * S.x[i]);
    PFun pf = PFun::from_nodes(S.g, f);
    double em = 0;
    std::vector<KTerm> kt;
    std::vector<double> o(nn);
    for (int l : {0, 1})
      for (int kind : {KLP, KLO, KT}) {
        Scaled fw, bw;
        fw.build(S, l, 1, 1);
        bw.build(S, l, 1, -1);
        kterms(S, kind, l, false, kt);
        kapply(S, l, kt, fw, bw, f.data(), o.data());
        const Fluct &F = kind == KT ? *S.FT : *S.FL;
        std::vector<double> r = F.apply(l, pf, kind == KLO ? Zm::orth : Zm::perp).at_nodes();
        double sc = 0;
        for (int i = 0; i < nn; ++i) sc = std::max(sc, std::fabs(r[i]));
        for (int i = 0; i < nn; ++i) em = std::max(em, std::fabs(o[i] - r[i]) / sc);
      }
    fprintf(stderr, "sunset: scaled apply against Fluct::apply, l = 0, 1 (exact there; for l >= 2 "
      "see rebar-integrate.waves-check apply): max |diff| / max %.1e\n", em);
  }
  // D1 in position space: (1/r) int drho M(rho) e^-rho [Q(r + rho) - Q(|r - rho|)], Q = int r'
  // Phi^2
  std::vector<double> q(nn), D1T(nn);
  for (int i = 0; i < nn; ++i) q[i] = S.x[i] * S.phi[i] * S.phi[i];
  PFun Q = PFun::from_nodes(S.g, q).cumint(+1);
  double QR = Q(S.g.rmax());
  auto Qf = [&](double t) { return t >= S.g.rmax() ? QR : Q(t); };
  {
    std::vector<double> gx, gw;
    gauss_legendre(16, gx, gw);
    for (int i = 0; i < nn; ++i) {
      double r = S.x[i], s = 0;
      std::vector<double> ed = {0, r};
      for (double e = r + 0.25; e < r + 12; e += 0.25) ed.push_back(e);
      for (double e = r + 13; e <= r + 40; e += 1) ed.push_back(e);
      for (size_t k = 0; k + 1 < ed.size(); ++k) {
        double a = ed[k], b = ed[k + 1];
        if (b <= a) continue;
        for (int j = 0; j < 16; ++j) {
          double rho = (a + b) / 2 + (b - a) / 2 * gx[j], w = (b - a) / 2 * gw[j];
          s += w * sp.M(rho) * std::exp(-rho) * (Qf(r + rho) - Qf(std::fabs(r - rho)));
        }
      }
      D1T[i] = s / r;
    }
  }
  double t1 = now();
  fprintf(stderr, "sunset: grid %g/%d/%g (%d nodes), LD %d (l <= %g p + 40), P %g, dp %g x %d: "
    "setup and D1 %.1f s\n", gR, gn, gh, nn, LD, lf, P, dp, nq, t1 - t0);
  // the jobs: tables, D lines (int w D), E lines (a ring of two points a, b with the dressed line
  // (K R K)(a, b) and a line K'(b, a): 'E tag w_a w_b K K'', K, K' = L or LT); E is the p integral
  // (2/pi) int p^2 dp R(p) sum_l (2l+1) <w_a U_l, K'_l (w_b U_l)>, (K R K)_l(r, r') = (2/pi) int
  // p^2 dp R(p) U_l(r, p) U_l(r', p)
  struct DJob {
    std::string tag, line;
    int sub;
    std::vector<double> w[2];
  };
  struct EJob {
    std::string tag, kd, kc;
    std::vector<double> wa[2], wb[2];
  };
  std::vector<DJob> djobs;
  std::vector<std::string> qres; // the results of Q lines
  std::vector<EJob> ejobs;
  Coinc C;
  Tables Tb;
  if (!jobs.empty()) {
    C.build(S, LH);
    std::ifstream in(jobs);
    if (!in) die("cannot open " + jobs);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::stringstream ls(line);
      std::string kind;
      ls >> kind;
      if (kind == "T") {
        int id, nd;
        std::string w, sl, ln, kids;
        ls >> id >> w >> sl >> ln >> nd >> kids;
        make_table(S, C, Tb, id, w, sl, ln, nd, kids);
      } else if (kind == "D") {
        DJob d;
        std::string w, sl;
        ls >> d.tag >> w >> sl >> d.line >> d.sub;
        if (!ls) die("bad line " + line);
        for (int g = 0; g < 2; ++g) d.w[g] = weight(S, C, Tb, w, sl, g);
        djobs.push_back(d);
      } else if (kind == "E") {
        EJob e;
        std::string wa, wb;
        ls >> e.tag >> wa >> wb >> e.kd >> e.kc;
        if (!ls) die("bad line " + line);
        for (int g = 0; g < 2; ++g) {
          e.wa[g] = weight(S, C, Tb, wa, "-", g);
          e.wb[g] = weight(S, C, Tb, wb, "-", g);
        }
        ejobs.push_back(e);
      } else if (kind == "Q") {
        // a pair of points tied by R alone: int int w0(x) R(x - y) w1(y) (x_hat . y_hat)^nd = sum_L
        // dotcoef(L, nd) 8 int p^2 dp R(p) A0_L(p) A1_L(p), A_L(p) = int r^2 w j_L(p r) dr (p <= P,
        // the same p nodes; A_L decays fast, the weights being smooth)
        std::string tag, w0, w1;
        int nd;
        ls >> tag >> w0 >> w1 >> nd;
        if (!ls) die("bad line " + line);
        std::vector<double> gx, gw;
        gauss_legendre(nq, gx, gw);
        std::vector<double> jj(nd + 1);
        for (int g = 0; g < 2; ++g) {
          std::vector<double> a = weight(S, C, Tb, w0, "-", g), b = weight(S, C, Tb, w1, "-", g);
          double v = 0, vh = 0;
          for (double p0 = 0; p0 < P - 1e-9; p0 += dp)
            for (int j = 0; j < nq; ++j) {
              double p = p0 + dp / 2 + dp / 2 * gx[j], wp = dp / 2 * gw[j], s = 0;
              std::vector<double> A0(nd + 1, 0), A1(nd + 1, 0);
              for (int i = 0; i < nn; ++i) {
                sphj(p * S.x[i], nd, jj.data());
                for (int L = 0; L <= nd; ++L) {
                  A0[L] += S.QW[i] * S.x[i] * S.x[i] * a[i] * jj[L];
                  A1[L] += S.QW[i] * S.x[i] * S.x[i] * b[i] * jj[L];
                }
              }
              for (int L = nd % 2; L <= nd; L += 2) s += dotcoef(L, nd) * A0[L] * A1[L];
              v += wp * 8 * p * p * kdiff(p) * s;
              if (p <= 0.75 * P) vh += wp * 8 * p * p * kdiff(p) * s;
            }
          char buf[256];
          snprintf(buf, sizeof buf, "%s %d %.17g %.3e 0 %.17g\n", tag.c_str(), g, v,
            std::fabs(v - vh), v);
          qres.push_back(buf);
        }
      } else die("bad line " + line);
    }
  }
  if (djobs.empty() && ejobs.empty() && !qres.empty()) P = 0; // nothing for the p loop of D
  int ne = (int)ejobs.size();
  // [thread][job][gauge][bucket 0..2]
  std::vector<std::vector<double>> accE(nth, std::vector<double>((size_t)ne * 2 * 3, 0));
  // Scaled integrators per l
  std::vector<Scaled> fw(LD + 1), bw(LD + 1);
  for (int l = 0; l <= LD; ++l) {
    fw[l].build(S, l, 1, 1);
    bw[l].build(S, l, 1, -1);
  }
  double t2 = now();
  fprintf(stderr, "sunset: %d LU sets %.1f s\n", LD + 1, t2 - t1);
  // p nodes
  std::vector<double> px, pw;
  {
    std::vector<double> gx, gw;
    gauss_legendre(nq, gx, gw);
    for (double a = 0; a < P - 1e-9; a += dp)
      for (int j = 0; j < nq; ++j) {
        px.push_back(a + dp / 2 + dp / 2 * gx[j]);
        pw.push_back(dp / 2 * gw[j]);
      }
  }
  int np = (int)px.size();
  // accumulators: [thread][kind 0 Lp, 1 Lo, 2 T, 3 first order (T)][bucket 0..2, 3 = l > 6p+40]
  // [node]
  int NB = 4;
  std::vector<std::vector<double>> acc(nth, std::vector<double>((size_t)4 * NB * nn, 0));
  double nchiL = S.FL->nchi, nchiT = S.FT->nchi;
  auto work = [&](int tid) {
    std::vector<double> J, f1(nn), f3(nn), g1(nn), wLp(nn), wLo(nn), wT(nn), a3(4 * nn), ua(nn),
        ub(nn), vb(nn);
    std::vector<KTerm> kt;
    std::vector<KTerm> kg0 = {{1., S.one.data(), S.one.data()}};
    double *A = &acc[tid][0];
    for (int ip = tid; ip < np; ip += nth) {
      double p = px[ip], pp1 = p * p + 1;
      int lmax = std::min(LD, (int)(lf * p) + 40), lhi = (int)(6 * p) + 40;
      int bucket = p <= P / 2 ? 0 : p <= 0.75 * P ? 1 : 2;
      J.assign((size_t)(lmax + 1) * nn, 0);
      std::vector<double> jj(lmax + 1);
      for (int i = 0; i < nn; ++i) {
        sphj(p * S.x[i], lmax, jj.data());
        for (int l = 0; l <= lmax; ++l) J[(size_t)l * nn + i] = jj[l];
      }
      std::fill(a3.begin(), a3.end(), 0.);
      std::vector<double> ahi(3 * nn, 0.);
      for (int l = 0; l <= lmax; ++l) {
        const double *jl = &J[(size_t)l * nn];
        for (int i = 0; i < nn; ++i) {
          f1[i] = S.phi[i] * S.phi[i] * jl[i];
          f3[i] = 3 * f1[i];
        }
        kapply(S, l, kg0, fw[l], bw[l], f1.data(), g1.data());
        kterms(S, KT, l, false, kt);
        kapply(S, l, kt, fw[l], bw[l], f1.data(), wT.data());
        kterms(S, KLP, l, false, kt);
        kapply(S, l, kt, fw[l], bw[l], f3.data(), wLp.data());
        if (l == 1) {
          kterms(S, KLO, l, false, kt);
          kapply(S, l, kt, fw[l], bw[l], f3.data(), wLo.data());
        } else {
          wLo = wLp;
        }
        if (l == 1) {
          double c = 0;
          for (int i = 0; i < nn; ++i) c += S.QW[i] * S.x[i] * S.x[i] * S.dphi[i] * jl[i];
          for (int i = 0; i < nn; ++i) {
            wLp[i] -= S.dphi[i] * c / nchiL;
            wLo[i] -= S.dphi[i] * c / nchiL;
          }
        }
        if (l == 0) {
          double c = 0;
          for (int i = 0; i < nn; ++i) c += S.QW[i] * S.x[i] * S.x[i] * S.phi[i] * jl[i];
          for (int i = 0; i < nn; ++i) wT[i] -= S.phi[i] * c / nchiT;
        }
        double dg = 2 * l + 1;
        double wgtE = pw[ip] * p * p * kdiff(p) * 2 / M_PI;
        for (int q = 0; q < ne; ++q)
          for (int g = 0; g < 2; ++g) {
            const EJob &e = ejobs[q];
            const std::vector<double> &raw = e.kd == "LT" ? wT : g ? wLo : wLp;
            for (int i = 0; i < nn; ++i) {
              double u = (jl[i] + raw[i]) / pp1;
              ua[i] = e.wa[g][i] * u;
              ub[i] = e.wb[g][i] * u;
            }
            kterms(S, e.kc == "LT" ? KT : g ? KLO : KLP, l, false, kt);
            kapply(S, l, kt, fw[l], bw[l], ub.data(), vb.data());
            double s = 0;
            for (int i = 0; i < nn; ++i) s += S.QW[i] * S.x[i] * S.x[i] * ua[i] * vb[i];
            accE[tid][((size_t)q * 2 + g) * 3 + bucket] += wgtE * dg * s;
          }
        for (int i = 0; i < nn; ++i) {
          double w1 = g1[i] / pp1, j2 = 2 * jl[i] / pp1;
          double vLp = wLp[i] / pp1, vLo = wLo[i] / pp1, vT = wT[i] / pp1;
          double tLp = dg * (j2 * (vLp - 3 * w1) + vLp * vLp);
          double tLo = dg * (j2 * (vLo - 3 * w1) + vLo * vLo);
          double tT = dg * (j2 * (vT - w1) + vT * vT);
          a3[i] += tLp;
          a3[nn + i] += tLo;
          a3[2 * nn + i] += tT;
          a3[3 * nn + i] += dg * j2 * w1;
          if (l > lhi) {
            ahi[i] += tLp;
            ahi[nn + i] += tLo;
            ahi[2 * nn + i] += tT;
          }
        }
      }
      double wgt = pw[ip] * p * p * kdiff(p) / (2 * M_PI * M_PI);
      for (int k = 0; k < 4; ++k)
        for (int i = 0; i < nn; ++i) A[((size_t)k * NB + bucket) * nn + i] += wgt * a3[k * nn + i];
      for (int k = 0; k < 3; ++k)
        for (int i = 0; i < nn; ++i) A[((size_t)k * NB + 3) * nn + i] += wgt * ahi[k * nn + i];
    }
  };
  std::vector<std::thread> th;
  for (int k = 1; k < nth; ++k) th.emplace_back(work, k);
  work(0);
  for (auto &x : th) x.join();
  for (int t = 1; t < nth; ++t)
    for (size_t k = 0; k < acc[0].size(); ++k) acc[0][k] += acc[t][k];
  double t3 = now();
  fprintf(stderr, "sunset: %d p nodes, %.1f s\n", np, t3 - t2);
  auto A = [&](int k, int b, int i) { return acc[0][((size_t)k * NB + b) * nn + i]; };
  // D per kind at the nodes
  std::vector<double> Dk[3];
  for (int k = 0; k < 3; ++k) {
    Dk[k].resize(nn);
    for (int i = 0; i < nn; ++i)
      Dk[k][i] = D0 + (k < 2 ? 3 : 1) * D1T[i] + A(k, 0, i) + A(k, 1, i) + A(k, 2, i);
  }
  FILE *fo = fopen(out.c_str(), "w");
  if (!fo) die("cannot write " + out);
  fprintf(fo, "# sunset: grid %g/%d/%g, P %g, dp %g x %d, LD %d (l <= %g p + 40); D0 %.15e\n# r "
    "D1(T) [D1(L) = 3 D1(T)] Drest(Lperp) Drest(Lorth) Drest(T) | at P/2: Lperp Lorth T | at 3P/4: "
    "Lperp Lorth T | l > 6p+40: Lperp Lorth T | D1(T) by the p integral\n", gR, gn, gh, P, dp, nq,
    LD, lf, D0);
  for (int i = 0; i < nn; ++i) {
    fprintf(fo, "%.10g %.15e", S.x[i], D1T[i]);
    for (int k = 0; k < 3; ++k) fprintf(fo, " %.15e", A(k, 0, i) + A(k, 1, i) + A(k, 2, i));
    for (int k = 0; k < 3; ++k) fprintf(fo, " %.6e", A(k, 0, i));
    for (int k = 0; k < 3; ++k) fprintf(fo, " %.6e", A(k, 0, i) + A(k, 1, i));
    for (int k = 0; k < 3; ++k) fprintf(fo, " %.3e", A(k, 3, i));
    fprintf(fo, " %.15e\n", A(3, 0, i) + A(3, 1, i) + A(3, 2, i));
  }
  fclose(fo);
  if (!jobs.empty()) {
    FILE *fr = fopen(res.c_str(), "w");
    std::string jb = jobs.substr(jobs.find_last_of('/') + 1);
    fprintf(fr, "# sunset %s: grid %g/%d/%g, P %g, dp %g x %d, LD %d (l <= %g p + 40), LH %d; "
      "per job and gauge: tag g value err(P: |v - v(3P/4)|) 0 value\n", jb.c_str(), gR, gn, gh, P,
      dp, nq, LD, lf, LH);
    for (const DJob &d : djobs)
      for (int g = 0; g < 2; ++g) {
        int k = d.line == "LT" ? 2 : g;
        double v = 0, v34 = 0;
        for (int i = 0; i < nn; ++i) {
          double dd = Dk[k][i] - (d.sub ? D0 : 0);
          double d34 = dd - A(k, 2, i);
          v += S.QW[i] * S.x[i] * S.x[i] * d.w[g][i] * dd;
          v34 += S.QW[i] * S.x[i] * S.x[i] * d.w[g][i] * d34;
        }
        v *= 4 * M_PI;
        v34 *= 4 * M_PI;
        fprintf(fr, "%s %d %.17g %.3e 0 %.17g\n", d.tag.c_str(), g, v, std::fabs(v - v34), v);
      }
    for (int t = 1; t < nth; ++t)
      for (size_t k = 0; k < accE[0].size(); ++k) accE[0][k] += accE[t][k];
    for (auto &s : qres) fprintf(fr, "%s", s.c_str());
    for (int q = 0; q < ne; ++q)
      for (int g = 0; g < 2; ++g) {
        const double *a = &accE[0][((size_t)q * 2 + g) * 3];
        double v = a[0] + a[1] + a[2], v34 = a[0] + a[1];
        fprintf(fr, "%s %d %.17g %.3e 0 %.17g\n", ejobs[q].tag.c_str(), g, v, std::fabs(v - v34),
          v);
      }
    fclose(fr);
  }
  fprintf(stderr, "sunset: total %.1f s\n", now() - t0);
  return 0;
}

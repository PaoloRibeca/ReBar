/*
    sdiag_q.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The program sdiag with another quadrature, for the robustness of S:
    NGQ-point Gauss-Legendre everywhere and radial panels of width PWQ
    in d = 3, both fixed at compile time (the Makefile and the allowance
    QUADRATURE of freeenergy.py use -DNGQ=14 -DPWQ=0.35); only d = 1 and
    d = 3:
      sdiag_q D LMAX DS
    writes what sdiag writes. See sdiag.cpp.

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

#include "green.hpp"
#include <cstdlib>
#include <string>

// A function of the main grid at r: Lagrange interpolation in s on the eight nearest points.
struct Interp {
  const Grid *g;
  double operator()(const std::vector<double> &f, double r) const {
    double s = r > 30 ? r + std::log1p(-std::exp(-r)) : std::log(std::expm1(r));
    double x = (s - g->smin) / g->ds; int i0 = (int)std::floor(x) - 3; if (i0 < 0) i0 = 0;
    if (i0 > g->N - 7) i0 = g->N - 7;
    double res = 0;
    for (int a = 0; a < 8; a++) {
      double w = 1;
      for (int b = 0; b < 8; b++) if (b != a) w *= (x - (i0 + b)) / (double)(a - b);
      res += w * f[i0 + a];
    }
    return res;
  }
};

int main(int argc, char **argv) {
  int d = atoi(argv[1]); int lmax = atoi(argv[2]); double ds = atof(argv[3]);
  if (d == 1) lmax = 1;
  double P0g = d == 1 ? 1.41421356 : (d == 2 ? 2.2062 : 4.3374);
  Grid g = make_instanton(d, std::log(1e-10), 30.0, ds, P0g); int N = g.N;
  Interp I{&g};
  std::vector<double> Phm(N + 1), dPhm(N + 1);
  for (int i = 0; i <= N; i++) { Phm[i] = g.phif[2 * i]; dPhm[i] = g.dphif[2 * i]; }
  double Om = d == 1 ? 2.0 : (d == 2 ? 2 * M_PI : 4 * M_PI);
  double I4;
  {
    std::vector<double> a(N + 1);
    for (int i = 0; i <= N; i++)
      a[i] = std::pow(g.rf[2 * i], d - 1) * g.rpf[2 * i] * std::pow(Phm[i], 4);
    I4 = Om * totint(a, g.ds);
  }
  double A = I4 / 4;
  // The channels.
  Lin L0 = lin_solve(g, 0, 0.0, false), F0 = lin_solve(g, 0, 0.0, true),
      F1 = lin_solve(g, 1, 0.0, true);
  double e0 = 0, e1 = 1e-6, K0 = lin_solve(g, 1, e0, false).K, K1 = lin_solve(g, 1, e1, false).K;
  for (int it = 0; it < 30; it++) {
    if (K1 == K0) break;
    double e2 = e1 - K1 * (e1 - e0) / (K1 - K0);
    e0 = e1; K0 = K1; e1 = e2; K1 = lin_solve(g, 1, e1, false).K;
    if (std::fabs(e1 - e0) < 1e-20) break;
  }
  double del = 2e-3; Lin Le[4]; double we[4]; int q = 0;
  for (int k = 1; k <= 2; k++) for (int sg = -1; sg <= 1; sg += 2) {
    Le[q] = lin_solve(g, 1, e1 + sg * k * del, false);
    we[q] = (k == 1 ? 4.0 / 3 : -1.0 / 3) * 0.5; q++;
  }
  std::vector<Ric> RI, RF;
  for (int l = 0; l <= lmax; l++) {
    if (l >= 2) {
      RI.push_back(ric_solve(g, l, 0.0, false)); RF.push_back(ric_solve(g, l, 0.0, true));
    } else {
      RI.push_back(Ric()); RF.push_back(Ric());
    }
  }
  fprintf(stderr, "channels ready, eps0=%.3e A=%.12f\n", e1, A);
  auto Glin = [&](const Lin &L, double ra, double rb) { return I(L.u, ra) * I(L.v, rb) / L.K; };
  auto Gric = [&](const Ric &R, double ra, double rb) {
    double e = I(R.eta, ra), z = I(R.zeta, ra), la = I(R.Lam, ra), lb = I(R.Lam, rb);
    return std::exp(lb - la) / (std::pow(ra, d - 2) * (e - z));
  };
  // H_l(r<, r>) for every l, in the gauge L_perp (ra < rb).
  auto Hls = [&](double ra, double rb, std::vector<double> &H) {
    H[0] = Glin(L0, ra, rb) - Glin(F0, ra, rb);
    if (lmax >= 1) {
      double gp = 0;
      for (int k = 0; k < 4; k++) gp += we[k] * Glin(Le[k], ra, rb);
      H[1] = gp - Glin(F1, ra, rb);
    }
    for (int l = 2; l <= lmax; l++) H[l] = Gric(RI[l], ra, rb) - Gric(RF[l], ra, rb);
  };
  // The Gauss-Legendre nodes, by Newton's method.
  const int NG = NGQ; double gx[NG], gw[NG];
  {
    for (int i = 0; i < NG; i++) {
      double x = std::cos(M_PI * (i + 0.75) / (NG + 0.5));
      for (int it = 0; it < 100; it++) {
        double p0 = 1, p1 = x;
        for (int k = 2; k <= NG; k++) {
          double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
          p0 = p1; p1 = p2;
        }
        double dp = NG * (x * p1 - p0) / (x * x - 1); double dx = p1 / dp; x -= dx;
        if (std::fabs(dx) < 1e-16) break;
      }
      double p0 = 1, p1 = x;
      for (int k = 2; k <= NG; k++) {
        double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
        p0 = p1; p1 = p2;
      }
      double dp = NG * (x * p1 - p0) / (x * x - 1);
      gx[i] = x; gw[i] = 2 / ((1 - x * x) * dp * dp);
    }
  }
  std::vector<double> H(lmax + 1);
  if (d == 1) {
    // S1 = 2 int int_0^inf dr dr' Phi Phi [(G0s + Hs)^3 - G0s^3 + (G0o + Ho)^3 - G0o^3], Hs = (H0 +
    // H1)/2, Ho = (H0 - H1)/2; and the G0^3 part of D_b, 2 int int Phi Phi [G0s^3 + G0o^3].
    double S[2] = {0, 0}, B3 = 0; double Rmax = 30, pw = 0.5; int np = (int)(Rmax / pw);
    for (int a = 0; a < np; a++) for (int ia = 0; ia < NG; ia++) {
      double r = (a + 0.5) * pw + 0.5 * pw * gx[ia], wr = 0.5 * pw * gw[ia];
      // r' in (0, r): panels in t = r - r'.
      int nt = (int)std::ceil(r / pw); double tp = r / nt;
      for (int b = 0; b < nt; b++) for (int ib = 0; ib < NG; ib++) {
        double t = (b + 0.5) * tp + 0.5 * tp * gx[ib], wt = 0.5 * tp * gw[ib]; double rp = r - t;
        Hls(rp, r, H); double phi = I(Phm, r) * I(Phm, rp);
        double G0s = 0.5 * std::exp(-t), G0o = 0.5 * std::exp(-(r + rp));
        for (int gauge = 0; gauge < 2; gauge++) {
          // On the full line L(x, y) = [G_e + s s' G_o]/2: the zero-mode term chi(x) chi(y)/A^2 =
          // s s' Phi'(r) Phi'(r')/A^2 adds 2 Phi'(r) Phi'(r')/A^2 to G_o.
          double h1 = H[1] + (gauge ? (2.0) * I(dPhm, r) * I(dPhm, rp) / (A * A) : 0.0);
          double Hs = 0.5 * (H[0] + h1), Ho = 0.5 * (H[0] - h1);
          double v = std::pow(G0s + Hs, 3) - std::pow(G0s, 3) + std::pow(G0o + Ho, 3)
              - std::pow(G0o, 3);
          S[gauge] += 2 * 2 * wr * wt * phi * v; // twice the triangle
        }
        B3 += 2 * 2 * wr * wt * phi * (std::pow(G0s, 3) + std::pow(G0o, 3));
      }
    }
    printf("d=1: S_perp=%.12f  S_G=%.12f  G0^3 part=%.12f\n"
      "  Db_perp=%.12f (exact -71/2016=%.12f)  Db_G=%.12f (direct: -0.067361111111)\n", S[0], S[1],
      B3, S[0] + B3, -71.0 / 2016, S[1] + B3);
    return 0;
  }
  // d = 3.
  std::vector<int> Lcut = {20, 40, 60, 80, 100, 120, 150, 200};
  std::vector<int> Lc;
  for (int L : Lcut) if (L <= lmax) Lc.push_back(L);
  int nc = Lc.size(); std::vector<double> Sacc(2 * nc, 0.0), part(2 * nc);
  double Rmax = 13.0, pw = PWQ; int np = (int)std::round(Rmax / pw);
  std::vector<double> Pl(lmax + 1);
  for (int a = 0; a < np; a++) {
    for (int ia = 0; ia < NG; ia++) {
      double r = (a + 0.5) * pw + 0.5 * pw * gx[ia], wr = 0.5 * pw * gw[ia];
      // The panels of t: [0, r 1e-10], then growing tenfold to r/10, then [r/10, r] split in three.
      std::vector<double> tb = {0.0};
      for (int k = -10; k <= -1; k++) tb.push_back(r * std::pow(10.0, k));
      tb.push_back(0.4 * r); tb.push_back(0.7 * r); tb.push_back(r);
      double phr = I(Phm, r), dphr = I(dPhm, r);
      for (size_t b = 0; b + 1 < tb.size(); b++) for (int ib = 0; ib < NG; ib++) {
        double t = 0.5 * (tb[b] + tb[b + 1]) + 0.5 * (tb[b + 1] - tb[b]) * gx[ib],
            wt = 0.5 * (tb[b + 1] - tb[b]) * gw[ib];
        double rp = r - t; Hls(rp, r, H); double phrp = I(Phm, rp), dphrp = I(dPhm, rp);
        double zm = dphr * dphrp / (A * A);
        // rho on [t, 2r - t], on panels growing fourfold from t.
        std::vector<double> rb;
        double rmn = t, rmx = 2 * r - t; rb.push_back(rmn); double x = std::max(rmn, 1e-14);
        while (x * 4 < rmx) { x *= 4; if (x > rmn) rb.push_back(x); }
        rb.push_back(rmx);
        std::fill(part.begin(), part.end(), 0.0);
        for (size_t pp = 0; pp + 1 < rb.size(); pp++) {
          double lo = rb[pp], hi = rb[pp + 1];
          for (int ic = 0; ic < NG; ic++) {
            double rho = 0.5 * (lo + hi) + 0.5 * (hi - lo) * gx[ic],
                wrho = 0.5 * (hi - lo) * gw[ic];
            double omc = (rho * rho - t * t) / (2 * r * rp); double c = 1 - omc;
            Pl[0] = 1; if (lmax >= 1) Pl[1] = c;
            for (int l = 2; l <= lmax; l++)
              Pl[l] = ((2 * l - 1) * c * Pl[l - 1] - (l - 1) * Pl[l - 2]) / l;
            double G0 = std::exp(-rho) / (4 * M_PI * rho); double jac = rho / (r * rp);
            double hs = 0; int ci = 0;
            for (int l = 0; l <= lmax; l++) {
              hs += (2 * l + 1) / (4 * M_PI) * H[l] * Pl[l];
              if (ci < nc && l == Lc[ci]) {
                for (int gauge = 0; gauge < 2; gauge++) {
                  double h = hs + (gauge ? c * zm : 0.0);
                  part[2 * ci + gauge] += wrho * jac * (3 * G0 * G0 * h + 3 * G0 * h * h
                      + h * h * h);
                }
                ci++;
              }
            }
          }
        }
        // 8 pi^2, twice the triangle.
        double w = 16 * M_PI * M_PI * wr * wt * r * r * rp * rp * phr * phrp;
        for (int k = 0; k < 2 * nc; k++) Sacc[k] += w * part[k];
      }
    }
    if (a % 4 == 3) fprintf(stderr, "r panel %d/%d done\n", a + 1, np);
  }
  for (int ci = 0; ci < nc; ci++)
    printf("L=%4d  S_perp=%.12f  S_G=%.12f\n", Lc[ci], Sacc[2 * ci], Sacc[2 * ci + 1]);
  return 0;
}

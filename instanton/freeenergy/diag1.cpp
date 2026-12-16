/*
    diag1.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The instanton and the one-point diagrams of the two-loop free energy
    of the one-component theory in d = 1, 2 or 3 dimensions, in the
    notation of Malatesta, Parisi and Rizzo, Nucl. Phys. B 922 (2017) 293
    (MPR):
      diag1 D LMAX DS
    writes to stdout Phi(0), the moments I2, I4, I6 and A = I4/4 with the
    virial identities; the diagram (107c) <Delta Phi|L|Delta Phi> against
    its closed form -d(d-2)A/4, and the identity L Delta Phi = -x.grad
    Phi/2; for d >= 2 the l = 2 sum <d_mu d_nu Phi|L|d_mu d_nu Phi>
    against (d-1)(d+2)A/4, with <tr E^2> and the coefficients of the
    tensor; then, in the two gauges L_perp (the inverse of M orthogonal to
    the zero modes) and L_G = (M + sum_mu |chi_mu><chi_mu|)^-1 = L_perp +
    sum_mu |chi_mu><chi_mu|/A^2, the diagrams (104) = int H^2, (107a) =
    <Phi H|L|Phi H> and (107b) = <Delta Phi|L|Phi H> (also through the
    identity), int H and the Cauchy-Schwarz bound of (107b), where H(x) =
    L(x, x) - G0(0) is the coincident kernel; in d = 1 also the diagrams
    of MPR's Eq. (72) with L(x, x) = 1/2 + H(x). It writes r, Phi, H in
    the gauge L_perp and H in the gauge L_G at every fifth point of the
    main grid to the file Hr_dD.dat of the current directory (for plotting H; no program of the repository reads it).

    The grid is that of inst.hpp, s = log(1e-10) .. 30 in steps DS. H is
    summed over the partial waves l <= LMAX (LMAX is not used in d = 1):
    l = 0 from the linear channel of green.hpp, l >= 2 from the Riccati
    form, l = 1 as the pseudo-inverse, the Richardson combination
    of the symmetric averages of the inverses at eps0 +- del and eps0 +-
    2 del (eps0 the discrete zero eigenvalue, found by the secant method
    on the Wronskian), plus a tail: in d = 3 N_l H_l = c1/(l+1/2)^2 +
    c2/(l+1/2)^4 + c3/(l+1/2)^6 fitted on the last three partial waves
    and summed beyond LMAX, in d = 2 N_l H_l = c/l^3 from the last one.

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

int main(int argc, char **argv) {
  int d = atoi(argv[1]); int lmax = atoi(argv[2]); double ds = atof(argv[3]);
  double P0g = d == 1 ? 1.41421356 : (d == 2 ? 2.2062 : 4.3374);
  Grid g = make_instanton(d, std::log(1e-10), 30.0, ds, P0g);
  int N = g.N; double h = g.ds; double Om = d == 1 ? 2.0 : (d == 2 ? 2 * M_PI : 4 * M_PI);
  printf("d=%d  N=%d ds=%g  Phi(0)=%.15f  C_tail=%.15f\n", d, N, ds, g.Phi0, g.Cas);
  auto rad = [&](std::function<double(int)> f) {
    std::vector<double> a(N + 1);
    for (int i = 0; i <= N; i++) a[i] = std::pow(g.rf[2 * i], d - 1) * g.rpf[2 * i] * f(i);
    return Om * totint(a, h);
  };
  auto Ph = [&](int i) { return g.phif[2 * i]; };
  auto dPh = [&](int i) { return g.dphif[2 * i]; };
  auto r = [&](int i) { return g.rf[2 * i]; };
  double I2 = rad([&](int i) { return std::pow(Ph(i), 2); }),
      I4 = rad([&](int i) { return std::pow(Ph(i), 4); }),
      I6 = rad([&](int i) { return std::pow(Ph(i), 6); });
  double A = I4 / 4, A2 = rad([&](int i) { return dPh(i) * dPh(i); }) / d;
  printf("I2=%.12f I4=%.12f I6=%.12f  A=I4/4=%.12f  (1/d)int(grad Phi)^2=%.12f  virial "
    "(I4-I2)/d=%.12f I2/(4-d)=%.12f\n", I2, I4, I6, A, A2, (I4 - I2) / d, I2 / (4 - d));
  // DPhi = Delta Phi = Phi - Phi^3; Kt = Phi'' - Phi'/r = Delta Phi - d Phi'/r, the radial factor
  // of the l = 2 part of d_mu d_nu Phi.
  std::vector<double> DPhi(N + 1), Kt(N + 1), PhiV(N + 1), xdPhi(N + 1);
  for (int i = 0; i <= N; i++) {
    double p = Ph(i);
    DPhi[i] = p - p * p * p; Kt[i] = (p - p * p * p) - d * dPh(i) / r(i); PhiV[i] = p;
    xdPhi[i] = r(i) * dPh(i);
  }
  // The l = 0 channel (interacting).
  Lin L0 = lin_solve(g, 0, 0.0, false), F0 = lin_solve(g, 0, 0.0, true);
  double c107 = Om * dbl_lin(g, L0, DPhi, DPhi);
  printf("(107c) <DPhi|L|DPhi> = %.12f   exact -d(d-2)A/4 = %.12f\n", c107, -d * (d - 2) * A / 4);
  // The identity L Delta Phi = -x.grad Phi/2, at 40 points of the grid.
  {
    std::vector<double> a(N + 1), b(N + 1);
    for (int i = 0; i <= N; i++) {
      double w = std::pow(r(i), d - 1) * g.rpf[2 * i];
      a[i] = w * DPhi[i] * L0.u[i]; b[i] = w * DPhi[i] * L0.v[i];
    }
    auto U = cumint(a, h), V = cumint(b, h); double mx = 0;
    for (int i = 0; i <= N; i += N / 40) {
      double val = (L0.v[i] * U[i] + L0.u[i] * (V[N] - V[i])) / L0.K;
      mx = std::max(mx, std::fabs(val + 0.5 * xdPhi[i]));
    }
    printf("max |L DeltaPhi + x.gradPhi/2| on grid = %.3e\n", mx);
  }
  if (d >= 2) {
    Lin L2 = lin_solve(g, 2, 0.0, false);
    // c2 holds the angular factors: dbl_lin gives int int r^(d-1) r'^(d-1) Kt G_2 Kt, without them.
    double c2 = d == 3 ? 8 * M_PI / 3 : M_PI;
    double tt = c2 * dbl_lin(g, L2, Kt, Kt) / (Om * Om) * Om * Om;
    tt = c2 * dbl_lin(g, L2, Kt, Kt);
    printf("l=2: sum_{mu nu}<S_mn|L|S_mn> = %.12f   predicted A(d-1)(d+2)/4 = %.12f\n", tt,
      A * (d - 1) * (d + 2) / 4);
    double trE2 = tt + c107 / d;
    printf("<tr E^2> = %.12f (pred d^2 A/4 = %.12f)   <(tr E)^2> = %.12f\n", trE2, d * d * A / 4,
      c107);
    printf("tensor coefficients: a=%.12f  b=%.12f   (pred a=-A/4=%.12f, b=A/4=%.12f)\n",
      (c107 / d - 2 * (tt / ((d - 1.0) * (d + 2)))) / d, tt / ((d - 1.0) * (d + 2)), -A / 4, A / 4);
  }
  // The coincident kernel H(r) = L(x, x) - G0(0), partial wave by partial wave.
  auto Nl = [&](int l) {
    if (d == 1) return 0.5;
    if (d == 2) return l == 0 ? 1 / (2 * M_PI) : 1 / M_PI;
    return (2 * l + 1) / (4 * M_PI);
  };
  int lm = d == 1 ? 1 : lmax;
  std::vector<std::vector<double>> Hl(lm + 1, std::vector<double>(N + 1, 0.0));
  for (int i = 0; i <= N; i++) Hl[0][i] = L0.u[i] * L0.v[i] / L0.K - F0.u[i] * F0.v[i] / F0.K;
  // l = 1: the generalized inverse through eps0 +- delta (eps0, the discrete zero eigenvalue).
  {
    auto Kof = [&](double e) { return lin_solve(g, 1, e, false).K; };
    double e0 = 0, e1 = 1e-6, K0 = Kof(e0), K1 = Kof(e1);
    for (int it = 0; it < 30; it++) {
      if (K1 == K0) break;
      double e2 = e1 - K1 * (e1 - e0) / (K1 - K0);
      e0 = e1; K0 = K1; e1 = e2; K1 = Kof(e1);
      if (std::fabs(e1 - e0) < 1e-20) break;
    }
    printf("l=1 discrete zero eigenvalue eps0 = %.3e\n", e1);
    double del = 2e-3; std::vector<double> gp(N + 1, 0.0);
    double wts[2] = {4.0 / 3, -1.0 / 3};
    for (int k = 1; k <= 2; k++) for (int sg = -1; sg <= 1; sg += 2) {
      Lin Le = lin_solve(g, 1, e1 + sg * k * del, false);
      for (int i = 0; i <= N; i++) gp[i] += wts[k - 1] * 0.5 * Le.u[i] * Le.v[i] / Le.K;
    }
    Lin F1 = lin_solve(g, 1, 0.0, true);
    for (int i = 0; i <= N; i++) Hl[1][i] = gp[i] - F1.u[i] * F1.v[i] / F1.K;
    // The orthogonality of G_perp to the zero modes, int G_perp(r, r') chi(r') r'^(d-1) dr' = 0, is
    // not checked: only the diagonal is used.
  }
  for (int l = 2; l <= lm; l++) {
    Ric R = ric_solve(g, l, 0.0, false), F = ric_solve(g, l, 0.0, true);
    for (int i = 0; i <= N; i++) {
      double rd2 = std::pow(r(i), d - 2);
      Hl[l][i] = 1 / (rd2 * (R.eta[i] - R.zeta[i])) - 1 / (rd2 * (F.eta[i] - F.zeta[i]));
    }
  }
  if (d >= 2) {
    Lin L2 = lin_solve(g, 2, 0.0, false), F2 = lin_solve(g, 2, 0.0, true); int i = N / 2; i = 0;
    while (r(i) < 1.0) i++;
    printf("l=2 diag check linear vs Riccati at r=%.3f: %.15e  %.15e\n", r(i),
      L2.u[i] * L2.v[i] / L2.K - F2.u[i] * F2.v[i] / F2.K, Hl[2][i]);
  }
  double Nr = rad([&](int i) { return dPh(i) * dPh(i); }) / Om; // int r^(d-1) Phi'^2 dr
  // The partial sums and their tails (d = 3: (2l+1) H_l = a/(l+1/2)^2 + b/(l+1/2)^4 + c/(l+1/2)^6
  // fitted on the last three l).
  std::vector<double> Hperp(N + 1, 0.0), HG(N + 1);
  double hz[4] = {0, 0, 0, 0}, hz2 = 0;
  for (int k = 1; k <= 3; k++) {
    double z = 0;
    for (int l = lm + 1; l < lm + 200000; l++) z += std::pow(l + 0.5, -2.0 * k);
    z += std::pow(lm + 200000.0, 1 - 2.0 * k) / (2 * k - 1); hz[k] = z;
  }
  for (int m = lm + 1; m < lm + 200000; m++) hz2 += std::pow(m, -3.0);
  hz2 += 0.5 * std::pow(lm + 200000.0, -2.0);
  for (int i = 0; i <= N; i++) {
    double s = 0;
    for (int l = 0; l <= lm; l++) s += Nl(l) * Hl[l][i];
    if (d == 3) {
      // The tail: N_l H_l = c_k/(l+1/2)^(2k), fitted on l = lm - 2 .. lm.
      double x[3], y[3];
      for (int k = 0; k < 3; k++) {
        int l = lm - 2 + k;
        x[k] = 1.0 / ((l + 0.5) * (l + 0.5)); y[k] = Nl(l) * Hl[l][i];
      }
      // y = a x + b x^2 + c x^3, solved.
      double M_[3][4];
      for (int k = 0; k < 3; k++) {
        M_[k][0] = x[k]; M_[k][1] = x[k] * x[k]; M_[k][2] = x[k] * x[k] * x[k]; M_[k][3] = y[k];
      }
      for (int c = 0; c < 3; c++) {
        for (int rr = c + 1; rr < 3; rr++) {
          double f = M_[rr][c] / M_[c][c];
          for (int q = c; q < 4; q++) M_[rr][q] -= f * M_[c][q];
        }
      }
      double cc[3];
      for (int c = 2; c >= 0; c--) {
        double t = M_[c][3];
        for (int q = c + 1; q < 3; q++) t -= M_[c][q] * cc[q];
        cc[c] = t / M_[c][c];
      }
      // The Hurwitz sums sum_{l > lm} (l+1/2)^(-2k).
      for (int k = 1; k <= 3; k++) s += cc[k - 1] * hz[k];
    }
    if (d == 2) { double x1 = Hl[lm][i] * Nl(lm); double c = x1 * std::pow(lm, 3.0); s += c * hz2; }
    Hperp[i] = s; HG[i] = s + dPh(i) * dPh(i) / (A * A);
  }
  printf("A=%.12f  N_r=int r^{d-1}Phi'^2=%.12f  check A = Om N_r/d: %.12f\n", A, Nr, Om * Nr / d);
  for (int gauge = 0; gauge < 2; gauge++) {
    auto &H = gauge == 0 ? Hperp : HG;
    printf("---- gauge: %s ----\n",
      gauge == 0 ? "L_perp (delta gauge)" : "L_G=(M+P)^-1 (Gaussian gauge)");
    std::vector<double> PH(N + 1);
    for (int i = 0; i <= N; i++) PH[i] = Ph(i) * H[i];
    double d104 = rad([&](int i) { return H[i] * H[i]; });
    double d107a = Om * dbl_lin(g, L0, PH, PH);
    double d107b = Om * dbl_lin(g, L0, DPhi, PH),
        d107b_id = rad([&](int i) { return -0.5 * xdPhi[i] * PH[i]; });
    double intH = rad([&](int i) { return H[i]; });
    printf("(104)=int H^2 = %.12f\n(107a) = %.12f\n(107b) = %.12f  via identity %.12f\n"
      " int H = %.12f\n", d104, d107a, d107b, d107b_id, intH);
    // d = 1: the diagrams of MPR's Eq. (72), with L(x, x) = 1/2 + H(x).
    if (d == 1) {
      double Da = Om * dbl_lin(g, L0, [&] {
        std::vector<double> t(N + 1);
        for (int i = 0; i <= N; i++) t[i] = Ph(i) * (0.5 + H[i]);
        return t;
      }(), [&] {
        std::vector<double> t(N + 1);
        for (int i = 0; i <= N; i++) t[i] = Ph(i) * (0.5 + H[i]);
        return t;
      }());
      double Dg = Om * dbl_lin(g, L0, DPhi, [&] {
        std::vector<double> t(N + 1);
        for (int i = 0; i <= N; i++) t[i] = Ph(i) * (0.5 + H[i]);
        return t;
      }());
      printf("d=1: Da=%.12f Dg=%.12f Dc-V/4=%.12f\n", Da, Dg, intH + d104);
    }
    double nrm = std::sqrt(rad([&](int i) { return std::pow(Ph(i) * xdPhi[i], 2); }));
    printf("Cauchy-Schwarz: |(107b)| <= 0.5*||Phi x.gradPhi||*sqrt(104) = 0.5*%.6f*sqrt(104) ; "
      "with MPR (104)=0.058015: %.6f\n", nrm, 0.5 * nrm * std::sqrt(0.058015));
  }
  // H at every fifth point of the main grid.
  FILE *f = fopen((std::string("Hr_d") + argv[1] + ".dat").c_str(), "w");
  for (int i = 0; i <= N; i += 5)
    fprintf(f, "%.10e %.15e %.15e %.15e\n", r(i), Ph(i), Hperp[i], HG[i]);
  fclose(f);
  return 0;
}

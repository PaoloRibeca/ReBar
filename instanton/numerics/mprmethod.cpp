/*
    mprmethod.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The eigenfunction representation of the propagator of Malatesta,
    Parisi and Rizzo (MPR, Eqs. 38, 75-78 and 91-92), in the l = 1 sector
    of the zero modes, against the Green functions of inst.cpp:
      mprmethod [-R RMAX] [-o FILE] H...
    for each grid step H, discretizes the radial M0 = -Delta + 1 and V =
    3 Phi^2 of l = 1 on r_i = i H, 0 < r_i < RMAX (default 18, Dirichlet
    at both ends; second-order flux form, symmetric), solves M0 psi =
    lambda V psi completely (<psi|M0|psi> = 1; the zero mode is lambda =
    1), and builds from the eigenfunctions
      L_MPR = sum_{lambda != 1} lambda/(lambda - 1) |psi><psi|
              + (n/A^2) |psi_chi><psi_chi|,  n = (I6 - I4)/d,
    MPR's representation, which treats the zero-mode term as diagonal in
    the eigenbasis, and the exact inverse of M + sum |chi><chi| in the
    same basis, which keeps the overlaps <psi|chi> of the other
    eigenfunctions with the zero mode (the block of the zero mode inverted
    exactly). It prints those overlaps and h_1(r, r) = ell_1(r, r) -
    g0_1(r, r) of both at a few radii, extrapolated in H^2 over the steps
    given, against the library's Zm::mpr (the inverse of M + (A/n)^2 sum
    V|chi><chi|V) and Zm::orth (MPR's Eq. 67), and writes them as JSON to
    FILE. Steps 0.04 and 0.02 take about 15 seconds.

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
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace inst;

// Dense symmetric eigenproblem.
// Householder reduction of the symmetric n x n matrix a (row-major) to tridiagonal form, d the
// diagonal and e the subdiagonal (e[i] couples i and i + 1), with the orthogonal transformation
// accumulated in z (a = z T z^T).
static void tridiagonalize(std::vector<double> &a, int n, std::vector<double> &d,
    std::vector<double> &e, std::vector<double> &z) {
  z.assign((size_t)n * n, 0);
  for (int i = 0; i < n; ++i) z[(size_t)i * n + i] = 1;
  std::vector<double> v(n), p(n), w(n);
  for (int k = 0; k + 2 < n; ++k) {
    // The Householder vector of the column below the diagonal, x = a[k+1.., k].
    double alpha = 0;
    for (int i = k + 1; i < n; ++i) alpha += a[(size_t)i * n + k] * a[(size_t)i * n + k];
    alpha = std::sqrt(alpha);
    if (alpha == 0) continue;
    double x0 = a[(size_t)(k + 1) * n + k], s = x0 > 0 ? -alpha : alpha;
    for (int i = k + 1; i < n; ++i) v[i] = a[(size_t)i * n + k];
    v[k + 1] -= s;
    double vn = 0;
    for (int i = k + 1; i < n; ++i) vn += v[i] * v[i];
    if (vn == 0) continue;
    double beta = 2 / vn;
    // a <- P a P on the trailing block, P = 1 - beta v v^T: with p = beta a v and w = p - (beta
    // p.v / 2) v, a <- a - v w^T - w v^T.
    for (int i = k + 1; i < n; ++i) {
      double t = 0;
      for (int j = k + 1; j < n; ++j) t += a[(size_t)i * n + j] * v[j];
      p[i] = beta * t;
    }
    double pv = 0;
    for (int i = k + 1; i < n; ++i) pv += p[i] * v[i];
    for (int i = k + 1; i < n; ++i) w[i] = p[i] - beta * pv / 2 * v[i];
    for (int i = k + 1; i < n; ++i)
      for (int j = k + 1; j < n; ++j) a[(size_t)i * n + j] -= v[i] * w[j] + w[i] * v[j];
    a[(size_t)(k + 1) * n + k] = a[(size_t)k * n + k + 1] = s;
    for (int i = k + 2; i < n; ++i) a[(size_t)i * n + k] = a[(size_t)k * n + i] = 0;
    // z <- z P.
    for (int i = 0; i < n; ++i) {
      double t = 0;
      for (int j = k + 1; j < n; ++j) t += z[(size_t)i * n + j] * v[j];
      t *= beta;
      for (int j = k + 1; j < n; ++j) z[(size_t)i * n + j] -= t * v[j];
    }
  }
  d.resize(n);
  e.assign(n, 0);
  for (int i = 0; i < n; ++i) d[i] = a[(size_t)i * n + i];
  for (int i = 0; i + 1 < n; ++i) e[i] = a[(size_t)(i + 1) * n + i];
}

// Implicit QL with Wilkinson-like shifts on the tridiagonal (d, e), the rotations accumulated in
// the columns of z: on return d holds the eigenvalues and the columns of z the eigenvectors.
static bool tridiagonal_ql(std::vector<double> &d, std::vector<double> &e, int n,
    std::vector<double> &z) {
  for (int l = 0; l < n; ++l) {
    int iter = 0, m;
    do {
      for (m = l; m < n - 1; ++m) {
        double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
        if (std::fabs(e[m]) <= 1e-17 * dd) break;
      }
      if (m == l) break;
      if (++iter > 60) return false;
      double g = (d[l + 1] - d[l]) / (2 * e[l]), r = std::hypot(g, 1.);
      g = d[m] - d[l] + e[l] / (g + (g >= 0 ? r : -r));
      double s = 1, c = 1, p = 0;
      int i;
      for (i = m - 1; i >= l; --i) {
        double f = s * e[i], b = c * e[i];
        r = std::hypot(f, g);
        e[i + 1] = r;
        if (r == 0) {
          d[i + 1] -= p;
          e[m] = 0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;
        for (int k = 0; k < n; ++k) {
          double zf = z[(size_t)k * n + i + 1];
          z[(size_t)k * n + i + 1] = s * z[(size_t)k * n + i] + c * zf;
          z[(size_t)k * n + i] = c * z[(size_t)k * n + i] - s * zf;
        }
      }
      if (r == 0 && i >= l) continue;
      d[l] -= p;
      e[l] = g;
      e[m] = 0;
    } while (m != l);
  }
  return true;
}

// The l = 1 sector on one grid.
struct Sector {
  double h;
  int n;
  std::vector<double> r, lambda; // Nodes; eigenvalues, ascending
  std::vector<double> psi; // psi[k * n + i]: eigenfunction k at node i
  std::vector<double> overlap; // <psi_k|chi> / <psi_chi|chi>, L2 on the radial measure
  int izm = 0; // The zero mode
};

static Sector solve(const Instanton &I, double h, double R) {
  Sector S;
  S.h = h;
  int N = (int)std::lround(R / h);
  int n = S.n = N - 1;
  S.r.resize(n);
  for (int i = 0; i < n; ++i) S.r[i] = (i + 1) * h;
  // K0 (tridiagonal: diagonal k, subdiagonal o) and V, as quadratic forms on the measure r^2 dr:
  // u^T K0 u = int [u'^2 + (l(l+1)/r^2 + 1) u^2] r^2 dr, l = 1.
  std::vector<double> k(n), o(n, 0), sv(n);
  for (int i = 0; i < n; ++i) {
    double r = S.r[i], rm = r - h / 2, rp = r + h / 2, f = I(r);
    k[i] = (rm * rm + rp * rp) / h + h * (2 + r * r);
    if (i + 1 < n) o[i] = -rp * rp / h;
    sv[i] = std::sqrt(h * r * r * 3 * f * f);
  }
  // Cholesky K0 = C C^T, C lower bidiagonal (diagonal c, subdiagonal b).
  std::vector<double> c(n), b(n, 0);
  c[0] = std::sqrt(k[0]);
  for (int i = 0; i + 1 < n; ++i) {
    b[i] = o[i] / c[i];
    c[i + 1] = std::sqrt(k[i + 1] - b[i] * b[i]);
  }
  // A = C^-1 V C^-T = B B^T, B = C^-1 V^(1/2) (lower triangular, column j by forward substitution).
  std::vector<double> B((size_t)n * n, 0), A((size_t)n * n, 0);
  for (int j = 0; j < n; ++j) {
    double x = sv[j] / c[j];
    B[(size_t)j * n + j] = x;
    for (int i = j; i + 1 < n; ++i) {
      x = -b[i] * x / c[i + 1];
      B[(size_t)(i + 1) * n + j] = x;
      if (std::fabs(x) < 1e-300) break;
    }
  }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j) {
      double t = 0;
      for (int q = 0; q <= j; ++q) t += B[(size_t)i * n + q] * B[(size_t)j * n + q];
      A[(size_t)i * n + j] = A[(size_t)j * n + i] = t;
    }
  // A y = mu y, mu = 1/lambda; psi = C^-T y (so that psi^T K0 psi = 1).
  std::vector<double> d, e, z;
  tridiagonalize(A, n, d, e, z);
  if (!tridiagonal_ql(d, e, n, z)) {
    fprintf(stderr, "mprmethod: the QL iteration did not converge (h = %g)\n", h);
    exit(1);
  }
  std::vector<int> ord(n);
  for (int i = 0; i < n; ++i) ord[i] = i;
  std::sort(ord.begin(), ord.end(), [&](int a, int b2) { return d[a] > d[b2]; });
  S.lambda.resize(n);
  S.psi.assign((size_t)n * n, 0);
  for (int q = 0; q < n; ++q) {
    int kk = ord[q];
    S.lambda[q] = 1 / d[kk];
    double *p = &S.psi[(size_t)q * n];
    p[n - 1] = z[(size_t)(n - 1) * n + kk] / c[n - 1];
    for (int i = n - 2; i >= 0; --i) p[i] = (z[(size_t)i * n + kk] - b[i] * p[i + 1]) / c[i];
  }
  // The zero mode is the eigenvalue nearest 1 (the lowest in l = 1); the overlaps <psi_k|chi> in
  // the L2 product of the radial measure, chi = Phi'.
  S.izm = 0;
  for (int q = 0; q < n; ++q)
    if (std::fabs(S.lambda[q] - 1) < std::fabs(S.lambda[S.izm] - 1)) S.izm = q;
  S.overlap.resize(n);
  for (int q = 0; q < n; ++q) {
    double t = 0;
    for (int i = 0; i < n; ++i) t += h * S.r[i] * S.r[i] * S.psi[(size_t)q * n + i] * I.d1(S.r[i]);
    S.overlap[q] = t;
  }
  double o0 = S.overlap[S.izm];
  for (double &x : S.overlap) x /= o0;
  return S;
}

// h_1(r_a, r_a) of MPR's representation and of the exact inverse of M + sum |chi><chi|, at the
// node a; kappa_1 = 3/(4 pi), A and n the full-space constants.
static void kernels(const Instanton &I, const Sector &S, int a, double A, double nmpr,
    double &h_mpr, double &h_67) {
  int n = S.n, z = S.izm;
  double kap = 3 / (4 * M_PI);
  // c~_k = <psi_k|chi> / sqrt(kappa_1) (the rank term is (1/kappa_1) |W chi><W chi| as a quadratic
  // form), d_k = 1 - 1/lambda_k, with the zero mode's d set to 0 exactly.
  std::vector<double> ct(n);
  for (int q = 0; q < n; ++q) {
    double t = 0;
    for (int i = 0; i < n; ++i)
      t += S.h * S.r[i] * S.r[i] * S.psi[(size_t)q * n + i] * I.d1(S.r[i]);
    ct[q] = t / std::sqrt(kap);
  }
  double pz = S.psi[(size_t)z * n + a], hm = 0, h6 = 0, k00 = 1 / (ct[z] * ct[z]), cross = 0;
  for (int q = 0; q < n; ++q) {
    if (q == z) continue;
    double pa = S.psi[(size_t)q * n + a], dq = 1 - 1 / S.lambda[q];
    hm += (1 / dq - 1) * pa * pa;
    h6 += (1 / dq - 1) * pa * pa;
    cross += ct[q] / (ct[z] * dq) * pa;
    k00 += ct[q] * ct[q] / (ct[z] * ct[z] * dq);
  }
  h_mpr = hm + (nmpr / (A * A) - 1) * pz * pz;
  h_67 = h6 - 2 * cross * pz + (k00 - 1) * pz * pz;
}

int main(int argc, char **argv) {
  double R = 18;
  std::string out;
  std::vector<double> hs;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-R" && i + 1 < argc)
      R = atof(argv[++i]);
    else if (a == "-o" && i + 1 < argc)
      out = argv[++i];
    else if (atof(a.c_str()) > 0)
      hs.push_back(atof(a.c_str()));
    else {
      fprintf(stderr, "usage: mprmethod [-R RMAX] [-o FILE] H...\n");
      return 2;
    }
  }
  if (hs.empty()) hs = {0.04, 0.02};
  std::sort(hs.begin(), hs.end(), [](double x, double y) { return x > y; });
  Grid g = Grid::make(36, 24, 0.25);
  Instanton I(3, g);
  Fluct F(I, 3, 1, 20);
  double A = I.a(), nmpr = (I.moment(6) - I.moment(4)) / 3;
  // Sample radii: nodes of every grid when the steps divide them.
  std::vector<double> rs = {0.24, 0.52, 1.0, 1.52, 2.0, 3.0, 4.0};
  std::vector<std::vector<double>> hm(hs.size(), std::vector<double>(rs.size()));
  std::vector<std::vector<double>> h6 = hm;
  std::vector<Sector> secs;
  for (size_t k = 0; k < hs.size(); ++k) {
    secs.push_back(solve(I, hs[k], R));
    const Sector &S = secs.back();
    fprintf(stderr, "h = %g: %d eigenfunctions, zero mode lambda - 1 = %.2e, next lambda %.6f %.6f "
      "%.6f\n", hs[k], S.n, S.lambda[S.izm] - 1, S.lambda[S.izm + 1], S.lambda[S.izm + 2],
      S.lambda[S.izm + 3]);
    for (size_t j = 0; j < rs.size(); ++j) {
      int a = (int)std::lround(rs[j] / hs[k]) - 1;
      kernels(I, S, a, A, nmpr, hm[k][j], h6[k][j]);
    }
  }
  // Richardson in h^2 between the two finest steps.
  size_t K = hs.size();
  auto rich = [&](const std::vector<std::vector<double>> &v, size_t j) {
    if (K < 2) return v[0][j];
    double q = hs[K - 2] / hs[K - 1];
    return (q * q * v[K - 1][j] - v[K - 2][j]) / (q * q - 1);
  };
  double emax_mpr = 0, emax_67 = 0, dmin = 1e300, qmax = 0;
  printf("%6s %16s %16s %10s %16s %16s %10s %12s\n", "r", "eig, MPR rule", "Zm::mpr", "diff",
    "eig, exact", "Zm::orth", "diff", "MPR - exact");
  std::vector<double> lm(rs.size()), lo(rs.size());
  for (size_t j = 0; j < rs.size(); ++j) {
    double em = rich(hm, j), e6 = rich(h6, j);
    lm[j] = F.hpw(1, rs[j], rs[j], Zm::mpr);
    lo[j] = F.hpw(1, rs[j], rs[j], Zm::orth);
    emax_mpr = std::max(emax_mpr, std::fabs(em - lm[j]));
    emax_67 = std::max(emax_67, std::fabs(e6 - lo[j]));
    dmin = std::min(dmin, std::fabs(em - e6));
    double dev = std::max(std::fabs(em - lm[j]), std::fabs(e6 - lo[j]));
    qmax = std::max(qmax, dev / std::fabs(em - e6));
    printf("%6.2f %16.10f %16.10f %10.1e %16.10f %16.10f %10.1e %12.4e\n", rs[j], em, lm[j],
      em - lm[j], e6, lo[j], e6 - lo[j], em - e6);
  }
  const Sector &S = secs.back();
  printf("overlaps <psi_k|chi>/<psi_chi|chi> of the next l = 1 eigenfunctions (h = %g):", S.h);
  for (int q = S.izm + 1; q <= S.izm + 6; ++q) printf(" %+.3f", S.overlap[q]);
  printf("\nmax |eig - library|: MPR rule vs Zm::mpr %.1e, exact block vs Zm::orth %.1e; min |MPR "
    "rule - exact| %.1e; largest |eig - library| / |MPR rule - exact| %.1e\n", emax_mpr, emax_67,
    dmin, qmax);
  if (!out.empty()) {
    FILE *f = fopen(out.c_str(), "w");
    if (!f) {
      fprintf(stderr, "mprmethod: cannot write %s\n", out.c_str());
      return 1;
    }
    fprintf(f, "{\n  \"h\": [");
    for (size_t k = 0; k < K; ++k) fprintf(f, "%s%g", k ? ", " : "", hs[k]);
    fprintf(f, "],\n  \"r\": [");
    for (size_t j = 0; j < rs.size(); ++j) fprintf(f, "%s%g", j ? ", " : "", rs[j]);
    auto row = [&](const char *name, const std::vector<double> &v) {
      fprintf(f, "],\n  \"%s\": [", name);
      for (size_t j = 0; j < v.size(); ++j) fprintf(f, "%s%.12g", j ? ", " : "", v[j]);
    };
    std::vector<double> em(rs.size()), e6(rs.size()), ov;
    for (size_t j = 0; j < rs.size(); ++j) {
      em[j] = rich(hm, j);
      e6[j] = rich(h6, j);
    }
    for (int q = S.izm + 1; q <= S.izm + 6; ++q) ov.push_back(S.overlap[q]);
    row("h1_eig_mpr_rule", em);
    row("h1_lib_mpr", lm);
    row("h1_eig_exact", e6);
    row("h1_lib_orth", lo);
    row("overlaps", ov);
    fprintf(f, "],\n  \"zero_mode_lambda_minus_1\": %.3e,\n  \"max_diff_mpr\": %.3e,\n  "
      "\"max_diff_orth\": %.3e,\n  \"min_mpr_minus_exact\": %.3e,\n  \"max_ratio\": %.3e\n}\n",
      S.lambda[S.izm] - 1, emax_mpr, emax_67, dmin, qmax);
    fclose(f);
  }
  return 0;
}

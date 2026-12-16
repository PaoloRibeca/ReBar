/*
    independent.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    A second computation of the d = 3 one-point integrals of d_1,
    written independently of the
    Green functions of inst.cpp, of which it takes only the instanton:
      independent [-x] [-h STEP] [-L LMAX] [-t THREADS] [-e EPS] [-o FILE]
    writes the 18 integrals PH KP H2 uPH F2 DH sH Q2 DHT DTT PT KT HHT HT2
    uPHT F2T sT Q2T (translations in the Gaussian gauge, rotations in the
    delta gauge; the two-point SL, ST and the momentum-space R are not
    recomputed) as a JSON object {name: value} to stdout or FILE, and its
    checks to stderr. With -x it repeats the computation with twice the
    step and half the partial waves, and with EPS/2, and writes {name:
    [value, change]}, the sum of the two changes being its error
    estimate. About 13 seconds on two threads (22 with -x).

    In the variable s = ln r, with w = r^(1/2) R, every radial operator
    -R'' - 2R'/r + l(l+1)R/r^2 + (1 + eps - V)R becomes w_ss = Q w, Q =
    (l + 1/2)^2 + r^2 (1 + eps - V), integrated by RK4 on one grid, r =
    1e-6 .. 70 (default step 2.5e-4). For l >= 1 (transverse) and l >= 2
    (longitudinal) Riccati equations for the logarithmic derivatives of the
    regular and the decaying solutions, and for their deviations from the
    free ones, give g_l - g0_l without cancellation. In the zero-mode
    sectors (transverse l = 0, longitudinal l = 1) the delta-gauge
    pseudo-inverse is the symmetric average of the inverses of M + eps0 +
    e and M + eps0 - e, in which the pole of the zero mode cancels
    exactly, extrapolated in e^2 (e = EPS, EPS/2, EPS/4; default 0.02);
    eps0 = O(h^4) is the zero eigenvalue of the discretized operator,
    found as the pole of g(eps). The Gaussian gauges add the rank terms
    Phi'^2/A^2 and Phi^2/I2^2. The sum over l runs to LMAX (default 400)
    with a fitted tail sum_k c_k (l + 1/2)^(-2k), k = 1..5, summed with
    Hurwitz zeta functions; the radial inverses carry the integrals of the
    Green functions along the same ODEs.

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
#include <thread>
#include <utility>
#include <vector>

using inst::Grid;
using inst::Instanton;
typedef long double LD;
using std::vector;

static const LD PI = 3.141592653589793238462643383279502884L;
static bool g_verbose = true;

// The s grid.
struct Setup {
  LD s0, h;
  int n, m, nout; // n RK4 steps; fine points j = 0..2n at s0 + j h/2; output every m steps
  vector<LD> r, phi, dphi; // At the fine points
  vector<LD> ro, phio, dphio; // At the output points (fine index 2 m i)
  LD hout() const { return h * m; }
};

static Setup make_setup(const Instanton &I, LD rmin, LD rmax, LD h, int m) {
  Setup S;
  S.s0 = logl(rmin);
  S.n = (int)((logl(rmax) - S.s0) / h / m) * m;
  S.h = h;
  S.m = m;
  S.nout = S.n / m + 1;
  int nf = 2 * S.n + 1;
  S.r.resize(nf);
  S.phi.resize(nf);
  S.dphi.resize(nf);
  for (int j = 0; j < nf; ++j) {
    LD r = expl(S.s0 + j * h / 2);
    S.r[j] = r;
    S.phi[j] = I((double)r);
    S.dphi[j] = I.d1((double)r);
  }
  for (int i = 0; i < S.nout; ++i) {
    S.ro.push_back(S.r[2 * m * i]);
    S.phio.push_back(S.phi[2 * m * i]);
    S.dphio.push_back(S.dphi[2 * m * i]);
  }
  return S;
}

// int d^3x F = 4 pi int r^3 F ds (the trapezoid rule in s is spectrally accurate here).
static LD integ(const Setup &S, const vector<LD> &F) {
  LD s = 0;
  for (int i = 0; i < S.nout; ++i) s += S.ro[i] * S.ro[i] * S.ro[i] * F[i];
  return 4 * PI * S.hout() * s;
}

// 8-point Lagrange interpolation in s of an output-grid function at the fine index j.
static LD interp_fine(const Setup &S, const vector<LD> &F, int j) {
  int M2 = 2 * S.m;
  if (j % M2 == 0) return F[j / M2];
  LD x = (LD)j / M2;
  int i0 = (int)floorl(x) - 3;
  if (i0 < 0) i0 = 0;
  if (i0 > S.nout - 8) i0 = S.nout - 8;
  LD s = 0;
  for (int a = 0; a < 8; ++a) {
    LD w = 1;
    for (int b = 0; b < 8; ++b)
      if (b != a) w *= (x - (i0 + b)) / (LD)(a - b);
    s += w * F[i0 + a];
  }
  return s;
}

static vector<LD> to_fine(const Setup &S, const vector<LD> &F) {
  vector<LD> f(2 * S.n + 1);
  for (int j = 0; j <= 2 * S.n; ++j) f[j] = interp_fine(S, F, j);
  return f;
}

// Riccati, large l.
// Delta g_l(r, r) = g_l - g0_l at the output points, potential V = cv Phi^2 (no zero mode in l).
static vector<LD> riccati_dg(const Setup &S, int l, LD cv) {
  LD nu = l + 0.5L, nu2 = nu * nu, h = S.h;
  int n = S.n, m = S.m;
  vector<LD> A0(S.nout), DA(S.nout);
  auto F = [&](int j, LD a0, LD da, LD &fa, LD &fd) {
    LD r2 = S.r[j] * S.r[j], V = cv * S.phi[j] * S.phi[j];
    fa = nu2 + r2 - a0 * a0;
    fd = -r2 * V - 2 * a0 * da - da * da;
  };
  // Outwards: the free logarithmic derivative a0 and its deviation da.
  {
    LD r2 = S.r[0] * S.r[0], V0 = cv * S.phi[0] * S.phi[0];
    LD a0 = nu + r2 / (2 * l + 3), da = -V0 * r2 / (2 * l + 3);
    A0[0] = a0;
    DA[0] = da;
    for (int i = 0; i < n; ++i) {
      int j = 2 * i;
      LD k1a, k1d, k2a, k2d, k3a, k3d, k4a, k4d;
      F(j, a0, da, k1a, k1d);
      F(j + 1, a0 + h / 2 * k1a, da + h / 2 * k1d, k2a, k2d);
      F(j + 1, a0 + h / 2 * k2a, da + h / 2 * k2d, k3a, k3d);
      F(j + 2, a0 + h * k3a, da + h * k3d, k4a, k4d);
      a0 += h / 6 * (k1a + 2 * k2a + 2 * k3a + k4a);
      da += h / 6 * (k1d + 2 * k2d + 2 * k3d + k4d);
      if ((i + 1) % m == 0) {
        A0[(i + 1) / m] = a0;
        DA[(i + 1) / m] = da;
      }
    }
  }
  // Inwards: the same for the decaying solution, and g_l - g0_l = 1/(r (a - b)) - 1/(r (a0 - b0)).
  vector<LD> dg(S.nout);
  {
    int j = 2 * n;
    LD r2 = S.r[j] * S.r[j];
    LD b0 = -sqrtl(nu2 + r2), db = 0;
    auto put = [&](int io) {
      LD a = A0[io] + DA[io], b = b0 + db;
      dg[io] = -(DA[io] - db) / (S.ro[io] * (a - b) * (A0[io] - b0));
    };
    put(S.nout - 1);
    for (int i = n; i > 0; --i) {
      int jj = 2 * i;
      LD k1a, k1d, k2a, k2d, k3a, k3d, k4a, k4d;
      F(jj, b0, db, k1a, k1d);
      F(jj - 1, b0 - h / 2 * k1a, db - h / 2 * k1d, k2a, k2d);
      F(jj - 1, b0 - h / 2 * k2a, db - h / 2 * k2d, k3a, k3d);
      F(jj - 2, b0 - h * k3a, db - h * k3d, k4a, k4d);
      b0 -= h / 6 * (k1a + 2 * k2a + 2 * k3a + k4a);
      db -= h / 6 * (k1d + 2 * k2d + 2 * k3d + k4d);
      if ((i - 1) % m == 0) put((i - 1) / m);
    }
  }
  return dg;
}

// Linear ODEs.
// The homogeneous solutions w1 (regular) and w2 (decaying) of w_ss = Q w, Q = nu^2 + r^2 (1 + eps -
// cv Phi^2), and, if f != nullptr (on the fine grid), the solution R of M_l R = f (radial, measure
// r^2 dr). At the output points: g = g_l(r, r) and v = R.
struct Lin {
  vector<LD> g, v;
};

static Lin linear(const Setup &S, int l, LD cv, LD eps, const vector<LD> *f) {
  LD nu = l + 0.5L, nu2 = nu * nu, h = S.h;
  int n = S.n, m = S.m;
  auto Q = [&](int j) {
    LD r = S.r[j];
    return nu2 + r * r * (1 + eps - cv * S.phi[j] * S.phi[j]);
  };
  auto src = [&](int j) { return f ? powl(S.r[j], 2.5L) * (*f)[j] : 0.0L; };
  // State y = (w, w_s, I), dI/ds = +w src (outwards) or -w src (inwards).
  auto F = [&](int j, const LD *y, LD *k, LD sg) {
    k[0] = y[1];
    k[1] = Q(j) * y[0];
    k[2] = sg * y[0] * src(j);
  };
  auto step = [&](int j, LD *y, LD dh, int dj, LD sg) {
    LD k1[3], k2[3], k3[3], k4[3], t[3];
    F(j, y, k1, sg);
    for (int c = 0; c < 3; ++c) t[c] = y[c] + dh / 2 * k1[c];
    F(j + dj, t, k2, sg);
    for (int c = 0; c < 3; ++c) t[c] = y[c] + dh / 2 * k2[c];
    F(j + dj, t, k3, sg);
    for (int c = 0; c < 3; ++c) t[c] = y[c] + dh * k3[c];
    F(j + 2 * dj, t, k4, sg);
    for (int c = 0; c < 3; ++c) y[c] += dh / 6 * (k1[c] + 2 * k2[c] + 2 * k3[c] + k4[c]);
  };
  // The source enters only through I1 = int_-inf^s w1 r^(5/2) f and I2 = int_s^inf w2 r^(5/2) f:
  // R = r^(-1/2) (w2 I1 + w1 I2) / W, W = w1_s w2 - w1 w2_s.
  vector<LD> W1(S.nout), W1s(S.nout), I1(S.nout);
  {
    LD r = S.r[0], V0 = cv * S.phi[0] * S.phi[0], c = (1 + eps - V0) / (2 * (2 * l + 3));
    LD y[3] = {powl(r, nu) * (1 + c * r * r), nu * powl(r, nu) + (nu + 2) * c * powl(r, nu + 2), 0};
    W1[0] = y[0];
    W1s[0] = y[1];
    I1[0] = y[2];
    for (int i = 0; i < n; ++i) {
      step(2 * i, y, h, 1, 1);
      if ((i + 1) % m == 0) {
        W1[(i + 1) / m] = y[0];
        W1s[(i + 1) / m] = y[1];
        I1[(i + 1) / m] = y[2];
      }
    }
  }
  Lin out;
  out.g.resize(S.nout);
  out.v.resize(S.nout);
  {
    int j = 2 * n;
    LD q = Q(j), qs = (Q(j) - Q(j - 2)) / h;
    LD y[3] = {1, -sqrtl(q) - qs / (4 * q), 0};
    auto put = [&](int io) {
      LD W = W1s[io] * y[0] - W1[io] * y[1];
      out.g[io] = W1[io] * y[0] / (S.ro[io] * W);
      out.v[io] = (y[0] * I1[io] + W1[io] * y[2]) / (sqrtl(S.ro[io]) * W);
    };
    put(S.nout - 1);
    for (int i = n; i > 0; --i) {
      step(2 * i, y, -h, -1, -1);
      if ((i - 1) % m == 0) put((i - 1) / m);
    }
  }
  return out;
}

// The zero eigenvalue eps0 = O(h^4) of the discretized operator in sector l, as the pole of
// g(r_ref, r_ref; eps) (secant on 1/g): the symmetric average must be taken about it, or an error
// eps0/e^2 remains.
static LD zero_mode_shift(const Setup &S, int l, LD cv) {
  int io = 0;
  while (S.ro[io] < 1) ++io;
  LD e0 = 1e-4L, e1 = -1e-4L;
  LD f0 = 1 / linear(S, l, cv, e0, nullptr).g[io], f1 = 1 / linear(S, l, cv, e1, nullptr).g[io];
  for (int it = 0; it < 6; ++it) {
    LD e2 = e1 - f1 * (e1 - e0) / (f1 - f0);
    e0 = e1;
    f0 = f1;
    e1 = e2;
    if (fabsl(e1 - e0) < 1e-24L) break;
    f1 = 1 / linear(S, l, cv, e1, nullptr).g[io];
  }
  return e1;
}

// The delta-gauge pseudo-inverse in a zero-mode sector: the symmetric average about eps0,
// Richardson in e^2 (e = e0, e0/2, e0/4).
static Lin pinv(const Setup &S, int l, LD cv, const vector<LD> *f, LD e0) {
  Lin res[3];
  LD ez = zero_mode_shift(S, l, cv);
  if (g_verbose)
    fprintf(stderr, "  [pinv l = %d cv = %g: zero eigenvalue of the discretized operator %.3Le]\n",
      l, (double)cv, ez);
  for (int q = 0; q < 3; ++q) {
    LD d = e0 / (1 << q);
    Lin p = linear(S, l, cv, ez + d, f), mm = linear(S, l, cv, ez - d, f);
    res[q].g.resize(S.nout);
    res[q].v.resize(S.nout);
    for (int i = 0; i < S.nout; ++i) {
      res[q].g[i] = (p.g[i] + mm.g[i]) / 2;
      res[q].v[i] = (p.v[i] + mm.v[i]) / 2;
    }
  }
  Lin out;
  out.g.resize(S.nout);
  out.v.resize(S.nout);
  for (int i = 0; i < S.nout; ++i) {
    LD g1 = (4 * res[1].g[i] - res[0].g[i]) / 3, g2 = (4 * res[2].g[i] - res[1].g[i]) / 3;
    LD v1 = (4 * res[1].v[i] - res[0].v[i]) / 3, v2 = (4 * res[2].v[i] - res[1].v[i]) / 3;
    out.g[i] = (16 * g2 - g1) / 15;
    out.v[i] = (16 * v2 - v1) / 15;
  }
  return out;
}

// The sum over l and its tail.
// zeta(s, a) for a >= 50 by Euler-Maclaurin at a.
static LD hurwitz(int s, LD a) {
  LD r = powl(a, 1 - s) / (s - 1) + powl(a, -s) / 2;
  const LD B[] = {1.0L / 6, -1.0L / 30, 1.0L / 42, -1.0L / 30, 5.0L / 66, -691.0L / 2730};
  LD fac = 1, poch = 1;
  for (int j = 1; j <= 6; ++j) {
    fac *= (2 * j - 1) * (2 * j);
    poch = 1;
    for (int q = 0; q < 2 * j - 1; ++q) poch *= (s + q);
    r += B[j - 1] / fac * poch * powl(a, -s - 2 * j + 1);
  }
  return r;
}

// The tail of sum_{l > L} t_l with t_l = sum_{k=1..K} c_k nu^-2k, fitted on l = L/2..L; c2out: c_1.
static LD tail(const vector<vector<LD>> &t, int io, int L, int K, LD *c2out = nullptr) {
  int l0 = L / 2;
  vector<vector<LD>> M(K, vector<LD>(K + 1, 0));
  LD nref = L + 0.5L;
  for (int l = l0; l <= L; ++l) {
    LD x = (nref / (l + 0.5L)) * (nref / (l + 0.5L)), p[8];
    p[0] = x;
    for (int k = 1; k < K; ++k) p[k] = p[k - 1] * x;
    LD y = t[l][io] * nref * nref;
    for (int a = 0; a < K; ++a) {
      for (int b = 0; b < K; ++b) M[a][b] += p[a] * p[b];
      M[a][K] += p[a] * y;
    }
  }
  for (int a = 0; a < K; ++a) {
    int piv = a;
    for (int b = a + 1; b < K; ++b)
      if (fabsl(M[b][a]) > fabsl(M[piv][a])) piv = b;
    std::swap(M[a], M[piv]);
    for (int b = 0; b < K; ++b)
      if (b != a) {
        LD q = M[b][a] / M[a][a];
        for (int c = a; c <= K; ++c) M[b][c] -= q * M[a][c];
      }
  }
  LD s = 0;
  for (int a = 0; a < K; ++a) {
    // The coefficient of nu^-2(a+1).
    LD ck = M[a][K] / M[a][a] * powl(nref, 2 * (a + 1)) / (nref * nref);
    if (a == 0 && c2out) *c2out = ck;
    s += ck * hurwitz(2 * (a + 1), L + 1.5L);
  }
  return s;
}

// H(x, x) in the delta gauge (sum to Lmax and fitted tail), its fitted c_1, and the terms (2l+1)
// Delta g_l at the output points. lzm: the zero-mode sector (-1: none); the sectors l <= lzm are
// solved by the linear ODEs (pinv in lzm), those above by Riccati, or taken from prev (computed on
// the same grid), which do not depend on e0.
struct Coinc {
  vector<LD> H, c2;
  vector<vector<LD>> t;
};

static Coinc coincident(const Setup &S, LD cv, int lzm, int Lmax, int nthreads, LD e0,
    const Coinc *prev) {
  Coinc C;
  C.t.assign(Lmax + 1, vector<LD>(S.nout, 0));
  int lpl = lzm + 1;
  for (int l = 0; l < lpl; ++l) {
    Lin fr = linear(S, l, 0, 0, nullptr);
    Lin g = (l == lzm) ? pinv(S, l, cv, nullptr, e0) : linear(S, l, cv, 0, nullptr);
    for (int i = 0; i < S.nout; ++i) C.t[l][i] = (2 * l + 1) * (g.g[i] - fr.g[i]);
  }
  if (prev) {
    for (int l = lpl; l <= Lmax; ++l) C.t[l] = prev->t[l];
    nthreads = 0;
  }
  std::vector<std::thread> th;
  for (int k = 0; k < nthreads; ++k)
    th.emplace_back([&, k]() {
      for (int l = lpl + k; l <= Lmax; l += nthreads) {
        vector<LD> dg = riccati_dg(S, l, cv);
        for (int i = 0; i < S.nout; ++i) C.t[l][i] = (2 * l + 1) * dg[i];
      }
    });
  for (auto &x : th) x.join();
  C.H.resize(S.nout);
  C.c2.resize(S.nout);
  for (int i = 0; i < S.nout; ++i) {
    LD s = 0, c2;
    for (int l = 0; l <= Lmax; ++l) s += C.t[l][i];
    C.H[i] = (s + tail(C.t, i, Lmax, 5, &c2)) / (4 * PI);
    C.c2[i] = c2;
  }
  return C;
}

// The integrals.
typedef std::vector<std::pair<std::string, LD>> Vals;

// The kernels of a previous computation with the same step and Lmax, reused when only e0 changes.
struct Kernels {
  LD h = 0;
  int Lmax = 0;
  Coinc T, L;
};

static Vals compute(const Instanton &I, LD h, int Lmax, int nth, LD e0, Kernels &K) {
  int m = (int)(0.004L / h + 0.5L);
  if (m < 1) m = 1;
  Setup S = make_setup(I, 1e-6L, 70.0L, h, m);
  if (g_verbose)
    fprintf(stderr, "independent: step %.3Lg in ln r, output step %.3Lg, %d steps, Lmax = %d, e = "
      "%.3Lg\n", h, S.hout(), S.n, Lmax, e0);
  vector<LD> P1(S.nout), P2(S.nout), P4(S.nout), X2(S.nout);
  for (int i = 0; i < S.nout; ++i) {
    LD p = S.phio[i];
    P1[i] = p;
    P2[i] = p * p;
    P4[i] = p * p * p * p;
    X2[i] = S.ro[i] * S.ro[i];
  }
  LD I1 = integ(S, P1), I2 = integ(S, P2), A = integ(S, P4) / 4;
  vector<LD> f(S.nout);
  auto I_ = [&](auto fn) {
    for (int i = 0; i < S.nout; ++i) f[i] = fn(i);
    return integ(S, f);
  };
  LD I3 = I_([&](int i) { return P1[i] * P2[i]; });
  if (g_verbose) {
    fprintf(stderr, "  moments on this grid: I1 - I3 of Giorgini et al. %.1Le, A - Giorgini et al. "
      "%.1Le, I1 - I3 %.1Le, I2 - A %.1Le\n", I1 - 31.6915218383234864515919072571202701704L,
      A - 18.8972513025461905052972479937632277638L, I1 - I3, I2 - A);
    // The free l = 0 coincident g0 against (1 - e^-2r)/(2r^2).
    Lin f0 = linear(S, 0, 0, 0, nullptr);
    LD e = 0;
    for (int i = 0; i < S.nout; ++i) {
      LD r = S.ro[i];
      if (r < 1e-3 || r > 40) continue;
      e = fmaxl(e, fabsl(f0.g[i] / (-expm1l(-2 * r) / (2 * r * r)) - 1));
    }
    fprintf(stderr, "  free l = 0 g0(r, r) against (1 - e^-2r)/(2 r^2), 1e-3 < r < 40: %.1Le "
      "relative\n", e);
  }
  // The coincident kernels: transverse (zero mode in l = 0) and longitudinal (in l = 1).
  bool reuse = K.h == h && K.Lmax == Lmax;
  Coinc T = coincident(S, 1, 0, Lmax, nth, e0, reuse ? &K.T : nullptr);
  Coinc L = coincident(S, 3, 1, Lmax, nth, e0, reuse ? &K.L : nullptr);
  K.h = h;
  K.Lmax = Lmax;
  K.T = T;
  K.L = L;
  if (g_verbose) {
    // Riccati against the linear ODEs at the first Riccati sector of each.
    vector<LD> a = riccati_dg(S, 1, 1), b = riccati_dg(S, 2, 3);
    Lin la = linear(S, 1, 1, 0, nullptr), fa = linear(S, 1, 0, 0, nullptr);
    Lin lb = linear(S, 2, 3, 0, nullptr), fb = linear(S, 2, 0, 0, nullptr);
    LD ea = 0, eb = 0;
    for (int i = 0; i < S.nout; ++i) {
      if (S.ro[i] > 30) continue;
      ea = fmaxl(ea, fabsl(a[i] - (la.g[i] - fa.g[i])));
      eb = fmaxl(eb, fabsl(b[i] - (lb.g[i] - fb.g[i])));
    }
    fprintf(stderr, "  Riccati - linear ODEs, Delta g_l(r, r), r < 30: transverse l = 1 %.1Le, "
      "longitudinal l = 2 %.1Le\n", ea, eb);
    // The partial-wave sum rules int r^2 V h_l dr (zero-mode sectors in the delta gauge).
    fprintf(stderr, "  int r^2 V h_l dr:");
    for (int l : {0, 1, 2, 3, 5, 10, 20}) {
      for (int i = 0; i < S.nout; ++i) f[i] = P2[i] * T.t[l][i] / (2 * l + 1);
      LD vT = integ(S, f) / (4 * PI);
      for (int i = 0; i < S.nout; ++i) f[i] = 3 * P2[i] * L.t[l][i] / (2 * l + 1);
      LD vL = integ(S, f) / (4 * PI);
      fprintf(stderr, " l = %d: T %+.13Lf L %+.13Lf;", l, vT, vL);
    }
    fprintf(stderr, "\n");
  }
  // The gauges: H Gaussian = H delta + Phi'^2/A^2; H_T delta as computed.
  vector<LD> H(S.nout), HT(S.nout);
  LD c2dev = 0;
  for (int i = 0; i < S.nout; ++i) {
    H[i] = L.H[i] + S.dphio[i] * S.dphio[i] / (A * A);
    HT[i] = T.H[i];
    if (S.ro[i] > 0.05 && S.ro[i] < 10)
      c2dev = fmaxl(c2dev, fabsl(T.c2[i] - S.ro[i] * P2[i] / 2) / (S.ro[i] * P2[i] / 2 + 1e-30L));
  }
  if (g_verbose)
    fprintf(stderr, "  tail: fitted c_1 against the exact r V/2 (transverse, 0.05 < r < 10): %.1Le "
      "relative\n", c2dev);
  auto rdp = [&](int i) { return S.ro[i] * S.dphio[i]; };
  LD PH = I_([&](int i) { return P2[i] * H[i]; });
  LD KP = I_([&](int i) { return P1[i] * rdp(i) * H[i]; });
  LD H2 = I_([&](int i) { return H[i] * H[i]; }), PT = I_([&](int i) { return P2[i] * HT[i]; });
  LD KT = I_([&](int i) { return P1[i] * rdp(i) * HT[i]; });
  LD HT2 = I_([&](int i) { return HT[i] * HT[i]; });
  LD HHT = I_([&](int i) { return H[i] * HT[i]; });
  // The radial solves: l = 0 longitudinal by the plain inverse, l = 0 transverse by the delta-gauge
  // pseudo-inverse.
  auto solve = [&](const vector<LD> &src, int l, LD cv, bool pseudo) {
    vector<LD> fs = to_fine(S, src);
    return pseudo ? pinv(S, l, cv, &fs, e0) : linear(S, l, cv, 0, &fs);
  };
  vector<LD> src(S.nout);
  for (int i = 0; i < S.nout; ++i) src[i] = 3 * P2[i];
  Lin U = solve(src, 0, 3, false); // u - 1 = M_0^-1 (3 Phi^2)
  vector<LD> u(S.nout);
  for (int i = 0; i < S.nout; ++i) u[i] = 1 + U.v[i];
  for (int i = 0; i < S.nout; ++i) src[i] = P1[i] * H[i];
  Lin TH = solve(src, 0, 3, false); // tauH = M_0^-1 (Phi H)
  for (int i = 0; i < S.nout; ++i) src[i] = P1[i] * HT[i];
  Lin TT = solve(src, 0, 3, false); // tauT = M_0^-1 (Phi H_T)
  for (int i = 0; i < S.nout; ++i) src[i] = P2[i] - (I3 / I2) * P1[i];
  Lin GT = solve(src, 0, 1, true); // G_T^perp (Phi^2 - (I1/I2) Phi), <Phi|.> = 0
  for (int i = 0; i < S.nout; ++i) src[i] = S.ro[i] * P2[i];
  Lin ZT = solve(src, 1, 1, false); // M_T,1^-1 (r Phi^2)
  Lin ZL = solve(src, 1, 3, true); // G^perp_1 (r Phi^2), longitudinal, delta gauge
  LD uPH = I_([&](int i) { return u[i] * P1[i] * H[i]; });
  LD uPHT = I_([&](int i) { return u[i] * P1[i] * HT[i]; });
  LD F2 = I_([&](int i) { return U.v[i]; });
  LD DH = I_([&](int i) { return P1[i] * H[i] * TH.v[i]; });
  LD DHT = I_([&](int i) { return P1[i] * HT[i] * TH.v[i]; });
  LD DTT = I_([&](int i) { return P1[i] * HT[i] * TT.v[i]; });
  LD sH = I_([&](int i) { return X2[i] * TH.v[i]; });
  LD sT = I_([&](int i) { return X2[i] * TT.v[i]; });
  LD F2T = -I1 * I1 / I2 + I_([&](int i) { return GT.v[i]; });
  LD X2uT = -(I1 / I2) * I_([&](int i) { return X2[i] * P1[i]; }) + I_([&](int i) {
    return X2[i] * GT.v[i];
  });
  LD Q2T = 2 * X2uT - 2 * I_([&](int i) { return S.ro[i] * ZT.v[i]; });
  LD X2u = I_([&](int i) { return X2[i] * U.v[i]; });
  // Gaussian translations: L = G^perp + |chi><chi|/A^2, hence int r z = int r z_perp + I1^2/A^2.
  LD ZLf = I_([&](int i) { return S.ro[i] * ZL.v[i]; }) + I1 * I1 / (A * A);
  LD Q2 = 2 * X2u - 6 * ZLf + 2 * 3 * I1 * I1 / A;
  if (g_verbose) {
    LD GPv = I_([&](int i) { return P1[i] * GT.v[i]; });
    LD F2b = 3 * I_([&](int i) { return u[i] * P2[i]; });
    LD F2Tb = I2 - 2 * I1 * I1 / I2 + I_([&](int i) { return P2[i] * GT.v[i]; });
    fprintf(stderr, "  checks: <Phi|G_T^perp(...)> %.1Le (0), F2 = int(u - 1) - 3 int u Phi^2 "
      "%.1Le, F2T two ways %.1Le\n", GPv, F2 - F2b, F2T - F2Tb);
  }
  return {{"PH", PH}, {"KP", KP}, {"H2", H2}, {"uPH", uPH}, {"F2", F2}, {"DH", DH}, {"sH", sH},
    {"Q2", Q2}, {"DHT", DHT}, {"DTT", DTT}, {"PT", PT}, {"KT", KT}, {"HHT", HHT}, {"HT2", HT2},
    {"uPHT", uPHT}, {"F2T", F2T}, {"sT", sT}, {"Q2T", Q2T}};
}

static int usage() {
  fprintf(stderr, "usage: independent [-x] [-h STEP] [-L LMAX] [-t THREADS] [-e EPS] [-o FILE]\n");
  return 2;
}

int main(int argc, char **argv) {
  LD h = 2.5e-4L, e0 = 0.02L;
  int Lmax = 400, nth = 2;
  bool twice = false;
  std::string out;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-x") {
      twice = true;
    } else if (i + 1 < argc && (a == "-h" || a == "-L" || a == "-t" || a == "-e" || a == "-o")) {
      const char *v = argv[++i];
      if (a == "-h") h = strtold(v, nullptr);
      if (a == "-L") Lmax = atoi(v);
      if (a == "-t") nth = std::max(1, atoi(v));
      if (a == "-e") e0 = strtold(v, nullptr);
      if (a == "-o") out = v;
    } else {
      return usage();
    }
  }
  if (h <= 0 || Lmax < 20 || e0 <= 0) return usage();
  Grid gr = Grid::make(36, 24, 0.25);
  Instanton I(3, gr);
  Kernels K, K2;
  Vals v = compute(I, h, Lmax, nth, e0, K), w, we;
  if (twice) {
    g_verbose = false;
    we = compute(I, h, Lmax, nth, e0 / 2, K);
    w = compute(I, 2 * h, Lmax / 2, nth, e0, K2);
  }
  FILE *f = out.empty() ? stdout : fopen(out.c_str(), "w");
  if (!f) {
    fprintf(stderr, "independent: cannot write %s\n", out.c_str());
    return 1;
  }
  fprintf(f, "{");
  for (size_t k = 0; k < v.size(); ++k) {
    if (twice)
      fprintf(f, "%s\"%s\": [%.17Lg, %.2Lg]", k ? ", " : "", v[k].first.c_str(), v[k].second,
        fabsl(v[k].second - w[k].second) + fabsl(v[k].second - we[k].second));
    else
      fprintf(f, "%s\"%s\": %.17Lg", k ? ", " : "", v[k].first.c_str(), v[k].second);
  }
  fprintf(f, "}\n");
  if (f != stdout) fclose(f);
  return 0;
}

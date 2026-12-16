/*
    table.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The table of the d = 3 propagators of the sampler: the smooth
    remainders of L and L_T on a grid of (r, r', sin(theta/2)) from the
    partial waves of the instanton library (../../numerics/inst.cpp), with
    a test of the interpolation against the direct sums.

      table d LMAX NR H NTH OUT.bin [--c C] [--theta] [--nohs] [--mu MU]
        [--test NTEST]
    writes the table; the one of the GPU runs is 'table 3 160 177 0.025 65
    OUT --c 1'.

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

/* The grid: in d = 3 r_i = s_i + s_i^2/(2 C), s_i = i H, i < NR (C = 0, the default: r_i = s_i),
   and NTH nodes of sigma = sin(theta/2) in [0, 1] (--theta: of theta in [0, pi]); in d = 1 NTH
   is ignored (z = +-1).  R(r, r', theta) = sum_l kappa_l P_l(cos theta) ho_l(r, r'), l <= LMAX,
   from the instanton library (Fluct::combine, orth treatment: the singular part W e_l subtracted
   per wave and resummed in closed form).  In d = 3 the table holds R2 = R + W K2 - Hs (kern.hpp;
   --mu: the mass of Hs, default 4); --nohs: R itself.  --test NTEST compares the interpolation
   with the direct sums at NTEST random (r, r', theta) with r, r' < 8, at NTEST near coincidence
   and at NTEST with r, r' < 1.5, and the direct sums at LMAX with those at 2 LMAX (the
   truncation error). */

#include "inst.hpp"
#include "kern.hpp"

#include <chrono>
#include <random>
#include <thread>

using namespace inst;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Direct sum R(r, r', theta) = sum_l kappa_l P_l(z) ho_l up to L (orth).
static double direct(const Fluct &F, double r, double rp, double th, int L) {
  Fluct::Cache a, b;
  double rl = std::min(r, rp), rg = std::max(r, rp);
  F.fill(rl, L, a);
  F.fill(rg, L, b);
  std::vector<double> ho(L + 1), hm(L + 1);
  F.combine(a, b, L, true, ho.data(), hm.data());
  int d = F.d;
  double z = d == 3 ? std::cos(th) : (th > 1.5 ? -1 : 1), s = 0, p0 = 1, p1 = z;
  for (int l = 0; l <= L; ++l) {
    double pl = l == 0 ? 1 : l == 1 ? z : ((2 * l - 1) * z * p1 - (l - 1) * p0) / l;
    if (l >= 2) {
      p0 = p1;
      p1 = pl;
    }
    if (d == 1) pl = l == 0 ? 1 : z;
    s += kappa(d, l) * pl * ho[l];
  }
  return s;
}

static void build(const Fluct &F, int L, Table &t, int nth_threads) {
  int nr = t.nr, nth = t.nth, d = F.d;
  std::vector<Fluct::Cache> C(nr);
  for (int i = 0; i < nr; ++i) F.fill(t.r_of(i * t.h), L, C[i]);
  std::vector<double> kp((size_t)nth * (L + 1));
  for (int k = 0; k < nth; ++k) {
    double z = d == 3 ? (t.svar ? 1 - 2 * (k * t.dth) * (k * t.dth) : std::cos(k * t.dth)) : (k == 0 ? 1 : -1),
           p0 = 1, p1 = z;
    for (int l = 0; l <= L; ++l) {
      double pl = l == 0 ? 1 : l == 1 ? z : ((2 * l - 1) * z * p1 - (l - 1) * p0) / l;
      if (l >= 2) {
        p0 = p1;
        p1 = pl;
      }
      if (d == 1) pl = l == 0 ? 1 : z;
      kp[(size_t)k * (L + 1) + l] = kappa(d, l) * pl;
    }
  }
  t.v.assign((size_t)nr * nr * nth, 0);
  auto work = [&](int tid) {
    std::vector<double> ho(L + 1), hm(L + 1);
    for (int i = tid; i < nr; i += nth_threads)
      for (int j = i; j < nr; ++j) {
        F.combine(C[i], C[j], L, true, ho.data(), hm.data());
        for (int k = 0; k < nth; ++k) {
          const double *p = &kp[(size_t)k * (L + 1)];
          double s = 0;
          for (int l = 0; l <= L; ++l) s += p[l] * ho[l];
          t.v[((size_t)i * nr + j) * nth + k] = s;
          t.v[((size_t)j * nr + i) * nth + k] = s;
        }
      }
  };
  std::vector<std::thread> th;
  for (int k = 1; k < nth_threads; ++k) th.emplace_back(work, k);
  work(0);
  for (auto &x : th) x.join();
}

int main(int argc, char **argv) {
  if (argc < 7) {
    fprintf(stderr, "usage: table d LMAX NR H NTH OUT.bin [--c C] [--theta] [--nohs] [--mu MU] [--test NTEST]\n");
    return 1;
  }
  int d = atoi(argv[1]), L = atoi(argv[2]), nr = atoi(argv[3]), nth = d == 1 ? 2 : atoi(argv[5]);
  double h = atof(argv[4]);
  std::string out = argv[6];
  int ntest = 0, hsub = 1, svar = 1;
  double cmap = 0, mu = 4;
  for (int a = 7; a < argc; ++a)
    if (std::string(argv[a]) == "--test" && a + 1 < argc)
      ntest = atoi(argv[++a]);
    else if (std::string(argv[a]) == "--c" && a + 1 < argc)
      cmap = atof(argv[++a]);
    else if (std::string(argv[a]) == "--theta")
      svar = 0;
    else if (std::string(argv[a]) == "--nohs")
      hsub = 0;
    else if (std::string(argv[a]) == "--mu" && a + 1 < argc)
      mu = atof(argv[++a]);
  double t0 = now();
  Grid g = d == 3 ? Grid::make(36, 24, 0.25) : Grid::make(36, 20, 0.5);
  Instanton I(d, g);
  int Lb = d == 3 ? (ntest ? 2 * L : L) : 1;
  Fluct F(I, 3, 1, Lb), T(I, 1, 0, Lb);
  double t1 = now();
  Kern K;
  K.d = d;
  K.A = I.moment(4) / 4;
  K.I2 = I.moment(2);
  for (Table *t : {&K.tl, &K.tt}) {
    t->d = d;
    t->nr = nr;
    t->nth = nth;
    t->h = h;
    t->svar = d == 3 ? svar : 0;
    t->dth = d == 3 ? (svar ? 1. / (nth - 1) : M_PI / (nth - 1)) : M_PI;
    t->lmax = d == 3 ? L : 1;
    t->c = cmap;
    t->mu = mu;
  }
  build(F, d == 3 ? L : 1, K.tl, 2);
  build(T, d == 3 ? L : 1, K.tt, 2);
  K.rad.d = d;
  K.rad.h = 1. / 512;
  K.rad.n = (int)(30 / K.rad.h) + 1;
  K.rad.cinf = I.cinf;
  K.rad.f.resize(K.rad.n);
  K.rad.fp.resize(K.rad.n);
  for (int i = 0; i < K.rad.n; ++i) {
    K.rad.f[i] = I(i * K.rad.h);
    K.rad.fp[i] = I.d1(i * K.rad.h);
  }
  if (d == 3 && hsub) // R -> R2 = R + W K2 - Hs at the nodes
    for (int which = 0; which < 2; ++which) {
      Table &t = which == 0 ? K.tl : K.tt;
      double cv = which == 0 ? 3 : 1;
      for (int i = 0; i < nr; ++i)
        for (int j = 0; j < nr; ++j) {
          double r = t.r_of(i * h), rp = t.r_of(j * h), f, fp, g, gp;
          K.phi(r, f, fp);
          K.phi(rp, g, gp);
          for (int k = 0; k < nth; ++k) {
            double z = t.svar ? 1 - 2 * (k * t.dth) * (k * t.dth) : std::cos(k * t.dth);
            double rho = std::sqrt(std::max(0., r * r + rp * rp - 2 * r * rp * z));
            t.v[((size_t)i * nr + j) * nth + k] -= K.hsing(cv, r, rp, z, rho, f, g, t.mu);
          }
        }
      t.hsub = 1;
    }
  double t2 = now();
  printf("# d %d, LMAX %d, NR %d, H %g, C %g (Rmax %g), NTH %d; instanton+Fluct %.1f s, tables %.1f s\n", d, L, nr,
      h, cmap, K.tl.rmax(), nth, t1 - t0, t2 - t1);
  printf("# Phi(0) %.15g, C %.15g, A %.15g, I2 %.15g\n", I.phi0, I.cinf, K.A, K.I2);
  if (!K.save(out)) {
    fprintf(stderr, "cannot write %s\n", out.c_str());
    return 1;
  }
  if (ntest) {
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> U(0, 1);
    for (int which = 0; which < 2; ++which) {
      const Fluct &FF = which == 0 ? F : T;
      for (int mode = 0; mode < 3; ++mode) {
        double emax = 0, etr = 0, rmsv = 0;
        int n = 0;
        for (int k = 0; k < ntest; ++k) {
          double r = 8 * U(rng), rp, th;
          if (mode == 0) { // generic
            rp = 8 * U(rng);
            th = d == 3 ? M_PI * U(rng) : (U(rng) < 0.5 ? 0 : M_PI);
          } else if (mode == 1) { // near coincidence
            rp = std::max(0., r + 0.2 * (U(rng) - 0.5));
            th = d == 3 ? 0.2 * U(rng) / std::max(r, 0.5) : 0;
          } else { // small radii
            r = 1.5 * U(rng);
            rp = 1.5 * U(rng);
            th = d == 3 ? M_PI * U(rng) : (U(rng) < 0.5 ? 0 : M_PI);
          }
          double vi = K.rfull(which, r, rp, th), vd = direct(FF, r, rp, th, d == 3 ? L : 1);
          double v2 = d == 3 ? direct(FF, r, rp, th, Lb) : vd;
          emax = std::max(emax, std::fabs(vi - vd));
          etr = std::max(etr, std::fabs(v2 - vd));
          rmsv = std::max(rmsv, std::fabs(vd));
          ++n;
        }
        printf("%s mode %d: %d points, max |R| %.3e, max |interp - direct| %.3e, max |direct(2L) - direct(L)| %.3e\n",
            which == 0 ? "L " : "LT", mode, n, rmsv, emax, etr);
      }
    }
  }
  return 0;
}

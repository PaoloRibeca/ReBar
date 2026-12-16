/*
    d3dev.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The device program of the tropical sampler: the sampler and the d = 3
    integrand of trop3p.cpp, operation by operation in the same order, for
    the CUDA device and for the emulated device on the host, so that the
    host build reproduces trop3p's per-sample weights bit for bit and the
    GPU differs only by its libm.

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

/* The sampler of trop3p.cpp in d = 3 and its integrand (kern.hpp's kernels), one source for the
   CUDA device (cuda/d3cuda.cu) and the emulated device on the host (src/emu.cpp, and nvcc's host
   pass of d3cuda.cu): the integrand of trop3p.cpp (weights Phi^k, xdPhi = r Phi'(r), x2 = r^2;
   self-loops H, HT at coincidence; subtracted terms by telescoping; the features of the low list;
   the leaf tables) and mixtures of up to D3_MAXC components (the balance heuristic; one class = one
   component, Philox stream = its index).
   Exactness: the arithmetic of trop3p's draw(), integrand3c(), logg_of() and sample() and of
   kern.hpp's Kern::phi, Kern::pair and Table::eval is reproduced operation by operation, in the
   same order, so that the host compile (g++ -ffp-contract=off) gives per-sample weights bitwise
   equal to trop3p's own (checked by the start-up self-test); on the GPU they differ only by the
   device libm (exp, log, sqrt, sin, cos: 1 or 2 ulp; --fmad=false).  The Hepp-sector choice uses
   only Philox uniforms and host-computed tables (J, J/lambda, top weights) with correctly rounded +
   * and comparisons, so it is identical on every backend (the self-test checks a hash of it).
   Host-computed constants (bitwise equal to trop3p's own expressions): ltop[e] = logc +
   log(Jtop/ctop[e]) and JL[S] = J[S]/lambda[S].
   Grouping (as in the integrator, integrators/tropical): chunk = D3_BLOCK * D3_SPT consecutive
   sample indices of one launch; lane t of a chunk takes samples first + j * D3_BLOCK + t, j <
   D3_SPT, accumulated in order; the D3_BLOCK lane accumulators are merged by a fixed binary tree;
   the host merges the chunk accumulators in chunk order.  An estimate therefore depends only on
   (key, sample range), never on the grid or the backend (up to the last bits of the per-sample
   weights).
   The subset table is compact: per subset S only JL(S) = J(S)/lambda(S) and lambda(S) (doubles)
   and 2 omega(S) (a byte), 17 bytes (17.8 MB at E = 20); J(S) of a level of the chain is summed
   from the JL(S\b) of its children, b ascending, as in trop3p's build_J(), the same sum in the
   same order.  A vertex may carry up to D3_MAXTV integrated leaves (weight factors T<k> of the
   key), radial tables per gauge (leaf.h, built by ../radial's leafbuild) multiplied into the
   gauge factors like the self-loops, after them, with their rates kappa in R. */

#pragma once
#include "rbar/config.h"
#include "rbar/philox.h"
#include "leaf.h"

#ifndef D3_BLOCK
#define D3_BLOCK 128
#endif
#ifndef D3_SPT
#define D3_SPT 64
#endif
#define D3_CHUNK ((uint64_t)D3_BLOCK * D3_SPT)
#define D3_MAXN 8 // vertices of the integral (trop3p's MAXN)
#define D3_MAXE 20 // lines of the surrogate (trop3p's MAXE)
#define D3_MAXP 16 // distinct pairs of points
#define D3_MAXG 16 // edges of the integrand
#define D3_NH 200 // log10 |w| histogram: bins of 0.4 from -40 (trop3p's --hist)
#define D3_MAXC 6 // mixture components (subG0 terms: one per distinct pair of points)
#define D3_MAXR2 2 // low: (x_i - x_j)^2 weights
#define D3_MAXDOT 6 // low: x_hat_i . x_hat_j contractions
#define D3_MAXTV 6 // integrated leaves (leaf tables) per vertex

#if D3_MAXE > 31
#error "D3_MAXE: the subsets of the surrogate's lines are 32-bit masks"
#endif

// one class = (integral spec, replica, mixture component): the spec and the adapted surrogate,
// plain data
struct D3View {
  int n, np, ne, sub;
  int pw[D3_MAXN], ng0r[D3_MAXN]; // Phi power and number of G0r factors (tests) per vertex
  int nx2[D3_MAXN], nxd[D3_MAXN]; // x2 = r^2 and xdPhi = r Phi'(r) factors per vertex
  int nh[D3_MAXN], nht[D3_MAXN]; // H = [L - G0](x,x) and HT = [L_T - G0](x,x) self-loops per vertex
  int pa[D3_MAXP], pb[D3_MAXP], pmult[D3_MAXP], phasL[D3_MAXP], phasT[D3_MAXP];
  int et[D3_MAXG], epair[D3_MAXG]; // lines between distinct points: type (0 L, 1 L_T, 2 G0, 5 Y) and pair
  // low: plain r factors (rPhi); (x_i - x_j)^2 weights; x_hat_i . x_hat_j; per pair: H needed for a
  // Y line; the kernels of each Y line (0 L, 1 L_T); the R lines (anchor, mover)
  int nr1[D3_MAXN], nr2, r2a[D3_MAXR2], r2b[D3_MAXR2], ndot, da[D3_MAXDOT], db[D3_MAXDOT], pY[D3_MAXP];
  int ey[D3_MAXG][3], nR, Ra[2], Rb[2];
  // the leaf tables of each vertex (ids into D3Tabs::lv) and their rates kappa
  int ntab[D3_MAXN], tid[D3_MAXN][D3_MAXTV], tk[D3_MAXN][D3_MAXTV];
  int E, ki, half; // the drawing component: lines; floor(omega), half-integer omega
  int lu[D3_MAXE], lv[D3_MAXE], lnu[D3_MAXE];
  double om, logg0, Jtop;
  double lm[D3_MAXE], topw[D3_MAXE], ltop[D3_MAXE];
  // the mixture: every component's lines and constant of log g, log pi; comp = the drawing one
  // (Philox stream)
  int C, comp;
  int cE[D3_MAXC], clu[D3_MAXC][D3_MAXE], clv[D3_MAXC][D3_MAXE], clnu[D3_MAXC][D3_MAXE];
  double clm[D3_MAXC][D3_MAXE], clogg0[D3_MAXC], clogpi[D3_MAXC];
  // the subset table of the drawing component (device or host memory): JL(S) = J(S)/lambda(S),
  // lambda(S), 2 omega(S), S < 2^E (d3_subs_bind)
  const double *sJL, *slam;
  const uint8_t *som2;
};

// the subset table of a class is one buffer of d3_subs_bytes(E) bytes: JL[2^E], lam[2^E] (doubles),
// then om2[2^E] (bytes); d3_subs_bind points a view at it
RB_HDI size_t d3_subs_bytes(int E) { return (size_t)17 << E; }
RB_HDI void d3_subs_bind(D3View *v, const void *base) {
  const size_t NS = (size_t)1 << v->E;
  v->sJL = (const double *)base;
  v->slam = v->sJL + NS;
  v->som2 = (const uint8_t *)(v->slam + NS);
}

// the kernel tables (kern.hpp's Kern, d = 3, tables): pointers into device or host memory
struct D3Tabs {
  int nr, nth, svar, hsub, radn;
  double h, dth, c, mu, A, I2, radh, cinf, rmax, radrmax;
  double rb; // trop3p's pairtail3: the radius the kernels beyond the table are continued from
  const double *tl, *tt, *rf, *rfp;
  // the leaf tables (leaf.h): tables, nodes per table, split node, blocks, step,
  // scale, values (lnt = 0: none)
  int lnt, ln, lim, lblk;
  double lh, lc;
  const double *lv;
};

// accumulator of one chunk / launch: gauges 0 (dd) and 1 (gd), compensated sums as trop3p's Acc
struct D3Acc {
  double n, nbad, s0, c0, q0, qc0, s1, c1, q1, qc1, a, ac, q4, maxw;
};

RB_HDI void d3_acc_zero(D3Acc *a) {
  a->n = a->nbad = a->s0 = a->c0 = a->q0 = a->qc0 = a->s1 = a->c1 = a->q1 = a->qc1 = a->a = a->ac = a->q4 =
      a->maxw = 0;
}
RB_HDI void d3_neu(double *s, double *c, double t) {
  const double y = *s + t;
  *c += (fabs(*s) >= fabs(t)) ? (*s - y) + t : (t - y) + *s;
  *s = y;
}
RB_HDI void d3_acc_add(D3Acc *a, double w0, double w1) {
  a->n += 1;
  d3_neu(&a->s0, &a->c0, w0);
  d3_neu(&a->q0, &a->qc0, w0 * w0);
  d3_neu(&a->s1, &a->c1, w1);
  d3_neu(&a->q1, &a->qc1, w1 * w1);
  const double aw = fabs(w0);
  d3_neu(&a->a, &a->ac, aw);
  a->q4 += (w0 * w0) * (w0 * w0);
  if (aw > a->maxw) a->maxw = aw;
}
RB_HDI void d3_acc_merge(D3Acc *a, const D3Acc *b) {
  a->n += b->n;
  a->nbad += b->nbad;
  d3_neu(&a->s0, &a->c0, b->s0);
  a->c0 += b->c0;
  d3_neu(&a->q0, &a->qc0, b->q0);
  a->qc0 += b->qc0;
  d3_neu(&a->s1, &a->c1, b->s1);
  a->c1 += b->c1;
  d3_neu(&a->q1, &a->qc1, b->q1);
  a->qc1 += b->qc1;
  d3_neu(&a->a, &a->ac, b->a);
  a->ac += b->ac;
  a->q4 += b->q4;
  if (b->maxw > a->maxw) a->maxw = b->maxw;
}
RB_HDI int d3_hbin(double aw) { // trop3p: floor((log10 |w| + 40) / 0.4), clamped to [0, 199]
  const int b = (int)floor((log10(aw) + 40) / 0.4);
  return b < 0 ? 0 : b > D3_NH - 1 ? D3_NH - 1 : b;
}

RB_HDI int d3_imin(int a, int b) { return b < a ? b : a; }
RB_HDI int d3_imax(int a, int b) { return a < b ? b : a; }
RB_HDI double d3_dmin(double a, double b) { return b < a ? b : a; } // std::min
RB_HDI double d3_dmax(double a, double b) { return a < b ? b : a; } // std::max

// Kern.hpp.
RB_HDI void d3_lag4(double s, double *w) {
  w[0] = -s * (s - 1) * (s - 2) / 6;
  w[1] = (s + 1) * (s - 1) * (s - 2) / 2;
  w[2] = -(s + 1) * s * (s - 2) / 2;
  w[3] = (s + 1) * s * (s - 1) / 6;
}
RB_HDI double d3_s_of(const D3Tabs &T, double r) { return T.c > 0 ? T.c * (sqrt(1 + 2 * r / T.c) - 1) : r; }
// Table::eval, d = 3
RB_HDS double d3_tab_eval(const D3Tabs &T, const double *v, double r, double rp, double th) {
  const double rm = T.rmax;
  if (r >= rm || rp >= rm) return 0;
  const double tr = d3_s_of(T, r) / T.h, tp = d3_s_of(T, rp) / T.h;
  const int nr = T.nr, nth = T.nth;
  const int i = d3_imax(1, d3_imin(nr - 3, (int)tr)), j = d3_imax(1, d3_imin(nr - 3, (int)tp));
  double wi[4], wj[4];
  d3_lag4(tr - i, wi);
  d3_lag4(tp - j, wj);
  const double tt = th / T.dth;
  const int k = d3_imax(0, d3_imin(T.svar ? nth - 3 : nth - 1, (int)tt));
  double wk[4];
  d3_lag4(tt - k, wk);
  int kk[4];
  for (int c = 0; c < 4; ++c) {
    int q = k - 1 + c;
    if (q < 0) q = -q;
    if (q > nth - 1) q = 2 * (nth - 1) - q;
    kk[c] = q;
  }
  double s = 0;
  for (int a = 0; a < 4; ++a) {
    double ta = 0;
    for (int b = 0; b < 4; ++b) {
      const double *cell = v + ((size_t)(i - 1 + a) * nr + (j - 1 + b)) * nth;
      ta += wj[b] * (wk[0] * RB_LDG(cell + kk[0]) + wk[1] * RB_LDG(cell + kk[1]) + wk[2] * RB_LDG(cell + kk[2]) +
                        wk[3] * RB_LDG(cell + kk[3]));
    }
    s += wi[a] * ta;
  }
  return s;
}
// Radial::eval (Kern::phi, tables)
RB_HDI void d3_phi(const D3Tabs &T, double r, double *phi, double *dphi) {
  if (r >= T.radrmax) {
    const double e = exp(-r);
    *phi = T.cinf * e / r;
    *dphi = -T.cinf * e * (1 / r + 1 / (r * r));
    return;
  }
  const double t = r / T.radh;
  const int i = d3_imax(1, d3_imin(T.radn - 3, (int)t));
  double w[4];
  d3_lag4(t - i, w);
  *phi = w[0] * RB_LDG(T.rf + i - 1) + w[1] * RB_LDG(T.rf + i) + w[2] * RB_LDG(T.rf + i + 1) +
      w[3] * RB_LDG(T.rf + i + 2);
  *dphi = w[0] * RB_LDG(T.rfp + i - 1) + w[1] * RB_LDG(T.rfp + i) + w[2] * RB_LDG(T.rfp + i + 1) +
      w[3] * RB_LDG(T.rfp + i + 2);
}
// Kern::pair; needh: also H = K - G0 (trop3p's pairh3: the same terms without G)
RB_HDS void d3_pairtail(const D3Tabs &T, double r, double f, double fp, double rp, double g, double gp, double rho,
    double th, double z, double e1, double *lperp, double *lorth, double *ltperp, double *hperp, double *horth,
    double *htperp);
RB_HDS void d3_pair(const D3Tabs &T, double r, double f, double fp, double rp, double g, double gp, double rho,
    double th, double z, double e1, int needl, int needt, double *lperp, double *lorth, double *ltperp, int needh,
    double *hperp, double *horth, double *htperp) {
  if (r >= T.rmax || rp >= T.rmax) { // beyond the table: trop3p's pairtail3
    d3_pairtail(T, r, f, fp, rp, g, gp, rho, th, z, e1, lperp, lorth, ltperp, hperp, horth, htperp);
    return;
  }
  const double G = e1 / (4 * M_PI * rho), S = e1 / (8 * M_PI), f2 = 0.5 * (f * f + g * g);
  double hs1 = 0, hs3 = 0;
  if (T.hsub) {
    const double mu = T.mu, m = 0.5 * sqrt(d3_dmax(0., r * r + rp * rp + 2 * r * rp * z));
    double F, Fp;
    d3_phi(T, m, &F, &Fp);
    const double Fpp = m > 1e-6 ? -2 * Fp / m + F - F * F * F : (F - F * F * F) / 3;
    const double V = F * F, V1 = 2 * F * Fp, V2 = 2 * (Fp * Fp + F * Fpp);
    double lap, rr;
    if (m > 1e-6) {
      const double rm = (r * r - rp * rp) / (2 * m);
      lap = V2 + 2 * V1 / m;
      rr = V2 * rm * rm + V1 / m * (rho * rho - rm * rm);
    } else {
      lap = 3 * V2;
      rr = V2 * rho * rho;
    }
    const double emu = mu == 4 ? (e1 * e1) * (e1 * e1) : exp(-mu * rho), c3 = (1 + mu * rho) / (mu * mu * mu);
    const double a1 = (V - f2) / (8 * M_PI * mu) + c3 * lap / (96 * M_PI) + rr / (192 * M_PI * mu);
    const double a2 = c3 * V * V / (32 * M_PI);
    hs1 = emu * (a1 + a2);
    hs3 = emu * (3 * a1 + 9 * a2);
  }
  if (needl) {
    const double te = d3_tab_eval(T, T.tl, r, rp, th);
    *lorth = G + 3 * f2 * S + hs3 + te;
    *lperp = *lorth - z * fp * gp / (T.A * T.A);
    if (needh) {
      *horth = 3 * f2 * S + hs3 + te;
      *hperp = *horth - z * fp * gp / (T.A * T.A);
    }
  }
  if (needt) {
    const double te = d3_tab_eval(T, T.tt, r, rp, th);
    *ltperp = G + f2 * S + hs1 + te - f * g / (T.I2 * T.I2);
    if (needh) *htperp = f2 * S + hs1 + te - f * g / (T.I2 * T.I2);
  }
}
// trop3p's pairtail3: a pair with one point beyond the table, H continued along the ray from rb (0
// if both are beyond rb); unscaled
RB_HDS void d3_pairtail(const D3Tabs &T, double r, double f, double fp, double rp, double g, double gp, double rho,
    double th, double z, double e1, double *lperp, double *lorth, double *ltperp, double *hperp, double *horth,
    double *htperp) {
  const double rb = T.rb;
  double ho = 0, hto = 0;
  if (d3_dmin(r, rp) < rb) {
    const double rn = r < rp ? r : rp, fn = r < rp ? f : g;
    double fb, fpb;
    d3_phi(T, rb, &fb, &fpb);
    const double rhob = sqrt(d3_dmax(0., rn * rn + rb * rb - 2 * rn * rb * z)), e1b = exp(-rhob);
    const double S = e1b / (8 * M_PI), f2 = 0.5 * (fn * fn + fb * fb);
    double hs1 = 0, hs3 = 0;
    if (T.hsub) {
      const double mu = T.mu, m = 0.5 * sqrt(d3_dmax(0., rn * rn + rb * rb + 2 * rn * rb * z));
      double F, Fp;
      d3_phi(T, m, &F, &Fp);
      const double Fpp = m > 1e-6 ? -2 * Fp / m + F - F * F * F : (F - F * F * F) / 3;
      const double V = F * F, V1 = 2 * F * Fp, V2 = 2 * (Fp * Fp + F * Fpp);
      double lap, rr;
      if (m > 1e-6) {
        const double rm = (rn * rn - rb * rb) / (2 * m);
        lap = V2 + 2 * V1 / m;
        rr = V2 * rm * rm + V1 / m * (rhob * rhob - rm * rm);
      } else {
        lap = 3 * V2;
        rr = V2 * rhob * rhob;
      }
      const double emu = mu == 4 ? (e1b * e1b) * (e1b * e1b) : exp(-mu * rhob), c3 = (1 + mu * rhob) / (mu * mu * mu);
      const double a1 = (V - f2) / (8 * M_PI * mu) + c3 * lap / (96 * M_PI) + rr / (192 * M_PI * mu);
      const double a2 = c3 * V * V / (32 * M_PI);
      hs1 = emu * (a1 + a2);
      hs3 = emu * (3 * a1 + 9 * a2);
    }
    const double ratio = (e1 / rho) * (rhob / e1b);
    ho = (3 * f2 * S + hs3 + d3_tab_eval(T, T.tl, rn, rb, th)) * ratio;
    hto = (f2 * S + hs1 + d3_tab_eval(T, T.tt, rn, rb, th)) * ratio;
  }
  const double G = e1 / (4 * M_PI * rho);
  *horth = ho;
  *hperp = ho - z * fp * gp / (T.A * T.A);
  *htperp = hto - f * g / (T.I2 * T.I2);
  *lorth = G + *horth;
  *lperp = G + *hperp;
  *ltperp = G + *htperp;
}
// trop3p's hxx3: H = L - G0 at coincidence (radius r, Phi f, Phi' fp), unscaled
RB_HDS void d3_hxx(const D3Tabs &T, double r, double f, double fp, double *hperp, double *horth, double *ht) {
  const double S = 1 / (8 * M_PI), f2 = 0.5 * (f * f + f * f);
  double hs1 = 0, hs3 = 0;
  if (T.hsub) {
    const double mu = T.mu, m = 0.5 * sqrt(d3_dmax(0., r * r + r * r + 2 * r * r));
    double F, Fp;
    d3_phi(T, m, &F, &Fp);
    const double Fpp = m > 1e-6 ? -2 * Fp / m + F - F * F * F : (F - F * F * F) / 3;
    const double V = F * F, V1 = 2 * F * Fp, V2 = 2 * (Fp * Fp + F * Fpp);
    const double lap = m > 1e-6 ? V2 + 2 * V1 / m : 3 * V2, c3 = 1 / (mu * mu * mu);
    const double a1 = (V - f2) / (8 * M_PI * mu) + c3 * lap / (96 * M_PI);
    const double a2 = c3 * V * V / (32 * M_PI);
    hs1 = a1 + a2;
    hs3 = 3 * a1 + 9 * a2;
  }
  *horth = 3 * f2 * S + hs3 + d3_tab_eval(T, T.tl, r, r, 0);
  *hperp = *horth - fp * fp / (T.A * T.A);
  *ht = f2 * S + hs1 + d3_tab_eval(T, T.tt, r, r, 0) - f * f / (T.I2 * T.I2);
}

// The sampler (trop3p.cpp's draw(), logg_of(), integrand() and sample()).
RB_HDI double d3_xexp(double x) { return fabs(x) < 1e-10 ? 1 + x + 0.5 * x * x : exp(x); }

// trop3p's draw(): one (alpha, x) from the surrogate's tropical density; returns log [g_par/p],
// positions in x, and a hash of the sampled Hepp sector (top line, then the level subsets S_{E-2}
// .. S_0)
RB_HDS double d3_draw(const D3View &V, RbStream *rs, double (*x)[3], uint32_t *hash) {
  const int E = V.E, n = V.n;
  double la[D3_MAXE];
  int ord[D3_MAXE];
  uint32_t S = (1u << E) - 1u;
  double target = rb_next(rs) * V.Jtop, acc = 0;
  int top = -1;
  for (int e = 0; e < E; ++e) {
    acc += V.topw[e];
    if (acc >= target || e == E - 1) { top = e; break; }
  }
  uint32_t h = 2166136261u;
  h = (h ^ (uint32_t)top) * 16777619u;
  la[top] = 0;
  ord[E - 1] = top;
  S &= ~(1u << top);
  double cum = 0, dly = 0;
  for (int k = E - 2; k >= 0; --k) {
    const double lam = RB_LDG(V.slam + S), om = 0.5 * RB_LDG(V.som2 + S);
    const double lv = log(rb_next(rs));
    cum += lv / lam;
    dly += (lam - om) * (-lv / lam);
    h = (h ^ S) * 16777619u;
    int e = -1;
    if (k == 0) e = RB_CTZ(S);
    else {
      // J(S) = sum_{b in S} JL(S\b), b ascending: trop3p's build_J(), the same terms in the same
      // order (|S| >= 2 here)
      double J = 0;
      for (uint32_t U = S; U; U &= U - 1) J += RB_LDG(V.sJL + (S & ~(1u << RB_CTZ(U))));
      target = rb_next(rs) * J;
      acc = 0;
      uint32_t U = S;
      while (U) {
        const int b = RB_CTZ(U);
        U &= U - 1;
        acc += RB_LDG(V.sJL + (S & ~(1u << b)));
        if (acc >= target || U == 0) { e = b; break; }
      }
    }
    la[e] = cum;
    ord[k] = e;
    S &= ~(1u << e);
  }
  *hash = h;
  // Kruskal minimum spanning tree in the sampled (ascending) order (trop3p does it after the
  // normals: it consumes no uniforms, so the order does not matter; done first, la can be
  // overwritten by a = e^la below)
  int uf[D3_MAXN + 1];
  for (int i = 0; i <= n; ++i) uf[i] = i;
  double ltree = 0;
  for (int k = 0; k < E; ++k) {
    const int e = ord[k];
    int a = V.lu[e], b = V.lv[e];
    while (uf[a] != a) a = uf[a];
    while (uf[b] != b) b = uf[b];
    if (a != b) { uf[a] = b; ltree += la[e]; }
  }
  // mass factor and the scale t ~ Gamma(omega, M); av = la from here on
  double M = 0, *av = la;
  for (int e = 0; e < E; ++e) {
    av[e] = la[e] == 0 ? 1 : exp(la[e]);
    M += V.lm[e] * V.lm[e] * av[e];
  }
  const int ki = V.ki, half = V.half;
  double gsum = 0;
  for (int i = 0; i < ki; i += 8) {
    double p = 1;
    for (int j = i; j < ki && j < i + 8; ++j) p *= rb_next(rs);
    gsum -= log(p);
  }
  const int nz = 3 * n, kz = nz + (half ? 1 : 0);
  double z[3 * D3_MAXN + 2];
  for (int i = 0; i < kz; i += 2) { // trop3p's normals()
    const double u1 = rb_next(rs), u2 = rb_next(rs);
    const double r = sqrt(-2 * log(u1)), ph = 2 * M_PI * u2;
#if defined(__CUDA_ARCH__)
    double sn, cs;
    sincos(ph, &sn, &cs);
    z[i] = r * cs;
    if (i + 1 < kz) z[i + 1] = r * sn;
#else
    z[i] = r * cos(ph);
    if (i + 1 < kz) z[i + 1] = r * sin(ph);
#endif
  }
  if (half) gsum += 0.5 * z[nz] * z[nz];
  const double t = gsum / M, lt = log(t);
  // star-mesh elimination of the free vertices 0..n-1 with weights w_e = 1/(4 t a_e). trop3p keeps W
  // symmetric (both triangles get the same additions in the same order) and coef apart; here W
  // lives in the upper triangle (i < j) and coef[v][u] in the lower one (C(u, v)): the same values,
  // less local memory on the device
  double W[D3_MAXN + 1][D3_MAXN + 1];
  for (int i = 0; i <= n; ++i)
    for (int j = 0; j <= n; ++j) W[i][j] = 0;
  for (int e = 0; e < E; ++e) {
    const double w = 0.25 / (t * av[e]);
    const int a = V.lu[e] < V.lv[e] ? V.lu[e] : V.lv[e], b = V.lu[e] < V.lv[e] ? V.lv[e] : V.lu[e];
    W[a][b] += w;
  }
  double sd[D3_MAXN], logdet = 0;
  for (int v = 0; v < n; ++v) {
    double Dv = 0;
    for (int u = v + 1; u <= n; ++u) Dv += W[v][u];
    logdet += log(Dv);
    sd[v] = 1 / sqrt(2 * Dv);
    for (int u = v + 1; u <= n; ++u) W[u][v] = W[v][u] / Dv; // coef[v][u]
    for (int u = v + 1; u <= n; ++u)
      for (int u2 = u + 1; u2 <= n; ++u2) W[u][u2] += W[v][u] * W[u2][v];
  }
  for (int c = 0; c < 3; ++c) {
    double xs[D3_MAXN + 1];
    xs[n] = 0;
    for (int v = n - 1; v >= 0; --v) {
      double m = 0;
      for (int u = v + 1; u <= n; ++u) m += W[u][v] * xs[u];
      xs[v] = m + sd[v] * z[c * n + v];
    }
    for (int v = 0; v < n; ++v) x[v][c] = xs[v];
  }
  const double lratio = logdet + n * (log(4.0) + lt) + ltree;
  return V.ltop[top] - 1.5 * lratio - V.om * log(M) + dly;
}

RB_HDI double d3_dist(const double (*x)[3], int n, int u, int v) {
  double s = 0;
  for (int c = 0; c < 3; ++c) {
    const double t = (u < n ? x[u][c] : 0) - (v < n ? x[v][c] : 0);
    s += t * t;
  }
  return sqrt(s);
}
// trop3p's logg_of(), d = 3, of mixture component k
RB_HDS double d3_logg(const D3View &V, int k, const double (*x)[3]) {
  double s = V.clogg0[k], poly = 1;
  for (int e = 0; e < V.cE[k]; ++e) {
    const double r = d3_dist(x, V.n, V.clu[k][e], V.clv[k][e]), mr = V.clm[k][e] * r;
    s -= mr;
    if (V.clnu[k][e] == 1) poly *= r;
    else if (V.clnu[k][e] == 3) poly /= 1 + mr;
    if (poly < 1e-150 || poly > 1e150) { s -= log(poly); poly = 1; }
  }
  return s - log(poly);
}

// trop3p's integrand3c(): ft0 dd (L_perp, L_T perp, H_perp), ft1 gd (L_orth, L_T perp, H_orth); f =
// e^-R ft; the R lines are left to d3_integrand
RB_HDS void d3_core(const D3View &V, const D3Tabs &T, const double (*x)[3], double *ft0, double *ft1,
    double *Rout) {
  double r[D3_MAXN], f[D3_MAXN], fp[D3_MAXN];
  double wv = 1, hd = 1, hg = 1, R = 0;
  for (int v = 0; v < V.n; ++v) {
    r[v] = sqrt(x[v][0] * x[v][0] + x[v][1] * x[v][1] + x[v][2] * x[v][2]);
    d3_phi(T, r[v], &f[v], &fp[v]);
    if (V.pw[v]) {
      const double fs = f[v] * exp(r[v]);
      for (int p = 0; p < V.pw[v]; ++p) wv *= fs;
      R += V.pw[v] * r[v];
    }
    for (int q = 0; q < V.ng0r[v]; ++q) { wv /= 4 * M_PI * r[v]; R += r[v]; }
    for (int q = 0; q < V.nx2[v]; ++q) wv *= r[v] * r[v];
    for (int q = 0; q < V.nxd[v]; ++q) { wv *= r[v] * fp[v] * exp(r[v]); R += r[v]; }
    for (int q = 0; q < V.nr1[v]; ++q) wv *= r[v];
    if (V.nh[v] + V.nht[v]) {
      double hp, ho, ht;
      d3_hxx(T, r[v], f[v], fp[v], &hp, &ho, &ht);
      const double e2 = exp(2 * r[v]);
      for (int q = 0; q < V.nh[v]; ++q) { hd *= hp * e2; hg *= ho * e2; R += 2 * r[v]; }
      for (int q = 0; q < V.nht[v]; ++q) { hd *= ht * e2; hg *= ht * e2; R += 2 * r[v]; }
    }
    // the integrated leaves of v (scaled by e^(kappa r)), as trop3p
    for (int q = 0; q < V.ntab[v]; ++q) {
      double fd, fg;
      lf_eval(T.lv, T.ln, T.lim, T.lblk, T.lh, T.lc, V.tid[v][q], r[v], &fd, &fg);
      hd *= fd;
      hg *= fg;
      R += V.tk[v][q] * r[v];
    }
  }
  for (int q = 0; q < V.nr2; ++q) {
    const int i = V.r2a[q], j = V.r2b[q];
    const double dx = x[i][0] - x[j][0], dy = x[i][1] - x[j][1], dz = x[i][2] - x[j][2];
    wv *= dx * dx + dy * dy + dz * dz;
  }
  for (int q = 0; q < V.ndot; ++q) {
    const int i = V.da[q], j = V.db[q];
    const double rr = r[i] * r[j];
    wv *= rr > 0 ? (x[i][0] * x[j][0] + x[i][1] * x[j][1] + x[i][2] * x[j][2]) / rr : 0.;
  }
  double lp[D3_MAXP], lo[D3_MAXP], lt[D3_MAXP], g0[D3_MAXP], hp[D3_MAXP], ho[D3_MAXP], hT[D3_MAXP];
  for (int p = 0; p < V.np; ++p) {
    const int i = V.pa[p], j = V.pb[p];
    const double dx = x[i][0] - x[j][0], dy = x[i][1] - x[j][1], dz = x[i][2] - x[j][2];
    const double rho = sqrt(dx * dx + dy * dy + dz * dz), e1 = exp(-rho);
    double z = 1, th = 0;
    if (r[i] > 0 && r[j] > 0) {
      const double dot = x[i][0] * x[j][0] + x[i][1] * x[j][1] + x[i][2] * x[j][2];
      z = dot / (r[i] * r[j]);
      const double ai = 1 / r[i], aj = 1 / r[j], ux = x[i][0] * ai - x[j][0] * aj, uy = x[i][1] * ai - x[j][1] * aj,
                   uz = x[i][2] * ai - x[j][2] * aj;
      th = T.svar ? d3_dmin(1., 0.5 * sqrt(ux * ux + uy * uy + uz * uz))
                  : 2 * asin(d3_dmin(1., 0.5 * sqrt(ux * ux + uy * uy + uz * uz)));
    }
    double a = 0, b = 0, c = 0, ha = 0, hb = 0, hc = 0;
    const int needh = V.sub || V.pY[p];
    d3_pair(T, r[i], f[i], fp[i], r[j], f[j], fp[j], rho, th, z, e1, V.phasL[p], V.phasT[p], &a, &b, &c, needh,
        &ha, &hb, &hc);
    const double sc = 1 / e1;
    lp[p] = a * sc;
    lo[p] = b * sc;
    lt[p] = c * sc;
    g0[p] = 1 / (4 * M_PI * rho);
    R += V.pmult[p] * rho;
    if (needh) {
      hp[p] = ha * sc;
      ho[p] = hb * sc;
      hT[p] = hc * sc;
    }
  }
  const double Wd = wv * hd, Wg = wv * hg;
  if (!V.sub) {
    double Fd = Wd, Fg = Wg;
    for (int e = 0; e < V.ne; ++e) {
      const int p = V.epair[e];
      if (V.et[e] == 5) { // low: Y = (G + H_a)(G + H_b)(G + H_c) - G^3, scaled (G = g0)
        double Hd[3], Hg[3];
        for (int k = 0; k < 3; ++k) {
          Hd[k] = V.ey[e][k] ? hT[p] : hp[p];
          Hg[k] = V.ey[e][k] ? hT[p] : ho[p];
        }
        const double gg = g0[p];
        Fd *= gg * gg * (Hd[0] + Hd[1] + Hd[2]) + gg * (Hd[0] * Hd[1] + Hd[0] * Hd[2] + Hd[1] * Hd[2]) +
            Hd[0] * Hd[1] * Hd[2];
        Fg *= gg * gg * (Hg[0] + Hg[1] + Hg[2]) + gg * (Hg[0] * Hg[1] + Hg[0] * Hg[2] + Hg[1] * Hg[2]) +
            Hg[0] * Hg[1] * Hg[2];
        continue;
      }
      if (V.et[e] == 2) { Fd *= g0[p]; Fg *= g0[p]; }
      else if (V.et[e]) { Fd *= lt[p]; Fg *= lt[p]; }
      else { Fd *= lp[p]; Fg *= lo[p]; }
    }
    *ft0 = Fd;
    *ft1 = Fg;
  } else {
    // prod K - prod G0 = sum_k (prod_{j<k} K_j) H_k (prod_{j>k} G0_j)
    double suf[D3_MAXG + 1];
    suf[V.ne] = 1;
    for (int k = V.ne - 1; k >= 0; --k) suf[k] = suf[k + 1] * g0[V.epair[k]];
    double sd = 0, sg = 0, pd = 1, pg = 1;
    for (int k = 0; k < V.ne; ++k) {
      const int p = V.epair[k], t = V.et[k];
      double Kd, Kg, Hd, Hg;
      if (t == 2) { Kd = Kg = g0[p]; Hd = Hg = 0; }
      else if (t) { Kd = Kg = lt[p]; Hd = Hg = hT[p]; }
      else { Kd = lp[p]; Kg = lo[p]; Hd = hp[p]; Hg = ho[p]; }
      sd += pd * Hd * suf[k + 1];
      sg += pg * Hg * suf[k + 1];
      pd *= Kd;
      pg *= Kg;
    }
    *ft0 = Wd * sd;
    *ft1 = Wg * sg;
  }
  *Rout = R;
}

// trop3p's integrand(): the R lines (int dz G0^3(z) [F(x_a + z)/2 + F(x_a - z)/2 - F(x_a)], mover b
// = x_a + z)
RB_HDS void d3_integrand(const D3View &V, const D3Tabs &T, const double (*x)[3], double *ft0, double *ft1,
    double *Rout) {
  const int nR = V.nR;
  if (!nR) { d3_core(V, T, x, ft0, ft1, Rout); return; }
  double y[D3_MAXN][3], g3 = 1, R3 = 0;
  for (int k = 0; k < nR; ++k) {
    const double rho = d3_dist(x, V.n, V.Ra[k], V.Rb[k]);
    const double g = 1 / (4 * M_PI * rho);
    g3 *= g * g * g;
    R3 += 3 * rho;
  }
  double a0 = 0, a1 = 0, R0 = 0;
  const int ncfg = nR == 1 ? 3 : 9;
  for (int cfg = 0; cfg < ncfg; ++cfg) {
    for (int v = 0; v < V.n; ++v)
      for (int c = 0; c < 3; ++c) y[v][c] = x[v][c];
    double coef = 1;
    for (int k = 0, q = cfg; k < nR; ++k, q /= 3) {
      const int a = V.Ra[k], b = V.Rb[k], m = q % 3;
      if (m == 1)
        for (int c = 0; c < 3; ++c) y[b][c] = 2 * x[a][c] - x[b][c];
      else if (m == 2)
        for (int c = 0; c < 3; ++c) y[b][c] = x[a][c];
      coef *= m == 2 ? -1. : 0.5;
    }
    double f0, f1, Rc;
    d3_core(V, T, y, &f0, &f1, &Rc);
    if (cfg == 0) R0 = Rc;
    const double sc = coef * exp(R0 - Rc);
    a0 += sc * f0;
    a1 += sc * f1;
  }
  *ft0 = g3 * a0;
  *ft1 = g3 * a1;
  *Rout = R0 + R3;
}

// trop3p's sample() for the drawing component V.comp (Philox stream V.comp): the weights of the two
// gauges with the balance heuristic over the V.C components; 0 if not finite
RB_HDS int d3_sample(const D3View &V, const D3Tabs &T, uint64_t key, uint64_t idx, double *w0, double *w1,
    uint32_t *hash) {
  RbStream st;
  rb_stream_init(&st, key, (uint32_t)V.comp, idx);
  double x[D3_MAXN][3];
  const double logw = d3_draw(V, &st, x, hash);
  double ft0, ft1, R;
  d3_integrand(V, T, x, &ft0, &ft1, &R);
  // trop3p: lg_k = log(pi_k) + logg_k + R; sc = xexp(logw - max - log(sum_k xexp(lg_k - max)))
  double lg[D3_MAXC], mx = -1e300;
  for (int k = 0; k < V.C; ++k) {
    lg[k] = (V.clogpi[k] + d3_logg(V, k, x)) + R;
    mx = d3_dmax(mx, lg[k]);
  }
  double se = 0;
  for (int k = 0; k < V.C; ++k) se += d3_xexp(lg[k] - mx);
  const double sc = d3_xexp(logw - mx - log(se));
  *w0 = ft0 * sc;
  *w1 = ft1 * sc;
  return isfinite(sc) && isfinite(*w0) && isfinite(*w1);
}

// one lane of a chunk: samples first + j D3_BLOCK + t (j < D3_SPT, below nleft); histogram via the
// callback
template <class H>
RB_HDS void d3_lane(const D3View &V, const D3Tabs &T, uint64_t key, uint64_t first, uint64_t nleft, int t,
    D3Acc *out, H &hist) {
  D3Acc a;
  d3_acc_zero(&a);
  for (int j = 0; j < D3_SPT; ++j) {
    const uint64_t off = (uint64_t)j * D3_BLOCK + (uint64_t)t;
    if (off >= nleft) break;
    double w0, w1;
    uint32_t hs;
    if (!d3_sample(V, T, key, first + off, &w0, &w1, &hs)) { a.nbad += 1; continue; }
    d3_acc_add(&a, w0, w1);
    const double aw = fabs(w0);
    if (aw > 0) hist(d3_hbin(aw), aw * aw);
  }
  *out = a;
}

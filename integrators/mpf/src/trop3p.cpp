/*
    trop3p.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The host reference of the tropical sampler of the four- and five-loop
    instanton integrals (d3 and d4): the surrogate free graph rooted at the centre of the
    instanton, its Hepp sectors and Schwinger parameters, the adapted
    tropical exponents, and the integrand (d = 1 with the closed-form
    kernels, d = 3 with the table of kern.hpp) for every feature of the
    lists of the GPU runs; a program of its own and, included by
    d3prod.cpp, the host side of the production driver.

      trop3p KEYS OUT [options]
    samples every integral of KEYS (lines 'id key') and writes its estimate
    in four gauge columns with its error and diagnostics; trop3p without
    arguments lists the options.

    With --rsurr 2 the surrogate of an R line, the sunset with its
    counterterm, is two lines and a line from its anchor to every other
    point tied to its mover, and the artificial root line of a subtracted
    term with an R line sits at its anchor: the weights of the integrals
    with a sunset then have a finite variance.  Only the surrogate changes,
    not the integrand.  By default (--rsurr 0) an R line is one line of the
    surrogate.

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

/* The integral of a key 'n|w_0;..;w_(n-1)|lines|r2|sub|dots' (the field dots optional) over n <=
   MAXN points x_v in d = 1 or 3 dimensions,
     I = int prod_v dx_v w_v(x_v) [prod_e K_e(x_i, x_j) (- prod_e G0(x_i, x_j) if sub)]
         prod_r2 (x_i - x_j)^2 prod_dots x_hat_i . x_hat_j:
     - weights: factors joined by '*', 1, Phi, Phi<k> = Phi^k, x2 = r^2, xdPhi = xxdPhi = x.grad Phi
       = r Phi'(r), G0r = e^-r/(4 pi r) (d = 3 tests), r, rPhi = r Phi, T<k> (the leaf table k of
       --leaf, d = 3); dPhi, ddPhi = LapPhi, x, xPhi and gradPhi2 in d = 1 only.  A factor adds its
       rate to the decay rate of its vertex: Phi, dPhi, ddPhi, xPhi, xdPhi, G0r 1, gradPhi2 2, x2,
       x, r 0, T<k> the table's kappa_k;
     - lines 'i-jT': T = L, LT (the propagators L, L_T), G (the free propagator of unit mass, d = 3
       tests), H, HT (self-loops i = j: the coincident [L - G0](x, x), [L_T - G0](x, x), each adding
       2 to the decay rate of its vertex), Y<abc> (a, b, c in L, T: K_a K_b K_c - G0^3) and R (the
       sunset with its counterterm, G0^3 - k0 delta, k0 = int G0^3);
     - r2: pairs 'i-j'; sub = 1: a subtracted (subG0) term prod K - prod G0; dots: pairs 'i.j'.
   A key has at most 16 lines and 16 distinct pairs of points, no self-loop and no Y line in a
   subtracted term, and at most two R lines; the mover of an R line is its end with fewer other
   links (lines, r2, dots), and no point is the mover of one R line and an end of another.  Y, R, r,
   rPhi, r2 and dots are the features of the keys of the low list (comments marked 'low:').
   Kernels and gauges.  In d = 1 the closed-form Poeschl-Teller kernels (Phi = sqrt2 sech x, as in
   eval2_d1.cpp), four gauges from the same points: 0 delta-delta (s_t, s_r) = (0, 0), 1
   gaussian-delta (9/16, 0), 2 delta-gaussian1 (0, 1/16), 3 gaussian2-gaussian2 (9/64, 1/64).  In d
   = 3 (--d 3 --tab TABLE) the kernels of kern.hpp's table (L_orth = G0 + W K2 + Hs + R2, R2
   tabulated on (r, r', sin(theta/2))), two gauges from the same points: 0 delta-delta (L_perp, L_T
   perp), 1 gaussian-delta (L_orth, L_T perp); columns 2 and 3 are zero.  In d = 3:
     - a self-loop comes from kern.hpp's split at rho = 0 (L_orth - G0 = 3 Phi^2 g0sq(0) + Hs(rho =
       0) + R2(r, r, 0), perp = orth - Phi'^2/A^2; L_T perp - G0 = Phi^2 g0sq(0) + Hs1 + R2_T -
       Phi^2/I2^2), dd: H_perp, gd: H_orth (in d = 1 from the cancellation-free K - G0 of the closed
       form at r = 0, G0(0) = 1/2);
     - a subtracted term is summed by telescoping, prod K - prod G0 = sum_k (prod_{j<k} K_j) H_k
       (prod_{j>k} G0_j), with H = K - G0 of each pair from kern.hpp's split (no G0 to cancel);
     - for a pair with a point beyond the table (r >= rmax, where R2 = 0 would leave L - G0 = W K2 +
       ..., a large e^-rho tail that the weights x2 and the weightless leaves would see), H = L - G0
       is continued along the ray from rb as H G0(rho)/G0(rho_b);
     - a leaf table T<k> multiplies the gauge factors of its vertex by table k (after its
       self-loops) and adds its rate kappa_k to the decay rate of the vertex (root line and R).
   An R line is integrated as int dz G0^3(z) [F(x_a + z)/2 + F(x_a - z)/2 - F(x_a)] (integrand()).
   Positions are 3-vectors in d = 3, x | alpha is the same Gaussian in each coordinate, and the
   lines of the surrogate are G0_m = e^(-m r)/(4 pi r) (nu = 2: e^(-m r)/(8 pi m), nu = 3: (1 + m r)
   e^(-m r)/(32 pi m^3)).  Every kernel is evaluated scaled by e^(+|x - y|) and every weight by
   e^(+k|x|), so that f/g needs no exponential of a large argument.
   Surrogate (a free graph G^ rooted at the centre of the instanton): every line of the integrand is
   a free line of mass mu (default 1; --merge: parallel lines joined into one of mass mu *
   multiplicity), self-loops are vertex factors; a root vertex at the origin is joined to every
   vertex whose weight decays as e^(-k|x|) (Phi^k, dPhi, ddPhi, x dPhi, ...) by one line of mass s k
   (--mode A) or by k lines of mass s (--mode B); a subtracted term (no background weight), and a
   weightless integral that is not one, gets one artificial root line of mass m_art, at every vertex
   in turn (a mixture) or at one (--artv).  With --subnu the surrogate of a subtracted term is a
   mixture with one component per distinct pair of points, nu = 2 on the pair's first line (with nu
   = 1 lines only, the triangle of double lines of V4^3 has omega = 0).  Lines may carry a
   propagator power nu (G0^(nu) = the kernel of (-Lap + m^2)^(-nu), Schwinger weight
   alpha^(nu-1)/Gamma(nu)): --nu cut (cut3) adds the components with nu = 2 (3) on the lines across
   each bipartition of the vertices (the lines straddling the centre, where L ~ G0 (6r - 8)).  An R
   line is one line of the surrogate, or more with --rsurr (above).
   Schwinger form: g(x) = prod_lines G0_m^(nu) = int dalpha g_par(alpha) N(x | alpha), with
     g_par = (4 pi)^(-L d/2) psi(alpha)^(-d/2) prod_e alpha_e^(nu_e-1)/Gamma(nu_e) exp(-sum_e m_e^2 alpha_e)
     (psi: Kirchhoff polynomial of G^, L = E - n its loops),
     N(x | alpha) = Gaussian, precision 2 Lambda, Lambda = reduced Laplacian (root removed), weights 1/(4 alpha_e).
   Sampling: alpha = t a, a_top = 1 (projective chart of the largest parameter):
     - Hepp sector and gaps by Borinsky's recursion J(S) = sum_{e in S} J(S\e)/lambda(S\e), omega(S)
       = sum_{e in S} nu_e - (d/2) L(S) (L(S): loops of the subgraph S of G^, the root a vertex like
       the others), lambda = soft * omega or adapted (--adapt: cross entropy on pilot samples, the
       weighted mean gap of every level S), top line weighted by c_e = m_e^(-2 omega(E)) (the
       tropical mass factor; adapted too); gap of level S ~ Exp(lambda(S));
     - t ~ Gamma(omega(E), M(a)), M = sum m_e^2 a_e: exact;
     - x | alpha by star-mesh elimination of the free vertices (a subtraction-free Cholesky of the
       Laplacian, whose pivots also give psi).
   Weight: w = [g_par/p](alpha) * f(x)/g_mix(x),
     [g_par/p] = (4 pi)^(-L d/2) Gamma(omega)/prod Gamma(nu) (J_top/c_top) (psi^tr/psi)^(d/2) M^(-omega)
                 exp(sum (lambda-omega) y),
     g_mix = sum_c pi_c g_c (balance heuristic over the mixture components, stratified N_c = pi_c N; shares
     adapted by Kleiss-Pittau with --kp).
   The number of uniforms per sample is fixed (no rejection): --qmc S replaces them by the points of
   a randomly shifted, tent-transformed Korobov lattice (randomised QMC on the tropical map).
   --ztest checks the surrogate normalisation E[g_par/p] = Z (exact Z in d = 1 by the orderings of
   the points; any d).
   build_J() divides J(S)/lambda(S) once per subset and keeps the quotients (Surr::JL, the subset
   table of the device program, d3dev.h).
   Philox4x32-10 and the class keys are those of the integrator
   (integrators/tropical/include/rbar/philox.h):
   key = rb_class_key(seed, FNV-1a(spec key)), counter = (sample, component stream).
   OUT: a line '# trop: ...' with the settings (and one with --rsurr), then per key the line 'id N
   cpu-seconds', per gauge 'I err', then the diagnostics C (components), E, om, Z, Zex, zerr, etrop
   (E[W]^2/E[W^2] of g_par/p per component), pi (shares), absr (E|w|/|I|), strad (fraction of
   samples with a line across the centre, its share of sum w^2), hill (tail index of |w| at k = 100,
   1000), maxw, top1000 (share of sum w^2), kurt, bad, relvar (N err^2/I^2, gauge 0), wall; and the
   line 'id extra Ew1 Ew2 r Ew2g1 max1 rate' (gauge 0, mixture-weighted): E|w|, E[w^2], r =
   Ew2/Ew1^2, E[w^2] of gauge 1, max w^2/sum w^2, samples per CPU second.
   Options also: --lamcap (the cap of the adapted exponents; 1: lambda <= omega), --ckpt (running
   estimates), --hist (the histogram of log10 |w|), --dbg W (the samples with |w| > W).  --nu pat
   (with --cpat, --m2, --kpilot) and --soft2 (with --pi2) are other mixtures of the surrogate,
   which d3prod.cpp does not use; its settings are those of the runs.  The line type G and the
   weight G0r give free one-loop integrals with closed forms, for tests. */

#include "rbar/philox.h"
#include "kern.hpp"
#include "leaf.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static const int NG = 4;
static const double ST[NG] = {0, 9. / 16, 0, 9. / 64}, SR[NG] = {0, 0, 1. / 16, 1. / 64};
static const double S2 = 1.4142135623730950488;
static const int MAXN = 8, MAXE = 20, MAXC = 64;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Spec keys.
enum { F_PHI, F_DPHI, F_DDPHI, F_X2, F_X, F_XPHI, F_XDPHI, F_GRAD2, F_G0R, F_R, F_TAB };
// F_G0R (d = 3 tests): e^-r/(4 pi r); F_R: r = |x|; F_TAB: a leaf table (its rate is the table's)
static const int F_RATE[] = {1, 1, 1, 0, 0, 1, 1, 2, 1, 0, 0};

// the leaf tables (leaf.h), loaded by --leaf before the keys are parsed; a weight
// factor 'T<k>' of a key is table k
struct LeafSet {
  int n = 0, ntab = 0, im = 0, blk = 0;
  double h = 0, c = 0;
  std::vector<int> kappa;
  std::vector<double> v;
  bool load(const std::string &fn) {
    FILE *f = fopen(fn.c_str(), "rb");
    if (!f) return false;
    char mg[8];
    int32_t hd[4];
    double hc[2];
    bool ok = fread(mg, 1, 8, f) == 8 && memcmp(mg, "RBLEAF3\n", 8) == 0 &&
        fread(hd, 4, 4, f) == 4 && fread(hc, 8, 2, f) == 2;
    if (ok) {
      n = hd[0];
      ntab = hd[1];
      im = hd[2];
      blk = hd[3];
      h = hc[0];
      c = hc[1];
      std::vector<int32_t> k(ntab);
      v.resize((size_t)2 * ntab * (im > 0 ? n + 1 : n));
      ok = n >= 4 && ntab >= 1 && (im == 0 || (im >= 3 && n - im >= 4)) && (blk == 0 || blk == 3) &&
          fread(k.data(), 4, ntab, f) == (size_t)ntab &&
          fread(v.data(), 8, v.size(), f) == v.size();
      kappa.assign(k.begin(), k.end());
    }
    fclose(f);
    return ok;
  }
};
static LeafSet gLeaf;

struct Edge {
  int a, b, t; // t = 0 L, 1 L_T, 2 G0 (unit mass; d = 3 tests), 3 H, 4 HT (self-loops: [L - G0](x,x), [L_T - G0](x,x))
  // low: 5 Y = K_a K_b K_c - G0^3 (y[k] = 0 L, 1 L_T), 6 R = G0^3 - k0 delta (the zero-momentum
  // subtracted sunset)
  int y[3] = {0, 0, 0};
};
struct Spec {
  int id = -1, n = 0;
  std::string key;
  std::vector<std::vector<int>> fac; // factor codes per vertex
  std::vector<int> rate; // decay rate per vertex
  std::vector<Edge> e; // all edges (self-loops included)
  std::vector<std::pair<int, int>> r2;
  bool sub = false;
  // d = 3: distinct pairs of distinct points, per pair L / L_T needed, per edge its pair; Phi power
  // per vertex
  std::vector<std::pair<int, int>> pr;
  std::vector<int> pmult, phasL, phasT, epair, pw;
  bool phionly = true;
  // D = 3 features per vertex (counts: G0r, x2, xdPhi factors; H, HT self-loops); d3ok: the
  // d = 3 integrand takes the spec (weights Phi, xdPhi, x2, G0r; lines L, LT, G; self-loops H, HT
  // only; no (x-y)^2)
  std::vector<int> ng0r, nx2, nxd, nH, nHT;
  bool d3ok = true;
  // low: plain r factors per vertex (rPhi = r Phi); dots x_hat_i . x_hat_j; per pair: has a Y line;
  // R lines as (anchor, mover): int dx_b R(x_a - x_b) F(x_b) = int dz G0^3(z) [F(x_a + z)/2 + F(x_a
  // - z)/2 - F(x_a)]
  std::vector<int> nr1, pY;
  std::vector<std::pair<int, int>> dots, Rl;
  // the leaf tables of each vertex (ids into gLeaf, in key order) and their rates
  std::vector<std::vector<int>> tab, tabk;
};

static std::vector<std::string> split(const std::string &s, char c) {
  std::vector<std::string> o;
  std::string t;
  std::stringstream ss(s);
  while (std::getline(ss, t, c)) o.push_back(t);
  if (!s.empty() && s.back() == c) o.push_back("");
  return o;
}

static Spec parse_key(int id, const std::string &key) {
  Spec s;
  s.id = id;
  s.key = key;
  std::vector<std::string> f = split(key, '|');
  if (f.size() != 5 && f.size() != 6) { fprintf(stderr, "bad key %s\n", key.c_str()); exit(1); }
  s.n = atoi(f[0].c_str());
  std::vector<std::string> ws = split(f[1], ';');
  if ((int)ws.size() != s.n || s.n > MAXN) { fprintf(stderr, "bad weights %s\n", key.c_str()); exit(1); }
  for (const std::string &w : ws) {
    std::vector<int> fc, tb, tk;
    for (const std::string &x : split(w, '*')) {
      if (x == "1") continue;
      if (x.size() >= 2 && x[0] == 'T' &&
          x.find_first_not_of("0123456789", 1) == std::string::npos) {
        const int k = atoi(x.c_str() + 1); // leaf table k
        if (k >= gLeaf.ntab) {
          fprintf(stderr, "bad key %s: leaf table %d (%d loaded; --leaf)\n", key.c_str(), k,
              gLeaf.ntab);
          exit(1);
        }
        fc.push_back(F_TAB);
        tb.push_back(k);
        tk.push_back(gLeaf.kappa[k]);
        continue;
      }
      if (x == "Phi") fc.push_back(F_PHI);
      else if (x.size() == 4 && x.compare(0, 3, "Phi") == 0 && isdigit(x[3]))
        for (int k = x[3] - '0'; k > 0; --k) fc.push_back(F_PHI);
      else if (x == "dPhi") fc.push_back(F_DPHI);
      else if (x == "ddPhi" || x == "LapPhi") fc.push_back(F_DDPHI);
      else if (x == "x2") fc.push_back(F_X2);
      else if (x == "x") fc.push_back(F_X);
      else if (x == "xPhi") fc.push_back(F_XPHI);
      else if (x == "xdPhi" || x == "xxdPhi") fc.push_back(F_XDPHI);
      else if (x == "gradPhi2") fc.push_back(F_GRAD2);
      else if (x == "G0r") fc.push_back(F_G0R);
      else if (x == "rPhi") { fc.push_back(F_PHI); fc.push_back(F_R); } // low: x_i Phi = r Phi x_hat_i
      else if (x == "r") fc.push_back(F_R); // a plain r = |x|
      else { fprintf(stderr, "unknown factor %s\n", x.c_str()); exit(1); }
    }
    int r = 0;
    for (int c : fc) r += F_RATE[c];
    for (int k : tk) r += k;
    s.fac.push_back(fc);
    s.rate.push_back(r);
    s.tab.push_back(tb);
    s.tabk.push_back(tk);
  }
  if (!f[2].empty())
    for (const std::string &x : split(f[2], ',')) {
      Edge e;
      size_t p = x.find('-');
      e.a = atoi(x.substr(0, p).c_str());
      size_t q = p + 1;
      while (q < x.size() && isdigit(x[q])) ++q;
      e.b = atoi(x.substr(p + 1, q - p - 1).c_str());
      std::string t = x.substr(q);
      e.t = t == "L" ? 0 : t == "LT" ? 1 : t == "G" ? 2 : t == "H" ? 3 : t == "HT" ? 4 : t == "R" ? 6 : -1;
      if (t.size() == 4 && t[0] == 'Y') { // low: Y<abc>, a, b, c in L, T
        e.t = 5;
        for (int k = 0; k < 3; ++k) {
          e.y[k] = t[1 + k] == 'L' ? 0 : t[1 + k] == 'T' ? 1 : -1;
          if (e.y[k] < 0) e.t = -1;
        }
      }
      if (e.t < 0 || (e.t >= 3 && e.t <= 4 && e.a != e.b) || (e.t >= 5 && e.a == e.b)) {
        fprintf(stderr, "bad edge %s\n", x.c_str());
        exit(1);
      }
      s.e.push_back(e);
    }
  if (!f[3].empty())
    for (const std::string &x : split(f[3], ',')) {
      size_t p = x.find('-');
      s.r2.push_back({atoi(x.substr(0, p).c_str()), atoi(x.substr(p + 1).c_str())});
    }
  s.sub = f[4] == "1";
  if (f.size() == 6 && !f[5].empty())
    for (const std::string &x : split(f[5], ',')) {
      size_t p = x.find('.');
      s.dots.push_back({atoi(x.substr(0, p).c_str()), atoi(x.substr(p + 1).c_str())});
    }
  // Per-vertex d = 3 counts; every H, HT self-loop adds 2 to the decay rate of its vertex
  s.ng0r.assign(s.n, 0);
  s.nx2.assign(s.n, 0);
  s.nxd.assign(s.n, 0);
  s.nH.assign(s.n, 0);
  s.nHT.assign(s.n, 0);
  s.nr1.assign(s.n, 0);
  for (int v = 0; v < s.n; ++v)
    for (int c : s.fac[v]) {
      if (c == F_G0R) s.ng0r[v]++;
      else if (c == F_X2) s.nx2[v]++;
      else if (c == F_XDPHI) s.nxd[v]++;
      else if (c == F_R) s.nr1[v]++;
      else if (c != F_PHI && c != F_TAB) s.d3ok = false;
    }
  for (const Edge &e : s.e) {
    if (e.t == 3) s.nH[e.a]++;
    else if (e.t == 4) s.nHT[e.a]++;
    else if (e.a == e.b) s.d3ok = false;
    if (e.t == 3 || e.t == 4) s.rate[e.a] += 2; // low: not Y, R
    if ((e.t == 3 || e.t == 4) && s.sub) { fprintf(stderr, "bad key %s: self-loops in a subG0 term\n", key.c_str()); exit(1); }
  }
  for (const std::vector<int> &fc : s.fac) {
    int p = 0;
    for (int c : fc) {
      if (c == F_PHI) ++p;
      else if (c != F_G0R) s.phionly = false;
    }
    s.pw.push_back(p);
  }
  for (const Edge &e : s.e) {
    if (e.a == e.b || e.t == 6) { s.phionly = false; s.epair.push_back(-1); continue; }
    const std::pair<int, int> k(std::min(e.a, e.b), std::max(e.a, e.b));
    int p = -1;
    for (size_t q = 0; q < s.pr.size(); ++q)
      if (s.pr[q] == k) p = (int)q;
    if (p < 0) {
      p = (int)s.pr.size();
      s.pr.push_back(k);
      s.pmult.push_back(0);
      s.phasL.push_back(0);
      s.phasT.push_back(0);
    }
    s.pmult[p] += e.t == 5 ? 3 : 1;
    if (e.t < 2) (e.t ? s.phasT : s.phasL)[p] = 1;
    if (e.t == 5)
      for (int k = 0; k < 3; ++k) (e.y[k] ? s.phasT : s.phasL)[p] = 1;
    s.epair.push_back(p);
  }
  s.pY.assign(s.pr.size(), 0);
  for (size_t e = 0; e < s.e.size(); ++e)
    if (s.e[e].t == 5) s.pY[s.epair[e]] = 1;
  // low: R lines; the mover of each is the endpoint with fewer other links (lines, r2, dots), not
  // the anchor of another R line, and not shared with another R line (else the key is refused)
  {
    std::vector<int> deg(s.n, 0);
    for (const Edge &e : s.e)
      if (e.a != e.b && e.t != 6) { deg[e.a]++; deg[e.b]++; }
    for (const auto &p : s.r2) { deg[p.first]++; deg[p.second]++; }
    for (const auto &p : s.dots) { deg[p.first]++; deg[p.second]++; }
    for (const Edge &e : s.e)
      if (e.t == 6) s.Rl.push_back(deg[e.a] < deg[e.b] ? std::make_pair(e.b, e.a) : std::make_pair(e.a, e.b));
    for (size_t k = 0; k < s.Rl.size(); ++k)
      for (size_t l = 0; l < s.Rl.size(); ++l)
        if (k != l && (s.Rl[k].second == s.Rl[l].first || s.Rl[k].second == s.Rl[l].second)) {
          fprintf(stderr, "bad key %s: R lines sharing a mover / mover = anchor\n", key.c_str());
          exit(1);
        }
    if (s.Rl.size() > 2) { fprintf(stderr, "bad key %s: > 2 R lines\n", key.c_str()); exit(1); }
    if (s.sub && !s.pY.empty())
      for (int y : s.pY)
        if (y) { fprintf(stderr, "bad key %s: Y in a subG0 term\n", key.c_str()); exit(1); }
  }
  if (!s.r2.empty() || !s.dots.empty() || !s.Rl.empty()) s.phionly = false;
  // The fixed arrays of integrand1c() (edges) and integrand3c() (distinct pairs)
  if (s.e.size() > 16 || s.pr.size() > 16) {
    fprintf(stderr, "bad key %s: %d edges, %d distinct pairs (at most 16 each)\n", key.c_str(),
        (int)s.e.size(), (int)s.pr.size());
    exit(1);
  }
  return s;
}

// D = 1 kernels.
// exp guarded against glibc 2.27's multiprecision slow path, taken for round-off residues near 0
static inline double xexp(double x) { return std::fabs(x) < 1e-10 ? 1 + x + 0.5 * x * x : std::exp(x); }

// gauge-free parts of L (GL) and L_T (GT), scaled by e^(y - x), and the same minus G0, for x <= y,
// x + y >= 0; omx = 1 - tanh x, omy = 1 - tanh y, opy = 1 + tanh y
static inline void kern(int t, double r, double omx, double omy, double opy, double &k, double &h) {
  if (t == 0) {
    const double a = 1 - omx, b = opy - 1;
    const double P = -3 * a * omx, Pp = 2 - 3 * a, Q = 3 * b * opy, Qp = 2 + 3 * b;
    k = -(Pp * Q + P * Qp - (r + 1. / 3) * P * Q) / 12;
    h = -(3 * omx * Q + 3 * omy * (2 + b) + P * Qp - (r + 1. / 3) * P * Q) / 12;
  } else {
    k = (opy + omx - (r + 1) * omx * opy) / 4;
    h = (omx - omy - (r + 1) * omx * opy) / 4;
  }
}

struct VtxVal {
  double x, ax, e2, om, op, phi, dphi, ddphi; // e2 = e^-2|x|, 1 -+ tanh x; phi, dphi, ddphi scaled by e^|x|
};
static inline VtxVal vtx(double x) {
  VtxVal v;
  v.x = x;
  v.ax = std::fabs(x);
  const double e2 = std::exp(-2 * v.ax), st = 2 / (1 + e2); // e^|x| sech x
  const double th = (x >= 0 ? 1 : -1) * (1 - e2) / (1 + e2), sh = st * std::sqrt(e2);
  v.e2 = e2;
  v.om = x > 0 ? e2 * st : st;
  v.op = x > 0 ? st : e2 * st;
  v.phi = S2 * st;
  v.dphi = -S2 * th * st;
  v.ddphi = S2 * st * (1 - 2 * sh * sh);
  return v;
}
static inline double factor(int c, const VtxVal &v) {
  switch (c) {
  case F_PHI: return v.phi;
  case F_DPHI: return v.dphi;
  case F_DDPHI: return v.ddphi;
  case F_X2: return v.x * v.x;
  case F_X: return v.x;
  case F_XPHI: return v.x * v.phi;
  case F_XDPHI: return v.x * v.dphi;
  case F_GRAD2: return v.dphi * v.dphi;
  case F_R: return v.ax;
  }
  return 0;
}

// Surrogate graph.
struct Line {
  int u, v;
  double m;
  int nu; // propagator power: G0^(nu) = kernel of (-Lap + m^2)^(-nu), Schwinger weight alpha^(nu-1)/Gamma(nu)
};
struct Surr {
  int n = 0, E = 0, L = 0, d = 1;
  double om = 0; // omega(E)
  std::vector<Line> ln; // root = vertex n
  std::vector<double> lam, J, ctop, topw; // topw_e = c_e J(E\e)/lambda(E\e)
  std::vector<double> JL; // J(S)/lambda(S) (build_J)
  std::vector<float> om_s; // multiples of 1/2: exact
  double Jtop = 0, logc = 0; // log[(4 pi)^(-L d/2) Gamma(omega)]
  double logg0 = 0; // the constant of log g(x): d = 1 -sum_e log(2 m_e), d = 3 see build_tables
  std::string desc;
};

static int loops_of(const Surr &g, uint32_t S) {
  int uf[MAXN + 1];
  for (int i = 0; i <= g.n; ++i) uf[i] = i;
  int rank = 0, cnt = 0;
  for (int e = 0; e < g.E; ++e)
    if (S >> e & 1u) {
      ++cnt;
      int x = g.ln[e].u, y = g.ln[e].v;
      while (uf[x] != x) x = uf[x];
      while (uf[y] != y) y = uf[y];
      if (x != y) { uf[x] = y; ++rank; }
    }
  return cnt - rank;
}

// J(S) = sum_{e in S} J(S\e)/lambda(S\e), J({e}) = 1; J_top = sum_e c_e J(E\e)/lambda(E\e).
// JL(S) = J(S)/lambda(S) is divided once, when J(S) is final (S\e < S), and summed in the order
// of e as before: the same values bit for bit
static void build_J(Surr &g) {
  const uint32_t full = (1u << g.E) - 1u;
  const size_t NS = (size_t)1 << g.E;
  g.JL.assign(NS, 0);
  for (uint32_t S = 1; S < NS; ++S) {
    if (__builtin_popcount(S) == 1) g.J[S] = 1;
    else {
      double s = 0;
      for (int e = 0; e < g.E; ++e)
        if (S >> e & 1u) s += g.JL[S & ~(1u << e)];
      g.J[S] = s;
    }
    g.JL[S] = g.J[S] / g.lam[S];
  }
  g.Jtop = 0;
  g.topw.assign(g.E, 0);
  for (int e = 0; e < g.E; ++e) {
    const uint32_t R = full & ~(1u << e);
    g.topw[e] = g.ctop[e] * (g.E == 1 ? 1 : g.J[R] / g.lam[R]);
    g.Jtop += g.topw[e];
  }
}

// Sizes only (E, L, omega, the constants), no 2^E tables: for drivers that
// size their batches before the adaptation
static bool g_sizes_only = false;

static void build_tables(Surr &g, double soft, bool use_ctop) {
  g.E = (int)g.ln.size();
  if (g.E > MAXE) { fprintf(stderr, "too many lines (%d)\n", g.E); exit(1); }
  const uint32_t full = (g.E >= 32) ? 0xffffffffu : ((1u << g.E) - 1u);
  g.L = loops_of(g, full);
  if (g.E - g.L != g.n) { fprintf(stderr, "surrogate not connected\n"); exit(1); }
  int sumnu = 0;
  for (const Line &l : g.ln) sumnu += l.nu;
  g.om = sumnu - 0.5 * g.d * g.L;
  g.logc = -0.5 * g.d * g.L * std::log(4 * M_PI) + std::lgamma(g.om);
  g.logg0 = 0;
  for (const Line &l : g.ln) {
    g.logc -= std::lgamma(l.nu);
    // d = 1: G0^(1) = e^-mr/(2m), G0^(2) = (1 + mr) e^-mr/(4m^3), G0^(3) = (3 + 3mr + m^2r^2)
    // e^-mr/(16m^5) d = 3: G0^(1) = e^-mr/(4 pi r), G0^(2) = e^-mr/(8 pi m), G0^(3) = (1 + mr)
    // e^-mr/(32 pi m^3)
    if (g.d == 3)
      g.logg0 -= l.nu == 1 ? std::log(4 * M_PI) : l.nu == 2 ? std::log(8 * M_PI * l.m)
                                                          : std::log(32 * M_PI * std::pow(l.m, 3));
    else
      g.logg0 -= l.nu == 1 ? std::log(2 * l.m) : l.nu == 2 ? std::log(4 * std::pow(l.m, 3))
                                                           : std::log(16 * std::pow(l.m, 5));
  }
  if (g_sizes_only) return;
  const size_t NS = (size_t)1 << g.E;
  g.lam.assign(NS, 0);
  g.om_s.assign(NS, 0);
  g.J.assign(NS, 0);
  for (uint32_t S = 1; S < NS; ++S) {
    int nu = 0;
    for (int e = 0; e < g.E; ++e)
      if (S >> e & 1u) nu += g.ln[e].nu;
    g.om_s[S] = nu - 0.5 * g.d * loops_of(g, S);
    if (S != full && g.om_s[S] <= 0) { fprintf(stderr, "omega <= 0: UV divergent subgraph\n"); exit(1); }
    g.lam[S] = soft * g.om_s[S];
  }
  g.ctop.assign(g.E, 1);
  for (int e = 0; e < g.E; ++e)
    if (use_ctop) g.ctop[e] = std::pow(g.ln[e].m, -2 * g.om);
  build_J(g);
}

// one draw of (alpha, x) from the surrogate's tropical density; returns log [g_par/p]
struct Draw {
  double x[MAXN][3]; // d = 1: x[v][0] only
  double logw;
  int top;
  uint32_t chS[MAXE]; // the chain: level subsets S_j and their gaps y_j (E - 1 of them)
  double chy[MAXE];
};

// uniforms: a Philox stream, or the coordinates of one (randomly shifted, tent-transformed) lattice
// point; the number of uniforms per sample is fixed for a surrogate (no rejection), so the tropical
// map is a change of variables of the unit cube of that dimension
struct USrc {
  RbStream *rs = nullptr;
  const double *u = nullptr;
  int k = 0, dim = 0;
  double next() {
    if (!u) return rb_next(rs);
    if (k >= dim) { fprintf(stderr, "lattice dimension exceeded\n"); exit(1); }
    return u[k++];
  }
};

static inline void normals(USrc *rs, double *z, int k) {
  for (int i = 0; i < k; i += 2) {
    const double u1 = rs->next(), u2 = rs->next();
    const double r = std::sqrt(-2 * std::log(u1)), ph = 2 * M_PI * u2;
    z[i] = r * std::cos(ph);
    if (i + 1 < k) z[i + 1] = r * std::sin(ph);
  }
}

static void draw(const Surr &g, USrc *rs, Draw &D) {
  const int E = g.E, n = g.n;
  double la[MAXE];
  int ord[MAXE];
  uint32_t S = (1u << E) - 1u;
  // top line
  double target = rs->next() * g.Jtop, acc = 0;
  int top = -1;
  for (int e = 0; e < E; ++e) {
    acc += g.topw[e];
    if (acc >= target || e == E - 1) { top = e; break; }
  }
  la[top] = 0;
  ord[E - 1] = top;
  S &= ~(1u << top);
  double cum = 0, dly = 0;
  for (int k = E - 2; k >= 0; --k) {
    const double lv = std::log(rs->next());
    cum += lv / g.lam[S];
    dly += (g.lam[S] - g.om_s[S]) * (-lv / g.lam[S]);
    D.chS[k] = S;
    D.chy[k] = -lv / g.lam[S];
    int e = -1;
    if (k == 0) e = __builtin_ctz(S);
    else {
      target = rs->next() * g.J[S];
      acc = 0;
      uint32_t T = S;
      while (T) {
        const int b = __builtin_ctz(T);
        T &= T - 1;
        acc += g.J[S & ~(1u << b)] / g.lam[S & ~(1u << b)];
        if (acc >= target || T == 0) { e = b; break; }
      }
    }
    la[e] = cum;
    ord[k] = e;
    S &= ~(1u << e);
  }
  // mass factor and the scale t ~ Gamma(omega, M)
  double M = 0, av[MAXE];
  for (int e = 0; e < E; ++e) {
    av[e] = la[e] == 0 ? 1 : std::exp(la[e]);
    M += g.ln[e].m * g.ln[e].m * av[e];
  }
  const int ki = (int)std::floor(g.om + 1e-9);
  const bool half = g.om - ki > 0.25;
  double gsum = 0;
  for (int i = 0; i < ki; i += 8) { // -log of products of up to 8 uniforms (> 2^-430: no underflow)
    double p = 1;
    for (int j = i; j < ki && j < i + 8; ++j) p *= rs->next();
    gsum -= std::log(p);
  }
  const int dd = g.d, nz = dd * n;
  double z[3 * MAXN + 2];
  normals(rs, z, nz + (half ? 1 : 0));
  if (half) gsum += 0.5 * z[nz] * z[nz];
  const double t = gsum / M, lt = std::log(t);
  // Kruskal minimum spanning tree in the sampled (ascending) order: psi^tr = prod_{e not in T} a_e
  int uf[MAXN + 1];
  for (int i = 0; i <= n; ++i) uf[i] = i;
  double ltree = 0; // sum_{e in T} log a_e
  for (int k = 0; k < E; ++k) {
    const int e = ord[k];
    int x = g.ln[e].u, y = g.ln[e].v;
    while (uf[x] != x) x = uf[x];
    while (uf[y] != y) y = uf[y];
    if (x != y) { uf[x] = y; ltree += la[e]; }
  }
  // star-mesh elimination of the free vertices 0..n-1 with weights w_e = 1/(4 t a_e)
  double W[MAXN + 1][MAXN + 1];
  for (int i = 0; i <= n; ++i)
    for (int j = 0; j <= n; ++j) W[i][j] = 0;
  for (int e = 0; e < E; ++e) {
    const double w = 0.25 / (t * av[e]);
    W[g.ln[e].u][g.ln[e].v] += w;
    W[g.ln[e].v][g.ln[e].u] += w;
  }
  double coef[MAXN][MAXN + 1], sd[MAXN], logdet = 0;
  for (int v = 0; v < n; ++v) {
    double Dv = 0;
    for (int u = v + 1; u <= n; ++u) Dv += W[v][u];
    logdet += std::log(Dv);
    sd[v] = 1 / std::sqrt(2 * Dv);
    for (int u = v + 1; u <= n; ++u) coef[v][u] = W[v][u] / Dv;
    for (int u = v + 1; u <= n; ++u)
      for (int u2 = u + 1; u2 <= n; ++u2) {
        const double add = W[u][v] * coef[v][u2];
        W[u][u2] += add;
        W[u2][u] += add;
      }
  }
  // positions, root last: the same Gaussian in each of the d coordinates
  for (int c = 0; c < dd; ++c) {
    double xs[MAXN + 1];
    xs[n] = 0;
    for (int v = n - 1; v >= 0; --v) {
      double m = 0;
      for (int u = v + 1; u <= n; ++u) m += coef[v][u] * xs[u];
      xs[v] = m + sd[v] * z[c * n + v];
    }
    for (int v = 0; v < n; ++v) D.x[v][c] = xs[v];
  }
  // log psi/psi^tr = log det Lambda(w) + n log(4t) + sum_{e in T} log a_e
  const double lratio = logdet + n * (std::log(4.0) + lt) + ltree;
  D.top = top;
  D.logw = g.logc + std::log(g.Jtop / g.ctop[top]) - 0.5 * g.d * lratio - g.om * std::log(M) + dly;
}

static inline double dist(int d, const double (*x)[3], int n, int u, int v) {
  if (d == 1) return std::fabs((u < n ? x[u][0] : 0) - (v < n ? x[v][0] : 0));
  double s = 0;
  for (int c = 0; c < 3; ++c) {
    const double t = (u < n ? x[u][c] : 0) - (v < n ? x[v][c] : 0);
    s += t * t;
  }
  return std::sqrt(s);
}
static inline double logg_of(const Surr &g, const double (*x)[3]) {
  double s = g.logg0, poly = 1;
  for (const Line &l : g.ln) {
    const double r = dist(g.d, x, g.n, l.u, l.v), mr = l.m * r;
    s -= mr;
    if (g.d == 3) {
      if (l.nu == 1) poly *= r; // 1/r
      else if (l.nu == 3) poly /= 1 + mr;
      if (poly < 1e-150 || poly > 1e150) { s -= std::log(poly); poly = 1; }
    } else if (l.nu == 2) poly *= 1 + mr;
    else if (l.nu == 3) poly *= 3 + mr * (3 + mr);
  }
  if (g.d == 3) return s - std::log(poly);
  return poly == 1 ? s : s + std::log(poly);
}

// The integrand.
// f = e^(-R) * ft[gauge], R = sum_{non-self edges} |dx| + sum_v rate_v |x_v|
static void integrand1c(const Spec &s, const double (*x3)[3], double *ft, double &R) {
  double x[MAXN];
  for (int v = 0; v < s.n; ++v) x[v] = x3[v][0];
  VtxVal vv[MAXN];
  for (int v = 0; v < s.n; ++v) vv[v] = vtx(x[v]);
  double wv = 1;
  R = 0;
  for (int v = 0; v < s.n; ++v) {
    for (int c : s.fac[v]) wv *= factor(c, vv[v]);
    R += s.rate[v] * vv[v].ax;
  }
  for (const auto &p : s.r2) wv *= (x[p.first] - x[p.second]) * (x[p.first] - x[p.second]);
  // low: x_hat_i . x_hat_j = sign x_i sign x_j in d = 1
  for (const auto &p : s.dots) wv *= (x[p.first] > 0 ? 1. : x[p.first] < 0 ? -1. : 0.) *
      (x[p.second] > 0 ? 1. : x[p.second] < 0 ? -1. : 0.);
  const int ne = (int)s.e.size();
  double kb[16], hb[16], gp[16], eh[16]; // gauge-free scaled K, H, and the scaled rank-1 gauge piece
  double yk[16][3], yh[16][3], yg[16][3]; // low: the three kernels of a Y line
  for (int i = 0; i < ne; ++i) {
    const Edge &e = s.e[i];
    if (e.t == 6) { kb[i] = hb[i] = gp[i] = 0; eh[i] = 1; continue; } // low: R lines (integrand1 wrapper)
    if (e.t == 5) { // low: Y = K_a K_b K_c - G0^3 from the three kernels
      const VtxVal &A0 = vv[e.a], &B0 = vv[e.b];
      const VtxVal &A = A0.x <= B0.x ? A0 : B0, &B = A0.x <= B0.x ? B0 : A0;
      const double r = B.x - A.x;
      const double sc = A.x * B.x >= 0 ? (A.ax < B.ax ? A.e2 : B.e2) : 1;
      for (int k = 0; k < 3; ++k) {
        if (A.x + B.x >= 0) kern(e.y[k], r, A.om, B.om, B.op, yk[i][k], yh[i][k]);
        else kern(e.y[k], r, B.op, A.op, A.om, yk[i][k], yh[i][k]);
        yg[i][k] = (e.y[k] == 0 ? A.dphi * B.dphi : A.phi * B.phi) * sc;
      }
      R += 3 * r;
      kb[i] = hb[i] = gp[i] = 0;
      eh[i] = 1;
      continue;
    }
    const int kt = e.t >= 3 ? e.t - 3 : e.t; // H, HT self-loops from the kernels of L, L_T
    const VtxVal &A0 = vv[e.a], &B0 = vv[e.b];
    const VtxVal &A = A0.x <= B0.x ? A0 : B0, &B = A0.x <= B0.x ? B0 : A0; // A.x <= B.x
    const double r = B.x - A.x;
    if (A.x + B.x >= 0) kern(kt, r, A.om, B.om, B.op, kb[i], hb[i]);
    else kern(kt, r, B.op, A.op, A.om, kb[i], hb[i]); // reflected: (x, y) -> (-y, -x)
    if (e.a != e.b) R += r;
    // e^(r - |x| - |y|) = e^(-2 min(|x|, |y|)) on the same side of the centre, 1 across it
    const double sc = A.x * B.x >= 0 ? (A.ax < B.ax ? A.e2 : B.e2) : 1;
    gp[i] = (kt == 0 ? A.dphi * B.dphi : A.phi * B.phi) * sc;
    eh[i] = e.t >= 3 ? std::exp(2 * A0.ax) : 1; // H(x,x) ~ e^-2|x|: scaled by e^(2|x|) (rate 2)
  }
  for (int g = 0; g < NG; ++g) {
    if (!s.sub) {
      double p = wv;
      for (int i = 0; i < ne; ++i) {
        const int t = s.e[i].t;
        if (t == 6) continue;
        if (t == 5) { // low: Y, scaled G0 = 1/2
          double H[3];
          for (int k = 0; k < 3; ++k) H[k] = yh[i][k] + (s.e[i].y[k] == 0 ? ST[g] : SR[g]) * yg[i][k];
          const double gg = 0.5;
          p *= gg * gg * (H[0] + H[1] + H[2]) + gg * (H[0] * H[1] + H[0] * H[2] + H[1] * H[2]) + H[0] * H[1] * H[2];
          continue;
        }
        if (t >= 3) p *= (hb[i] + (t == 3 ? ST[g] : SR[g]) * gp[i]) * eh[i];
        else p *= kb[i] + (t == 0 ? ST[g] : SR[g]) * gp[i];
      }
      ft[g] = p;
    } else {
      // prod K - prod G0 = sum_k (prod_{j<k} K_j) H_k (prod_{j>k} G0_j), scaled G0 = 1/2
      double sum = 0, pre = 1;
      int nl = 0; // low: R lines are not part of prod K - prod G0
      for (int k = 0; k < ne; ++k)
        if (s.e[k].t != 6) ++nl;
      for (int k = 0, q = 0; k < ne; ++k) {
        if (s.e[k].t == 6) continue;
        const double add = (s.e[k].t == 0 ? ST[g] : SR[g]) * gp[k];
        const double K = kb[k] + add, H = hb[k] + add;
        sum += pre * H * std::pow(0.5, nl - 1 - q);
        pre *= K;
        ++q;
      }
      ft[g] = wv * sum;
    }
  }
}

// d = 3: f = e^(-R) ft, R = sum_edges rho_e + sum_v p_v r_v; ft[0] delta-delta (L_perp, L_T perp),
// ft[1] gaussian-delta (L_orth, L_T perp), from kern.hpp's Kern::pair (exactly as qmc.cpp
// evaluates them)
static const Kern *gK = nullptr;
static int gD = 1;
// The coincident H = L - G0 at x (radius r, Phi f, Phi' fp), unscaled: kern.hpp's
// Kern::pair at rho = 0 without G (r' = r, z = 1, sigma = theta = 0, e^-rho = 1; the (rho_i rho_j
// d_i d_j V) term vanishes)
static void hxx3(const Kern &K, double r, double f, double fp, double &hperp, double &horth, double &ht) {
  const double S = 1 / (8 * M_PI), f2 = 0.5 * (f * f + f * f);
  double hs1 = 0, hs3 = 0;
  if (K.tl.hsub) {
    const double mu = K.tl.mu, m = 0.5 * std::sqrt(std::max(0., r * r + r * r + 2 * r * r));
    double F, Fp;
    K.phi(m, F, Fp);
    const double Fpp = m > 1e-6 ? -2 * Fp / m + F - F * F * F : (F - F * F * F) / 3;
    const double V = F * F, V1 = 2 * F * Fp, V2 = 2 * (Fp * Fp + F * Fpp);
    const double lap = m > 1e-6 ? V2 + 2 * V1 / m : 3 * V2, c3 = 1 / (mu * mu * mu);
    const double a1 = (V - f2) / (8 * M_PI * mu) + c3 * lap / (96 * M_PI);
    const double a2 = c3 * V * V / (32 * M_PI);
    hs1 = a1 + a2;
    hs3 = 3 * a1 + 9 * a2;
  }
  horth = 3 * f2 * S + hs3 + K.tl.eval(r, r, 0);
  hperp = horth - fp * fp / (K.A * K.A);
  ht = f2 * S + hs1 + K.tt.eval(r, r, 0) - f * f / (K.I2 * K.I2);
}
// H = K - G0 of a pair of distinct points (unscaled), kern.hpp's Kern::pair without G
static void pairh3(const Kern &K, double r, double f, double fp, double rp, double g, double gp, double rho,
    double th, double z, double e1, bool needl, bool needt, double &hperp, double &horth, double &ht) {
  const double S = e1 / (8 * M_PI), f2 = 0.5 * (f * f + g * g);
  double hs1 = 0, hs3 = 0;
  if (K.tl.hsub) {
    const double mu = K.tl.mu, m = 0.5 * std::sqrt(std::max(0., r * r + rp * rp + 2 * r * rp * z));
    double F, Fp;
    K.phi(m, F, Fp);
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
    const double emu = mu == 4 ? (e1 * e1) * (e1 * e1) : std::exp(-mu * rho), c3 = (1 + mu * rho) / (mu * mu * mu);
    const double a1 = (V - f2) / (8 * M_PI * mu) + c3 * lap / (96 * M_PI) + rr / (192 * M_PI * mu);
    const double a2 = c3 * V * V / (32 * M_PI);
    hs1 = emu * (a1 + a2);
    hs3 = emu * (3 * a1 + 9 * a2);
  }
  if (needl) {
    horth = 3 * f2 * S + hs3 + K.tl.eval(r, rp, th);
    hperp = horth - z * fp * gp / (K.A * K.A);
  }
  if (needt) ht = f2 * S + hs1 + K.tt.eval(r, rp, th) - f * g / (K.I2 * K.I2);
}
// The kernels of a pair with one point beyond the table (r or r' >= rmax, where kern.hpp's
// R2 is 0 and L - G0 would be left with W K2 ~ e^-rho, while the true H = L - G0 decays as c
// e^-r'/r'): the orth parts of H (3 Phi^2 K2 + Hs + R2 for L, Phi^2 K2 + Hs1 + R2_T for L_T) taken
// at the point moved along its ray to the radius rb (the third-to-last grid radius) and continued
// as H(rho) = H(rho_b) G0(rho)/G0(rho_b); 0 if both points are beyond rb; the rank-one gauge parts
// exact. Unscaled; the caller scales by e^(+rho).
static void pairtail3(const Kern &K, double r, double f, double fp, double rp, double g, double gp, double rho,
    double th, double z, double e1, double &lperp, double &lorth, double &ltperp, double &hperp, double &horth,
    double &htperp) {
  const double rb = K.tl.r_of((K.tl.nr - 3) * K.tl.h);
  double ho = 0, hto = 0;
  if (std::min(r, rp) < rb) {
    const double rn = r < rp ? r : rp, fn = r < rp ? f : g;
    double fb, fpb;
    K.phi(rb, fb, fpb);
    const double rhob = std::sqrt(std::max(0., rn * rn + rb * rb - 2 * rn * rb * z)), e1b = std::exp(-rhob);
    const double S = e1b / (8 * M_PI), f2 = 0.5 * (fn * fn + fb * fb);
    double hs1 = 0, hs3 = 0;
    if (K.tl.hsub) {
      const double mu = K.tl.mu, m = 0.5 * std::sqrt(std::max(0., rn * rn + rb * rb + 2 * rn * rb * z));
      double F, Fp;
      K.phi(m, F, Fp);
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
      const double emu = mu == 4 ? (e1b * e1b) * (e1b * e1b) : std::exp(-mu * rhob), c3 = (1 + mu * rhob) / (mu * mu * mu);
      const double a1 = (V - f2) / (8 * M_PI * mu) + c3 * lap / (96 * M_PI) + rr / (192 * M_PI * mu);
      const double a2 = c3 * V * V / (32 * M_PI);
      hs1 = emu * (a1 + a2);
      hs3 = emu * (3 * a1 + 9 * a2);
    }
    const double ratio = (e1 / rho) * (rhob / e1b);
    ho = (3 * f2 * S + hs3 + K.tl.eval(rn, rb, th)) * ratio;
    hto = (f2 * S + hs1 + K.tt.eval(rn, rb, th)) * ratio;
  }
  const double G = e1 / (4 * M_PI * rho);
  horth = ho;
  hperp = ho - z * fp * gp / (K.A * K.A);
  htperp = hto - f * g / (K.I2 * K.I2);
  lorth = G + horth;
  lperp = G + hperp;
  ltperp = G + htperp;
}
static void integrand3c(const Spec &s, const double (*x)[3], double *ft, double &R) {
  const Kern &K = *gK;
  const double rmx = K.tl.rmax();
  double r[MAXN], f[MAXN], fp[MAXN];
  double wv = 1, hd = 1, hg = 1; // Hd, hg the H, HT self-loop factors of the gauges dd, gd
  R = 0;
  for (int v = 0; v < s.n; ++v) {
    r[v] = std::sqrt(x[v][0] * x[v][0] + x[v][1] * x[v][1] + x[v][2] * x[v][2]);
    K.phi(r[v], f[v], fp[v]);
    if (s.pw[v]) {
      const double fs = f[v] * std::exp(r[v]); // Phi e^r
      for (int p = 0; p < s.pw[v]; ++p) wv *= fs;
      R += s.pw[v] * r[v];
    }
    // The other vertex factors in a fixed order (G0r, x2, xdPhi, H, HT), whatever their
    // order in the key
    for (int q = 0; q < s.ng0r[v]; ++q) { wv /= 4 * M_PI * r[v]; R += r[v]; }
    for (int q = 0; q < s.nx2[v]; ++q) wv *= r[v] * r[v];
    for (int q = 0; q < s.nxd[v]; ++q) { wv *= r[v] * fp[v] * std::exp(r[v]); R += r[v]; } // r Phi' e^r
    for (int q = 0; q < s.nr1[v]; ++q) wv *= r[v]; // low: rPhi's r
    if (s.nH[v] + s.nHT[v]) {
      double hp, ho, ht;
      hxx3(K, r[v], f[v], fp[v], hp, ho, ht);
      const double e2 = std::exp(2 * r[v]);
      for (int q = 0; q < s.nH[v]; ++q) { hd *= hp * e2; hg *= ho * e2; R += 2 * r[v]; }
      for (int q = 0; q < s.nHT[v]; ++q) { hd *= ht * e2; hg *= ht * e2; R += 2 * r[v]; }
    }
    // the integrated leaves of v (scaled by e^(kappa r))
    for (size_t q = 0; q < s.tab[v].size(); ++q) {
      double fd, fg;
      lf_eval(gLeaf.v.data(), gLeaf.n, gLeaf.im, gLeaf.blk, gLeaf.h, gLeaf.c, s.tab[v][q], r[v],
          &fd, &fg);
      hd *= fd;
      hg *= fg;
      R += s.tabk[v][q] * r[v];
    }
  }
  // low: (x_i - x_j)^2 weights, x_hat_i . x_hat_j contractions
  for (const auto &q : s.r2) {
    const int i = q.first, j = q.second;
    const double dx = x[i][0] - x[j][0], dy = x[i][1] - x[j][1], dz = x[i][2] - x[j][2];
    wv *= dx * dx + dy * dy + dz * dz;
  }
  for (const auto &q : s.dots) {
    const int i = q.first, j = q.second;
    const double rr = r[i] * r[j];
    wv *= rr > 0 ? (x[i][0] * x[j][0] + x[i][1] * x[j][1] + x[i][2] * x[j][2]) / rr : 0.;
  }
  const int np = (int)s.pr.size();
  double lp[16], lo[16], lt[16], g0[16], hp[16], ho[16], hT[16];
  for (int p = 0; p < np; ++p) {
    const int i = s.pr[p].first, j = s.pr[p].second;
    const double dx = x[i][0] - x[j][0], dy = x[i][1] - x[j][1], dz = x[i][2] - x[j][2];
    const double rho = std::sqrt(dx * dx + dy * dy + dz * dz), e1 = std::exp(-rho);
    double z = 1, th = 0;
    if (r[i] > 0 && r[j] > 0) {
      const double dot = x[i][0] * x[j][0] + x[i][1] * x[j][1] + x[i][2] * x[j][2];
      z = dot / (r[i] * r[j]);
      const double ai = 1 / r[i], aj = 1 / r[j], ux = x[i][0] * ai - x[j][0] * aj, uy = x[i][1] * ai - x[j][1] * aj,
                   uz = x[i][2] * ai - x[j][2] * aj;
      th = K.tl.svar ? std::min(1., 0.5 * std::sqrt(ux * ux + uy * uy + uz * uz))
                     : 2 * std::asin(std::min(1., 0.5 * std::sqrt(ux * ux + uy * uy + uz * uz)));
    }
    double a = 0, b = 0, c = 0, ha = 0, hb = 0, hc = 0;
    if (r[i] < rmx && r[j] < rmx) {
      K.pair(r[i], f[i], fp[i], r[j], f[j], fp[j], rho, th, z, e1, s.phasL[p], s.phasT[p], a, b, c);
      if (s.sub || s.pY[p]) // H = K - G0 for the telescoping; low: and for Y
        pairh3(K, r[i], f[i], fp[i], r[j], f[j], fp[j], rho, th, z, e1, s.phasL[p], s.phasT[p], ha, hb, hc);
    } else pairtail3(K, r[i], f[i], fp[i], r[j], f[j], fp[j], rho, th, z, e1, a, b, c, ha, hb, hc);
    const double sc = 1 / e1; // e^(+rho)
    lp[p] = a * sc;
    lo[p] = b * sc;
    lt[p] = c * sc;
    g0[p] = 1 / (4 * M_PI * rho);
    R += s.pmult[p] * rho;
    if (s.sub || s.pY[p]) {
      hp[p] = ha * sc;
      ho[p] = hb * sc;
      hT[p] = hc * sc;
    }
  }
  const double Wd = wv * hd, Wg = wv * hg;
  if (!s.sub) {
    double Fd = Wd, Fg = Wg;
    for (size_t e = 0; e < s.e.size(); ++e) {
      if (s.e[e].a == s.e[e].b || s.e[e].t == 6) continue;
      const int p = s.epair[e];
      if (s.e[e].t == 5) { // low: Y = (G + H_a)(G + H_b)(G + H_c) - G^3, scaled (G = g0)
        double Hd[3], Hg[3];
        for (int k = 0; k < 3; ++k) {
          Hd[k] = s.e[e].y[k] ? hT[p] : hp[p];
          Hg[k] = s.e[e].y[k] ? hT[p] : ho[p];
        }
        const double gg = g0[p];
        Fd *= gg * gg * (Hd[0] + Hd[1] + Hd[2]) + gg * (Hd[0] * Hd[1] + Hd[0] * Hd[2] + Hd[1] * Hd[2]) +
            Hd[0] * Hd[1] * Hd[2];
        Fg *= gg * gg * (Hg[0] + Hg[1] + Hg[2]) + gg * (Hg[0] * Hg[1] + Hg[0] * Hg[2] + Hg[1] * Hg[2]) +
            Hg[0] * Hg[1] * Hg[2];
        continue;
      }
      if (s.e[e].t == 2) { Fd *= g0[p]; Fg *= g0[p]; }
      else if (s.e[e].t) { Fd *= lt[p]; Fg *= lt[p]; }
      else { Fd *= lp[p]; Fg *= lo[p]; }
    }
    ft[0] = Fd;
    ft[1] = Fg;
  } else {
    // Prod K - prod G0 = sum_k (prod_{j<k} K_j) H_k (prod_{j>k} G0_j) over the lines
    // (scaled: G0 = g0)
    int idx[MAXE], m = 0;
    for (size_t e = 0; e < s.e.size(); ++e)
      if (s.e[e].a != s.e[e].b && s.e[e].t != 6) idx[m++] = (int)e;
    double suf[MAXE + 1];
    suf[m] = 1;
    for (int k = m - 1; k >= 0; --k) suf[k] = suf[k + 1] * g0[s.epair[idx[k]]];
    double sd = 0, sg = 0, pd = 1, pg = 1;
    for (int k = 0; k < m; ++k) {
      const int p = s.epair[idx[k]], t = s.e[idx[k]].t;
      double Kd, Kg, Hd, Hg;
      if (t == 2) { Kd = Kg = g0[p]; Hd = Hg = 0; }
      else if (t) { Kd = Kg = lt[p]; Hd = Hg = hT[p]; }
      else { Kd = lp[p]; Kg = lo[p]; Hd = hp[p]; Hg = ho[p]; }
      sd += pd * Hd * suf[k + 1];
      sg += pg * Hg * suf[k + 1];
      pd *= Kd;
      pg *= Kg;
    }
    ft[0] = Wd * sd;
    ft[1] = Wg * sg;
  }
  ft[2] = ft[3] = 0;
}
// low: the R lines. int dx_b R(x_a - x_b) F(x_b) = int dz G0^3(z) [F(x_a + z)/2 + F(x_a - z)/2 -
// F(x_a)], z = x_b - x_a (R = G0^3 - k0 delta, k0 = int G0^3): the integrand without the R lines
// (the core) at the sampled point, at the mover reflected through the anchor and at the mover on
// the anchor, times G0^3 at the sampled distance (two R lines: the 9 products; their movers are
// distinct and no anchor); the remainder is O(z^2) G0^3 ~ 1/z
static inline void integrand_core(const Spec &s, const double (*x)[3], double *ft, double &R) {
  if (gD == 3) integrand3c(s, x, ft, R);
  else integrand1c(s, x, ft, R);
}
static inline void integrand(const Spec &s, const double (*x)[3], double *ft, double &R) {
  const int nR = (int)s.Rl.size();
  if (!nR) { integrand_core(s, x, ft, R); return; }
  double y[MAXN][3], g3 = 1, R3 = 0;
  for (int k = 0; k < nR; ++k) {
    const int a = s.Rl[k].first, b = s.Rl[k].second;
    const double rho = dist(gD, x, s.n, a, b);
    const double g = gD == 3 ? 1 / (4 * M_PI * rho) : 0.5;
    g3 *= g * g * g;
    R3 += 3 * rho;
  }
  double acc[NG] = {0, 0, 0, 0}, R0 = 0;
  const int ncfg = nR == 1 ? 3 : 9;
  for (int cfg = 0; cfg < ncfg; ++cfg) {
    for (int v = 0; v < s.n; ++v)
      for (int c = 0; c < 3; ++c) y[v][c] = x[v][c];
    double coef = 1;
    for (int k = 0, q = cfg; k < nR; ++k, q /= 3) {
      const int a = s.Rl[k].first, b = s.Rl[k].second, m = q % 3;
      if (m == 1)
        for (int c = 0; c < 3; ++c) y[b][c] = 2 * x[a][c] - x[b][c];
      else if (m == 2)
        for (int c = 0; c < 3; ++c) y[b][c] = x[a][c];
      coef *= m == 2 ? -1. : 0.5;
    }
    double fc[NG], Rc;
    integrand_core(s, y, fc, Rc);
    if (cfg == 0) R0 = Rc;
    const double sc = coef * std::exp(R0 - Rc);
    for (int g = 0; g < NG; ++g) acc[g] += sc * fc[g];
  }
  for (int g = 0; g < NG; ++g) ft[g] = g3 * acc[g];
  R = R0 + R3;
}

// Options.
struct Opt {
  long long N = 1000000;
  uint64_t seed = 1;
  char mode = 'A';
  double soft = 1, mu = 1, mart = 1, lam = 1;
  bool merge = false, ctop = true, artmix = true, mixab = false, ztest = false;
  bool subnu = false; // subG0 surrogates as the mixture over pairs with nu = 2 on one line
  int artv = 0, d = 1, topk = 2000, adapt = 0;
  long long apilot = 10000;
  double dbg = 0;
  bool atz = true; // adapt on g_par/p alone (true) or on |w| (false)
  bool ckpt = false; // running estimates on stderr
  double lamcap = 1.75; // adapted lambda(S) <= lamcap omega(S) (<= 1: g_par/p bounded)
  double soft2 = 0, pi2 = 0.5; // second component: root lines of scale soft2, share pi2
  std::string nu = "none"; // propagator-power components: none, cut (nu = 2 on the lines across a cut)
  double nupi = 0.25; // share of the nu = 1 component when --nu cut
  int qmc = 0; // randomised QMC with this many shifts (0: Monte Carlo)
  int kp = 0; // Kleiss-Pittau rounds for the mixture shares
  double cpat = 1; // --nu pat: coefficient of every nu = 2 line
  double m2 = 0; // --nu pat: mass of the nu = 2 lines (0: the same as the nu = 1 ones)
  long long kpilot = 0; // pilot samples per component of the Kleiss-Pittau rounds (0: apilot)
  // --rsurr: the surrogate of the R lines (0: one line, the default; 1: two lines; 2: two lines and a
  // line from the anchor to every other point tied to the mover, and a subG0 term's artificial
  // root line at the anchor)
  int rsurr = 0;
  std::set<int> ids;
  std::string histfile, tab; // tab: the kernel table (kern.hpp; d = 3)
};

static void usage() {
  fprintf(stderr,
      "usage: trop3p KEYS OUT [options]\n"
      "  --n N         samples per spec (default 1e6)\n"
      "  --seed S      Philox seed (default 1)\n"
      "  --mode A|B    root lines: one of mass s k (A) or k of mass s (B) (default A)\n"
      "  --soft s      root-line mass scale s (default 1)\n"
      "  --mu m        mass of the lines of G (default 1)\n"
      "  --merge       parallel lines of G -> one line of mass mu * multiplicity\n"
      "  --mart m      mass of the artificial root line of sub terms (default 1)\n"
      "  --artv v      artificial root at vertex v only (default: mixture over the vertices)\n"
      "  --mixab       non-sub terms: mixture of modes A and B (half each)\n"
      "  --subnu       sub terms: one component per distinct pair of points, nu = 2 on its first line\n"
      "  --lam s       tropical exponents lambda = s omega (default 1)\n"
      "  --adapt K     K rounds of pilot samples adapting lambda(S) and the top weights (cross entropy)\n"
      "  --apilot P    pilot samples per round and component (default 10000)\n"
      "  --lamcap x    adapted lambda(S) <= x omega(S) (default 1.75; <= 1 keeps g_par/p bounded)\n"
      "  --ckpt        running estimates (n = 1, 3 x 10^k) on stderr (one component)\n"
      "  --soft2 s2    a second mixture component with root lines of scale s2 (the core); --pi2 p its share\n"
      "  --atarget z|f adapt to g_par (z, default) or to |w| (f)\n"
      "  --nu cut      mixture components with nu = 2 on the lines across each bipartition of the vertices\n"
      "                (lines straddling the centre: L ~ G0 (6r - 8)); --nupi p: share of the nu = 1 one\n"
      "  --qmc S       randomised QMC: Korobov lattices (P2 criterion), S random shifts, tent transform\n"
      "  --kp K        K rounds of Kleiss-Pittau adaptation of the mixture shares (after --adapt)\n"
      "  --nu cut3     as cut, with nu = 3 on the lines across the cut\n"
      "  --nu pat      every pattern of nu = 1, 2 on the lines of G (2^E_G components), mixture coefficients\n"
      "                cpat^(number of nu = 2 lines): g_mix = prod_lines (G0^(1) + cpat G0^(2)) in product form;\n"
      "                --kp then adapts the sampling shares alone (Neyman); --kpilot P pilot samples per component\n"
      "  --cpat c      coefficient of a nu = 2 line (default 1)\n"
      "  --m2 m        mass of the nu = 2 lines of --nu pat (default: mu)\n"
      "  --noctop      no tropical mass weight of the top line\n"
      "  --ids a,b,..  only these spec ids\n"
      "  --hist FILE   append the log10 |w| histogram (gauge 0) of every spec\n"
      "  --ztest       only E[g_par/p] (the surrogate normalisation), d from --d\n"
      "  --d D         dimension (default 1; 3 needs --tab unless --ztest)\n"
      "  --tab FILE    d = 3 kernel table (kern.hpp format, e.g. build/s3-h025.bin)\n"
      "  --leaf FILE   d = 3 leaf tables (leafbuild): weight factors T<k> of the keys\n"
      "  --rsurr K     the surrogate of an R line: 0 one line (default), 1 two lines,\n"
      "                2 two lines and a line from its anchor to every other point tied to\n"
      "                its mover, and a subG0 term's root line at the anchor\n"
      "                (the cure of the sunset)\n");
  exit(1);
}

// --nu pat: the product-form mixture g_mix = prod_{e < EG} (G0^(1)_e + c G0^(2)_e) prod_{root
// lines} G0^(1); gam = the mixture coefficient of each component (c^|P|), the sampling shares pi
// are separate
struct PatMix {
  bool on = false;
  int EG = 0;
  double c = 1, m2 = 0;
  std::vector<double> gam;
} pm;

// the mixture components of a spec
static std::vector<Surr> surrogates(const Spec &s, const Opt &o, std::vector<double> &pi) {
  pm.on = false;
  if (o.nu == "pat" && (s.sub || o.mixab)) { fprintf(stderr, "--nu pat: not with sub terms or --mixab\n"); exit(1); }
  std::vector<Line> base;
  {
    std::vector<int> cnt((MAXN + 1) * (MAXN + 1), 0);
    for (const Edge &e : s.e)
      if (e.a != e.b) cnt[std::min(e.a, e.b) * (MAXN + 1) + std::max(e.a, e.b)] += e.t == 5 ? 2 : 1; // low: Y 2
    for (int a = 0; a < s.n; ++a)
      for (int b = a + 1; b < s.n; ++b) {
        const int c = cnt[a * (MAXN + 1) + b];
        if (!c) continue;
        if (o.merge) base.push_back({a, b, o.mu * c, 1});
        else
          for (int k = 0; k < c; ++k) base.push_back({a, b, o.mu, 1});
      }
  }
  // --rsurr: the surrogate of the R lines.  Its one
  // line (1/rho) is dominated by G0^3 wherever the mover meets another point tied to it, an
  // infinite variance; --rsurr 1 adds a second line between anchor and mover (1/rho^2), --rsurr 2
  // also a line from the anchor to every other point tied to the mover by a line of the integrand
  // (once per point), after the lines of the graph (the first nb of base, over which the mixture of
  // a subG0 term runs, so that its components stay one per distinct pair) and before the root lines
  const size_t nb = base.size();
  if (o.rsurr && !s.Rl.empty()) {
    for (const auto &am : s.Rl)
      base.push_back({std::min(am.first, am.second), std::max(am.first, am.second), o.mu, 1});
    if (o.rsurr >= 2)
      for (const auto &am : s.Rl) {
        const int a = am.first, b = am.second;
        std::set<int> cs;
        for (const Edge &e : s.e)
          if (e.a != e.b && e.t != 6 && (e.a == b || e.b == b)) {
            const int c = e.a == b ? e.b : e.a;
            if (c != a) cs.insert(c);
          }
        for (int c : cs) base.push_back({std::min(a, c), std::max(a, c), o.mu, 1});
      }
  }
  std::vector<Surr> out;
  std::vector<double> share;
  // every root choice comes with the nu patterns: nu = 1, and (--nu cut) nu = 2 on the lines of G
  // across each bipartition {P, complement} of the vertices (P contains vertex 0)
  auto make = [&](std::vector<Line> ln, const std::string &desc) {
    std::vector<int> cuts = {0};
    if (o.nu == "cut" || o.nu == "cut3")
      for (int P = 1; P < (1 << s.n) - 1; P += 2) cuts.push_back(P);
    if (o.nu == "pat") {
      const int EG = (int)base.size();
      if (EG > 10) { fprintf(stderr, "--nu pat: too many lines (%d)\n", EG); exit(1); }
      pm.on = true;
      pm.EG = EG;
      pm.c = o.cpat;
      pm.m2 = o.m2 > 0 ? o.m2 : o.mu;
      pm.gam.clear();
      for (int P = 0; P < (1 << EG); ++P) {
        Surr g;
        g.n = s.n;
        g.d = o.d;
        g.ln = ln;
        for (int e = 0; e < EG; ++e)
          if (P >> e & 1) { g.ln[e].nu = 2; g.ln[e].m = pm.m2; }
        g.desc = desc + "/pat" + std::to_string(P);
        build_tables(g, o.lam, o.ctop);
        out.push_back(g);
        share.push_back(1.0);
        pm.gam.push_back(std::pow(o.cpat, __builtin_popcount(P)));
      }
      return;
    }
    for (int P : cuts) {
      Surr g;
      g.n = s.n;
      g.d = o.d;
      g.ln = ln;
      bool any = P == 0;
      for (Line &l : g.ln)
        if (P && l.u < s.n && l.v < s.n && ((P >> l.u & 1) != (P >> l.v & 1))) {
          l.nu = o.nu == "cut3" ? 3 : 2;
          any = true;
        }
      if (!any) continue;
      g.desc = desc + (P ? "/cut" + std::to_string(P) : "");
      build_tables(g, o.lam, o.ctop);
      out.push_back(g);
      share.push_back(P == 0 ? 1.0 : -1.0);
    }
  };
  if (s.sub) {
    // --rsurr 2 puts the artificial root line of a subG0 term with an R line
    // at the anchor of its first R line (at vertex artv the weights keep an infinite variance
    // where the anchor and the mover sit near the centre and the other points away from it)
    const int artv = o.rsurr >= 2 && !s.Rl.empty() ? s.Rl[0].first : o.artv;
    for (int v = 0; v < s.n; ++v) {
      if (!o.artmix && v != artv) continue;
      if (o.subnu) { // Nu = 2 on the first line of each distinct pair in turn (base is grouped by pair)
        int np = 0;
        for (size_t e = 0; e < nb; ++e) { // nb: the lines of the graph
          if (e > 0 && base[e].u == base[e - 1].u && base[e].v == base[e - 1].v) continue;
          std::vector<Line> ln = base;
          ln[e].nu = 2;
          ln.push_back({v, s.n, o.mart, 1});
          make(ln, "art" + std::to_string(v) + "/nu2p" + std::to_string(np++));
        }
        continue;
      }
      std::vector<Line> ln = base;
      ln.push_back({v, s.n, o.mart, 1});
      make(ln, "art" + std::to_string(v));
    }
  } else {
    std::vector<char> modes;
    if (o.mixab) modes = {'A', 'B'};
    else modes = {o.mode};
    for (char md : modes) {
      std::vector<Line> ln = base;
      bool root = false;
      for (int v = 0; v < s.n; ++v) {
        if (!s.rate[v]) continue;
        root = true;
        if (md == 'A') ln.push_back({v, s.n, o.soft * s.rate[v], 1});
        else
          for (int k = 0; k < s.rate[v]; ++k) ln.push_back({v, s.n, o.soft, 1});
      }
      // low: a weightless integral that is not a subG0 term (it decays through its Y, R or H-type
      // kernels): the artificial root line of the subG0 terms (vertex --artv, mass --mart)
      if (!root) ln.push_back({o.artv, s.n, o.mart, 1});
      make(ln, std::string("mode") + md);
    }
    if (o.soft2 > 0 && o.nu != "pat") { // a second component with root lines of scale soft2 (the core)
      std::vector<Line> ln = base;
      for (int v = 0; v < s.n; ++v)
        if (s.rate[v]) ln.push_back({v, s.n, o.soft2 * s.rate[v], 1});
      make(ln, "soft2");
    }
  }
  if (pm.on) { // initial sampling shares ~ gam (Kleiss-Pittau / Neyman with --kp)
    double t = 0;
    for (double x : pm.gam) t += x;
    pi.resize(out.size());
    for (size_t c = 0; c < out.size(); ++c) pi[c] = pm.gam[c] / t;
    return out;
  }
  // shares: the nu = 1 components get nupi in all (if there are others), the rest equally
  int n1 = 0, n2 = 0;
  for (double x : share) (x > 0 ? n1 : n2)++;
  pi.resize(out.size());
  for (size_t c = 0; c < out.size(); ++c)
    pi[c] = n2 == 0 ? 1.0 / n1 : share[c] > 0 ? o.nupi / n1 : (1 - o.nupi) / n2;
  if (o.soft2 > 0 && out.size() == 2 && n2 == 0) { pi[0] = 1 - o.pi2; pi[1] = o.pi2; }
  return out;
}

// Accumulation.
struct Acc {
  double n = 0, s = 0, sc = 0, q = 0, qc = 0, q3 = 0, q4 = 0, maxw = 0;
  void add(double w) {
    n += 1;
    neu(s, sc, w);
    neu(q, qc, w * w);
    q3 += w * w * w;
    q4 += w * w * w * w;
    if (std::fabs(w) > maxw) maxw = std::fabs(w);
  }
  static void neu(double &s, double &c, double t) {
    const double y = s + t;
    c += (std::fabs(s) >= std::fabs(t)) ? (s - y) + t : (t - y) + s;
    s = y;
  }
  double mean() const { return (s + sc) / n; }
  double var() const { const double m = mean(); return std::max(0.0, (q + qc) / n - m * m); }
};

// rank-1 Korobov lattices (as qmc.cpp): N prime, generator a among random candidates by
// the P2 criterion with weights 1/2
static bool isprime(uint64_t n) {
  if (n < 2) return false;
  for (uint64_t p = 2; p * p <= n; ++p)
    if (n % p == 0) return false;
  return true;
}
static uint64_t korobov(uint64_t N, int dim, int ncand, uint64_t seed) {
  RbStream st;
  rb_stream_init(&st, seed, 0xC0DEu, N);
  uint64_t best = 1;
  double bc = 1e300;
  for (int c = 0; c < ncand; ++c) {
    const uint64_t a = 2 + (uint64_t)(rb_next(&st) * (N - 3));
    std::vector<uint64_t> z(dim);
    z[0] = 1;
    for (int j = 1; j < dim; ++j) z[j] = (z[j - 1] * a) % N;
    const uint64_t step = std::max<uint64_t>(1, N / 20011); // subsampled criterion for large N
    long double sum = 0;
    double cnt = 0;
    for (uint64_t k = 0; k < N; k += step) {
      double p = 1;
      for (int j = 0; j < dim; ++j) {
        const double x = (double)((k * z[j]) % N) / N;
        p *= 1 + 0.5 * 2 * M_PI * M_PI * (x * x - x + 1. / 6);
      }
      sum += p;
      cnt += 1;
    }
    const double cr = (double)(sum / cnt) - 1;
    if (cr < bc) { bc = cr; best = a; }
  }
  return best;
}

// one sample of component c: weights of the four gauges; false if not finite
static bool sample(const Spec &s, const std::vector<Surr> &G, const std::vector<double> &pi, int c, USrc *rs,
    Draw &D, double *wg) {
  const int C = (int)G.size();
  draw(G[c], rs, D);
  double ft[NG], R;
  integrand(s, D.x, ft, R);
  double sc;
  if (pm.on) {
    // log g_mix + R; lines of G: log[e^-mr (1/(4 pi r) + c/(8 pi m))] (d = 3), root lines nu = 1
    const Surr &g0 = G[0];
    double lgm = R;
    for (int e = 0; e < g0.E; ++e) {
      const Line &l = g0.ln[e];
      const double r = dist(g0.d, D.x, g0.n, l.u, l.v);
      if (g0.d == 3)
        lgm += -l.m * r + std::log(e < pm.EG ? 1 / (4 * M_PI * r) + pm.c * xexp(-(pm.m2 - l.m) * r) / (8 * M_PI * pm.m2)
                                             : 1 / (4 * M_PI * r));
      else
        lgm += -l.m * r + std::log(e < pm.EG ? 1 / (2 * l.m) + pm.c * (1 + l.m * r) / (4 * l.m * l.m * l.m)
                                             : 1 / (2 * l.m));
    }
    sc = xexp(D.logw - lgm) * pm.gam[c] / pi[c];
  } else {
    double lg[MAXC], mx = -1e300;
    for (int k = 0; k < C; ++k) {
      lg[k] = std::log(pi[k]) + logg_of(G[k], D.x) + R;
      mx = std::max(mx, lg[k]);
    }
    double se = 0;
    for (int k = 0; k < C; ++k) se += xexp(lg[k] - mx);
    sc = xexp(D.logw - mx - std::log(se));
  }
  bool ok = std::isfinite(sc);
  for (int g = 0; g < NG; ++g) {
    wg[g] = ft[g] * sc;
    ok = ok && std::isfinite(wg[g]);
  }
  return ok;
}

// cross-entropy adaptation of every component's lambda(S) (weighted mean gap of level S) and top
// weights (weighted share of each top line), on pilot samples weighted by |w| (gauge 0; g_par/p
// alone with --ztest). The pilot streams (2^20 + ...) are disjoint from the production ones.
static void adapt(const Spec &s, std::vector<Surr> &G, const std::vector<double> &pi, const Opt &o,
    uint64_t key64) {
  const int C = (int)G.size();
  for (int it = 0; it < o.adapt; ++it)
    for (int c = 0; c < C; ++c) {
      Surr &g = G[c];
      const int E = g.E;
      if (E < 2) continue;
      const size_t NS = (size_t)1 << E;
      std::vector<double> sw(NS, 0), swy(NS, 0), cnt(NS, 0), wt(E, 0);
      for (long long i = 0; i < o.apilot; ++i) {
        RbStream st;
        rb_stream_init(&st, key64, (1u << 20) + (uint32_t)(it * (C > 64 ? 1024 : 64) + c), (uint64_t)i);
        USrc rs;
        rs.rs = &st;
        Draw D;
        double W, wg[NG];
        if (o.ztest || o.atz) { draw(g, &rs, D); W = xexp(D.logw); }
        else {
          if (!sample(s, G, pi, c, &rs, D, wg)) continue;
          W = std::fabs(wg[0]);
        }
        if (!std::isfinite(W)) continue;
        for (int k = 0; k < E - 1; ++k) {
          sw[D.chS[k]] += W;
          swy[D.chS[k]] += W * D.chy[k];
          cnt[D.chS[k]] += 1;
        }
        wt[D.top] += W;
      }
      for (size_t S = 1; S + 1 < NS; ++S)
        if (cnt[S] >= 20 && swy[S] > 0)
          g.lam[S] = std::min(o.lamcap * g.om_s[S], std::max(0.25 * g.om_s[S], sw[S] / swy[S]));
      build_J(g);
      double tot = 0;
      for (int e = 0; e < E; ++e) tot += wt[e];
      if (tot > 0) {
        const uint32_t full = (uint32_t)(NS - 1);
        for (int e = 0; e < E; ++e) {
          const uint32_t R = full & ~(1u << e);
          g.ctop[e] = std::max(wt[e] / tot, 0.02 / E) * g.lam[R] / g.J[R];
        }
        build_J(g);
      }
    }
}

// Kleiss-Pittau adaptation of the mixture shares: pi_c <- pi_c sqrt(E_c[w^2]) (gauge 0),
// normalised, floored at 0.02/C; K rounds of P pilot samples per component (streams 2^22 + ...)
static void adapt_pi(const Spec &s, const std::vector<Surr> &G, std::vector<double> &pi, const Opt &o,
    uint64_t key64) {
  const int C = (int)G.size();
  if (C < 2) return;
  for (int it = 0; it < o.kp; ++it) {
    std::vector<double> m2(C, 0);
    for (int c = 0; c < C; ++c) {
      double s2 = 0, n = 0;
      const long long P = o.kpilot > 0 ? o.kpilot : o.apilot;
      for (long long i = 0; i < P; ++i) {
        RbStream st;
        rb_stream_init(&st, key64, (1u << 22) + (uint32_t)(it * (C > 64 ? 1024 : 64) + c), (uint64_t)i);
        USrc rs;
        rs.rs = &st;
        Draw D;
        double wg[NG];
        if (!sample(s, G, pi, c, &rs, D, wg)) continue;
        s2 += wg[0] * wg[0];
        n += 1;
      }
      m2[c] = n > 0 ? s2 / n : 0;
    }
    double tot = 0;
    for (int c = 0; c < C; ++c) { pi[c] *= std::sqrt(m2[c]); tot += pi[c]; }
    if (!(tot > 0)) { pi.assign(C, 1.0 / C); return; }
    double t2 = 0;
    for (int c = 0; c < C; ++c) { pi[c] = std::max(pi[c] / tot, 0.02 / C); t2 += pi[c]; }
    for (int c = 0; c < C; ++c) pi[c] /= t2;
  }
}

// exact normalisation of a d = 1 surrogate: sum over the orderings of its n + 1 points (root
// included) of the product over the gaps of 1/(sum of the masses of the lines across the gap),
// times prod_e 1/(2 m_e)
static double exactZ1(const Surr &g) {
  std::vector<int> p(g.n + 1);
  for (int i = 0; i <= g.n; ++i) p[i] = i;
  double Z = 0;
  do {
    int pos[MAXN + 1];
    for (int i = 0; i <= g.n; ++i) pos[p[i]] = i;
    double pr = 1;
    for (int k = 1; k <= g.n; ++k) {
      double c = 0;
      for (const Line &l : g.ln)
        if ((pos[l.u] < k) != (pos[l.v] < k)) c += l.m;
      pr /= c;
    }
    Z += pr;
  } while (std::next_permutation(p.begin(), p.end()));
  for (const Line &l : g.ln) Z /= 2 * l.m;
  return Z;
}

static uint64_t fnv1a(const std::string &s) {
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
  return h;
}

int main(int argc, char **argv) {
  if (argc < 3) usage();
  Opt o;
  for (int i = 3; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() -> std::string { if (i + 1 >= argc) usage(); return argv[++i]; };
    if (a == "--n") o.N = (long long)atof(nx().c_str());
    else if (a == "--seed") o.seed = strtoull(nx().c_str(), 0, 10);
    else if (a == "--mode") o.mode = nx()[0];
    else if (a == "--soft") o.soft = atof(nx().c_str());
    else if (a == "--mu") o.mu = atof(nx().c_str());
    else if (a == "--merge") o.merge = true;
    else if (a == "--mart") o.mart = atof(nx().c_str());
    else if (a == "--artv") { o.artv = atoi(nx().c_str()); o.artmix = false; }
    else if (a == "--mixab") o.mixab = true;
    else if (a == "--subnu") o.subnu = true;
    else if (a == "--lam") o.lam = atof(nx().c_str());
    else if (a == "--adapt") o.adapt = atoi(nx().c_str());
    else if (a == "--apilot") o.apilot = (long long)atof(nx().c_str());
    else if (a == "--noctop") o.ctop = false;
    else if (a == "--ids") { for (const std::string &x : split(nx(), ',')) o.ids.insert(atoi(x.c_str())); }
    else if (a == "--hist") o.histfile = nx();
    else if (a == "--ztest") o.ztest = true;
    else if (a == "--dbg") o.dbg = atof(nx().c_str());
    else if (a == "--atarget") o.atz = nx() == "z";
    else if (a == "--nu") o.nu = nx();
    else if (a == "--qmc") o.qmc = atoi(nx().c_str());
    else if (a == "--kp") o.kp = atoi(nx().c_str());
    else if (a == "--cpat") o.cpat = atof(nx().c_str());
    else if (a == "--m2") o.m2 = atof(nx().c_str());
    else if (a == "--ckpt") o.ckpt = true;
    else if (a == "--lamcap") o.lamcap = atof(nx().c_str());
    else if (a == "--soft2") o.soft2 = atof(nx().c_str());
    else if (a == "--pi2") o.pi2 = atof(nx().c_str());
    else if (a == "--kpilot") o.kpilot = (long long)atof(nx().c_str());
    else if (a == "--nupi") o.nupi = atof(nx().c_str());
    else if (a == "--d") o.d = atoi(nx().c_str());
    else if (a == "--tab") o.tab = nx();
    else if (a == "--rsurr") o.rsurr = atoi(nx().c_str());
    else if (a == "--leaf") {
      const std::string fn = nx();
      if (!gLeaf.load(fn)) {
        fprintf(stderr, "cannot load the leaf tables %s\n", fn.c_str());
        return 1;
      }
    } else usage();
  }
  if (o.d != 1 && o.d != 3) usage();
  if (o.rsurr < 0 || o.rsurr > 2) usage();
  if (gLeaf.ntab && o.d != 3) { fprintf(stderr, "--leaf: d = 3 only\n"); return 1; }
  static Kern kern;
  if (o.d == 3 && !o.ztest) {
    if (o.tab.empty() || !kern.load(o.tab) || kern.d != 3) { fprintf(stderr, "cannot load d = 3 table\n"); return 1; }
    gK = &kern;
  }
  gD = o.ztest ? 1 : o.d;
  std::ifstream in(argv[1]);
  FILE *out = fopen(argv[2], "a");
  FILE *hf = o.histfile.empty() ? 0 : fopen(o.histfile.c_str(), "a");
  if (!in || !out) { fprintf(stderr, "cannot open files\n"); return 1; }
  fprintf(out, "# trop: N %lld seed %llu mode %c soft %g mu %g merge %d mart %g artmix %d artv %d mixab %d lam %g "
      "ctop %d ztest %d d %d\n", o.N, (unsigned long long)o.seed, o.mode, o.soft, o.mu, (int)o.merge, o.mart,
      (int)o.artmix, o.artv, (int)o.mixab, o.lam, (int)o.ctop, (int)o.ztest, o.d);
  if (o.rsurr) fprintf(out, "# trop: R lines' surrogate rsurr %d\n", o.rsurr);
  fflush(out);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ls(line);
    int id;
    std::string key;
    ls >> id >> key;
    if (!o.ids.empty() && !o.ids.count(id)) continue;
    const Spec s = parse_key(id, key);
    if (o.d == 3 && !o.ztest && !s.d3ok) { fprintf(stderr, "spec %d: not a d = 3 spec of trop3p\n", id); continue; }
    std::vector<double> pi;
    std::vector<Surr> G = surrogates(s, o, pi);
    const int C = (int)G.size();
    const double t0 = now();
    const std::clock_t c0 = std::clock();
    std::vector<Acc> acc((size_t)C * NG), accz(C);
    std::priority_queue<double, std::vector<double>, std::greater<double>> heap;
    std::vector<double> hist(200, 0); // log10 |w| from -40 to +40 in steps of 0.4 (gauge 0)
    double nbad = 0, sabsw = 0, sq_str = 0, sq_all = 0, n_str = 0; // share of sum w^2 from straddling samples
    const uint64_t key64 = rb_class_key(o.seed, fnv1a(key));
    if (o.adapt) adapt(s, G, pi, o, key64);
    if (pm.on) {
      // initial sampling shares of the pattern mixture: pi_c ~ gam_c Z_c (the balance heuristic),
      // Z_c from the tropical weights of P pilot draws (streams 2^23 + c)
      const long long P = o.kpilot > 0 ? o.kpilot : o.apilot;
      double tot = 0;
      for (int c = 0; c < C; ++c) {
        double z = 0;
        for (long long i = 0; i < P; ++i) {
          RbStream st;
          rb_stream_init(&st, key64, (1u << 23) + (uint32_t)c, (uint64_t)i);
          USrc rs;
          rs.rs = &st;
          Draw D;
          draw(G[c], &rs, D);
          z += xexp(D.logw) / P;
        }
        pi[c] = pm.gam[c] * z;
        tot += pi[c];
      }
      for (int c = 0; c < C; ++c) pi[c] /= tot;
    }
    if (o.kp) adapt_pi(s, G, pi, o, key64);
    for (int c = 0; c < C; ++c) {
      const long long Nc = (long long)std::llround(pi[c] * o.N);
      for (long long i = 0; i < Nc && !o.qmc; ++i) {
        RbStream st;
        rb_stream_init(&st, key64, (uint32_t)c, (uint64_t)i);
        USrc rs;
        rs.rs = &st;
        Draw D;
        if (o.ztest) {
          draw(G[c], &rs, D);
          accz[c].add(xexp(D.logw));
          continue;
        }
        double wg[NG];
        if (!sample(s, G, pi, c, &rs, D, wg)) { nbad += 1; continue; }
        accz[c].add(xexp(D.logw));
        for (int g = 0; g < NG; ++g) acc[c * NG + g].add(wg[g]);
        const double aw = std::fabs(wg[0]);
        {
          bool st = false;
          for (const Edge &e : s.e)
            st = st || D.x[e.a][0] * D.x[e.b][0] + (o.d == 3 ? D.x[e.a][1] * D.x[e.b][1] + D.x[e.a][2] * D.x[e.b][2]
                                                               : 0) < 0;
          sq_all += pi[c] * aw * aw / std::max(1LL, Nc);
          if (st) { sq_str += pi[c] * aw * aw / std::max(1LL, Nc); n_str += pi[c] / std::max(1LL, Nc); }
        }
        if (o.dbg > 0 && aw > o.dbg) {
          double ft[NG], R;
          integrand(s, D.x, ft, R);
          fprintf(stderr, "id %d c %d i %lld w %.3e logWpar %.3f top %d x", id, c, i, wg[0], D.logw, D.top);
          for (int v = 0; v < s.n; ++v)
            fprintf(stderr, o.d == 3 ? " (%.3f,%.3f,%.3f)" : " %.3f", D.x[v][0], D.x[v][1], D.x[v][2]);
          fprintf(stderr, " ft %.3e R %.3f logg-R", ft[0], R);
          for (int k = 0; k < C; ++k) fprintf(stderr, " %.3f", logg_of(G[k], D.x) + R);
          fprintf(stderr, "\n");
        }
        sabsw += pi[c] * aw / std::max(1LL, Nc);
        if ((int)heap.size() < o.topk) heap.push(aw);
        else if (aw > heap.top()) { heap.pop(); heap.push(aw); }
        if (o.ckpt && C == 1) { // running estimates at n = 1, 3 x 10^k (one component)
          const long long n1 = i + 1;
          long long p10 = 1;
          while (p10 * 10 <= n1) p10 *= 10;
          if (n1 >= 10000 && (n1 == p10 || n1 == 3 * p10)) {
            const Acc &a = acc[0];
            std::vector<double> tp;
            auto hc = heap;
            while (!hc.empty()) { tp.push_back(hc.top()); hc.pop(); }
            std::reverse(tp.begin(), tp.end());
            auto hl = [&](int k) {
              if ((int)tp.size() <= k || tp[k] <= 0) return 0.0;
              double sl = 0;
              for (int j = 0; j < k; ++j) sl += std::log(tp[j] / tp[k]);
              return k / sl;
            };
            fprintf(stderr, "ckpt %d n %lld I %.6e err %.3e Ew1 %.4e Ew2 %.4e var %.4e maxw %.3e max1 %.3e hill %.3f %.3f "
                "cpu %.1f\n", id, n1, a.mean(), std::sqrt(a.var() / a.n), sabsw * o.N / n1, sq_all * o.N / n1,
                a.var(), tp.empty() ? 0.0 : tp[0], tp.empty() ? 0.0 : tp[0] * tp[0] / (a.q + a.qc), hl(100), hl(1000),
                double(std::clock() - c0) / CLOCKS_PER_SEC);
          }
        }
        if (aw > 0) {
          const int b = (int)std::floor((std::log10(aw) + 40) / 0.4);
          hist[std::max(0, std::min(199, b))] += 1;
        }
      }
    }
    // randomised QMC on the tropical map: per component a Korobov lattice (N_c prime ~ pi_c N / S,
    // generator by the P2 criterion), S random shifts, tent transform; the S shift estimates give
    // the mean and its error
    std::vector<std::vector<double>> qest(NG, std::vector<double>(o.qmc, 0));
    if (o.qmc) {
      for (int c = 0; c < C; ++c) {
        USrc cnt;
        std::vector<double> half(256, 0.5);
        cnt.u = half.data();
        cnt.dim = 256;
        Draw D;
        draw(G[c], &cnt, D);
        const int dim = cnt.k;
        uint64_t Nc = std::max<uint64_t>(101, (uint64_t)std::llround(pi[c] * o.N / o.qmc));
        while (!isprime(Nc)) ++Nc;
        const uint64_t a = korobov(Nc, dim, 16, key64 + c);
        std::vector<uint64_t> z(dim);
        z[0] = 1;
        for (int j = 1; j < dim; ++j) z[j] = (z[j - 1] * a) % Nc;
        std::vector<double> u(dim), sh(dim);
        for (int q = 0; q < o.qmc; ++q) {
          RbStream st;
          rb_stream_init(&st, key64, (1u << 21) + (uint32_t)(q * 64 + c), 0);
          for (int j = 0; j < dim; ++j) sh[j] = rb_next(&st);
          double sum[NG] = {0}, sabs = 0;
          for (uint64_t i = 0; i < Nc; ++i) {
            for (int j = 0; j < dim; ++j) {
              double x = (double)((i * z[j]) % Nc) / Nc + sh[j];
              x -= std::floor(x);
              x = 1 - std::fabs(2 * x - 1);
              u[j] = std::min(1 - 1e-16, std::max(1e-16, x));
            }
            USrc rs;
            rs.u = u.data();
            rs.dim = dim;
            double wg[NG];
            if (!sample(s, G, pi, c, &rs, D, wg)) { nbad += 1; continue; }
            for (int g = 0; g < NG; ++g) sum[g] += wg[g];
            sabs += std::fabs(wg[0]);
          }
          for (int g = 0; g < NG; ++g) qest[g][q] += pi[c] * sum[g] / Nc;
          sabsw += pi[c] * sabs / Nc / o.qmc;
        }
      }
    }
    const double dt = now() - t0, cpu = double(std::clock() - c0) / CLOCKS_PER_SEC;
    // stratified combination: I = sum_c pi_c mean_c, var = sum_c pi_c^2 var_c / N_c
    fprintf(out, "%d %lld %.3f", id, o.N, cpu);
    double I0 = 0, v0 = 0;
    for (int g = 0; g < NG; ++g) {
      double I = 0, v = 0;
      if (o.qmc) {
        for (double x : qest[g]) I += x / o.qmc;
        for (double x : qest[g]) v += (x - I) * (x - I) / (o.qmc - 1) / o.qmc;
      }
      for (int c = 0; c < C && !o.qmc; ++c) {
        const Acc &a = acc[c * NG + g];
        if (a.n < 2) continue;
        I += pi[c] * a.mean();
        v += pi[c] * pi[c] * a.var() / a.n;
      }
      if (g == 0) { I0 = I; v0 = v; }
      fprintf(out, " %.12e %.4e", I, std::sqrt(v));
    }
    // diagnostics: tropical efficiency per component (E[W]^2/E[W^2]), Z estimates, Hill tail index
    // of |w| (gauge 0) at k = 100 and 1000, max |w| / sum |w|, share of sum w^2 in the top 1000,
    // kurtosis of gauge 0, bad samples
    std::vector<double> top;
    while (!heap.empty()) { top.push_back(heap.top()); heap.pop(); }
    std::reverse(top.begin(), top.end()); // descending
    auto hill = [&](int k) {
      if ((int)top.size() <= k || top[k] <= 0) return 0.0;
      double s = 0;
      for (int i = 0; i < k; ++i) s += std::log(top[i] / top[k]);
      return k / s;
    };
    double sq = 0, m4 = 0, m2 = 0, nn = 0;
    for (int c = 0; c < C; ++c) {
      const Acc &a = acc[c * NG];
      sq += a.q + a.qc;
      m4 += a.q4;
      nn += a.n;
    }
    m2 = sq / std::max(1.0, nn);
    double sqtop = 0;
    for (size_t i = 0; i < top.size() && i < 1000; ++i) sqtop += top[i] * top[i];
    fprintf(out, "  C %d E", C);
    const int Cp = C > 64 ? 1 : C; // many components (--nu pat): the first one only
    for (int c = 0; c < Cp; ++c) fprintf(out, "%s%d", c ? "," : " ", G[c].E);
    fprintf(out, " om");
    for (int c = 0; c < Cp; ++c) fprintf(out, "%s%g", c ? "," : " ", G[c].om);
    fprintf(out, " Z");
    for (int c = 0; c < Cp; ++c) fprintf(out, "%s%.6e", c ? "," : " ", accz[c].mean());
    fprintf(out, " Zex");
    for (int c = 0; c < Cp; ++c) {
      bool nu1 = true;
      for (const Line &l : G[c].ln) nu1 = nu1 && l.nu == 1;
      fprintf(out, "%s%.6e", c ? "," : " ", G[c].d == 1 && nu1 ? exactZ1(G[c]) : 0.0);
    }
    fprintf(out, " zerr");
    for (int c = 0; c < Cp; ++c) fprintf(out, "%s%.2e", c ? "," : " ", std::sqrt(accz[c].var() / accz[c].n));
    fprintf(out, " etrop");
    for (int c = 0; c < Cp; ++c) {
      const double m = accz[c].mean();
      fprintf(out, "%s%.4f", c ? "," : " ", m * m / ((accz[c].q + accz[c].qc) / accz[c].n));
    }
    fprintf(out, " pi");
    for (int c = 0; c < Cp; ++c) fprintf(out, "%s%.3f", c ? "," : " ", pi[c]);
    fprintf(out, " absr %.4e strad %.3f %.3f", I0 != 0 ? sabsw / std::fabs(I0) : 0.0, n_str,
        sq_all > 0 ? sq_str / sq_all : 0.0);
    fprintf(out, " hill %.3f %.3f maxw %.4e top1000 %.4f kurt %.3e bad %g relvar %.4e wall %.3f\n", hill(100),
        hill(1000), top.empty() ? 0.0 : top[0], sq > 0 ? sqtop / sq : 0.0, m2 > 0 ? (m4 / nn) / (m2 * m2) : 0.0,
        nbad, I0 != 0 ? v0 * o.N / (I0 * I0) : 0.0, dt);
    // d = 3 diagnostics: E|w|, E[w^2] (gauge 0, mixture-weighted), r, E[w^2] of gauge 1, max w^2 /
    // sum w^2, rate
    double ew2g1 = 0;
    for (int c = 0; c < C; ++c) {
      const Acc &a = acc[c * NG + 1];
      if (a.n > 0) ew2g1 += pi[c] * (a.q + a.qc) / a.n;
    }
    fprintf(out, "%d extra Ew1 %.4e Ew2 %.4e r %.4e Ew2g1 %.4e max1 %.4e rate %.4e\n", id, sabsw, sq_all,
        sabsw > 0 ? sq_all / (sabsw * sabsw) : 0.0, ew2g1, sq > 0 && !top.empty() ? top[0] * top[0] / sq : 0.0,
        cpu > 0 ? o.N / cpu : 0.0);
    fflush(out);
    if (hf) {
      fprintf(hf, "%d", id);
      for (double h : hist) fprintf(hf, " %g", h);
      fprintf(hf, "\n");
      fflush(hf);
    }
  }
  fclose(out);
  if (hf) fclose(hf);
  return 0;
}

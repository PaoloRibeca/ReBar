/*
    leafbuild.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The leaf tables of the sampler of the multi-point factors (integrators/mpf): every leaf of a plan (a point
    whose lines all go to one neighbour, with its own weight, self-loops
    and integrated leaves) integrated out, by deterministic quadrature with
    the kernels of the device program, into a radial function of the
    neighbour, tabulated per gauge; and the integrals whose points reduce
    to one, computed whole.
      leafbuild --tab TABLE --plan PLAN --out FILE [options]
    builds the tables of PLAN (lines 'T id kappa weight selfloops lines
    nr2 ndot children', children first) into FILE (leaf.h's format) and
    writes the one-point integrals (lines 'D id weight selfloops') to the
    file of --det; leafbuild without arguments lists the options.
      leafbuild --tab TABLE --plan PLAN --ids @IDS --have PART ...
          --part FILE --tag TAG
    builds only the tables IDS, their children loaded from the part
    files of earlier runs, into a part file (the
    sharded build of a CPU cluster, level by level of the plan's tree);
      leafbuild --tab TABLE --plan PLAN --ids none --have PART ... --out
          FILE [--det FILE]
    assembles the part files into the tables of the whole plan, checking
    that every table is there, once and finite; --dets selects D lines,
    and --at evaluates leaves at chosen radii by direct quadrature.
    The values do not depend on the split: a table is computed from the
    same doubles whichever run built its children.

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

/* A leaf y with weight w_g(y) and lines K_1 .. K_m to its parent x (|x| = r) gives
     f_g(r) = int d^3y w_g(y) prod_k K_k,g(x, y) [(x - y)^2]^nr2 [x_hat . y_hat]^ndot,
   g = 0 (dd: L_perp, H_perp) and 1 (gd: L_orth, H_orth); L_T perp in both.  In the coordinates
   rho = |x - y| and r' = |y| (d^3y = (2 pi / r) rho r' drho dr', r' in [|r - rho|, r + rho]),
   with r' = r + rho t for rho < r and r' = rho + r t for rho > r (t in [-1, 1]), the coincidence
   y = x is the edge rho = 0, where rho^2 prod K stays finite for m <= 2 single lines or one Y
   line, and the origin y = 0 is the edge r' = 0: the integrand is smooth inside every panel.
   Panels: rho split at r and at r -+ 0.25, 1, 2.5, 5, 10, 20, 40, t split where r' = 0.25, 1,
   2.5, 5, 10, 20 and where the kernels (r' = rmax of the kernel table) and Phi (its tail) switch;
   Gauss-Legendre of order --q in each.  The node r = 0 is the limit r -> 0 (r = 1e-9: the angular
   average of the kernels; the integrand's z = 1 at r = 0 exactly is a set of measure 0), and the
   node at rmax is stored twice, as the limits from below and from above (leaf.h: F jumps where the
   parent leaves the kernel table).  The weight: Phi^p (d3_phi), r^2 (x2), r
   Phi' (xdPhi), r Phi (rPhi), H / HT self-loops (d3_hxx), and the tables of the leaf's own
   leaves (lf_eval at the current step) times e^(-kappa r'); the kernels: d3_pair (pairtail
   beyond the kernel table), Y = (G + H_a)(G + H_b)(G + H_c) - G^3 from its H = K - G0.  The
   table holds F_g = f_g e^(kappa r) at r_i = r_of(i h), i < n, r_of(s) = s + s^2 / (2 c), n - 1
   = ceil(s(--rend) / h).  A one-point integral: I_g = 4 pi int r^2 dr w_g(r), r split at 0.25,
   1, 2.5, 5, 10, 20, 40, 60 and at the switches of the kernels and of Phi, order 2 --q. */

#include "kern.hpp"
#include "d3dev.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
// The weight of a point and the lines to its parent.
struct Node {
  int id = -1, kappa = 0, pw = 0, nx2 = 0, nxd = 0, nr1 = 0, nH = 0, nHT = 0, nr2 = 0, nd = 0;
  int ng0r = 0; // tests: G0r = e^-r / (4 pi r) factors
  // lines: 0 L, 1 L_T, 2 G (unit-mass G0: tests), 3 HL, 4 HLT, 5 Y, 6 R (alone)
  std::vector<int> lt;
  std::vector<std::array<int, 3>> ly; // the kernels of each Y line (0 L, 1 L_T)
  std::vector<int> kids; // tables of its own leaves
  bool needl = false, needt = false, needh = false;
};

std::vector<std::string> split(const std::string &s, char c) {
  std::vector<std::string> o;
  std::string t;
  std::stringstream ss(s);
  while (std::getline(ss, t, c)) o.push_back(t);
  return o;
}

void die(const char *m, const std::string &x) {
  fprintf(stderr, "leafbuild: %s %s\n", m, x.c_str());
  exit(1);
}

// weight factors ('1', Phi, PhiK, x2, xdPhi, rPhi, T<k>) and self-loops ('-' or H,HT,..)
void parse_weight(Node &a, const std::string &w, const std::string &sl) {
  for (const std::string &x : split(w, '*')) {
    if (x == "1") continue;
    if (x == "Phi") a.pw += 1;
    else if (x.size() == 4 && x.compare(0, 3, "Phi") == 0 && isdigit(x[3])) a.pw += x[3] - '0';
    else if (x == "x2") a.nx2 += 1;
    else if (x == "xdPhi") a.nxd += 1;
    else if (x == "rPhi") { a.pw += 1; a.nr1 += 1; }
    // |y|: the l = 1 tables (with a dot to the parent)
    else if (x == "r") a.nr1 += 1;
    else if (x == "G0r") a.ng0r += 1; // tests: e^-r / (4 pi r)
    else if (x.size() >= 2 && x[0] == 'T') a.kids.push_back(atoi(x.c_str() + 1));
    else die("unknown weight factor", x);
  }
  if (sl != "-")
    for (const std::string &x : split(sl, ',')) {
      if (x == "H") a.nH += 1;
      else if (x == "HT") a.nHT += 1;
      else die("unknown self-loop", x);
    }
}

struct Leaves {
  // nodes, split node, blocks (leaf.h), values per table and gauge
  int n = 0, im = 0, blk = 0, m = 0;
  double h = 0, c = 1;
  std::vector<int> kappa;
  std::vector<double> v; // (2 k + g) m + j
};

// the weight of a point at radius rp, both gauges (unscaled), without the lines
void weight(const D3Tabs &T, const Leaves &L, const Node &a, double rp, double g, double gp,
    double *wd, double *wg) {
  double w = 1;
  for (int q = 0; q < a.pw; ++q) w *= g;
  for (int q = 0; q < a.nx2; ++q) w *= rp * rp;
  for (int q = 0; q < a.nxd; ++q) w *= rp * gp;
  for (int q = 0; q < a.nr1; ++q) w *= rp;
  for (int q = 0; q < a.ng0r; ++q) w *= exp(-rp) / (4 * M_PI * rp);
  double d = w, e = w;
  if (a.nH + a.nHT) {
    double hp, ho, ht;
    d3_hxx(T, rp, g, gp, &hp, &ho, &ht);
    for (int q = 0; q < a.nH; ++q) { d *= hp; e *= ho; }
    for (int q = 0; q < a.nHT; ++q) { d *= ht; e *= ht; }
  }
  for (int k : a.kids) {
    double fd, fg;
    lf_eval(L.v.data(), L.n, L.im, L.blk, L.h, L.c, k, rp, &fd, &fg);
    const double ex = exp(-L.kappa[k] * rp);
    d *= fd * ex;
    e *= fg * ex;
  }
  *wd = d;
  *wg = e;
}

// the integrand of leaf a at (r, rp, rho) with 1 - z = om, both gauges (unscaled)
void leafint(const D3Tabs &T, const Leaves &L, const Node &a, double r, double f, double fp,
    double rp, double rho, double om, double *od, double *og) {
  double g, gp;
  d3_phi(T, rp, &g, &gp);
  double wd, wg;
  weight(T, L, a, rp, g, gp, &wd, &wg);
  if (wd == 0 && wg == 0) { *od = *og = 0; return; }
  if (om < 0) om = 0;
  if (om > 2) om = 2;
  const double z = 1 - om, sh = d3_dmin(1., sqrt(0.5 * om)), th = T.svar ? sh : 2 * asin(sh);
  const double e1 = exp(-rho);
  double lp = 0, lo = 0, lt = 0, hp = 0, ho = 0, hT = 0;
  d3_pair(T, r, f, fp, rp, g, gp, rho, th, z, e1, a.needl, a.needt, &lp, &lo, &lt, a.needh, &hp,
      &ho, &hT);
  const double G = e1 / (4 * M_PI * rho);
  for (size_t k = 0; k < a.lt.size(); ++k) {
    if (a.lt[k] == 5) {
      double Hd[3], Hg[3];
      for (int q = 0; q < 3; ++q) {
        Hd[q] = a.ly[k][q] ? hT : hp;
        Hg[q] = a.ly[k][q] ? hT : ho;
      }
      wd *= G * G * (Hd[0] + Hd[1] + Hd[2]) + G * (Hd[0] * Hd[1] + Hd[0] * Hd[2] + Hd[1] * Hd[2]) +
          Hd[0] * Hd[1] * Hd[2];
      wg *= G * G * (Hg[0] + Hg[1] + Hg[2]) + G * (Hg[0] * Hg[1] + Hg[0] * Hg[2] + Hg[1] * Hg[2]) +
          Hg[0] * Hg[1] * Hg[2];
    } else if (a.lt[k] == 1) {
      wd *= lt;
      wg *= lt;
    } else if (a.lt[k] == 3) { // H = K - G0 of a line L (the leaves of subG0 terms)
      wd *= hp;
      wg *= ho;
    } else if (a.lt[k] == 4) { // H_T = L_T - G0
      wd *= hT;
      wg *= hT;
    } else if (a.lt[k] == 2) {
      wd *= G;
      wg *= G;
    } else {
      wd *= lp;
      wg *= lo;
    }
  }
  for (int q = 0; q < a.nr2; ++q) { wd *= rho * rho; wg *= rho * rho; }
  for (int q = 0; q < a.nd; ++q) { wd *= z; wg *= z; }
  *od = wd;
  *og = wg;
}

// Gauss-Legendre nodes and weights on [-1, 1]
void gauss(int n, std::vector<double> &x, std::vector<double> &w) {
  x.assign(n, 0);
  w.assign(n, 0);
  for (int i = 0; i < n; ++i) {
    double t = cos(M_PI * (i + 0.75) / (n + 0.5)), dp = 1;
    for (int it = 0; it < 100; ++it) {
      double p0 = 1, p1 = t;
      for (int k = 2; k <= n; ++k) {
        const double p2 = ((2 * k - 1) * t * p1 - (k - 1) * p0) / k;
        p0 = p1;
        p1 = p2;
      }
      dp = n * (t * p1 - p0) / (t * t - 1);
      const double dt = p1 / dp;
      t -= dt;
      if (fabs(dt) < 1e-16) break;
    }
    x[i] = t;
    w[i] = 2 / ((1 - t * t) * dp * dp);
  }
}

const double RB[] = {0.25, 1, 2.5, 5, 10, 20, 40};

// the breakpoints of r': 0.25, 1, 2.5, 5, 10, 20, and where the kernels (T.rmax: beyond it trop3p's
// pairtail3) and Phi (T.radrmax: its tail formula) switch
std::vector<double> rp_breaks(const D3Tabs &T) {
  std::vector<double> b = {0.25, 1, 2.5, 5, 10, 20, T.rmax, T.radrmax};
  std::sort(b.begin(), b.end());
  return b;
}

// f_g(r) of leaf a, both gauges (r > 0: the node r = 0 is taken as the limit, at r = 1e-9)
void leafval(const D3Tabs &T, const Leaves &L, const Node &a, double r, int q, double *fd,
    double *fg) {
  std::vector<double> gx, gw;
  gauss(q, gx, gw);
  const std::vector<double> PB = rp_breaks(T);
  double f, fp;
  d3_phi(T, r, &f, &fp);
  // rho split near the coincidence (the lines' decay) and near the origin y = 0 (the weight's)
  std::vector<double> br = {0, r};
  for (double d : RB) {
    if (d < r + 40) br.push_back(d);
    if (r - d > 0) br.push_back(r - d);
    br.push_back(r + d);
  }
  std::sort(br.begin(), br.end());
  double sd = 0, sg = 0;
  for (size_t p = 0; p + 1 < br.size(); ++p) {
    const double a0 = br[p], a1 = br[p + 1], hm = 0.5 * (a1 - a0), mid = 0.5 * (a1 + a0);
    if (hm <= 1e-15) continue;
    for (int i = 0; i < q; ++i) {
      const double rho = mid + hm * gx[i], wr = hm * gw[i];
      // t breakpoints where r' crosses PB
      const bool in = rho < r;
      const double lo = in ? r - rho : rho - r, span = in ? rho : r, base = in ? r : rho;
      std::vector<double> bt = {-1};
      for (double P : PB)
        if (P > lo && P < base + span) bt.push_back((P - base) / span);
      bt.push_back(1);
      std::sort(bt.begin(), bt.end());
      double td = 0, tg = 0;
      for (size_t u = 0; u + 1 < bt.size(); ++u) {
        const double t0 = bt[u], t1 = bt[u + 1], hh = 0.5 * (t1 - t0), mm = 0.5 * (t1 + t0);
        if (hh <= 0) continue;
        for (int j = 0; j < q; ++j) {
          const double t = mm + hh * gx[j], rp = base + span * t;
          if (rp <= 0) continue;
          // 1 - z without cancellation
          const double om = in ? rho * rho * (1 - t * t) / (2 * r * rp)
                               : (1 - t) * (2 * rho - r * (1 - t)) / (2 * rp);
          double od, og;
          leafint(T, L, a, r, f, fp, rp, rho, om, &od, &og);
          td += hh * gw[j] * rp * od;
          tg += hh * gw[j] * rp * og;
        }
      }
      // drho dr' (2 pi / r) rho r' with dr' = span dt
      const double jac = 2 * M_PI / r * rho * span;
      sd += wr * jac * td;
      sg += wr * jac * tg;
    }
  }
  *fd = sd;
  *fg = sg;
}

// the table of a leaf held by one R line (the free sunset with its counterterm, trop3p's R =
// G0^3 - k0 delta, G0 of unit mass): (R f)(x) = int d^3y G0(|x - y|)^3 [f(y) - f(x)], f(y) = w(y)
// (x_hat . y_hat)^nd |x - y|^(2 nr2), w the leaf's weight (its factors, self-loops and its own
// tables, both gauges).  Per distance rho the shell integral, in leafval's coordinates (r' = base +
// span t), minus the shell's area times f(x): the difference is O(rho^4) as rho -> 0, against G0^3
// ~ rho^-3.
void leafval_r(const D3Tabs &T, const Leaves &L, const Node &a, double r, int q, double *fd,
    double *fg) {
  std::vector<double> gx, gw;
  gauss(q, gx, gw);
  const std::vector<double> PB = rp_breaks(T);
  double f, fp, w0d = 0, w0g = 0;
  d3_phi(T, r, &f, &fp);
  if (a.nr2 == 0) weight(T, L, a, r, f, fp, &w0d, &w0g); // f(x) (z = 1 at y = x)
  std::vector<double> br = {0, 0.01, 0.05, 0.25, 1, 2.5, 5, 10, 20, r};
  for (double d : RB) {
    if (r - d > 0) br.push_back(r - d);
    if (r + d < 20) br.push_back(r + d);
  }
  std::sort(br.begin(), br.end());
  br.erase(std::unique(br.begin(), br.end()), br.end());
  double sd = 0, sg = 0;
  for (size_t p = 0; p + 1 < br.size(); ++p) {
    const double a0 = br[p], a1 = br[p + 1], hm = 0.5 * (a1 - a0), mid = 0.5 * (a1 + a0);
    if (hm <= 1e-15 || a0 >= 20) continue;
    for (int i = 0; i < q; ++i) {
      const double rho = mid + hm * gx[i], wr = hm * gw[i];
      const bool in = rho < r;
      const double lo = in ? r - rho : rho - r, span = in ? rho : r, base = in ? r : rho;
      std::vector<double> bt = {-1};
      for (double P : PB)
        if (P > lo && P < base + span) bt.push_back((P - base) / span);
      bt.push_back(1);
      std::sort(bt.begin(), bt.end());
      double td = 0, tg = 0;
      for (size_t u = 0; u + 1 < bt.size(); ++u) {
        const double t0 = bt[u], t1 = bt[u + 1], hh = 0.5 * (t1 - t0), mm = 0.5 * (t1 + t0);
        if (hh <= 0) continue;
        for (int j = 0; j < q; ++j) {
          const double t = mm + hh * gx[j], rp = base + span * t;
          if (rp <= 0) continue;
          const double om = in ? rho * rho * (1 - t * t) / (2 * r * rp)
                               : (1 - t) * (2 * rho - r * (1 - t)) / (2 * rp);
          double g, gp, wd, wg;
          d3_phi(T, rp, &g, &gp);
          weight(T, L, a, rp, g, gp, &wd, &wg);
          double ang = 1;
          for (int k = 0; k < a.nd; ++k) ang *= 1 - om;
          for (int k = 0; k < a.nr2; ++k) ang *= rho * rho;
          td += hh * gw[j] * rp * wd * ang;
          tg += hh * gw[j] * rp * wg * ang;
        }
      }
      // the shell: (2 pi / r) rho span int r' f dt, minus 4 pi rho^2 f(x); G0^3 = e^(-3 rho) /
      // (4 pi rho)^3
      const double jac = 2 * M_PI / r * rho * span, area = 4 * M_PI * rho * rho;
      const double g3 = std::exp(-3 * rho) / (64 * M_PI * M_PI * M_PI * rho * rho * rho);
      sd += wr * g3 * (jac * td - area * w0d);
      sg += wr * g3 * (jac * tg - area * w0g);
    }
  }
  *fd = sd;
  *fg = sg;
}

// the table of a leaf at radius r: an R-held leaf by leafval_r, any other by leafval
void leafval_any(const D3Tabs &T, const Leaves &L, const Node &a, double r, int q, double *fd,
    double *fg) {
  if (a.lt.size() == 1 && a.lt[0] == 6) leafval_r(T, L, a, r, q, fd, fg);
  else leafval(T, L, a, r, q, fd, fg);
}

// the one-point integral of a point with weight a: 4 pi int r^2 w(r) dr
void onept(const D3Tabs &T, const Leaves &L, const Node &a, int q, double *id, double *ig) {
  std::vector<double> gx, gw;
  gauss(q, gx, gw);
  std::vector<double> br = rp_breaks(T);
  br.insert(br.begin(), 0);
  br.push_back(40);
  br.push_back(60);
  std::sort(br.begin(), br.end());
  double sd = 0, sg = 0;
  for (size_t p = 0; p + 1 < br.size(); ++p) {
    const double hm = 0.5 * (br[p + 1] - br[p]), mid = 0.5 * (br[p + 1] + br[p]);
    for (int i = 0; i < q; ++i) {
      const double r = mid + hm * gx[i];
      double g, gp, wd, wg;
      d3_phi(T, r, &g, &gp);
      weight(T, L, a, r, g, gp, &wd, &wg);
      sd += hm * gw[i] * 4 * M_PI * r * r * wd;
      sg += hm * gw[i] * 4 * M_PI * r * r * wg;
    }
  }
  *id = sd;
  *ig = sg;
}

// A list of ids: comma-separated, or @FILE (ids separated by blanks, lines starting with '#'
// skipped); "none" or "": no id.
bool read_ids(const std::string &s, std::vector<int> &o, std::string *err) {
  o.clear();
  if (s.empty() || s == "none") return true;
  std::string text = s;
  if (s[0] == '@') {
    std::ifstream in(s.substr(1));
    if (!in) { *err = "cannot open " + s.substr(1); return false; }
    std::string line;
    text.clear();
    while (std::getline(in, line))
      if (!line.empty() && line[0] != '#') text += line + " ";
  }
  for (char &x : text)
    if (x == ',') x = ' ';
  std::stringstream ss(text);
  std::string t;
  while (ss >> t) {
    char *e;
    const long k = strtol(t.c_str(), &e, 10);
    if (*e || k < 0 || k > 1000000000) { *err = "bad id " + t; return false; }
    o.push_back((int)k);
  }
  return true;
}

// The part files of a sharded build (--part, --have).
// "RBLEAFP1", then int32 n, ntab, im, blk, q, nk, double h, c, char tag[64], int32 ids[nk],
// kappa[nk], and double v[2 m nk]: table ids[i] at v[2 m i], in leaf.h's layout (m values of
// gauge dd, then m of gd); ntab is the number of tables of the plan, q the Gauss-Legendre order
// and tag a label of the build (in the runs: the plan and the kernel table).  Written to FILE.tmp and
// renamed when complete.
const char PART_MAGIC[8] = {'R', 'B', 'L', 'E', 'A', 'F', 'P', '1'};

bool finite_table(const Leaves &L, int k) {
  const double *a = L.v.data() + (size_t)2 * k * L.m;
  for (int j = 0; j < 2 * L.m; ++j)
    if (!std::isfinite(a[j])) return false;
  return true;
}

bool write_part(const std::string &fn, const Leaves &L, int q, const std::string &tag,
    const std::vector<int> &ids, std::string *err) {
  const std::string tmp = fn + ".tmp";
  FILE *f = fopen(tmp.c_str(), "wb");
  if (!f) { *err = "cannot write " + tmp; return false; }
  const int32_t hd[6] = {L.n, (int32_t)L.kappa.size(), L.im, L.blk, q, (int32_t)ids.size()};
  const double hc[2] = {L.h, L.c};
  char tg[64] = {0};
  strncpy(tg, tag.c_str(), 63);
  std::vector<int32_t> ii(ids.begin(), ids.end()), kk;
  for (int k : ids) kk.push_back(L.kappa[k]);
  fwrite(PART_MAGIC, 1, 8, f);
  fwrite(hd, 4, 6, f);
  fwrite(hc, 8, 2, f);
  fwrite(tg, 1, 64, f);
  fwrite(ii.data(), 4, ii.size(), f);
  fwrite(kk.data(), 4, kk.size(), f);
  for (int k : ids) fwrite(L.v.data() + (size_t)2 * k * L.m, 8, (size_t)2 * L.m, f);
  const bool ok = !ferror(f);
  if (fclose(f) != 0 || !ok || rename(tmp.c_str(), fn.c_str()) != 0) {
    *err = "cannot write " + fn;
    return false;
  }
  return true;
}

// Loads the tables of a part file into L (have[k] set); a table loaded twice must be bitwise the
// same.
bool read_part(const std::string &fn, Leaves &L, int q, const std::string &tag,
    std::vector<char> &have, int *count, std::string *err) {
  FILE *f = fopen(fn.c_str(), "rb");
  if (!f) { *err = "cannot open"; return false; }
  char mg[8], tg[65] = {0};
  int32_t hd[6];
  double hc[2];
  bool ok = fread(mg, 1, 8, f) == 8 && memcmp(mg, PART_MAGIC, 8) == 0 && fread(hd, 4, 6, f) == 6
      && fread(hc, 8, 2, f) == 2 && fread(tg, 1, 64, f) == 64;
  if (!ok) { fclose(f); *err = "not a part file (RBLEAFP1)"; return false; }
  char why[512];
  if (hd[0] != L.n || hd[1] != (int32_t)L.kappa.size() || hd[2] != L.im || hd[3] != L.blk
      || hc[0] != L.h || hc[1] != L.c || hd[4] != q || (!tag.empty() && tag != tg) || hd[5] < 0) {
    snprintf(why, sizeof why, "built with n %d, %d tables, split %d, blk %d, h %.17g, c %g, q %d, "
        "tag '%s', not n %d, %d tables, split %d, blk %d, h %.17g, c %g, q %d, tag '%s'", hd[0],
      hd[1], hd[2], hd[3], hc[0], hc[1], hd[4], tg, L.n, (int)L.kappa.size(), L.im, L.blk, L.h, L.c,
      q, tag.c_str());
    fclose(f);
    *err = why;
    return false;
  }
  const int nk = hd[5];
  std::vector<int32_t> ii(nk), kk(nk);
  std::vector<double> v((size_t)2 * L.m);
  ok = fread(ii.data(), 4, nk, f) == (size_t)nk && fread(kk.data(), 4, nk, f) == (size_t)nk;
  for (int i = 0; ok && i < nk; ++i) {
    const int k = ii[i];
    if (k < 0 || k >= (int)L.kappa.size() || kk[i] != L.kappa[k]) {
      snprintf(why, sizeof why, "table %d (kappa %d) is not in the plan", k, kk[i]);
      fclose(f);
      *err = why;
      return false;
    }
    if (fread(v.data(), 8, v.size(), f) != v.size()) { ok = false; break; }
    double *a = L.v.data() + (size_t)2 * k * L.m;
    if (have[k]) {
      if (memcmp(a, v.data(), v.size() * 8) != 0) {
        snprintf(why, sizeof why, "table %d loaded twice with different values", k);
        fclose(f);
        *err = why;
        return false;
      }
    } else {
      memcpy(a, v.data(), v.size() * 8);
      have[k] = 1;
    }
  }
  ok = ok && fgetc(f) == EOF;
  fclose(f);
  if (!ok) { *err = "truncated or longer than its header says"; return false; }
  *count = nk;
  return true;
}

void usage() {
  fprintf(stderr,
      "usage: leafbuild --tab TABLE --plan PLAN [--out FILE] [--part FILE] [--det FILE] [options]\n"
      "  --h H          step of the tables in s(r) (default 0.025 / 3)\n"
      "  --c C          scale of s(r) = c (sqrt(1 + 2 r / c) - 1) (default 1)\n"
      "  --rend R       last node at r >= R (default 40)\n"
      "  --q Q          Gauss-Legendre order per panel (default 12)\n"
      "  --det FILE     the one-point integrals of the plan's D lines (id I_dd I_gd)\n"
      "  --threads T    OpenMP threads over the nodes (default 1)\n"
      "  --blk B        3: cubics on blocks of 3 steps inside the kernel table's cells (its step\n"
      "                 a multiple of 3 h); 0: around each cell (default 3)\n"
      "  --probe FILE   F_dd, F_gd of every table at r = 0, 0.5, 1, 2, 5, 10, 20, 40, 60\n"
      "Sharded builds:\n"
      "  --ids LIST     build only these tables (comma list or @FILE; none: no table; default:\n"
      "                 every table not loaded by --have)\n"
      "  --have FILE    load the tables of a part file (repeatable; same grid, q and tag)\n"
      "  --part FILE    write the tables built by this run to a part file\n"
      "  --out FILE     write every table of the plan (leaf.h's file; all built or loaded)\n"
      "  --dets LIST    with --det, only these D lines (comma list or @FILE; default all)\n"
      "  --tag S        label of the build, stored in part files and checked on loading\n"
      "  --times FILE   per table built: id, wall seconds, threads\n"
      "  --at R,..      with --at-ids: f_dd, f_gd (unscaled) of those tables at these radii, by\n"
      "                 direct quadrature (their children built or loaded), to --at-out FILE\n");
  exit(1);
}
} // namespace

int main(int argc, char **argv) {
  std::string tab, plan, out, det, probe, part, ids_s, dets_s, tag, times, at_s, at_ids_s, at_out;
  std::vector<std::string> haves;
  bool ids_given = false, dets_given = false;
  double h = 0.025 / 3, c = 1, rend = 40;
  int q = 12, threads = 1, blk = 3;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto nx = [&]() -> std::string { if (i + 1 >= argc) usage(); return argv[++i]; };
    if (a == "--tab") tab = nx();
    else if (a == "--plan") plan = nx();
    else if (a == "--out") out = nx();
    else if (a == "--det") det = nx();
    else if (a == "--probe") probe = nx();
    else if (a == "--h") h = atof(nx().c_str());
    else if (a == "--c") c = atof(nx().c_str());
    else if (a == "--rend") rend = atof(nx().c_str());
    else if (a == "--q") q = atoi(nx().c_str());
    else if (a == "--threads") threads = atoi(nx().c_str());
    else if (a == "--blk") blk = atoi(nx().c_str());
    else if (a == "--part") part = nx();
    else if (a == "--have") haves.push_back(nx());
    else if (a == "--ids") { ids_s = nx(); ids_given = true; }
    else if (a == "--dets") { dets_s = nx(); dets_given = true; }
    else if (a == "--tag") tag = nx();
    else if (a == "--times") times = nx();
    else if (a == "--at") at_s = nx();
    else if (a == "--at-ids") at_ids_s = nx();
    else if (a == "--at-out") at_out = nx();
    else usage();
  }
  if (tab.empty() || plan.empty() || h <= 0 || q < 2 || tag.size() > 63) usage();
  if (out.empty() && part.empty() && det.empty() && at_s.empty()) usage();
  if (at_s.empty() != at_ids_s.empty() || at_s.empty() != at_out.empty()) usage();
  static Kern kern;
  if (!kern.load(tab) || kern.d != 3 || kern.closed) die("cannot load the d = 3 table", tab);
  D3Tabs T;
  memset(&T, 0, sizeof T);
  T.nr = kern.tl.nr;
  T.nth = kern.tl.nth;
  T.svar = kern.tl.svar;
  T.hsub = kern.tl.hsub;
  T.radn = kern.rad.n;
  T.h = kern.tl.h;
  T.dth = kern.tl.dth;
  T.c = kern.tl.c;
  T.mu = kern.tl.mu;
  T.A = kern.A;
  T.I2 = kern.I2;
  T.radh = kern.rad.h;
  T.cinf = kern.rad.cinf;
  T.rmax = kern.tl.rmax();
  T.radrmax = kern.rad.rmax();
  T.rb = kern.tl.r_of((kern.tl.nr - 3) * kern.tl.h);
  T.tl = kern.tl.v.data();
  T.tt = kern.tt.v.data();
  T.rf = kern.rad.f.data();
  T.rfp = kern.rad.fp.data();
  // the plan
  std::vector<Node> tabs;
  std::vector<std::pair<int, Node>> dets;
  {
    std::ifstream in(plan);
    if (!in) die("cannot open", plan);
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::stringstream ls(line);
      std::string kind;
      ls >> kind;
      Node a;
      if (kind == "T") {
        std::string w, sl, lines, kids;
        ls >> a.id >> a.kappa >> w >> sl >> lines >> a.nr2 >> a.nd >> kids;
        if (!ls || a.id != (int)tabs.size()) die("bad plan line", line);
        parse_weight(a, w, sl);
        if (!a.kids.empty()) die("children in the weight of", line);
        if (kids != "-")
          for (const std::string &x : split(kids, ',')) {
            const int k = atoi(x.c_str());
            if (k >= a.id) die("child after its parent:", line);
            a.kids.push_back(k);
          }
        for (const std::string &x : split(lines, ',')) {
          std::array<int, 3> y = {0, 0, 0};
          if (x == "L") { a.lt.push_back(0); a.needl = true; }
          else if (x == "LT") { a.lt.push_back(1); a.needt = true; }
          else if (x == "HL") { a.lt.push_back(3); a.needl = a.needh = true; } // L - G0
          else if (x == "HLT") { a.lt.push_back(4); a.needt = a.needh = true; } // L_T - G0
          else if (x == "G") a.lt.push_back(2); // tests: the unit-mass free propagator
          else if (x == "R") a.lt.push_back(6); // the R line (leafval_r)
          else if (x.size() == 4 && x[0] == 'Y') {
            for (int k = 0; k < 3; ++k) {
              if (x[1 + k] != 'L' && x[1 + k] != 'T') die("bad Y line", x);
              y[k] = x[1 + k] == 'T';
              (y[k] ? a.needt : a.needl) = true;
            }
            a.lt.push_back(5);
            a.needh = true;
          } else die("unknown line", x);
          a.ly.push_back(y);
        }
        tabs.push_back(a);
      } else if (kind == "D") {
        int id;
        std::string w, sl;
        ls >> id >> w >> sl;
        if (!ls) die("bad plan line", line);
        parse_weight(a, w, sl);
        for (int k : a.kids)
          if (k < 0 || k >= (int)tabs.size()) die("D line before its tables:", line);
        dets.push_back({id, a});
      } else die("bad plan line", line);
    }
  }
  if (tabs.empty()) die("no table in the plan", plan);
  Leaves L;
  L.h = h;
  L.c = c;
  const double send = c > 0 ? c * (sqrt(1 + 2 * rend / c) - 1) : rend;
  L.n = (int)ceil(send / h - 1e-9) + 1;
  if (L.n < 4) L.n = 4;
  L.blk = blk;
  if (blk == 3) { // whole blocks, aligned with the kernel table's cells
    L.n = 3 * ((L.n - 1 + 2) / 3) + 1;
    const double k = T.h / h;
    if (fabs(k - std::lround(k)) > 1e-9 || std::lround(k) % 3 != 0 || c != T.c)
      die("--blk 3: the kernel table's step must be a multiple of 3 h (and --c its c)", "");
  } else if (blk != 0) die("--blk must be 0 or 3", "");
  L.kappa.resize(tabs.size());
  for (size_t k = 0; k < tabs.size(); ++k) L.kappa[k] = tabs[k].kappa;
  // the split node: the kernel table's edge T.rmax, a node of this grid when c = the table's c and
  // its step is a multiple of h (the kernels jump there: leaf.h)
  {
    const double sm = (c > 0 ? c * (sqrt(1 + 2 * T.rmax / c) - 1) : T.rmax) / h;
    L.im = (int)std::lround(sm);
    if (fabs(sm - L.im) > 1e-6 || L.im < 3 || L.n - L.im < 4)
      die("the kernel table's rmax is not a node of the leaf grid (--h, --c, --rend)", "");
  }
  L.m = L.n + 1;
  L.v.assign((size_t)2 * tabs.size() * L.m, 0);
  // the tables loaded from part files, and those to build (in id order: children first)
  const int ntab = (int)tabs.size();
  std::vector<char> have(ntab, 0);
  std::string err;
  for (const std::string &fn : haves) {
    int cnt = 0;
    if (!read_part(fn, L, q, tag, have, &cnt, &err)) die(("part file " + fn + ":").c_str(), err);
  }
  int nhave = 0;
  for (int k = 0; k < ntab; ++k) nhave += have[k];
  std::vector<int> build;
  if (ids_given) {
    if (!read_ids(ids_s, build, &err)) die("--ids:", err);
    std::sort(build.begin(), build.end());
    for (size_t i = 0; i < build.size(); ++i) {
      if (build[i] >= ntab) die("--ids: no such table", std::to_string(build[i]));
      if (have[build[i]]) die("--ids: table already loaded by --have", std::to_string(build[i]));
      if (i > 0 && build[i] == build[i - 1]) die("--ids: repeated", std::to_string(build[i]));
    }
  } else
    for (int k = 0; k < ntab; ++k)
      if (!have[k]) build.push_back(k);
  {
    std::vector<char> av(have);
    for (int k : build) {
      for (int j : tabs[k].kids)
        if (!av[j])
          die(("table " + std::to_string(k) + " needs table").c_str(),
            std::to_string(j) + ", neither loaded (--have) nor built (--ids)");
      av[k] = 1;
    }
  }
  if (!haves.empty() || ids_given)
    fprintf(stderr, "leafbuild: %d tables in the plan, %d loaded from %d part files, %d to build\n",
      ntab, nhave, (int)haves.size(), (int)build.size());
  FILE *tf = nullptr;
  if (!times.empty() && !(tf = fopen(times.c_str(), "w"))) die("cannot write", times);
  const auto t0 = std::chrono::steady_clock::now();
  for (int k : build) {
    const Node &a = tabs[k];
    const auto tk = std::chrono::steady_clock::now();
    // node j of the values: i <= im the first segment (node im: the limit from below), then im ..
    // n - 1 (node im: from above)
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int j = 0; j < L.m; ++j) {
      const int i = j <= L.im ? j : j - 1;
      const double s = i * h;
      double r = c > 0 ? s + s * s / (2 * c) : s;
      if (i == 0) r = 1e-9; // the limit r -> 0
      if (j == L.im) r = std::min(r, std::nextafter(T.rmax, 0.)); // below the edge
      if (j == L.im + 1) r = std::max(r, T.rmax); // at and above it
      double fd, fg;
      leafval_any(T, L, a, r, q, &fd, &fg);
      const double ex = exp(a.kappa * r);
      L.v[(2 * k) * L.m + j] = fd * ex;
      L.v[(2 * k + 1) * L.m + j] = fg * ex;
    }
    if (!finite_table(L, k)) die("non-finite values in table", std::to_string(k));
    have[k] = 1;
    if (tf)
      fprintf(tf, "%d %.3f %d\n", k,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tk).count(), threads);
  }
  if (tf) fclose(tf);
  const double t1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double sl = (L.n - 1) * h;
  fprintf(stderr, "leafbuild: %d tables of %d nodes (h %g, c %g, r <= %g, split at node %d, r %g), "
      "q %d: %.1f s\n", (int)build.size(), L.n, h, c, c > 0 ? sl + sl * sl / (2 * c) : sl, L.im,
      T.rmax, q, t1);
  if (!part.empty() && !write_part(part, L, q, tag, build, &err)) die("--part:", err);
  if (!out.empty()) {
    for (int k = 0; k < ntab; ++k) {
      if (!have[k]) die("--out: table neither loaded nor built:", std::to_string(k));
      if (!finite_table(L, k)) die("--out: non-finite values in table", std::to_string(k));
    }
    const std::string tmp = out + ".tmp";
    FILE *f = fopen(tmp.c_str(), "wb");
    if (!f) die("cannot write", tmp);
    const int32_t hd[4] = {L.n, (int32_t)tabs.size(), L.im, L.blk};
    const double hc[2] = {L.h, L.c};
    std::vector<int32_t> kk(L.kappa.begin(), L.kappa.end());
    fwrite("RBLEAF3\n", 1, 8, f);
    fwrite(hd, 4, 4, f);
    fwrite(hc, 8, 2, f);
    fwrite(kk.data(), 4, kk.size(), f);
    fwrite(L.v.data(), 8, L.v.size(), f);
    const bool ok = !ferror(f);
    if (fclose(f) != 0 || !ok || rename(tmp.c_str(), out.c_str()) != 0) die("cannot write", out);
  }
  if (!probe.empty()) {
    FILE *p = fopen(probe.c_str(), "w");
    if (!p) die("cannot write", probe);
    const double rs[] = {0, 0.5, 1, 2, 5, 10, 20, 40, 60};
    for (size_t k = 0; k < tabs.size(); ++k) {
      if (!have[k]) continue;
      fprintf(p, "%d %d", (int)k, L.kappa[k]);
      for (double r : rs) {
        double fd, fg;
        lf_eval(L.v.data(), L.n, L.im, L.blk, L.h, L.c, (int)k, r, &fd, &fg);
        fprintf(p, " %.10e %.10e", fd, fg);
      }
      fprintf(p, "\n");
    }
    fclose(p);
  }
  if (!at_s.empty()) {
    std::vector<int> ai;
    if (!read_ids(at_ids_s, ai, &err)) die("--at-ids:", err);
    std::vector<double> rs;
    for (const std::string &x : split(at_s, ',')) rs.push_back(atof(x.c_str()));
    FILE *p = fopen(at_out.c_str(), "w");
    if (!p) die("cannot write", at_out);
    fprintf(p, "# leafbuild f_dd, f_gd at given radii: id r f_dd f_gd (q %d, table %s)\n", q,
      tab.c_str());
    for (int k : ai) {
      if (k >= ntab) die("--at-ids: no such table", std::to_string(k));
      for (int j : tabs[k].kids)
        if (!have[j]) die("--at-ids: a child is neither loaded nor built:", std::to_string(j));
      std::vector<double> fd(rs.size()), fg(rs.size());
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
      for (int i = 0; i < (int)rs.size(); ++i)
        leafval_any(T, L, tabs[k], rs[i] > 0 ? rs[i] : 1e-9, q, &fd[i], &fg[i]);
      for (size_t i = 0; i < rs.size(); ++i)
        fprintf(p, "%d %.17g %.17g %.17g\n", k, rs[i], fd[i], fg[i]);
    }
    fclose(p);
  }
  if (!det.empty()) {
    std::vector<int> want;
    if (dets_given && !read_ids(dets_s, want, &err)) die("--dets:", err);
    std::map<int, int> pos;
    for (size_t i = 0; i < dets.size(); ++i)
      if (!pos.insert({dets[i].first, (int)i}).second)
        die("D line repeated in the plan:", std::to_string(dets[i].first));
    std::vector<int> sel;
    if (dets_given)
      for (int id : want) {
        auto it = pos.find(id);
        if (it == pos.end()) die("--dets: no D line", std::to_string(id));
        sel.push_back(it->second);
      }
    else
      for (size_t i = 0; i < dets.size(); ++i) sel.push_back((int)i);
    for (int i : sel)
      for (int k : dets[i].second.kids)
        if (!have[k])
          die(("D " + std::to_string(dets[i].first) + " needs table").c_str(),
            std::to_string(k) + ", neither loaded nor built");
    std::vector<double> vd(sel.size()), vg(sel.size());
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (int i = 0; i < (int)sel.size(); ++i)
      onept(T, L, dets[sel[i]].second, 2 * q, &vd[i], &vg[i]);
    const std::string tmp = det + ".tmp";
    FILE *p = fopen(tmp.c_str(), "w");
    if (!p) die("cannot write", tmp);
    fprintf(p, "# leafbuild one-point integrals: id I_dd I_gd (h %g, c %g, n %d, q %d, table %s)\n",
      h, c, L.n, q, tab.c_str());
    for (size_t i = 0; i < sel.size(); ++i) {
      if (!std::isfinite(vd[i]) || !std::isfinite(vg[i]))
        die("non-finite one-point integral", std::to_string(dets[sel[i]].first));
      fprintf(p, "%d %.17g %.17g\n", dets[sel[i]].first, vd[i], vg[i]);
    }
    const bool ok = !ferror(p);
    if (fclose(p) != 0 || !ok || rename(tmp.c_str(), det.c_str()) != 0) die("cannot write", det);
  }
  return 0;
}

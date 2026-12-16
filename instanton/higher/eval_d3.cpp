/*
    eval_d3.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The quadrature of the d = 3 integrals of the regrouped O(t^2) pieces
    of the second correction d2 (all but the 11 three- and four-point
    integrals of the vacuum part, which qmc.cpp computes), and of the
    one-point factors and radial moments of the deterministic part of d3,
    in the two translation gauges, on the instanton library of
    ../numerics (inst.hpp, inst.cpp).  The job file lists, per component,
    one-dimensional radial integrals, products of them and two-point
    integrals over x and y (for d2: ../data/d2-jobs-d3.txt.xz):
      eval_d3 JOB OUT [-g 0|1|2] [-L LH] [-q NR NH NRP] [-c LC1,LC2,..]
          [-t THREADS] [-1]          (-1: the one-point terms only)
    writes, per component, its value in the Gaussian (gauge 0) and the
    delta (gauge 1) translation gauge, with the Richardson error over the
    partial-wave cutoffs LC and the value at every cutoff.
    Build: g++ -O2 -std=c++17 -pthread -I../numerics eval_d3.cpp
    ../numerics/inst.cpp.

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

/* The method.  Translations in the
   Gaussian gauge (L = (M + sum |chi><chi|)^-1, gauge 0) and in the delta gauge (gauge 1); rotations
   in the delta gauge (L_T = G_T^perp). Radial functions are PFuns at the grid nodes; L0, T0 are the
   l = 0 inverses (Fluct::apply), H(x,x) the resummed coincident kernels (hcoinc_pfun, cutoff LH,
   tail c4 c6 c8). Two-point integrals use ReBar's (r, rho, r') quadrature, H(x,y) = W e^-rho/8pi +
   sum_l kappa_l P_l (h_l - W e_l) at the cutoffs LC (Richardson in L^-4 on the last two), and the
   composite kernels C = K w K in partial waves: for l outside the zero-mode sector and inside it
   alike,
     C_l(r<, r>) = g0_l sum_tt' c_t c_t' { [i k B_t S1](r<) B_t'(r>) + A_t(r<) [B_t' D](r>)
                                           - [A_t D](r<) B_t'(r>) + A_t(r<) [i k A_t' S3](r>) },
     S1 = (1/i^2) int_0^r s^2 i^2 A_t A_t' w, D = int_0^r s^2 i k B_t A_t' w,
     S3 = (1/k^2) int_r^R s^2 k^2 B_t B_t' w
   (first-order ODEs with the logarithmic derivatives of i_l, k_l), with the singular part W_C e_l,
   W_C = (w(r) + w(r'))/2, subtracted per partial wave and W_C e^-rho/8pi added back. */

#include "inst.hpp"
#include "comp.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace inst;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void die(const std::string &s) {
  fprintf(stderr, "eval_d3: %s\n", s.c_str());
  exit(1);
}

// S-expressions.
struct Node {
  std::string atom;
  std::vector<Node> kids;
  bool leaf() const { return kids.empty() && !atom.empty() && atom[0] != '('; }
};
static void skip(const std::string &s, size_t &p) {
  while (p < s.size() && s[p] == ' ') ++p;
}
static Node parse(const std::string &s, size_t &p) {
  skip(s, p);
  Node n;
  if (s[p] == '(') {
    ++p;
    skip(s, p);
    size_t q = p;
    while (q < s.size() && s[q] != ' ' && s[q] != ')') ++q;
    n.atom = "(" + s.substr(p, q - p);
    p = q;
    for (;;) {
      skip(s, p);
      if (s[p] == ')') {
        ++p;
        break;
      }
      n.kids.push_back(parse(s, p));
    }
  } else {
    size_t q = p;
    while (q < s.size() && s[q] != ' ' && s[q] != ')') ++q;
    n.atom = s.substr(p, q - p);
    p = q;
  }
  return n;
}
static double num(const std::string &a) {
  size_t k = a.find('/');
  if (k == std::string::npos) return atof(a.c_str());
  return atof(a.substr(0, k).c_str()) / atof(a.substr(k + 1).c_str());
}

// The context.
struct Ctx {
  const Grid *g;
  const Instanton *I;
  const Fluct *F, *T;
  int Lh;
  std::vector<double> pw, x;
  double A, I1, I2, J1;
  std::vector<double> Ho, Hp, HTp;
  std::map<std::string, std::vector<double>> memo[2];
  int nn() const { return (int)x.size(); }
  std::vector<double> nodes_of(const PFun &f) const { return f.at_nodes(); }
  std::vector<double> apply(const Fluct &K, int l, const std::vector<double> &src, Zm zm) const {
    return K.apply(l, PFun::from_nodes(*g, src), zm).at_nodes();
  }
  void init() {
    x = g->nodes();
    A = I->a();
    I1 = I->moment(1);
    I2 = I->moment(2);
    J1 = I->moment(1, 2);
    Ho = F->hcoinc_pfun(Zm::orth, Lh, pw).at_nodes();
    std::vector<double> hto = T->hcoinc_pfun(Zm::orth, Lh, pw).at_nodes();
    Hp.resize(nn());
    HTp.resize(nn());
    for (int i = 0; i < nn(); ++i) {
      Hp[i] = Ho[i] - F->rank_full(x[i], x[i], 1);
      HTp[i] = hto[i] - T->rank_full(x[i], x[i], 1);
    }
  }
  std::vector<double> fun(const std::string &name, int gg) {
    int n = nn();
    std::vector<double> v(n);
    auto phi = [&](int i) { return (*I)(x[i]); };
    if (name == "one") {
      for (int i = 0; i < n; ++i) v[i] = 1;
    } else if (name == "r") {
      for (int i = 0; i < n; ++i) v[i] = x[i];
    } else if (name == "Phi") {
      for (int i = 0; i < n; ++i) v[i] = phi(i);
    } else if (name == "dPhi") {
      for (int i = 0; i < n; ++i) v[i] = I->d1(x[i]);
    } else if (name == "HL") {
      v = gg ? Hp : Ho;
    } else if (name == "HT") {
      v = HTp;
    } else if (name == "u" || name == "v") {
      std::vector<double> s(n);
      for (int i = 0; i < n; ++i) s[i] = phi(i) * phi(i) * (name == "u" ? 1 : x[i] * x[i] + 6);
      std::vector<double> a = apply(*F, 0, s, Zm::orth);
      for (int i = 0; i < n; ++i) v[i] = (name == "u" ? 1 : x[i] * x[i] + 6) + 3 * a[i];
    } else if (name == "uT" || name == "vT") {
      std::vector<double> s(n);
      for (int i = 0; i < n; ++i) s[i] = phi(i) * phi(i) * (name == "uT" ? 1 : x[i] * x[i] + 6);
      std::vector<double> a = apply(*T, 0, s, Zm::perp);
      double c = name == "uT" ? I1 / I2 : (J1 + 6 * I1) / I2;
      for (int i = 0; i < n; ++i) v[i] = (name == "uT" ? 1 : x[i] * x[i] + 6) + a[i] - c * phi(i);
    } else if (name == "tL") {
      std::vector<double> s(n);
      for (int i = 0; i < n; ++i) s[i] = x[i] * phi(i) * phi(i);
      std::vector<double> a = apply(*F, 1, s, gg ? Zm::perp : Zm::orth);
      for (int i = 0; i < n; ++i) v[i] = x[i] + I1 / A * I->d1(x[i]) + 3 * a[i];
    } else if (name == "tT") {
      std::vector<double> s(n);
      for (int i = 0; i < n; ++i) s[i] = x[i] * phi(i) * phi(i);
      std::vector<double> a = apply(*T, 1, s, Zm::orth);
      for (int i = 0; i < n; ++i) v[i] = x[i] + a[i];
    } else {
      die("unknown function " + name);
    }
    return v;
  }
  std::vector<double> eval(const Node &e, int gg, const std::string &key) {
    auto it = memo[gg].find(key);
    if (it != memo[gg].end()) return it->second;
    std::vector<double> v = eval_(e, gg);
    memo[gg][key] = v;
    return v;
  }
  std::vector<double> sub(const Node &e, int gg) {
    // the key of a subexpression: re-serialize
    return eval(e, gg, ser(e));
  }
  static std::string ser(const Node &e) {
    if (e.kids.empty()) return e.atom[0] == '(' ? e.atom + ")" : e.atom;
    std::string s = e.atom;
    for (auto &k : e.kids) s += " " + ser(k);
    return s + ")";
  }
  std::vector<double> eval_(const Node &e, int gg) {
    int n = nn();
    std::vector<double> v(n, 0);
    const std::string &op = e.atom;
    if (op == "(mono") {
      int a = atoi(e.kids[0].atom.c_str()), b = atoi(e.kids[1].atom.c_str()),
        c = atoi(e.kids[2].atom.c_str());
      for (int i = 0; i < n; ++i)
        v[i] = std::pow((*I)(x[i]), a) * std::pow(x[i], b) * std::pow(I->d1(x[i]), c);
    } else if (op == "(fun") {
      v = fun(e.kids[0].atom, gg);
    } else if (op == "(mul") {
      for (int i = 0; i < n; ++i) v[i] = 1;
      for (auto &k : e.kids) {
        std::vector<double> w = sub(k, gg);
        for (int i = 0; i < n; ++i) v[i] *= w[i];
      }
    } else if (op == "(add") {
      for (auto &k : e.kids) {
        std::vector<double> w = sub(k, gg);
        for (int i = 0; i < n; ++i) v[i] += w[i];
      }
    } else if (op == "(sub") {
      std::vector<double> a = sub(e.kids[0], gg), b = sub(e.kids[1], gg);
      for (int i = 0; i < n; ++i) v[i] = a[i] - b[i];
    } else if (op == "(scale") {
      double c = num(e.kids[0].atom);
      std::vector<double> w = sub(e.kids[1], gg);
      for (int i = 0; i < n; ++i) v[i] = c * w[i];
    } else if (op == "(L0") {
      v = apply(*F, 0, sub(e.kids[0], gg), Zm::orth);
    } else if (op == "(T0") {
      v = apply(*T, 0, sub(e.kids[0], gg), Zm::perp);
    } else {
      die("unknown operation " + op);
    }
    return v;
  }
  std::vector<double> eval_str(const std::string &s, int gg) {
    size_t p = 0;
    Node e = parse(s, p);
    return eval(e, gg, ser(e));
  }
  // Omega int r^2 f
  double integral(const std::vector<double> &f) const {
    std::vector<double> w(nn());
    for (int i = 0; i < nn(); ++i) w[i] = x[i] * x[i] * f[i];
    return 4 * M_PI * PFun::from_nodes(*g, w).integral();
  }
};

// ReBar's xy_points with, in addition, the r' range split geometrically towards r' = r (at
// r +- rho/2^k, k = 1..kgeo), where the high partial waves of the kernels decay on the scale r/l.
static std::vector<XYPoint> xy_points2(const std::vector<double> &redges, int nr,
    const std::vector<double> &rhoedges, int nrho, const std::vector<double> &rpb, int nrp,
    int kgeo, int agp, bool rhosplit) {
  std::vector<double> xr, wr, xh, wh, gx, gw;
  composite_gl(redges, nr, xr, wr);
  composite_gl(rhoedges, nrho, xh, wh);
  gauss_legendre(nrp, gx, gw);
  std::vector<XYPoint> pts;
  for (size_t i = 0; i < xr.size(); ++i) {
    double r = xr[i];
    if (rhosplit) {
      // the rho panels split at rho = r, where the r' range reaches the origin
      std::vector<double> he = rhoedges;
      if (r > he.front() && r < he.back()) he.push_back(r);
      std::sort(he.begin(), he.end());
      composite_gl(he, nrho, xh, wh);
    }
    for (size_t j = 0; j < xh.size(); ++j) {
      double rho = xh[j], a = std::fabs(r - rho), b = r + rho;
      std::vector<double> e = {a};
      for (double t : rpb)
        if (t > a && t < b) e.push_back(t);
      if (r > a && r < b) e.push_back(r);
      for (int k = 1; k <= kgeo; ++k) {
        double d = rho / (1 << k);
        if (r - d > a && r - d < b) e.push_back(r - d);
        if (r + d > a && r + d < b) e.push_back(r + d);
      }
      for (int k = -3; k <= agp; ++k) {
        double t = a * (1 + std::pow(2., k));
        if (a > 0 && t > a && t < b) e.push_back(t);
      }
      e.push_back(b);
      std::sort(e.begin(), e.end());
      for (size_t k = 0; k + 1 < e.size(); ++k) {
        double s = (e[k + 1] - e[k]) / 2, m = (e[k + 1] + e[k]) / 2;
        if (s <= 1e-14) continue;
        for (int q = 0; q < nrp; ++q) {
          double rp = m + s * gx[q], z = (r * r + rp * rp - rho * rho) / (2 * r * rp);
          z = std::max(-1., std::min(1., z));
          double w = 8 * M_PI * M_PI * r * rho * rp * wr[i] * wh[j] * s * gw[q];
          pts.push_back({r, rp, z, rho, w});
        }
      }
    }
  }
  return pts;
}

// The job.
struct Kern {
  int type; // 0 K2, 1 K2s, 2 Y, 3 W, 4 HR, 5 R, 6 KC
  int a[4];
  int na;
  int comp[2]; // composite per gauge (KC)
};
struct T2 {
  int comp_id;
  double coef;
  Kern k;
  int zk;
  int fi[2], gi[2]; // radial function indices per gauge
};
struct T1 {
  int comp_id;
  double coef;
  int kind; // 0 integral of f, 1 product
  int zk;
  int fi[2], gi[2];
};

static int ktype(const std::string &s) {
  return s == "L" ? 0 : s == "T" ? 1 : -1;
}

int main(int argc, char **argv) {
  if (argc < 3)
    die("usage: eval_d3 JOB OUT [-g 0|1|2] [-L LH] [-q NR NH NRP] [-c LCs] [-t THREADS] [-1]");
  int gridk = 0, Lh = 320, nr = 10, nh = 10, nrp = 10, nth = 2;
  bool only1 = false;
  std::vector<int> Ls = {40, 80, 160};
  for (int a = 3; a < argc; ++a) {
    std::string o = argv[a];
    if (o == "-g") gridk = atoi(argv[++a]);
    else if (o == "-L") Lh = atoi(argv[++a]);
    else if (o == "-q") {
      nr = atoi(argv[++a]);
      nh = atoi(argv[++a]);
      nrp = atoi(argv[++a]);
    } else if (o == "-c") {
      Ls.clear();
      std::stringstream ss(argv[++a]);
      std::string t;
      while (std::getline(ss, t, ',')) Ls.push_back(atoi(t.c_str()));
    } else if (o == "-t") nth = atoi(argv[++a]);
    else if (o == "-1") only1 = true;
    else die("bad option " + o);
  }
  double t0 = now();
  Grid g = gridk == 0 ? Grid::make(36, 20, 0.5) : gridk == 1 ? Grid::make(36, 24, 0.25)
                                                             : Grid::make(40, 28, 0.25, 6);
  Instanton I(3, g);
  int lmax = std::max(Lh, Ls.back());
  Fluct F(I, 3, 1, lmax), T(I, 1, 0, lmax);
  Ctx C;
  C.g = &g;
  C.I = &I;
  C.F = &F;
  C.T = &T;
  C.Lh = Lh;
  C.pw = {4, 6, 8};
  C.init();
  fprintf(stderr, "eval_d3: grid %d (%d nodes), LH %d, LC", gridk, g.nn(), Lh);
  for (int l : Ls) fprintf(stderr, " %d", l);
  fprintf(stderr, ", quadrature %d/%d/%d; setup %.1f s\n", nr, nh, nrp, now() - t0);
  // read the job
  std::ifstream in(argv[1]);
  std::string line;
  std::vector<int> comps;
  std::vector<T1> t1s;
  std::vector<T2> t2s;
  std::vector<std::vector<double>> rf; // radial functions at the nodes
  std::map<std::string, int> rfi;
  auto rfun = [&](const std::string &s, int gg) {
    std::string key = std::to_string(gg) + "|" + s;
    auto it = rfi.find(key);
    if (it != rfi.end()) return it->second;
    rf.push_back(C.eval_str(s, gg));
    rfi[key] = (int)rf.size() - 1;
    return (int)rf.size() - 1;
  };
  std::vector<std::unique_ptr<Comp>> cps;
  std::map<std::string, int> cpi;
  int cur = -1;
  // split "A B C ..." where expressions are parenthesized
  auto fields = [](const std::string &s) {
    std::vector<std::string> out;
    size_t p = 0;
    while (p < s.size()) {
      while (p < s.size() && s[p] == ' ') ++p;
      if (p >= s.size()) break;
      size_t q = p;
      int depth = 0;
      while (q < s.size()) {
        if (s[q] == '(') depth++;
        if (s[q] == ')') depth--;
        if (s[q] == ' ' && depth == 0) break;
        ++q;
      }
      out.push_back(s.substr(p, q - p));
      p = q;
    }
    return out;
  };
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    std::vector<std::string> f = fields(line);
    if (f[0] == "C") {
      cur = atoi(f[1].c_str());
      comps.push_back(cur);
    } else if (f[0] == "E") {
      cur = -1;
    } else if (f[0] == "T1" || f[0] == "TP") {
      T1 t;
      t.comp_id = cur;
      t.coef = num(f[1]);
      t.kind = f[0] == "TP";
      t.zk = t.kind ? atoi(f[2].c_str()) : 0;
      for (int gg = 0; gg < 2; ++gg) {
        t.fi[gg] = rfun(f[t.kind ? 3 : 2], gg);
        t.gi[gg] = t.kind ? rfun(f[4], gg) : -1;
      }
      t1s.push_back(t);
    } else if (f[0] == "T2") {
      if (only1) continue;
      T2 t;
      t.comp_id = cur;
      t.coef = num(f[1]);
      std::string ks = f[2];
      // kernel: TYPE:a:b..., KC:a:b:c:W
      std::vector<std::string> kp;
      size_t p = 0;
      for (int cnt = 0; cnt < 4 && p != std::string::npos; ++cnt) {
        size_t q = ks.find(':', p);
        if (ks.compare(0, 2, "KC") == 0 && cnt == 3) {
          kp.push_back(ks.substr(p, q - p));
          kp.push_back(ks.substr(q + 1));
          p = std::string::npos;
          break;
        }
        kp.push_back(ks.substr(p, q == std::string::npos ? std::string::npos : q - p));
        p = q == std::string::npos ? q : q + 1;
      }
      if (p != std::string::npos) {
        while (p != std::string::npos) {
          size_t q = ks.find(':', p);
          kp.push_back(ks.substr(p, q == std::string::npos ? std::string::npos : q - p));
          p = q == std::string::npos ? q : q + 1;
        }
      }
      std::string ty = kp[0];
      Kern &k = t.k;
      k.na = 0;
      k.type = ty == "K2" ? 0 : ty == "K2s" ? 1 : ty == "Y" ? 2 : ty == "W" ? 3 : ty == "HR" ? 4
          : ty == "R" ? 5 : ty == "KC" ? 6 : ty == "C1" ? 7 : -1;
      if (k.type < 0) die("unknown kernel " + ks);
      if (k.type == 7) {
        // the composite alone (tests): C1:c:W, written as KC with a[2] = c
        std::string rest = ks.substr(3);
        kp = {"C1", "L", "L", rest.substr(0, 1), rest.substr(2)};
      }
      int nk = k.type >= 6 ? 3 : (int)kp.size() - 1;
      for (int j = 0; j < nk; ++j) k.a[k.na++] = ktype(kp[1 + j]);
      if (k.type >= 6) {
        const std::string &ws = kp[4];
        for (int gg = 0; gg < 2; ++gg) {
          std::vector<double> wn = C.eval_str(ws, gg);
          // gauge independent composites are shared
          bool dep = k.a[2] == 0 || C.eval_str(ws, 0) != C.eval_str(ws, 1);
          std::string key = std::to_string(k.a[2]) + "|" + (dep ? std::to_string(gg) : "*") + "|"
              + ws;
          auto it = cpi.find(key);
          if (it == cpi.end()) {
            double tc = now();
            cps.emplace_back(new Comp());
            const Fluct &K = k.a[2] == 0 ? F : T;
            Zm zm = k.a[2] == 0 ? (gg ? Zm::perp : Zm::orth) : Zm::perp;
            cps.back()->build(K, wn, Ls.back(), zm);
            it = cpi.emplace(key, (int)cps.size() - 1).first;
            fprintf(stderr, "  composite %s: %zu functions, %.1f s\n", key.c_str(),
              cps.back()->funs.size(), now() - tc);
          }
          k.comp[gg] = it->second;
        }
      }
      t.zk = atoi(f[3].c_str());
      for (int gg = 0; gg < 2; ++gg) {
        t.fi[gg] = rfun(f[4], gg);
        t.gi[gg] = rfun(f[5], gg);
      }
      t2s.push_back(t);
    } else {
      die("bad job line " + line);
    }
  }
  fprintf(stderr,
    "  %zu components, %zu one-point terms, %zu two-point terms, %zu radial functions, %zu "
    "composites; %.1f s\n", comps.size(), t1s.size(), t2s.size(), rf.size(), cps.size(),
    now() - t0);
  // one-point terms
  std::map<int, double> val[2];
  for (int gg = 0; gg < 2; ++gg) {
    for (const T1 &t : t1s) {
      double v;
      if (t.kind == 0)
        v = C.integral(rf[t.fi[gg]]);
      else
        v = (t.zk % 2 ? 0. : 1. / (t.zk + 1)) * C.integral(rf[t.fi[gg]]) * C.integral(rf[t.gi[gg]]);
      val[gg][t.comp_id] += t.coef * v;
    }
  }
  // two-point terms
  size_t nl = Ls.size(), nt = t2s.size();
  std::vector<double> sums;
  if (nt) {
    std::vector<PFun> rpf(rf.size());
    std::vector<int> used(rf.size(), 0);
    for (const T2 &t : t2s)
      for (int gg = 0; gg < 2; ++gg) used[t.fi[gg]] = used[t.gi[gg]] = 1;
    std::vector<int> bidx(rf.size(), -1);
    std::vector<const PFun *> bp;
    for (size_t i = 0; i < rf.size(); ++i)
      if (used[i]) {
        rpf[i] = PFun::from_nodes(g, rf[i]);
        bidx[i] = (int)bp.size();
        bp.push_back(&rpf[i]);
      }
    Bank rbank;
    rbank.build(g, bp);
    bool needhr = false;
    for (const T2 &t : t2s) needhr |= t.k.type == 4;
    // r up to R: some two-point integrands decay only like r^3 e^-r (a single Phi with the growing
    // L x^2)
    std::vector<double> re = {0, 0.5, 1, 1.5, 2, 3, 4, 6, 9, 13, 20, 28, 36};
    if (getenv("RMAX20")) re = {0, 0.5, 1, 1.5, 2, 3, 4, 6, 9, 13, 20};
    std::vector<double> he = {0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 9, 13, 20, 28};
    if (getenv("HEGEO")) {
      int ng = atoi(getenv("HEGEO"));
      std::vector<double> h2;
      h2.push_back(0);
      for (int k = ng; k >= 1; --k) h2.push_back(0.25 / (1 << k));
      for (size_t k = 1; k < he.size(); ++k) h2.push_back(he[k]);
      he = h2;
    }
    std::vector<double> rpb = {0.5, 1, 1.5, 2, 3, 4, 6, 9, 13, 20, 28};
    int kgeo = getenv("KGEO") ? atoi(getenv("KGEO")) : 0;
    int agp = getenv("AGEO") ? atoi(getenv("AGEO")) : -4;
    bool rhosplit = !getenv("NORHOSPLIT");
    std::vector<XYPoint> pts = xy_points2(re, nr, he, nh, rpb, nrp, kgeo, agp, rhosplit);
    int L = Ls.back();
    double phi00 = I(0) * I(0);
    fprintf(stderr, "  two-point quadrature: %zu points\n", pts.size());
    double tq = now();
    std::vector<std::vector<double>> accs(nth, std::vector<double>(nt * 2 * nl, 0.));
    std::vector<size_t> blk(pts.size());
    for (size_t ip = 0, b = 0; ip < pts.size(); ++ip) {
      if (ip > 0 && pts[ip].r != pts[ip - 1].r) ++b;
      blk[ip] = b;
    }
    auto work = [&](int th) {
      // blocks of equal r, dealt round-robin to the threads (the cost per point depends on r)
      Fluct::Cache cx[2], cy[2];
      std::vector<double> ho(L + 1), hm(L + 1), Pl(L + 1);
      // Coincident partial sums (orth).
      std::vector<double> hLx(nl), hTx(nl), hLy(nl), hTy(nl);
      std::vector<double> hL(nl), hT(nl);
      std::vector<double> fx(bp.size()), fy(bp.size());
      size_t nc = cps.size();
      std::vector<std::vector<double>> cfx(nc), cfy(nc), csum(nc, std::vector<double>(nl));
      double lastr = -1;
      auto coinc = [&](const Fluct &K, Fluct::Cache &c, std::vector<double> &out) {
        K.combine(c, c, L, true, ho.data(), hm.data());
        double s = K.wsub(c.r, c.r) * g0sq_kernel(3, 0);
        size_t jj = 0;
        for (int l = 0; l <= L; ++l) {
          s += kappa(3, l) * ho[l];
          while (jj < nl && Ls[jj] == l) out[jj++] = s;
        }
      };
      for (size_t ip = 0; ip < pts.size(); ++ip) {
        if (blk[ip] % nth != (size_t)th) continue;
        const XYPoint &q = pts[ip];
        if (q.r != lastr) {
          F.fill(q.r, L, cx[0]);
          T.fill_from(cx[0], cx[1]);
          rbank.eval(q.r, fx.data());
          for (size_t k = 0; k < nc; ++k) {
            cfx[k].resize(cps[k]->bank.nf);
            cps[k]->bank.eval(q.r, cfx[k].data());
          }
          if (needhr) {
            coinc(F, cx[0], hLx);
            coinc(T, cx[1], hTx);
          }
          lastr = q.r;
        }
        F.fill(q.rp, L, cy[0]);
        T.fill_from(cy[0], cy[1]);
        rbank.eval(q.rp, fy.data());
        if (needhr) {
          coinc(F, cy[0], hLy);
          coinc(T, cy[1], hTy);
        }
        bool sw = q.rp < q.r;
        const Fluct::Cache &cl0 = sw ? cy[0] : cx[0], &cg0 = sw ? cx[0] : cy[0];
        const Fluct::Cache &cl1 = sw ? cy[1] : cx[1], &cg1 = sw ? cx[1] : cy[1];
        // Legendre polynomials
        Pl[0] = 1;
        if (L >= 1) Pl[1] = q.z;
        for (int l = 2; l <= L; ++l)
          Pl[l] = ((2 * l - 1) * q.z * Pl[l - 1] - (l - 1) * Pl[l - 2]) / l;
        // H(x, y) partial sums (orth)
        for (int kk = 0; kk < 2; ++kk) {
          const Fluct &K = kk ? T : F;
          K.combine(kk ? cl1 : cl0, kk ? cg1 : cg0, L, true, ho.data(), hm.data());
          double s = K.wsub(q.r, q.rp) * g0sq_kernel(3, q.rho);
          size_t jj = 0;
          std::vector<double> &out = kk ? hT : hL;
          for (int l = 0; l <= L; ++l) {
            s += kappa(3, l) * Pl[l] * ho[l];
            while (jj < nl && Ls[jj] == l) out[jj++] = s;
          }
        }
        double rLf = F.rank_full(q.r, q.rp, q.z), rTf = T.rank_full(q.r, q.rp, q.z);
        double rLx = F.rank_full(q.r, q.r, 1), rLy = F.rank_full(q.rp, q.rp, 1);
        double rTx = T.rank_full(q.r, q.r, 1), rTy = T.rank_full(q.rp, q.rp, 1);
        // composites (only where Phi(r) Phi(r') matters)
        bool docomp = nc > 0 && I(q.r) * I(q.rp) > 1e-15 * phi00;
        if (docomp) {
          for (size_t k = 0; k < nc; ++k) {
            const Comp &cp = *cps[k];
            cfy[k].resize(cp.bank.nf);
            cp.bank.eval(q.rp, cfy[k].data());
            const std::vector<double> &al = sw ? cfy[k] : cfx[k], &ag = sw ? cfx[k] : cfy[k];
            const Fluct::Cache &kl = cp.K == &F ? cl0 : cl1, &kg = cp.K == &F ? cg0 : cg1;
            double W = (cp.w(q.r) + cp.w(q.rp)) / 2;
            double s = W * g0sq_kernel(3, q.rho);
            size_t jj = 0;
            for (int l = 0; l <= cp.Lc; ++l) {
              double g0 = std::exp(kl.li[l] + kg.lk[l]), t = 0;
              for (const Comp::T4 &tt : cp.terms[l])
                t += tt.coef * (tt.ca ? al[tt.ia] : kl.f[tt.ia])
                    * (tt.cb ? ag[tt.ib] : kg.f[tt.ib]);
              double e = -0.5 * g0 * (1 + kl.r * kl.yu[l] + kg.r * kg.yw[l]);
              s += kappa(3, l) * Pl[l] * (g0 * t - W * e);
              while (jj < nl && Ls[jj] == l) csum[k][jj++] = s;
            }
          }
        }
        double G = g0_kernel(3, q.rho), G2 = G * G, G3 = G2 * G;
        double *acc = accs[th].data();
        for (size_t it = 0; it < nt; ++it) {
          const T2 &t = t2s[it];
          if (t.k.type >= 6 && !docomp) continue;
          double zf = t.zk == 0 ? 1 : t.zk == 1 ? q.z : t.zk == 2 ? q.z * q.z : std::pow(q.z, t.zk);
          for (int gg = 0; gg < 2; ++gg) {
            double fr = fx[bidx[t.fi[gg]]], gr = fy[bidx[t.gi[gg]]];
            double base = q.w * t.coef * zf;
            for (size_t j = 0; j < nl; ++j) {
              double Hs[2] = {hL[j] - (gg ? rLf : 0), hT[j] - rTf};
              const Kern &k = t.k;
              double v = 0;
              switch (k.type) {
              case 0:
                v = (G + Hs[k.a[0]]) * (G + Hs[k.a[1]]);
                break;
              case 1:
                v = (G + Hs[k.a[0]]) * (G + Hs[k.a[1]]) - G2;
                break;
              case 2:
                v = (G + Hs[k.a[0]]) * (G + Hs[k.a[1]]) * (G + Hs[k.a[2]]) - G3;
                break;
              case 3: {
                double p = 1, sh = 0;
                for (int a = 0; a < 4; ++a) {
                  p *= G + Hs[k.a[a]];
                  sh += Hs[k.a[a]];
                }
                v = p - G2 * G2 - G3 * sh;
                break;
              }
              case 4: {
                double hx = k.a[0] == 0 ? hLx[j] - (gg ? rLx : 0) : hTx[j] - rTx;
                double hy = k.a[0] == 0 ? hLy[j] - (gg ? rLy : 0) : hTy[j] - rTy;
                v = G3 * (Hs[k.a[0]] - (hx + hy) / 2);
                break;
              }
              case 5: {
                double fy_ = fy[bidx[t.fi[gg]]], gx_ = fx[bidx[t.gi[gg]]];
                v = G3 * (fr * gr - (fr * gx_ + fy_ * gr) / 2);
                // the weights are inside: undo the outer product below
                acc[(it * 2 + gg) * nl + j] += base * v;
                continue;
              }
              case 6:
                v = (G + Hs[k.a[0]]) * (G + Hs[k.a[1]]) * csum[k.comp[gg]][j];
                break;
              case 7:
                v = csum[k.comp[gg]][j];
                break;
              }
              acc[(it * 2 + gg) * nl + j] += base * fr * gr * v;
            }
          }
        }
      }
    };
    std::vector<std::thread> ths;
    for (int th = 1; th < nth; ++th) ths.emplace_back(work, th);
    work(0);
    for (auto &x : ths) x.join();
    sums.assign(nt * 2 * nl, 0.);
    for (int th = 0; th < nth; ++th)
      for (size_t i = 0; i < sums.size(); ++i) sums[i] += accs[th][i];
    fprintf(stderr, "  two-point integrals: %.1f s\n", now() - tq);
  }
  // Output: per component, the value at every cutoff (one-point terms added) and the Richardson
  // value.
  FILE *fo = fopen(argv[2], "w");
  fprintf(fo, "# eval_d3: grid %d, LH %d, quadrature %d/%d/%d, cutoffs", gridk, Lh, nr, nh, nrp);
  for (int l : Ls) fprintf(fo, " %d", l);
  fprintf(fo, "\n# id  gauge0: value err (last cutoff, Richardson)  gauge1: value err\n");
  for (int cid : comps) {
    fprintf(fo, "%d", cid);
    for (int gg = 0; gg < 2; ++gg) {
      std::vector<double> v(nl, val[gg].count(cid) ? val[gg][cid] : 0.);
      for (size_t it = 0; it < nt; ++it)
        if (t2s[it].comp_id == cid)
          for (size_t j = 0; j < nl; ++j) v[j] += sums[(it * 2 + gg) * nl + j];
      double best = v[nl - 1], err = 0;
      if (nl >= 2) {
        double r1 = richardson(v[nl - 2], v[nl - 1], 4);
        err = std::fabs(r1 - v[nl - 1]);
        if (nl >= 3) err += std::fabs(r1 - richardson(v[nl - 3], v[nl - 2], 4));
        best = r1;
      }
      fprintf(fo, " %.16e %.2e", best, err);
      for (size_t j = 0; j < nl; ++j) fprintf(fo, " %.16e", v[j]);
    }
    fprintf(fo, "\n");
  }
  fclose(fo);
  fprintf(stderr, "  total %.1f s\n", now() - t0);
  return 0;
}

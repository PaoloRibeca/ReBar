/*
    jobs.hpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    What the programs of the integrator in partial waves share to read
    their job files (tools/waves-jobs.py): the coincident kernels H(x, x)
    at the nodes, the radial weights of the points (Phi^k, x^2, r Phi',
    r Phi, r, H, H_T and the leaf tables), and the leaf tables of one
    line, f(r) = int d^3y w(y) K(x, y) (x_hat . y_hat)^ndot, from the l
    components of K w with the scaled apply of pw.hpp, and of two lines
    without dots (the bubbles), per gauge (0 dd: L_perp; 1 gd: L_orth;
    L_T perp in both).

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

#pragma once
#include "pw.hpp"

#include <map>
#include <sstream>
#include <string>

namespace pw {
inline void die(const std::string &s) {
  fprintf(stderr, "pw: %s\n", s.c_str());
  exit(1);
}
inline std::vector<std::string> split(const std::string &s, char c) {
  std::vector<std::string> o;
  std::string t;
  std::stringstream ss(s);
  while (std::getline(ss, t, c)) o.push_back(t);
  return o;
}

// The coincident kernels at the nodes: H_perp, H_orth (L), H_T perp; sum to LH with the tail c4
// c6 c8 (rebar-integrate.waves-check kern: equal to inst's hcoinc and to integrals-d3.json's H2,
// HT2, HHT within 1e-12).
struct Coinc {
  std::vector<double> hp, ho, ht;
  void build(const Setup &S, int LH) {
    std::vector<double> pw4 = {4, 6, 8};
    hp.resize(S.nn);
    ho.resize(S.nn);
    ht.resize(S.nn);
    for (int i = 0; i < S.nn; ++i) {
      ho[i] = S.FL->hcoinc(S.x[i], LH, Zm::orth, pw4);
      hp[i] = S.FL->hcoinc(S.x[i], LH, Zm::perp, pw4);
      ht[i] = S.FT->hcoinc(S.x[i], LH, Zm::perp, pw4);
    }
  }
};

struct Tables {
  std::map<int, std::vector<double>> v[2]; // per gauge
};

// The weight of a point at the nodes in gauge g (0 dd, 1 gd): factors joined by '*'.
inline std::vector<double> weight(const Setup &S, const Coinc &C, const Tables &T,
    const std::string &w, const std::string &sl, int g) {
  std::vector<double> v(S.nn, 1.);
  auto mul = [&](const std::vector<double> &a) {
    for (int i = 0; i < S.nn; ++i) v[i] *= a[i];
  };
  for (const std::string &x : split(w, '*')) {
    if (x == "1") continue;
    if (x == "Phi") mul(S.phi);
    else if (x.size() == 4 && x.compare(0, 3, "Phi") == 0 && isdigit(x[3]))
      for (int k = 0; k < x[3] - '0'; ++k) mul(S.phi);
    else if (x == "x2")
      for (int i = 0; i < S.nn; ++i) v[i] *= S.x[i] * S.x[i];
    else if (x == "xdPhi")
      for (int i = 0; i < S.nn; ++i) v[i] *= S.x[i] * S.dphi[i];
    else if (x == "rPhi")
      for (int i = 0; i < S.nn; ++i) v[i] *= S.x[i] * S.phi[i];
    else if (x == "r")
      for (int i = 0; i < S.nn; ++i) v[i] *= S.x[i];
    else if (x == "H") mul(g ? C.ho : C.hp);
    else if (x == "HT") mul(C.ht);
    else if (x.size() >= 2 && x[0] == 'T') {
      auto it = T.v[g].find(atoi(x.c_str() + 1));
      if (it == T.v[g].end()) die("table not defined: " + x);
      mul(it->second);
    } else die("unknown weight factor " + x);
  }
  if (sl != "-" && !sl.empty())
    for (const std::string &x : split(sl, ',')) {
      if (x == "H") mul(g ? C.ho : C.hp);
      else if (x == "HT") mul(C.ht);
      else die("unknown self-loop " + x);
    }
  return v;
}

// (2 l + 1) / 2 int_-1^1 P_l(z) z^nd dz: the l components of (x_hat . y_hat)^nd.
inline double dotcoef(int l, int nd) {
  std::vector<double> x, w;
  gauss_legendre(32, x, w);
  double s = 0;
  for (size_t k = 0; k < x.size(); ++k) {
    double z = x[k], p0 = 1, p1 = z, pl = l == 0 ? 1 : z;
    for (int j = 2; j <= l; ++j) {
      pl = ((2 * j - 1) * z * p1 - (j - 1) * p0) / j;
      p0 = p1;
      p1 = pl;
    }
    s += w[k] * pl * std::pow(z, nd);
  }
  return (2 * l + 1) / 2. * s;
}

// A bubble leaf (two lines to the parent, no dots): f(r) = sum_l (2l+1)/(4 pi) int s^2 w K1_l K2_l
// ds = sum_l (2l+1)/(4 pi) sum_tu c_t c_u e^2 [b_t b_u A_tu + a_t a_u B_tu] (scaled integrals of
// c = 2), its terms falling like (l + 1/2)^-2: the sum to LB plus the tail {2, 4, 6, 8} fitted on
// [LB/2, LB] at every node (the free bubble to 6e-11, the stored bubble tables to 1e-4).
inline void bubble_table(const Setup &S, int LB, int k1, int k2, const std::vector<double> &w,
    std::vector<double> &out) {
  int nn = S.nn;
  std::vector<std::vector<double>> T(LB + 1, std::vector<double>(nn, 0));
  std::vector<KTerm> t1, t2;
  std::vector<double> F(nn), A(nn), B(nn);
  for (int l = 0; l <= LB; ++l) {
    Scaled fw, bw;
    fw.build(S, l, 2, 1);
    bw.build(S, l, 2, -1);
    kterms(S, k1, l, false, t1);
    kterms(S, k2, l, false, t2);
    const double *e = &S.e[(size_t)l * nn];
    for (const KTerm &t : t1)
      for (const KTerm &u : t2) {
        for (int i = 0; i < nn; ++i) F[i] = S.x[i] * S.x[i] * w[i] * t.a[i] * u.a[i];
        fw.solve(F.data(), A.data());
        for (int i = 0; i < nn; ++i) F[i] = S.x[i] * S.x[i] * w[i] * t.b[i] * u.b[i];
        bw.solve(F.data(), B.data());
        for (int i = 0; i < nn; ++i)
          T[l][i] += (2 * l + 1) / (4 * M_PI) * t.c * u.c * e[i] * e[i] *
              (t.b[i] * u.b[i] * A[i] + t.a[i] * u.a[i] * B[i]);
      }
  }
  out.assign(nn, 0);
  std::vector<double> t(LB + 1);
  for (int i = 0; i < nn; ++i) {
    double s = 0;
    for (int l = 0; l <= LB; ++l) s += (t[l] = T[l][i]);
    out[i] = s + tail_sum(t, LB / 2, LB, {2, 4, 6, 8});
  }
}

inline void make_table(const Setup &S, const Coinc &C, Tables &T, int id, const std::string &w,
    const std::string &sl, const std::string &line, int nd, const std::string &kids, int LB = 320) {
  std::vector<std::string> two = split(line, ',');
  if (two.size() == 2) {
    if (nd != 0) die("bubble leaf with dots: " + line);
    for (int g = 0; g < 2; ++g) {
      std::vector<double> src = weight(S, C, T, w, sl, g);
      if (kids != "-")
        for (const std::string &k : split(kids, ',')) {
          auto it = T.v[g].find(atoi(k.c_str()));
          if (it == T.v[g].end()) die("child table not defined: " + k);
          for (int i = 0; i < S.nn; ++i) src[i] *= it->second[i];
        }
      int k1 = two[0] == "LT" ? KT : g ? KLO : KLP, k2 = two[1] == "LT" ? KT : g ? KLO : KLP;
      bubble_table(S, std::min(LB, S.L), k1, k2, src, T.v[g][id]);
    }
    return;
  }
  for (int g = 0; g < 2; ++g) {
    std::vector<double> src = weight(S, C, T, w, sl, g);
    if (kids != "-")
      for (const std::string &k : split(kids, ',')) {
        auto it = T.v[g].find(atoi(k.c_str()));
        if (it == T.v[g].end()) die("child table not defined: " + k);
        for (int i = 0; i < S.nn; ++i) src[i] *= it->second[i];
      }
    // the l components by pw's scaled apply (in the scaled form in which inst's Fluct::apply
    // integrates for l >= 2)
    std::vector<double> out(S.nn, 0), a(S.nn);
    int kind = line == "LT" ? KT : g ? KLO : KLP;
    if (line != "L" && line != "LT") die("table line " + line);
    std::vector<KTerm> kt;
    for (int l = nd % 2; l <= nd; l += 2) {
      double c = dotcoef(l, nd);
      Scaled fw, bw;
      fw.build(S, l, 1, 1);
      bw.build(S, l, 1, -1);
      kterms(S, kind, l, false, kt);
      kapply(S, l, kt, fw, bw, src.data(), a.data());
      for (int i = 0; i < S.nn; ++i) out[i] += c * a[i];
    }
    T.v[g][id] = out;
  }
}
} // namespace pw

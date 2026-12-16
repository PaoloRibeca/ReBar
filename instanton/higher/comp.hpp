/*
    comp.hpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The composite kernels C = K w K of eval_d3.cpp in partial waves, from
    scaled separable terms and first-order ODEs (see eval_d3.cpp).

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
#include "inst.hpp"
#include <cmath>
#include <map>
#include <vector>

namespace inst {
// Composite kernels.
struct Comp {
  const Fluct *K;
  int Lc;
  std::vector<PFun> funs;
  struct T4 {
    double coef;
    int ia, ib;
    bool ca, cb; // true: the composite's own function, false: K's
  };
  std::vector<std::vector<T4>> terms;
  Bank bank;
  PFun w;
  void build(const Fluct &K_, const std::vector<double> &wn, int Lc_, Zm zm) {
    K = &K_;
    Lc = Lc_;
    const Grid &g = *K->g;
    int n = g.nn();
    std::vector<double> x = g.nodes();
    w = PFun::from_nodes(g, wn);
    int m = Lc + 1;
    std::vector<double> LI(n * m), LK(n * m), YU(n * m), YW(n * m);
    for (int i = 0; i < n; ++i)
      free_logs(3, x[i], Lc, &LI[i * m], &LK[i * m], &YU[i * m], &YW[i * m]);
    std::map<int, std::vector<double>> kv;
    auto kn = [&](int idx) -> const std::vector<double> & {
      auto it = kv.find(idx);
      if (it == kv.end()) it = kv.emplace(idx, K->funs[idx].at_nodes()).first;
      return it->second;
    };
    terms.assign(m, {});
    std::vector<double> P(n), F(n), e(n);
    for (int l = 0; l <= Lc; ++l) {
      const std::vector<Term> &ts = K->terms(l, zm);
      for (int i = 0; i < n; ++i) e[i] = std::exp(LI[i * m + l] + LK[i * m + l]);
      for (const Term &t : ts)
        for (const Term &u : ts) {
          const std::vector<double> &At = kn(t.ia), &Bt = kn(t.ib), &Au = kn(u.ia), &Bu = kn(u.ib);
          double cc = t.coef * u.coef;
          for (int i = 0; i < n; ++i) {
            P[i] = 2 * YU[i * m + l];
            F[i] = x[i] * x[i] * At[i] * Au[i] * wn[i];
          }
          std::vector<double> S1 = solve_first(g, P, F, 0, +1).at_nodes();
          for (int i = 0; i < n; ++i) {
            P[i] = 0;
            F[i] = x[i] * x[i] * e[i] * Bt[i] * Au[i] * wn[i];
          }
          std::vector<double> D = solve_first(g, P, F, 0, +1).at_nodes();
          for (int i = 0; i < n; ++i) {
            P[i] = 2 * YW[i * m + l];
            F[i] = -x[i] * x[i] * Bt[i] * Bu[i] * wn[i];
          }
          std::vector<double> S3 = solve_first(g, P, F, 0, -1).at_nodes();
          std::vector<double> a1(n), a3(n), b2(n), b4(n);
          for (int i = 0; i < n; ++i) {
            a1[i] = e[i] * Bt[i] * S1[i];
            a3[i] = At[i] * D[i];
            b2[i] = Bu[i] * D[i];
            b4[i] = e[i] * Au[i] * S3[i];
          }
          int k0 = (int)funs.size();
          funs.push_back(PFun::from_nodes(g, a1));
          funs.push_back(PFun::from_nodes(g, a3));
          funs.push_back(PFun::from_nodes(g, b2));
          funs.push_back(PFun::from_nodes(g, b4));
          terms[l].push_back({cc, k0, u.ib, true, false});
          terms[l].push_back({cc, t.ia, k0 + 2, false, true});
          terms[l].push_back({-cc, k0 + 1, u.ib, true, false});
          terms[l].push_back({cc, t.ia, k0 + 3, false, true});
        }
    }
    std::vector<const PFun *> fp;
    for (auto &f : funs) fp.push_back(&f);
    bank.build(g, fp);
  }
};

} // namespace inst

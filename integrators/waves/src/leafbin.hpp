/*
    leafbin.hpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The stored leaf tables (integrators/mpf/src/leaf.h's RBLEAF3 format,
    written by integrators/radial's leafbuild), read whole and evaluated
    with leaf.h's lf_eval, for the comparisons with the leaf tables in
    partial waves.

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
#include "jobs.hpp"
#include "leaf.h"

#include <cstring>

namespace pw {
struct Leaf {
  int n = 0, ntab = 0, im = 0, blk = 0, m = 0;
  double h = 0, c = 0;
  std::vector<int> kappa;
  std::vector<double> v;
  void load(const std::string &fn) {
    FILE *f = fopen(fn.c_str(), "rb");
    if (!f) die("cannot open " + fn);
    char mg[8];
    if (fread(mg, 1, 8, f) != 8 || memcmp(mg, "RBLEAF3\n", 8)) die("not RBLEAF3: " + fn);
    int hd[4];
    double dh[2];
    if (fread(hd, sizeof(int), 4, f) != 4 || fread(dh, sizeof(double), 2, f) != 2)
      die("short " + fn);
    n = hd[0];
    ntab = hd[1];
    im = hd[2];
    blk = hd[3];
    h = dh[0];
    c = dh[1];
    m = im > 0 ? n + 1 : n;
    kappa.resize(ntab);
    v.resize((size_t)2 * ntab * m);
    if (fread(kappa.data(), sizeof(int), ntab, f) != (size_t)ntab ||
        fread(v.data(), sizeof(double), v.size(), f) != v.size())
      die("short " + fn);
    fclose(f);
  }
  // F_dd, F_gd of table k at radius r, unscaled
  void eval(int k, double r, double &fd, double &fg) const {
    lf_eval(v.data(), n, im, blk, h, c, k, r, &fd, &fg);
    double e = std::exp(-kappa[k] * r);
    fd *= e;
    fg *= e;
  }
  bool zero(int k) const {
    if (k >= ntab) return true;
    for (int j = 0; j < 2 * m; ++j)
      if (v[(size_t)2 * k * m + j] != 0) return false;
    return true;
  }
  // the table k at the nodes of S, per gauge, into T
  void put(const Setup &S, int k, Tables &T) const {
    for (int g = 0; g < 2; ++g) T.v[g][k].resize(S.nn);
    for (int i = 0; i < S.nn; ++i) {
      double fd, fg;
      eval(k, S.x[i], fd, fg);
      T.v[0][k][i] = fd;
      T.v[1][k][i] = fg;
    }
  }
};
} // namespace pw

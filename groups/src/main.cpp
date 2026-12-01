/*
    main.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    groupweights: the tensor weights of the classes of one order of the
    ledger in a theory with two couplings, their exact checks, and the sum
    of the order with its covariance, as polynomials in N:
      groupweights GROUP KIND L CLASSES [--m M] [--counts FILE]
          [--sums FILE]
    reads CLASSES (groups/classes.py: one class per line, "nickel <TAB>
    weight polynomial as exact fractions <TAB> integral <TAB> its error",
    '#' lines skipped) of the order KIND L (b, h or c), counts the weights
    of GROUP (cubic or onm, the latter with M flavours, default 2) of
    every class, checks them exactly (cubic.cpp, onm.cpp), and writes the
    order's sums to the JSON file of --sums:
      sum(t, k, j) = sum_G S_G I_G w_G(t, k, j)
    the coefficient of N^j of the projection t of the order at
    u^(V-k) v^k, and their covariance
      cov(q, q') = sum_G S_G^2 err_G^2 w_G(q) w_G(q')
    over the entries q = (t, k, j) that any class reaches ("index"),
    classes being independent; with the number of classes and the counts
    of the exact checks passed and failed. --counts FILE writes the
    counts of every class, "nickel <TAB> V <TAB> E <TAB> t:k:c_0,c_1,...;
    ..." (the nonzero (t, k) blocks, c_j the count with j closed loops).
    The sums are accumulated in list order in long double, so that the
    output does not depend on the number of threads (OMP_NUM_THREADS).
    Exit status 1 if a graph cannot be counted or a check fails.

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

#include "tensors.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <omp.h>

static const char *USAGE =
  "usage: groupweights GROUP KIND L CLASSES [--m M] [--counts FILE] [--sums FILE]\n"
  "  GROUP cubic | onm; KIND b | h | c; L loops; CLASSES the class table of groups/classes.py\n";

int main(int argc, char **argv) {
  if (argc < 5) { fputs(USAGE, stderr); return 2; }
  Group group;
  if (!group_from_string(argv[1], &group)) {
    fprintf(stderr, "groupweights: unknown group '%s'\n%s", argv[1], USAGE);
    return 2;
  }
  const std::string kind = argv[2];
  const int L = atoi(argv[3]);
  if ((kind != "b" && kind != "h" && kind != "c") || L < 1) { fputs(USAGE, stderr); return 2; }
  // The vertices and legs of the graphs of the order.
  const int Vord = kind == "b" ? L + 1 : L, Eord = kind == "b" ? 4 : 2;
  if (Vord > MAXV) {
    fprintf(stderr, "groupweights: %s%d has more than %d vertices\n", kind.c_str(), L, MAXV);
    return 2;
  }
  int m = 2;
  std::string countsfile, sumsfile;
  for (int a = 5; a < argc; ++a) {
    const std::string o = argv[a];
    if (o == "--m" && a + 1 < argc) m = atoi(argv[++a]);
    else if (o == "--counts" && a + 1 < argc) countsfile = argv[++a];
    else if (o == "--sums" && a + 1 < argc) sumsfile = argv[++a];
    else { fprintf(stderr, "groupweights: unknown option '%s'\n%s", o.c_str(), USAGE); return 2; }
  }
  if (m < 1 || m > 8) { fprintf(stderr, "groupweights: --m must be 1 to 8\n"); return 2; }
  std::vector<ClassRow> rows;
  {
    std::ifstream f(argv[4]);
    if (!f) { fprintf(stderr, "groupweights: cannot read %s\n", argv[4]); return 2; }
    std::string line, err;
    long ln = 0;
    while (std::getline(f, line)) {
      ++ln;
      if (line.empty() || line[0] == '#') continue;
      ClassRow r;
      if (!parse_row(line, r, &err)) {
        fprintf(stderr, "groupweights: %s, line %ld: %s\n", argv[4], ln, err.c_str());
        return 2;
      }
      rows.push_back(r);
    }
  }
  const long n = (long)rows.size();
  // Counted in chunks (the counts of one chunk in memory), checked and summed in list order.
  const long CHUNK = 32768;
  int maxst = 0, maxw = 0;
  OrderSums sums(group, m, kind, L);
  FILE *cf = countsfile.empty() ? nullptr : fopen(countsfile.c_str(), "w");
  if (!countsfile.empty() && !cf) {
    fprintf(stderr, "groupweights: cannot write %s\n", countsfile.c_str());
    return 2;
  }
  const double t0 = omp_get_wtime();
  double tcount = 0;
  for (long c0 = 0; c0 < n; c0 += CHUNK) {
    const long c1 = std::min(n, c0 + CHUNK);
    std::vector<Counts> res(c1 - c0);
    std::vector<std::string> errs(c1 - c0);
    std::vector<char> ok(c1 - c0, 0);
    const double ta = omp_get_wtime();
#pragma omp parallel
    {
      CubicCounter cc;
      OnmCounter oc;
#pragma omp for schedule(dynamic, 16)
      for (long i = c0; i < c1; ++i) {
        Graph G;
        std::string *err = &errs[i - c0];
        if (!parse_nickel(rows[i].nickel, G, err)) continue;
        if (G.V != Vord || G.E != Eord) { *err = "not a graph of this order"; continue; }
        ok[i - c0] = group == Group::Cubic ? cc.run(G, res[i - c0], err)
            : oc.run(G, m, res[i - c0], err);
      }
#pragma omp critical
      {
        maxst = std::max(maxst, std::max(cc.max_states, oc.max_states));
        maxw = std::max(maxw, std::max(cc.max_width, oc.max_width));
      }
    }
    tcount += omp_get_wtime() - ta;
    for (long i = c0; i < c1; ++i) {
      const ClassRow &r = rows[i];
      sums.add("groupweights", i, r, ok[i - c0] ? &res[i - c0] : nullptr, errs[i - c0]);
      if (ok[i - c0] && cf) fputs(counts_line(r.nickel, res[i - c0]).c_str(), cf);
    }
  }
  if (cf) fclose(cf);
  const double t1 = omp_get_wtime();
  fprintf(stderr, "groupweights %s%s %s%d: %ld classes, counted in %.1f s (%.1f s in all), largest "
    "cut %d, at most %d states; failed %ld; exact checks:", group_name(group),
    group == Group::Cubic ? "" : (" m=" + std::to_string(m)).c_str(), kind.c_str(), L, n, tcount,
    t1 - t0, maxw, maxst, sums.failed);
  for (int q = 0; q < sums.nchecks(); ++q)
    fprintf(stderr, " %s %ld ok %ld bad;", sums.check_name(q), sums.checked - sums.bad[q],
      sums.bad[q]);
  fprintf(stderr, "\n");
  if (!sumsfile.empty() && !sums.write(sumsfile)) {
    fprintf(stderr, "groupweights: cannot write %s\n", sumsfile.c_str());
    return 2;
  }
  return sums.failed || sums.bad[0] || sums.bad[1] || sums.bad[2] ? 1 : 0;
}

/*
    ring.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Rings of points joined by single lines (L, L_T), with radial weights
    and leaf tables, by the integrator in partial waves of pw.hpp, in both
    translation gauges (dd: L in the delta gauge; gd: L in the Gaussian
    gauge; L_T in the delta gauge in both).
      rebar-integrate.waves-ring JOBS OUT [-L LMAX] [-G R,N,H] [-H LH]
          [-t THREADS] [-p TERMS] [-T LEAF.bin]
    computes the jobs of JOBS (tools/waves-jobs.py): P lines (one-point
    integrals, 'P tag weight selfloops'), T lines (leaf tables of one line
    or bubbles, computed per gauge by the l components of K w (x_hat .
    y_hat)^ndot, jobs.hpp) and R lines (rings, 'R tag n w_0 .. w_n-1 k_0
    .. k_n-1').  OUT: per job and gauge (0 dd, 1 gd) 'tag g value err_tail
    tail S(L)', the sum over l to LMAX with its tail fitted in even powers
    and the error of the tail; TERMS: every per-l term.  -T: the leaf
    tables stored in LEAF.bin (where not zero) instead of those in partial
    waves; -G: the radial grid (default 36,24,0.25); -H: the partial waves
    of H(x, x) (default 640).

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

#include "leafbin.hpp"

#include <chrono>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>

using namespace pw;

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Ring {
  std::string tag;
  int n = 0;
  std::vector<std::vector<double>> w[2];
  std::vector<std::string> k;
  bool gauge = false; // does gd differ from dd
  std::vector<double> terms[2];
};

int main(int argc, char **argv) {
  if (argc < 3)
    die("usage: rebar-integrate.waves-ring JOBS OUT [-L LMAX] [-G R,N,H] [-H LH] [-t THREADS] "
        "[-p TERMS] [-T LEAF.bin]");
  std::string jobs = argv[1], out = argv[2], tfile, lfile, replaced;
  int L = 640, nth = 1, LH = 640;
  double gR = 36, gh = 0.25;
  int gn = 24;
  for (int a = 3; a + 1 < argc; a += 2) {
    std::string o = argv[a];
    if (o == "-L") L = atoi(argv[a + 1]);
    else if (o == "-t") nth = atoi(argv[a + 1]);
    else if (o == "-p") tfile = argv[a + 1];
    else if (o == "-H") LH = atoi(argv[a + 1]);
    else if (o == "-T") lfile = argv[a + 1];
    else if (o == "-G") {
      std::vector<std::string> f = split(argv[a + 1], ',');
      gR = atof(f[0].c_str());
      gn = atoi(f[1].c_str());
      gh = atof(f[2].c_str());
    } else die("unknown option " + o);
  }
  double t0 = now();
  Setup S;
  S.build(gR, gn, gh, std::max(L, LH));
  Coinc C;
  C.build(S, LH);
  double t1 = now();
  Tables T;
  Leaf LF;
  if (!lfile.empty()) LF.load(lfile);
  std::vector<Ring> rings;
  std::vector<std::string> ones; // the results of P lines
  std::ifstream in(jobs);
  if (!in) die("cannot open " + jobs);
  std::string line;
  int ntab = 0;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ls(line);
    std::string kind;
    ls >> kind;
    if (kind == "T") {
      int id, nd;
      std::string w, sl, ln, kids;
      ls >> id >> w >> sl >> ln >> nd >> kids;
      if (!ls) die("bad line " + line);
      make_table(S, C, T, id, w, sl, ln, nd, kids);
      if (!lfile.empty() && !LF.zero(id)) {
        LF.put(S, id, T); // the stored table instead (its children too, when stored)
        replaced += " " + std::to_string(id);
      }
      ++ntab;
    } else if (kind == "R") {
      Ring r;
      ls >> r.tag >> r.n;
      std::vector<std::string> ws(r.n);
      for (auto &x : ws) ls >> x;
      r.k.resize(r.n);
      for (auto &x : r.k) ls >> x;
      if (!ls) die("bad line " + line);
      for (int g = 0; g < 2; ++g)
        for (auto &x : ws) r.w[g].push_back(weight(S, C, T, x, "-", g));
      for (auto &x : r.k)
        if (x == "L") r.gauge = true;
      for (int g = 0; g < 2 && !r.gauge; ++g)
        for (int p = 0; p < r.n; ++p)
          if (r.w[0][p] != r.w[1][p]) r.gauge = true;
      for (int g = 0; g < 2; ++g) r.terms[g].assign(L + 1, 0);
      rings.push_back(std::move(r));
    } else if (kind == "P") { // a one-point integral: 4 pi int r^2 w(r) dr per gauge
      std::string tag, w, sl;
      ls >> tag >> w >> sl;
      if (!ls) die("bad line " + line);
      for (int g = 0; g < 2; ++g) {
        std::vector<double> wt = weight(S, C, T, w, sl, g);
        double v = 0;
        for (int i = 0; i < S.nn; ++i) v += S.QW[i] * S.x[i] * S.x[i] * wt[i];
        char buf[256];
        snprintf(buf, sizeof buf, "%s %d %.17g 0 0 %.17g\n", tag.c_str(), g, 4 * M_PI * v,
          4 * M_PI * v);
        ones.push_back(buf);
      }
    } else die("bad line " + line);
  }
  int nmax = 0;
  for (auto &r : rings) nmax = std::max(nmax, r.n);
  double t2 = now();
  fprintf(stderr, "ring: grid %g/%d/%g (%d nodes), L %d, LH %d: setup %.1f s; %d tables %.1f s; %d "
          "rings\n", gR, gn, gh, S.nn, L, LH, t1 - t0, ntab, t2 - t1, (int)rings.size());
  auto work = [&](int tid) {
    std::vector<Scaled> sc(std::max(1, nmax / 2));
    std::vector<const Scaled *> scp;
    for (auto &s : sc) scp.push_back(&s);
    std::vector<std::vector<KTerm>> kt;
    for (int l = tid; l <= L; l += nth) {
      for (size_t c = 0; c < sc.size(); ++c) sc[c].build(S, l, 2. * (c + 1));
      for (auto &r : rings)
        for (int g = 0; g < 2; ++g) {
          if (g == 1 && !r.gauge) {
            r.terms[1][l] = r.terms[0][l];
            continue;
          }
          kt.assign(r.n, {});
          for (int j = 0; j < r.n; ++j)
            kterms(S, r.k[j] == "LT" ? KT : r.k[j] == "G0" ? KG0 : g ? KLO : KLP, l, false, kt[j]);
          std::vector<const double *> wp;
          for (auto &x : r.w[g]) wp.push_back(x.data());
          r.terms[g][l] = (2 * l + 1) * ring_l(S, l, r.n, wp, kt, scp);
        }
    }
  };
  std::vector<std::thread> th;
  for (int k = 1; k < nth; ++k) th.emplace_back(work, k);
  work(0);
  for (auto &x : th) x.join();
  double t3 = now();
  fprintf(stderr, "ring: partial waves %.1f s (%.3f s per ring and l)\n", t3 - t2,
      (t3 - t2) * nth / (rings.size() * (L + 1.)));
  FILE *fo = fopen(out.c_str(), "w");
  if (!fo) die("cannot write " + out);
  std::string jb = jobs.substr(jobs.find_last_of('/') + 1);
  fprintf(fo, "# ring %s: grid %g/%d/%g, L %d, LH %d; per ring and gauge (0 dd, 1 gd): tag g value "
          "err_tail tail S(L)\n", jb.c_str(), gR, gn, gh, L, LH);
  if (!lfile.empty()) fprintf(fo, "# stored tables from %s:%s\n", lfile.c_str(), replaced.c_str());
  for (auto &p : ones) fprintf(fo, "%s", p.c_str());
  for (auto &r : rings)
    for (int g = 0; g < 2; ++g) {
      double s = 0, err, tail;
      for (int l = 0; l <= L; ++l) s += r.terms[g][l];
      double v = lsum(r.terms[g], L, err, tail);
      fprintf(fo, "%s %d %.17g %.3e %.6e %.17g\n", r.tag.c_str(), g, v, err, tail, s);
    }
  fclose(fo);
  if (!tfile.empty()) {
    FILE *ft = fopen(tfile.c_str(), "w");
    for (auto &r : rings)
      for (int g = 0; g < 2; ++g) {
        fprintf(ft, "%s %d", r.tag.c_str(), g);
        for (int l = 0; l <= L; ++l) fprintf(ft, " %.17g", r.terms[g][l]);
        fprintf(ft, "\n");
      }
    fclose(ft);
  }
  return 0;
}

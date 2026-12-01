/*
    strands_main.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    strands: the group factor of a graph from a group file
    (theories/groups/README.md) by the transfer of strands.h, printed as
    theories/strands.py prints it; and the weights of the classes of an
    order of the ledger, their exact checks and the sums of the order,
    the production engine of groups/ (groupweights, with the hard-wired
    counters of cubic.cpp and onm.cpp, checks it):
      rebar-forge.groups GROUPFILE (--nickel NICKEL | --graph GRAPH)
          [--set NAME=VALUE ...] [--raw] [--stats]
    prints one line per partition of the external strand ends
    ("leg.strand ... | ..." TAB polynomial), then the basis on which the
    graph is read and one line per structure (name TAB coefficient), the
    output of theories/strands.py with the same options; --raw stops
    before the projection, --stats first prints the vertex order, the
    largest cut, frontier and number of states and the time.
      rebar-forge.groups GROUPFILE --classes TABLE [--set NAME=VALUE ...]
          [--model cubic|onm --order ORDER] [--counts FILE] [--sums FILE]
          [--factors FILE] [--gsums FILE --order ORDER] [--lines A-B,...]
    reads a class table (groups/classes.py), or its lines A to B (and C to
    D ...), contracts and projects every class (OpenMP threads over the
    classes, OMP_NUM_THREADS) and writes in table order with --factors the
    coefficients of the structures of the basis ("nickel TAB
    structure=coefficient ..."). With --model and --order (b7, h9, ...) the
    classes are those of a theory with two couplings as groupweights counts
    them: the coefficients of the structures t = 0, 1 of the basis,
    polynomials in u, v and N (cubic) or n (onm, the O(n) x O(m) model with
    m fixed by --set m=M), are turned into the counts cnt(t, k, j) of
    cubic.cpp or onm.cpp, every class gets their exact checks, and the
    files of --counts and --sums are those that groupweights writes with
    the same options: the sums are accumulated in table order in long
    double by the code of groupweights (tensors.h, OrderSums), so that they
    do not depend on the engine nor on the number of threads. With --gsums
    and --order, for any group file, the general sums of the order: per
    structure of the basis and per monomial of its coefficient in all the
    free symbols of the file, the sums of S_G I_G c_G and of S_G^2 err_G^2
    c_G c_G' over the classes (a JSON with the values given to --set, the
    lines read and the failed classes: groups/interp.py computes those,
    groups/gsums.py adds partial files and turns them into the sums that
    groups/rg.py reads). A summary goes to standard error; exit status 1 if
    a class fails or a check fails.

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

#include "strands.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <omp.h>
#include <sstream>
#include "tensors.h"

// tensors.h has a Graph and a Group of its own: those of strands.h are named in full.
using strands::Basis;
using strands::Contractor;
using strands::Error;
using strands::Poly;
using strands::Projector;
using strands::Rat;
using strands::Stats;
using strands::TensorMap;
using strands::rat;

static const char *USAGE =
  "usage: rebar-forge.groups GROUPFILE (--nickel NICKEL | --graph GRAPH) [--set NAME=VALUE ...]\n"
  "         [--raw] [--stats]\n"
  "       rebar-forge.groups GROUPFILE --classes TABLE [--set NAME=VALUE ...]\n"
  "         [--model cubic|onm --order ORDER]\n"
  "         [--counts FILE] [--sums FILE] [--factors FILE]\n"
  "         [--gsums FILE --order ORDER] [--lines A-B[,C-D...]]\n";

// The counts of groupweights (cubic.cpp, onm.cpp) from the coefficients of the structures of a
// graph with V vertices, E legs and l lines, polynomials in u, v and the dimension (ids su, sv,
// sd): for cubic cnt(t, k, j) = 3^(V-k) w(t, k, j), w(t, k, j) the coefficient of u^(V-k) v^k N^j
// of the structure t; for onm X(t', r, j), with 6^V w(t', r, j) = sum_(o<=r) X(t', o, j) 2^(V-o)
// binom(V-o, r-o) (-1)^(r-o), gives cnt(1) = X(1) and cnt(0) = X(0) - X(1). The bound of the closed
// loops is that of the counters, J = l - V + 3. False, with the reason in *err, if the coefficients
// are not of that form or the counts not natural numbers below 2^64.
static bool model_counts(bool cubic, int V, int E, int l, const std::vector<Poly> &coefs, int su,
    int sv, int sd, Counts &out, std::string *err) {
  const int T = (int)coefs.size(), J = l - V + 3;
  if (T < 1 || T > 2) { *err = "not one or two structures"; return false; }
  std::vector<std::map<std::pair<int, int>, Rat>> w(2);
  for (int t = 0; t < T; ++t)
    for (const auto &x : coefs[t].t) {
      int eu = 0, ev = 0, ed = 0;
      for (const auto &se : x.first)
        if (se.first == su) eu = se.second;
        else if (se.first == sv) ev = se.second;
        else if (se.first == sd) ed = se.second;
        else {
          *err = "the symbol " + strands::symbol_name(se.first) + " in a coefficient";
          return false;
        }
      if (eu < 0 || ev < 0 || ed < 0 || eu + ev != V) {
        *err = "a monomial not of the form u^(V-k) v^k N^j";
        return false;
      }
      if (ed >= J) { *err = "more closed loops than the cyclomatic bound"; return false; }
      w[t][std::make_pair(ev, ed)] = x.second;
    }
  std::vector<i128> cnt((size_t)2 * (V + 1) * J, 0);
  auto at = [&](int t, int k, int j) -> i128 & { return cnt[((size_t)t * (V + 1) + k) * J + j]; };
  try {
    if (cubic) {
      for (int t = 0; t < 2; ++t)
        for (const auto &x : w[t]) {
          const Rat y = x.second * rat(ipow(3, V - x.first.first));
          if (y.q != 1) { *err = "a count that is not an integer"; return false; }
          at(t, x.first.first, x.first.second) = y.p;
        }
    } else {
      std::vector<i128> X((size_t)2 * (V + 1) * J, 0);
      for (int tp = 0; tp < 2; ++tp)
        for (int j = 0; j < J; ++j)
          for (int r = 0; r <= V; ++r) {
            const auto it = w[tp].find(std::make_pair(r, j));
            const Rat y = (it == w[tp].end() ? Rat() : it->second) * rat(ipow(6, V));
            if (y.q != 1) { *err = "a count that is not an integer"; return false; }
            i128 z = y.p;
            for (int o = 0; o < r; ++o)
              z -= X[((size_t)tp * (V + 1) + o) * J + j] * ipow(2, V - o) * binom(V - o, r - o)
                * ((r - o) % 2 ? -1 : 1);
            const i128 d = ipow(2, V - r);
            if (z % d) { *err = "a count that is not an integer"; return false; }
            X[((size_t)tp * (V + 1) + r) * J + j] = z / d;
          }
      for (int k = 0; k <= V; ++k)
        for (int j = 0; j < J; ++j) {
          const i128 x0 = X[(size_t)k * J + j], x1 = X[((size_t)(V + 1) + k) * J + j];
          at(0, k, j) = x0 - x1;
          at(1, k, j) = x1;
        }
    }
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  out.reset(V, J, E);
  for (int t = 0; t < 2; ++t)
    for (int k = 0; k <= V; ++k)
      for (int j = 0; j < J; ++j) {
        const i128 x = at(t, k, j);
        if (x < 0 || (x >> 64)) { *err = "a count that is negative or too large"; return false; }
        out.at(t, k, j) = (uint64_t)x;
      }
  return true;
}

// One graph, printed as theories/strands.py prints it.
static int one_graph(const strands::Group &g, bool by_nickel, const std::string &text, bool raw,
    bool stats) {
  strands::Graph G;
  std::string err;
  if (!(by_nickel ? strands::nickel_graph(g, text, G, &err)
      : strands::parse_graph(g, text, G, &err))) {
    fprintf(stderr, "rebar-forge.groups: graph '%s': %s\n", text.c_str(), err.c_str());
    return 1;
  }
  Contractor C;
  std::vector<int> legs;
  TensorMap tensor;
  Stats st;
  const double t0 = omp_get_wtime();
  if (!C.contract(g, G, legs, tensor, st, &err)) {
    fprintf(stderr, "rebar-forge.groups: graph '%s': %s\n", text.c_str(), err.c_str());
    return 1;
  }
  if (stats) {
    std::string order;
    for (const int v : st.order) order += (order.empty() ? "" : " ") + std::to_string(v);
    printf("# vertex order %s; largest cut %d lines; largest frontier %d strand ends; largest "
      "number of states %ld; %.3f s\n", order.c_str(), st.cut_lines, st.frontier, st.states,
      omp_get_wtime() - t0);
  }
  if (G.arranged) {
    std::string names;
    for (const int f : legs) names += " " + g.fields[f].name;
    printf("# legs%s, the mean over the arrangements of these fields on the external legs\n",
      names.empty() ? " (none)" : names.c_str());
  }
  for (const auto &x : tensor)
    printf("%s\t%s\n", strands::format_partition(g, legs, x.first).c_str(),
      x.second.str().c_str());
  if (raw) return 0;
  Projector P;
  int b;
  std::vector<Poly> coefs;
  if (!P.project(g, legs, tensor, &b, coefs, &err)) {
    fprintf(stderr, "rebar-forge.groups: graph '%s': %s\n", text.c_str(), err.c_str());
    return 1;
  }
  if (b < 0) {
    std::string names;
    for (const int f : legs) names += (names.empty() ? "" : " ") + g.fields[f].name;
    printf("# no basis of the group file has the legs %s\n", names.c_str());
    return 0;
  }
  const Basis &B = g.bases[b];
  printf("# basis %s%s\n", B.name.c_str(), B.symmetrize ? ", symmetrized over the legs" : "");
  for (size_t i = 0; i < coefs.size(); ++i)
    printf("%s\t%s\n", g.tensors[B.structures[i]].name.c_str(), coefs[i].str().c_str());
  return 0;
}

// The general sums of an order (--gsums), for any group file: per structure t of the basis and per
// monomial of its coefficient (e the exponents of the free symbols of the file, by name), over the
// classes in table order,
//   sum(t, e) = sum_G S_G I_G c_G(t, e)
//   cov(q, q') = sum_G S_G^2 err_G^2 c_G(q) c_G(q'), q <= q' in the order of the index
// accumulated in long double as OrderSums does: each coefficient p/q is rounded once, then
// multiplied by S_G (the weight polynomial at N = 1) and summed. The components are those the
// classes reach, numbered as met; the covariance is kept as a triangle in that numbering.
class GeneralSums {
 public:
  explicit GeneralSums(const strands::Group &g) {
    std::vector<std::pair<std::string, int>> ss;
    std::vector<char> seen;
    auto note = [&](const Poly &p) {
      for (const auto &x : p.t)
        for (const auto &se : x.first) {
          if (se.first == strands::IMAG) continue;
          if ((int)seen.size() <= se.first) seen.resize(se.first + 1, 0);
          if (!seen[se.first]) ss.emplace_back(strands::symbol_name(se.first), se.first);
          seen[se.first] = 1;
        }
    };
    for (const auto &T : g.tensors)
      for (const auto &term : T.terms) note(term.coef);
    for (const auto &s : g.spaces) note(s.loop);
    std::sort(ss.begin(), ss.end());
    for (const auto &x : ss) {
      names.push_back(x.first);
      pos_.resize(std::max((int)pos_.size(), x.second + 1), -1);
      pos_[x.second] = (int)syms_.size();
      syms_.push_back(x.second);
    }
  }
  // The next class, its coefficients on the structures of basis b; false, with the reason in *err,
  // if they are not of the sums (another basis, i, a symbol outside the file).
  bool add(const ClassRow &r, int b, const std::vector<Poly> &coefs, std::string *err) {
    if (basis < 0) basis = b;
    if (b != basis) { *err = "not on the basis of the other classes"; return false; }
    const long double S = (long double)r.S.p / (long double)r.S.q, val = r.value,
      e2 = (long double)r.error * r.error;
    nz_.clear();
    std::vector<int> key(1 + syms_.size());
    for (size_t t = 0; t < coefs.size(); ++t)
      for (const auto &x : coefs[t].t) {
        std::fill(key.begin(), key.end(), 0);
        key[0] = (int)t;
        for (const auto &se : x.first) {
          if (se.first >= (int)pos_.size() || pos_[se.first] < 0) {
            *err = "the symbol " + strands::symbol_name(se.first) + " in a coefficient";
            return false;
          }
          key[1 + pos_[se.first]] = se.second;
        }
        const auto ins = ids_.emplace(key, (int)keys_.size());
        if (ins.second) {
          keys_.push_back(key);
          sum_.push_back(0);
          cov_.resize(cov_.size() + keys_.size(), 0);
        }
        nz_.emplace_back(ins.first->second,
          (long double)x.second.p / (long double)x.second.q * S);
      }
    // In the order of the index, so that every pair is taken once.
    std::sort(nz_.begin(), nz_.end(), [&](const std::pair<int, long double> &a,
        const std::pair<int, long double> &c) { return keys_[a.first] < keys_[c.first]; });
    for (size_t a = 0; a < nz_.size(); ++a) {
      sum_[nz_[a].first] += nz_[a].second * val;
      const long double x = nz_[a].second * e2;
      for (size_t c = a; c < nz_.size(); ++c)
        cov_[tri(nz_[a].first, nz_[c].first)] += x * nz_[c].second;
    }
    ++classes;
    return true;
  }
  void fail(long line, const std::string &nickel, const std::string &err) {
    failed.emplace_back(line, nickel + "\t" + err);
  }
  // The JSON of the order (the components sorted by their index), with the values given to --set
  // and the lines of the table read in ranges; false if path cannot be written.
  bool write(const std::string &path, const strands::Group &g, const std::string &file,
      const std::vector<std::pair<std::string, std::string>> &settings, const std::string &kind,
      int L, int V, const std::vector<std::pair<long, long>> &ranges) const {
    FILE *f = fopen(path.c_str(), "w");
    if (!f) return false;
    auto quoted = [](const std::string &s) {
      std::string q = "\"";
      for (const char ch : s) {
        if (ch == '"' || ch == '\\') q += '\\';
        q += ch;
      }
      return q + "\"";
    };
    fprintf(f, "{\"group\": %s, \"file\": %s, \"set\": {", quoted(g.name).c_str(),
      quoted(file).c_str());
    for (size_t s = 0; s < settings.size(); ++s)
      fprintf(f, "%s%s: %s", s ? ", " : "", quoted(settings[s].first).c_str(),
        quoted(settings[s].second).c_str());
    fprintf(f, "}, \"symbols\": [");
    for (size_t s = 0; s < names.size(); ++s)
      fprintf(f, "%s%s", s ? ", " : "", quoted(names[s]).c_str());
    fprintf(f, "], \"basis\": %s, \"structures\": [",
      basis < 0 ? "null" : quoted(g.bases[basis].name).c_str());
    for (size_t t = 0; basis >= 0 && t < g.bases[basis].structures.size(); ++t) {
      const std::string &s = g.tensors[g.bases[basis].structures[t]].name;
      fprintf(f, "%s%s", t ? ", " : "", quoted(s).c_str());
    }
    fprintf(f, "],\n \"kind\": \"%s\", \"L\": %d, \"V\": %d, \"lines\": [", kind.c_str(), L, V);
    for (size_t a = 0; a < ranges.size(); ++a)
      fprintf(f, "%s[%ld, %ld]", a ? ", " : "", ranges[a].first, ranges[a].second);
    fprintf(f, "], \"classes\": %ld, \"failed\": [", classes);
    for (size_t a = 0; a < failed.size(); ++a) {
      const std::string &x = failed[a].second;
      const size_t tab = x.find('\t');
      fprintf(f, "%s[%ld, %s, %s]", a ? ", " : "", failed[a].first,
        quoted(x.substr(0, tab)).c_str(), quoted(x.substr(tab + 1)).c_str());
    }
    std::vector<int> order(keys_.size());
    for (size_t a = 0; a < order.size(); ++a) order[a] = (int)a;
    std::sort(order.begin(), order.end(), [&](int a, int c) { return keys_[a] < keys_[c]; });
    fprintf(f, "],\n \"index\": [");
    for (size_t a = 0; a < order.size(); ++a) {
      fprintf(f, "%s[", a ? ", " : "");
      for (size_t s = 0; s < keys_[order[a]].size(); ++s)
        fprintf(f, "%s%d", s ? ", " : "", keys_[order[a]][s]);
      fprintf(f, "]");
    }
    fprintf(f, "],\n \"sum\": [");
    for (size_t a = 0; a < order.size(); ++a) fprintf(f, "%s%.17Lg", a ? ", " : "", sum_[order[a]]);
    fprintf(f, "],\n \"cov\": [");
    for (size_t a = 0; a < order.size(); ++a)
      for (size_t c = a; c < order.size(); ++c)
        fprintf(f, "%s%.17Lg", a || c ? ", " : "", cov_[tri(order[a], order[c])]);
    fprintf(f, "]}\n");
    return fclose(f) == 0;
  }
  std::vector<std::string> names;
  int basis = -1;
  long classes = 0;
  std::vector<std::pair<long, std::string>> failed;
 private:
  static size_t tri(int a, int c) {
    const size_t hi = std::max(a, c), lo = std::min(a, c);
    return hi * (hi + 1) / 2 + lo;
  }
  std::vector<int> syms_, pos_;
  std::map<std::vector<int>, int> ids_;
  std::vector<std::vector<int>> keys_;
  std::vector<long double> sum_, cov_;
  std::vector<std::pair<int, long double>> nz_;
};

// The options of the class mode.
struct ClassOptions {
  std::string table, model, order, countsfile, sumsfile, factorsfile, gsumsfile, groupfile;
  std::vector<std::pair<long, long>> ranges;
  std::vector<std::pair<std::string, std::string>> settings;
};

// Every class of a table, in chunks (the counts of one chunk in memory), checked and summed in
// table order.
static int classes(const strands::Group &g, const ClassOptions &o) {
  const bool counting = !o.model.empty();
  ::Group group = ::Group::Cubic;
  int m = 0, L = 0;
  if (counting) {
    group_from_string(o.model, &group);
    L = atoi(o.order.c_str() + 1);
    if (group == ::Group::Onm) {
      const auto it = g.constants.find("m");
      const Poly *p = it == g.constants.end() ? nullptr : &it->second;
      if (p && p->unit() && !p->has_symbols() && p->t.begin()->second.q == 1)
        m = (int)p->t.begin()->second.p;
      if (m < 1 || m > 8) {
        fprintf(stderr, "rebar-forge.groups: --model onm needs --set m=M, M = 1 to 8\n");
        return 2;
      }
    }
  }
  OrderSums sums(group, m, counting ? o.order.substr(0, 1) : "b", counting ? L : 1);
  const bool general = !o.gsumsfile.empty();
  GeneralSums gsums(g);
  // The classes of the table, or of its line ranges (sorted, disjoint), with their line numbers.
  std::vector<ClassRow> rows;
  std::vector<long> lines;
  long lastline = 0;
  {
    std::ifstream f(o.table);
    if (!f) { fprintf(stderr, "rebar-forge.groups: cannot read %s\n", o.table.c_str()); return 2; }
    std::string line, err;
    long ln = 0;
    size_t q = 0;
    while (std::getline(f, line)) {
      ++ln;
      if (!o.ranges.empty()) {
        while (q < o.ranges.size() && ln > o.ranges[q].second) ++q;
        if (q == o.ranges.size()) break;
        if (ln < o.ranges[q].first) continue;
      }
      lastline = ln;
      if (line.empty() || line[0] == '#') continue;
      ClassRow r;
      if (!parse_row(line, r, &err)) {
        fprintf(stderr, "rebar-forge.groups: %s, line %ld: %s\n", o.table.c_str(), ln, err.c_str());
        return 2;
      }
      rows.push_back(r);
      lines.push_back(ln);
    }
  }
  const int gL = general ? atoi(o.order.c_str() + 1) : 0, gV = o.order[0] == 'b' ? gL + 1 : gL,
    gE = o.order[0] == 'b' ? 4 : 2;
  FILE *files[2] = {nullptr, nullptr};
  const std::string *names[2] = {&o.countsfile, &o.factorsfile};
  for (int q = 0; q < 2; ++q)
    if (!names[q]->empty() && !(files[q] = fopen(names[q]->c_str(), "w"))) {
      fprintf(stderr, "rebar-forge.groups: cannot write %s\n", names[q]->c_str());
      return 2;
    }
  // A chunk of classes is done in parallel, then taken in table order; with --gsums the
  // coefficients of a chunk are kept until then, so the chunks are smaller.
  const long n = (long)rows.size(), CHUNK = general ? 256 : 32768;
  const bool cubic = group == ::Group::Cubic;
  const int su = strands::symbol_id("u"), sv = strands::symbol_id("v"),
    sd = strands::symbol_id(cubic ? "N" : "n");
  int maxcut = 0, maxfront = 0;
  long maxstates = 0, wide = 0, failed = 0;
  double tcon = 0, tproj = 0, tcount = 0;
  const double t0 = omp_get_wtime();
  for (long c0 = 0; c0 < n; c0 += CHUNK) {
    const long c1 = std::min(n, c0 + CHUNK);
    std::vector<Counts> res(c1 - c0);
    std::vector<std::string> factors(c1 - c0), errs(c1 - c0);
    std::vector<char> ok(c1 - c0, 0);
    std::vector<std::vector<Poly>> gcoefs(general ? c1 - c0 : 0);
    std::vector<int> gbasis(c1 - c0, -1);
    const double ta = omp_get_wtime();
#pragma omp parallel
    {
      Contractor C;
      Projector P;
      int mc = 0, mf = 0;
      long ms = 0, mw = 0;
      double tc = 0, tp = 0;
#pragma omp for schedule(dynamic, 4)
      for (long i = c0; i < c1; ++i) {
        strands::Graph G;
        std::vector<int> legs;
        TensorMap tensor;
        Stats st;
        std::vector<Poly> coefs;
        int b;
        std::string *err = &errs[i - c0];
        if (!strands::nickel_graph(g, rows[i].nickel, G, err)) continue;
        if ((counting
            && ((int)G.vertices.size() != sums.V || (int)G.external.size() != sums.E))
            || (general && ((int)G.vertices.size() != gV || (int)G.external.size() != gE))) {
          *err = "not a graph of this order";
          continue;
        }
        const double tx = omp_get_wtime();
        const bool con = C.contract(g, G, legs, tensor, st, err);
        const double ty = omp_get_wtime();
        tc += ty - tx;
        if (!con) continue;
        mc = std::max(mc, st.cut_lines);
        mf = std::max(mf, st.frontier);
        ms = std::max(ms, st.states);
        mw += st.wide;
        const bool pro = P.project(g, legs, tensor, &b, coefs, err);
        tp += omp_get_wtime() - ty;
        if (!pro) continue;
        if (b < 0) { *err = "no basis of the group file has the legs of the graph"; continue; }
        if (counting
            && !model_counts(cubic, (int)G.vertices.size(), (int)legs.size(), (int)G.lines.size(),
              coefs, su, sv, sd, res[i - c0], err))
          continue;
        if (files[1]) {
          std::string &x = factors[i - c0];
          x = rows[i].nickel;
          for (size_t s = 0; s < coefs.size(); ++s)
            x += "\t" + g.tensors[g.bases[b].structures[s]].name + "=" + coefs[s].str();
          x += "\n";
        }
        if (general) {
          gcoefs[i - c0].swap(coefs);
          gbasis[i - c0] = b;
        }
        ok[i - c0] = 1;
      }
#pragma omp critical
      {
        maxcut = std::max(maxcut, mc);
        maxfront = std::max(maxfront, mf);
        maxstates = std::max(maxstates, ms);
        wide += mw;
        tcon += tc;
        tproj += tp;
      }
    }
    tcount += omp_get_wtime() - ta;
    // In table order: a class that failed, out of memory included, is reported on stderr and left
    // out of the files (the sums count it as "failed"), the run goes on and its exit status is 1.
    for (long i = c0; i < c1; ++i) {
      const ClassRow &r = rows[i];
      if (general && ok[i - c0] && !gsums.add(r, gbasis[i - c0], gcoefs[i - c0], &errs[i - c0]))
        ok[i - c0] = 0;
      if (general && !ok[i - c0]) gsums.fail(lines[i], r.nickel, errs[i - c0]);
      if (counting) sums.add("strands", i, r, ok[i - c0] ? &res[i - c0] : nullptr, errs[i - c0]);
      else if (!ok[i - c0]) {
        ++failed;
        fprintf(stderr, "rebar-forge.groups: class %ld (%s): %s\n", i + 1, r.nickel.c_str(),
          errs[i - c0].c_str());
      }
      if (!ok[i - c0]) continue;
      if (files[0]) fputs(counts_line(r.nickel, res[i - c0]).c_str(), files[0]);
      if (files[1]) fputs(factors[i - c0].c_str(), files[1]);
    }
  }
  for (int q = 0; q < 2; ++q)
    if (files[q]) fclose(files[q]);
  const double t1 = omp_get_wtime();
  if (counting) failed = sums.failed;
  fprintf(stderr, "strands %s %s: %ld classes, counted in %.1f s (%.1f s in all; contraction "
    "%.1f s, projection %.1f s, summed over %d threads), largest cut %d lines, largest frontier "
    "%d strand ends, at most %ld states; %ld redone on 128 bits; failed %ld", g.name.c_str(),
    counting ? o.order.c_str() : o.table.c_str(), n, tcount, t1 - t0, tcon, tproj,
    omp_get_max_threads(), maxcut, maxfront, maxstates, wide, failed);
  if (counting) {
    fprintf(stderr, "; exact checks:");
    for (int q = 0; q < sums.nchecks(); ++q)
      fprintf(stderr, " %s %ld ok %ld bad;", sums.check_name(q), sums.checked - sums.bad[q],
        sums.bad[q]);
  }
  fprintf(stderr, "\n");
  if (!o.sumsfile.empty() && !sums.write(o.sumsfile)) {
    fprintf(stderr, "rebar-forge.groups: cannot write %s\n", o.sumsfile.c_str());
    return 2;
  }
  // The ranges read: the whole table, or those given, the last one ending at most at the last line.
  std::vector<std::pair<long, long>> read(1, std::make_pair(1L, lastline));
  if (!o.ranges.empty()) {
    read.clear();
    for (const auto &x : o.ranges)
      if (x.first <= lastline) read.emplace_back(x.first, std::min(x.second, lastline));
  }
  if (general && !gsums.write(o.gsumsfile, g, o.groupfile.substr(o.groupfile.find_last_of('/') + 1),
      o.settings, o.order.substr(0, 1), gL, gV, read)) {
    fprintf(stderr, "rebar-forge.groups: cannot write %s\n", o.gsumsfile.c_str());
    return 2;
  }
  return failed || sums.bad[0] || sums.bad[1] || sums.bad[2] ? 1 : 0;
}

int main(int argc, char **argv) {
  if (argc < 3) { fputs(USAGE, stderr); return 2; }
  const std::string path = argv[1];
  std::string nickel, graph;
  ClassOptions co;
  int inputs = 0;
  bool raw = false, stats = false;
  std::vector<std::pair<std::string, std::string>> settings;
  for (int a = 2; a < argc; ++a) {
    const std::string o = argv[a];
    if (o == "--nickel" && a + 1 < argc) { nickel = argv[++a]; ++inputs; }
    else if (o == "--graph" && a + 1 < argc) { graph = argv[++a]; ++inputs; }
    else if (o == "--classes" && a + 1 < argc) { co.table = argv[++a]; ++inputs; }
    else if (o == "--set" && a + 1 < argc) {
      const std::string x = argv[++a];
      const size_t eq = x.find('=');
      std::string k = x.substr(0, eq);
      const std::string v = eq == std::string::npos ? "" : x.substr(eq + 1);
      k.erase(0, k.find_first_not_of(" \t"));
      k.erase(k.find_last_not_of(" \t") + 1);
      bool found = false;
      for (auto &s : settings)
        if (s.first == k) { s.second = v; found = true; }
      if (!found) settings.emplace_back(k, v);
    } else if (o == "--model" && a + 1 < argc) co.model = argv[++a];
    else if (o == "--order" && a + 1 < argc) co.order = argv[++a];
    else if (o == "--counts" && a + 1 < argc) co.countsfile = argv[++a];
    else if (o == "--sums" && a + 1 < argc) co.sumsfile = argv[++a];
    else if (o == "--factors" && a + 1 < argc) co.factorsfile = argv[++a];
    else if (o == "--gsums" && a + 1 < argc) co.gsumsfile = argv[++a];
    else if (o == "--lines" && a + 1 < argc) {
      // Ranges A-B[,C-D...], increasing and disjoint.
      std::stringstream ss(argv[++a]);
      std::string x;
      while (std::getline(ss, x, ',')) {
        const size_t dash = x.find('-');
        char *e1, *e2 = nullptr;
        const long first = strtol(x.c_str(), &e1, 10),
          last = dash == std::string::npos ? 0 : strtol(x.c_str() + dash + 1, &e2, 10);
        if (dash == std::string::npos || e1 != x.c_str() + dash || *e2 || first < 1 || last < first
            || (!co.ranges.empty() && first <= co.ranges.back().second)) {
          fprintf(stderr, "rebar-forge.groups: --lines A-B[,C-D...], 1 <= A <= B < C <= D ...\n%s",
            USAGE);
          return 2;
        }
        co.ranges.emplace_back(first, last);
      }
    } else if (o == "--raw") raw = true;
    else if (o == "--stats") stats = true;
    else {
      fprintf(stderr, "rebar-forge.groups: unknown option '%s'\n%s", o.c_str(), USAGE);
      return 2;
    }
  }
  if (inputs != 1) {
    fprintf(stderr, "rebar-forge.groups: one of --nickel, --graph, --classes\n%s", USAGE);
    return 2;
  }
  ::Group group = ::Group::Cubic;
  const bool order_ok = co.order.size() >= 2 && (co.order[0] == 'b' || co.order[0] == 'h'
      || co.order[0] == 'c') && atoi(co.order.c_str() + 1) >= 1
      && co.order.find_first_not_of("0123456789", 1) == std::string::npos;
  if (!co.model.empty() && (!group_from_string(co.model, &group) || !order_ok)) {
    fprintf(stderr,
      "rebar-forge.groups: --model cubic or onm with --order KIND L (b7, h9, c10)\n%s", USAGE);
    return 2;
  }
  if (co.model.empty() && ((!co.order.empty() && co.gsumsfile.empty()) || !co.countsfile.empty()
      || !co.sumsfile.empty())) {
    fprintf(stderr, "rebar-forge.groups: --order, --counts and --sums need --model\n%s", USAGE);
    return 2;
  }
  if (!co.gsumsfile.empty() && !order_ok) {
    fprintf(stderr, "rebar-forge.groups: --gsums needs --order KIND L (b7, h9, c10)\n%s", USAGE);
    return 2;
  }
  co.groupfile = path;
  co.settings = settings;
  if (!co.order.empty() && atoi(co.order.c_str() + 1) + (co.order[0] == 'b') > MAXV) {
    fprintf(stderr, "rebar-forge.groups: %s has more than %d vertices\n", co.order.c_str(), MAXV);
    return 2;
  }
  strands::Group g;
  std::string err;
  if (!g.load(path, settings, &err)) {
    fprintf(stderr, "rebar-forge.groups: %s: %s\n", path.c_str(), err.c_str());
    return 2;
  }
  if (!co.table.empty()) return classes(g, co);
  return one_graph(g, !nickel.empty(), nickel.empty() ? graph : nickel, raw, stats);
}

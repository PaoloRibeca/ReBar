/*
    graphs_main.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    rebar-temper.graphs: a rule of the kind choose in the materialized
    form (transformations/phi4-bubbles.json) applied to a list of graphs:
      rebar-temper.graphs RULES.json --rule R --strategy S
          [--theory THEORY.json] [--trace FILE] LIST...
    For every graph of the lists (Nickel indices or neutral
    identifiers, with their weights), the matches of the pattern of the
    rule (a cycle of lines of one colour through distinct points), each
    kept only if the side condition of the rule holds for it (every part
    of the rule it names contains the match, lies inside it or is
    vertex-disjoint from it); then one set of compatible matches, picked
    by the strategy, every match replaced by a line of the new colour
    between its two points. The strategies: canonical-order (the matches
    taken one by one, each time the first compatible one in the
    canonical order of the graph with the chosen ones marked),
    first-only (the first of them alone), most-loops-removed (a
    compatible set that removes most loops, the first in the canonical
    order of the marked graphs). The order is that of the neutral
    identifiers (theories/src/canon.h), so that the same graph is always
    transformed in the same way whatever its labelling. Writes the new
    graphs, one per line, "identifier TAB weight" sorted by identifier,
    the weights of equal graphs added, exactly (a weight given in
    decimals is read as the rational of least denominator that prints
    as it). With --trace one line per graph of the lists: its name, its
    identifier, its matches, those the side condition allows, those
    replaced, the new identifier and the weight. A summary goes to
    standard error, with the total weight of the lists and the
    zero-dimensional total of the output (every line of value 1, a new
    line of the value the rule file gives it); exit status 1 on an
    error.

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

#include <sys/resource.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "temper.h"
#include "../../theories/src/canon.h"
#include "../../theories/src/exact.h"

using namespace rebar;

static const char *USAGE =
  "usage: rebar-temper.graphs RULES.json --rule R --strategy S [--theory THEORY.json]\n"
  "         [--trace FILE] LIST...\n";

// A match of a pattern: its lines and vertices, and whether the side condition allows it.
struct Match {
  uint32_t S = 0, Vm = 0;
  bool allowed = true;
};

// The cycles of k lines of a colour through k distinct vertices (self-loops excluded), by their
// sets of lines.
static void find_matches(const TGraph &G, int colour, int k, std::vector<Match> &out) {
  std::set<uint32_t> seen;
  uint32_t lines = 0, verts = 0;
  int start = 0;
  std::function<void(int, int)> step = [&](int v, int depth) {
    for (int e = 0; e < G.l(); ++e) {
      if (G.colour[e] != colour || G.eu[e] == G.ev[e] || ((lines >> e) & 1u)) continue;
      if (G.eu[e] != v && G.ev[e] != v) continue;
      const int w = G.eu[e] == v ? G.ev[e] : G.eu[e];
      if (depth + 1 == k) {
        if (w == start && seen.insert(lines | (1u << e)).second)
          out.push_back(Match{lines | (1u << e), verts, true});
        continue;
      }
      if (w <= start || ((verts >> w) & 1u)) continue;
      lines |= 1u << e;
      verts |= 1u << w;
      step(w, depth + 1);
      lines &= ~(1u << e);
      verts &= ~(1u << w);
    }
  };
  for (start = 0; start < G.V; ++start) {
    lines = 0;
    verts = 1u << start;
    step(start, 0);
  }
}

// The canonical names of the graphs: the neutral identifier, the leg points of the theory joined
// to their vertices by its leg line; and the canonical encoding of a graph with two sets of lines
// marked (as lines of other colours), which orders the matches.
class Namer {
 public:
  bool setup(const TheoryNames &th, const std::vector<std::string> &colours, std::string *err) {
    if (th.inner_points.size() != 1 || th.leg_points.size() != 1) {
      *err = "the theory " + th.name + " has not one kind of vertex and one kind of leg";
      return false;
    }
    colours_ = colours;
    for (Vocabulary *v : {&voc_, &vocm_}) {
      v->add_label(Label(th.inner_points[0], Attrs()));
      v->add_label(Label(th.leg_points[0], Attrs()));
    }
    for (const auto &c : colours) {
      voc_.add_colour(c);
      for (const char *m : {"", "~1", "~2"}) vocm_.add_colour(m + c);
    }
    voc_.freeze();
    vocm_.freeze();
    inner_ = th.inner_points[0];
    leg_ = th.leg_points[0];
    leg_line_ = th.leg_line;
    if (std::find(colours.begin(), colours.end(), leg_line_) == colours.end()) {
      *err = "the leg line " + leg_line_ + " is not a colour of the lines";
      return false;
    }
    return true;
  }
  std::string name(const TGraph &G) const {
    std::vector<int> key;
    canonical(graph(G, voc_, 0, 0), &key);
    return identifier_text(key, voc_, {});
  }
  std::vector<int> marked(const TGraph &G, uint32_t A, uint32_t B) const {
    std::vector<int> key;
    canonical(graph(G, vocm_, A, B), &key);
    return key;
  }
 private:
  CGraph graph(const TGraph &G, const Vocabulary &voc, uint32_t A, uint32_t B) const {
    CGraph g;
    const int in = voc.label_id(Label(inner_, Attrs())), lg = voc.label_id(Label(leg_, Attrs()));
    const int ll = voc.colour_id(leg_line_);
    g.label.assign(G.V, in);
    for (int v = 0; v < G.V; ++v)
      for (int k = 0; k < G.ext[v]; ++k) {
        g.label.push_back(lg);
        g.edges.push_back({(int)g.label.size() - 1, v, ll});
      }
    for (int e = 0; e < G.l(); ++e) {
      const std::string m = ((A >> e) & 1u) ? "~1" : ((B >> e) & 1u) ? "~2" : "";
      g.edges.push_back({G.eu[e], G.ev[e], voc.colour_id(m + colours_[G.colour[e]])});
    }
    return g;
  }
  std::vector<std::string> colours_;
  Vocabulary voc_, vocm_;
  std::string inner_, leg_, leg_line_;
};

// The rational of a weight: "p", "p/q", or decimals read as the rational of least denominator
// (a convergent of the continued fraction) that prints with as many significant digits as the text
// the same number.
static bool parse_weight(const std::string &s, Rat *r, std::string *err) {
  try {
    const size_t slash = s.find('/');
    if (slash != std::string::npos || s.find_first_of(".eE") == std::string::npos) {
      char *end = nullptr;
      const long long p = strtoll(s.c_str(), &end, 10);
      long long q = 1;
      if (*end == '/') q = strtoll(end + 1, &end, 10);
      if (*end || s.empty()) throw Error("bad weight '" + s + "'");
      *r = rat(p, q);
      return true;
    }
    const long double x = strtold(s.c_str(), nullptr);
    int nd = 0;
    bool lead = true;
    for (const char c : s) {
      if (c == 'e' || c == 'E') break;
      if (isdigit((unsigned char)c) && !(lead && c == '0')) { lead = false; ++nd; }
    }
    char want[64], got[64];
    snprintf(want, sizeof want, "%.*Lg", std::max(nd, 1), x);
    long double y = fabsl(x);
    long long h0 = 1, h1 = 0, k0 = 0, k1 = 1;
    for (int it = 0; it < 40; ++it) {
      const long double a = floorl(y);
      if (a > 1e15L) break;
      const long long ai = (long long)a, h = ai * h0 + h1, k = ai * k0 + k1;
      h1 = h0; h0 = h; k1 = k0; k0 = k;
      const long double v = (x < 0 ? -1.0L : 1.0L) * h / k;
      snprintf(got, sizeof got, "%.*Lg", std::max(nd, 1), v);
      if (!strcmp(want, got)) {
        *r = rat(x < 0 ? -h : h, k);
        return true;
      }
      if (y - a < 1e-18L) break;
      y = 1.0L / (y - a);
    }
    throw Error("no rational for the weight '" + s + "'");
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
}

int main(int argc, char **argv) {
  if (argc < 3) { fputs(USAGE, stderr); return 2; }
  const std::string rules_path = argv[1];
  std::string rule_name, strategy, theory_path, trace_path;
  std::vector<std::string> lists;
  for (int a = 2; a < argc; ++a) {
    const std::string o = argv[a];
    const bool more = a + 1 < argc;
    if (o == "--rule" && more) rule_name = argv[++a];
    else if (o == "--strategy" && more) strategy = argv[++a];
    else if (o == "--theory" && more) theory_path = argv[++a];
    else if (o == "--trace" && more) trace_path = argv[++a];
    else if (o.size() > 1 && o[0] == '-') { fputs(USAGE, stderr); return 2; }
    else lists.push_back(o);
  }
  if (lists.empty() || rule_name.empty() || strategy.empty()) { fputs(USAGE, stderr); return 2; }
  std::string err;
  RuleFile rf;
  if (!rf.load(rules_path, &err)) {
    fprintf(stderr, "rebar-temper.graphs: %s\n", err.c_str());
    return 1;
  }
  const auto rit = rf.chooses.find(rule_name);
  if (rit == rf.chooses.end()) {
    fprintf(stderr, "rebar-temper.graphs: no rule %s of the kind choose in %s\n",
      rule_name.c_str(), rules_path.c_str());
    return 1;
  }
  const ChooseRule &C = rit->second;
  if (std::find(C.strategies.begin(), C.strategies.end(), strategy) == C.strategies.end()
      || (strategy != "canonical-order" && strategy != "first-only"
      && strategy != "most-loops-removed")) {
    fprintf(stderr, "rebar-temper.graphs: the strategy %s is not one of the rule %s or not known\n",
      strategy.c_str(), C.name.c_str());
    return 1;
  }
  if (C.pattern_cycle != 2) {
    fprintf(stderr, "rebar-temper.graphs: only a cycle of two lines (a bubble) is replaced by a "
      "line; the rule %s has a cycle of %d\n", C.name.c_str(), C.pattern_cycle);
    return 1;
  }
  // The side condition: the parts of a rule of the kind sum of another rule file.
  const std::string dir = rules_path.find('/') == std::string::npos ? ""
    : rules_path.substr(0, rules_path.find_last_of('/') + 1);
  RuleFile side;
  const SumRule *SR = nullptr;
  if (!C.side_file.empty()) {
    if (!side.load(dir + C.side_file, &err)) {
      fprintf(stderr, "rebar-temper.graphs: %s\n", err.c_str());
      return 1;
    }
    const auto s = side.sums.find(C.side_rule);
    if (s == side.sums.end()) {
      fprintf(stderr, "rebar-temper.graphs: no rule %s in %s\n", C.side_rule.c_str(),
        C.side_file.c_str());
      return 1;
    }
    SR = &s->second;
  }
  TheoryNames th;
  if (!th.load(theory_path.empty() ? dir + "../theories/" + rf.theory + ".json" : theory_path,
      &err)) {
    fprintf(stderr, "rebar-temper.graphs: %s\n", err.c_str());
    return 1;
  }
  std::vector<std::string> colours = {th.leg_line};
  std::vector<TGraph> gs;
  for (const auto &l : lists)
    if (!read_list(l, th.leg_points, colours, gs, &err)) {
      fprintf(stderr, "rebar-temper.graphs: %s\n", err.c_str());
      return 1;
    }
  int pc = (int)(std::find(colours.begin(), colours.end(), C.pattern_colour) - colours.begin());
  if (pc == (int)colours.size()) pc = -1;
  if (std::find(colours.begin(), colours.end(), C.line) == colours.end()) colours.push_back(C.line);
  const int nc = (int)(std::find(colours.begin(), colours.end(), C.line) - colours.begin());
  Namer namer;
  if (!namer.setup(th, colours, &err)) {
    fprintf(stderr, "rebar-temper.graphs: %s\n", err.c_str());
    return 1;
  }
  Rat zline;
  if (!parse_weight(C.zero_dim, &zline, &err)) {
    fprintf(stderr, "rebar-temper.graphs: the zero-dimensional value of %s: %s\n", C.line.c_str(),
      err.c_str());
    return 1;
  }
  FILE *trace = nullptr;
  if (!trace_path.empty() && !(trace = fopen(trace_path.c_str(), "w"))) {
    fprintf(stderr, "rebar-temper.graphs: cannot write %s\n", trace_path.c_str());
    return 1;
  }
  if (trace)
    fprintf(trace, "# graph\tidentifier\tmatches\tallowed\treplaced\tnew identifier\tweight\n");
  const auto t0 = std::chrono::steady_clock::now();
  const bool by_vertex = C.compatibility == "no-common-vertex";
  auto compatible = [&](const Match &a, const Match &b) {
    return by_vertex ? !(a.Vm & b.Vm) : !(a.S & b.S);
  };
  std::map<std::string, Rat> out;
  Rat win = rat(0), wout = rat(0);
  long nmatch = 0, nallowed = 0, nrepl = 0, nchanged = 0;
  try {
    for (const TGraph &G : gs) {
      Rat w;
      if (!parse_weight(G.weight.empty() ? "1" : G.weight, &w, &err))
        throw Error(G.name + ": " + err);
      win = win + w;
      std::vector<Match> ms;
      if (pc >= 0) find_matches(G, pc, C.pattern_cycle, ms);
      if (SR) {
        std::vector<TPart> parts;
        if (!find_parts(G, *SR, parts, &err)) throw Error(G.name + ": " + err);
        for (auto &m : ms)
          for (const auto &P : parts)
            if (P.S != m.S && (m.S & ~P.S) && (P.S & ~m.S) && (P.Vm & m.Vm)) {
              m.allowed = false;
              break;
            }
      }
      std::vector<int> ok;
      for (int k = 0; k < (int)ms.size(); ++k)
        if (ms[k].allowed) ok.push_back(k);
      nmatch += (long)ms.size();
      nallowed += (long)ok.size();
      // The strategy.
      std::vector<int> chosen;
      if (strategy == "most-loops-removed") {
        std::vector<int> cur, best;
        std::vector<int> bestkey;
        std::function<void(size_t)> rec = [&](size_t i) {
          if (cur.size() + (ok.size() - i) < best.size()) return;
          if (i == ok.size()) {
            uint32_t A = 0;
            for (const int k : cur) A |= ms[k].S;
            const std::vector<int> key = namer.marked(G, A, 0);
            if (cur.size() > best.size() || (cur.size() == best.size() && key < bestkey)) {
              best = cur;
              bestkey = key;
            }
            return;
          }
          bool fits = true;
          for (const int k : cur) fits = fits && compatible(ms[k], ms[ok[i]]);
          if (fits) {
            cur.push_back(ok[i]);
            rec(i + 1);
            cur.pop_back();
          }
          rec(i + 1);
        };
        rec(0);
        chosen = best;
      } else {
        for (;;) {
          uint32_t A = 0;
          for (const int k : chosen) A |= ms[k].S;
          int pick = -1;
          std::vector<int> pkey;
          for (const int k : ok) {
            bool fits = std::find(chosen.begin(), chosen.end(), k) == chosen.end();
            for (const int j : chosen) fits = fits && compatible(ms[j], ms[k]);
            if (!fits) continue;
            const std::vector<int> key = namer.marked(G, A, ms[k].S);
            if (pick < 0 || key < pkey) { pick = k; pkey = key; }
          }
          if (pick < 0) break;
          chosen.push_back(pick);
          if (strategy == "first-only") break;
        }
      }
      // The new graph: the lines of every chosen match replaced by one line of the new colour.
      TGraph H = G;
      uint32_t drop = 0;
      for (const int k : chosen) drop |= ms[k].S;
      H.eu.clear(); H.ev.clear(); H.colour.clear();
      for (int e = 0; e < G.l(); ++e)
        if (!((drop >> e) & 1u)) {
          H.eu.push_back(G.eu[e]);
          H.ev.push_back(G.ev[e]);
          H.colour.push_back(G.colour[e]);
        }
      for (const int k : chosen) {
        const int a = __builtin_ctz(ms[k].Vm), b = 31 - __builtin_clz(ms[k].Vm);
        H.eu.push_back(a);
        H.ev.push_back(b);
        H.colour.push_back(nc);
      }
      const std::string id = namer.name(H);
      auto it = out.find(id);
      if (it == out.end()) out[id] = w;
      else it->second = it->second + w;
      Rat z = w;
      for (size_t k = 0; k < chosen.size(); ++k) z = z * zline;
      wout = wout + z;
      nrepl += (long)chosen.size();
      if (!chosen.empty()) ++nchanged;
      if (trace)
        fprintf(trace, "%s\t%s\t%zu\t%zu\t%zu\t%s\t%s\n", G.name.c_str(), namer.name(G).c_str(),
          ms.size(), ok.size(), chosen.size(), id.c_str(), rat_str(w).c_str());
    }
  } catch (const Error &e) {
    fprintf(stderr, "rebar-temper.graphs: %s\n", e.what());
    return 1;
  }
  for (const auto &x : out) printf("%s\t%s\n", x.first.c_str(), rat_str(x.second).c_str());
  if (trace) fclose(trace);
  const std::chrono::duration<double> secs = std::chrono::steady_clock::now() - t0;
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  fprintf(stderr, "rebar-temper.graphs: %zu graphs, rule %s, strategy %s: %ld matches, %ld allowed "
    "by the side condition, %ld replaced in %ld graphs; %zu new graphs; total weight %s, "
    "zero-dimensional total %s (%s = %s); %.2f s, %.1f MB\n", gs.size(), C.name.c_str(),
    strategy.c_str(), nmatch, nallowed, nrepl, nchanged, out.size(), rat_str(win).c_str(),
    rat_str(wout).c_str(), C.line.c_str(), C.zero_dim.c_str(), secs.count(), ru.ru_maxrss / 1024.0);
  return 0;
}

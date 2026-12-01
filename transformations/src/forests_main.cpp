/*
    forests_main.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    rebar-temper.forests: a rule of the kind sum in the decoration form
    (a renormalization of transformations/) applied to a list of graphs,
    the compiled counterpart of the reference of check I5:
      rebar-temper.forests RULES.json --kinds KINDS.json --kind K LIST...
    the kind (its legs, dots, derivative and rule, the formulas of the
    power and of the prefactor, the orders at which it is defined) from
    the kinds file of an integrator;
      rebar-temper.forests RULES.json --rule R --legs E [--dots N]
          [--derivative] [--min-loops L] [--max-loops L]
          [--kinds KINDS.json] LIST...
    an explicit kind, the formulas from the kinds file if given.
    Writes one line per graph, tab-separated: the graph, its lines and
    loops, its candidate parts, its configurations of the dots, its
    forests summed over the configurations, the power and the prefactor
    of its integrand, and its value ("-"; "zero" when the rule makes it
    vanish, "refused" outside the orders of the kind). A graph of a list
    is a Nickel index or a neutral identifier (the colours of the leg
    points from the theory file that the rule file names, beside it in
    ../theories/, or --theory FILE). Options:
      --decoration FILE
    writes the whole decoration, one JSON object per graph after a
    header (the format rebar-decoration 1 of transformations/README.md):
    the parts, every configuration with its multiplicity, the order of
    every part and every forest; - is the standard output;
      --count laminar|walk|both
    counts the forests by the laminar recursion (default, for the
    vertex-disjoint compatibility), by walking them one by one, or both,
    an error if they differ;
      --summary FILE
    the table to FILE instead of the standard output. A summary of the
    run goes to standard error; exit status 1 on an error.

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
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "temper.h"

using namespace rebar;

static const char *USAGE =
  "usage: rebar-temper.forests RULES.json --kinds KINDS.json --kind K [OPTIONS] LIST...\n"
  "       rebar-temper.forests RULES.json --rule R --legs E [--dots N] [--derivative]\n"
  "         [--min-loops L] [--max-loops L] [--kinds KINDS.json] [OPTIONS] LIST...\n"
  "options: --theory THEORY.json  --decoration FILE  --count laminar|walk|both  --summary FILE\n";

// The directory of a path, with its final '/', or "".
static std::string dir_of(const std::string &p) {
  const size_t k = p.find_last_of('/');
  return k == std::string::npos ? "" : p.substr(0, k + 1);
}

// A JSON list of integers.
static std::string ints(const std::vector<int> &v) {
  std::string s = "[";
  for (size_t k = 0; k < v.size(); ++k) s += (k ? "," : "") + std::to_string(v[k]);
  return s + "]";
}

static std::string quoted(const std::string &s) {
  std::string o = "\"";
  for (const char c : s)
    if (c == '"' || c == '\\') o += std::string("\\") + c;
    else o += c;
  return o + "\"";
}

static std::string mask_list(uint32_t m) {
  std::vector<int> v;
  for (uint32_t T = m; T; T &= T - 1) v.push_back(__builtin_ctz(T));
  return ints(v);
}

int main(int argc, char **argv) {
  if (argc < 3) { fputs(USAGE, stderr); return 2; }
  const std::string rules_path = argv[1];
  std::string kinds_path, kind_name, rule_name, theory_path, deco_path, summary_path;
  std::string method = "laminar";
  Kind K;
  bool explicit_kind = false;
  std::vector<std::string> lists;
  for (int a = 2; a < argc; ++a) {
    const std::string o = argv[a];
    const bool more = a + 1 < argc;
    if (o == "--kinds" && more) kinds_path = argv[++a];
    else if (o == "--kind" && more) kind_name = argv[++a];
    else if (o == "--rule" && more) { rule_name = argv[++a]; explicit_kind = true; }
    else if (o == "--legs" && more) K.legs = atoi(argv[++a]);
    else if (o == "--dots" && more) K.dots = atoi(argv[++a]);
    else if (o == "--derivative") K.derivative = true;
    else if (o == "--min-loops" && more) K.min_loops = atoi(argv[++a]);
    else if (o == "--max-loops" && more) K.max_loops = atoi(argv[++a]);
    else if (o == "--theory" && more) theory_path = argv[++a];
    else if (o == "--decoration" && more) deco_path = argv[++a];
    else if (o == "--summary" && more) summary_path = argv[++a];
    else if (o == "--count" && more) method = argv[++a];
    else if (o.size() > 1 && o[0] == '-' && o != "-") { fputs(USAGE, stderr); return 2; }
    else lists.push_back(o);
  }
  if (lists.empty() || (explicit_kind == !kind_name.empty())
      || (!explicit_kind && kinds_path.empty())
      || (method != "laminar" && method != "walk" && method != "both")) {
    fputs(USAGE, stderr);
    return 2;
  }
  std::string err;
  RuleFile rf;
  if (!rf.load(rules_path, &err)) {
    fprintf(stderr, "rebar-temper.forests: %s\n", err.c_str());
    return 1;
  }
  if (rf.form != "decoration") {
    fprintf(stderr, "rebar-temper.forests: %s is of the materialized form (rebar-temper.graphs)\n",
      rules_path.c_str());
    return 1;
  }
  KindsFile kf;
  if (!kinds_path.empty()) {
    if (!kf.load(kinds_path, &err)) {
      fprintf(stderr, "rebar-temper.forests: %s\n", err.c_str());
      return 1;
    }
    if (kf.transformation != rf.name || kf.theory != rf.theory) {
      fprintf(stderr, "rebar-temper.forests: %s is for %s (%s), %s is %s (%s)\n",
        kinds_path.c_str(), kf.transformation.c_str(), kf.theory.c_str(), rules_path.c_str(),
        rf.name.c_str(), rf.theory.c_str());
      return 1;
    }
  }
  if (!explicit_kind) {
    const auto it = kf.kinds.find(kind_name);
    if (it == kf.kinds.end()) {
      fprintf(stderr, "rebar-temper.forests: no kind %s in %s\n", kind_name.c_str(),
        kinds_path.c_str());
      return 1;
    }
    K = it->second;
  } else {
    K.name = "-";
    K.rule = rule_name;
  }
  const auto rit = rf.sums.find(K.rule);
  if (rit == rf.sums.end()) {
    fprintf(stderr, "rebar-temper.forests: no rule %s in %s\n", K.rule.c_str(), rules_path.c_str());
    return 1;
  }
  const SumRule &R = rit->second;
  if (K.dots < 0 || K.dots > 5) {
    fprintf(stderr, "rebar-temper.forests: 0 to 5 dots\n");
    return 1;
  }
  if (method != "walk" && !R.vertex_disjoint) method = "walk";
  // The graphs.
  TheoryNames th;
  std::vector<std::string> colours;
  std::vector<TGraph> gs;
  for (const auto &l : lists) {
    // The theory file is read when it is named or a list may hold identifiers (the standard
    // input, or a file whose first line has one): the colours of the leg points come from it.
    std::string head;
    if (l != "-") {
      FILE *f = fopen(l.c_str(), "r");
      char buf[512] = {0};
      if (f) {
        if (!fgets(buf, sizeof buf, f)) buf[0] = 0;
        fclose(f);
      }
      head = buf;
    }
    if (th.name.empty() && (!theory_path.empty() || l == "-"
        || head.find("[V=") != std::string::npos)) {
      const std::string tp = theory_path.empty()
        ? dir_of(rules_path) + "../theories/" + rf.theory + ".json" : theory_path;
      if (!th.load(tp, &err) && (!theory_path.empty() || l != "-")) {
        fprintf(stderr, "rebar-temper.forests: %s\n", err.c_str());
        return 1;
      }
    }
    if (!read_list(l, th.leg_points, colours, gs, &err)) {
      fprintf(stderr, "rebar-temper.forests: %s\n", err.c_str());
      return 1;
    }
  }
  FILE *sum = stdout, *deco = nullptr;
  if (!summary_path.empty() && summary_path != "-" && !(sum = fopen(summary_path.c_str(), "w"))) {
    fprintf(stderr, "rebar-temper.forests: cannot write %s\n", summary_path.c_str());
    return 1;
  }
  if (!deco_path.empty()) {
    deco = deco_path == "-" ? stdout : fopen(deco_path.c_str(), "w");
    if (!deco) {
      fprintf(stderr, "rebar-temper.forests: cannot write %s\n", deco_path.c_str());
      return 1;
    }
    if (deco == stdout && sum == stdout) {
      fprintf(stderr, "rebar-temper.forests: --decoration - needs --summary FILE\n");
      return 1;
    }
    fprintf(deco, "{\"format\": \"rebar-decoration 1\", \"rules\": %s, \"rule\": %s, \"kind\": "
      "{\"name\": %s, \"legs\": %d, \"dots\": %d, \"derivative\": %s}, \"subgraphs\": %s, "
      "\"forests\": %s, \"power\": %s, \"prefactor\": %s, \"term\": \"every forest F of every "
      "configuration: (-1)^|F| times the multiplicity, every part of F replaced by its "
      "subtraction to the order given, as the rule describes it\", \"description\": %s}\n",
      quoted(rf.name).c_str(), quoted(R.name).c_str(), quoted(K.name).c_str(), K.legs, K.dots,
      K.derivative ? "true" : "false", quoted(R.subgraphs).c_str(), quoted(R.vertex_disjoint ?
      "nested-or-vertex-disjoint" : "nested-or-line-disjoint").c_str(),
      quoted(kf.power.empty() ? "-" : kf.power).c_str(),
      quoted(kf.prefactor.empty() ? "-" : kf.prefactor).c_str(), quoted(R.description).c_str());
  }
  fprintf(sum, "# graph\tlines\tloops\tparts\tconfigurations\tforests\tpower\tprefactor\tvalue\n");
  const auto t0 = std::chrono::steady_clock::now();
  long nzero = 0, nrefused = 0;
  unsigned long long total = 0, maxf = 0;
  std::string maxname;
  std::vector<std::vector<int>> cfg;
  std::vector<long> mult;
  for (const TGraph &G : gs) {
    if (K.legs >= 0 && G.legs() != K.legs) {
      fprintf(stderr, "rebar-temper.forests: %s has %d legs, the kind %d\n", G.name.c_str(),
        G.legs(), K.legs);
      return 1;
    }
    const int L = G.loops();
    std::string pw = "-", pref = "-";
    if (!kf.power.empty()) {
      std::map<std::string, long double> vars = {{"lines", G.l()}, {"loops", L},
        {"dots", K.dots}, {"derivative", K.derivative ? 1 : 0}, {"legs", G.legs()},
        {"vertices", G.V}};
      long double p, f;
      char b[64];
      if (!eval_formula(kf.power, vars, &p, &err)) {
        fprintf(stderr, "rebar-temper.forests: %s\n", err.c_str());
        return 1;
      }
      snprintf(b, sizeof b, "%.17Lg", p);
      pw = b;
      vars["power"] = p;
      if (!eval_formula(kf.prefactor, vars, &f, &err)) {
        fprintf(stderr, "rebar-temper.forests: %s\n", err.c_str());
        return 1;
      }
      snprintf(b, sizeof b, "%.17Lg", f);
      pref = b;
    }
    if (L < K.min_loops || (K.max_loops >= 0 && L > K.max_loops)) {
      ++nrefused;
      fprintf(sum, "%s\t%d\t%d\t-\t-\t-\t%s\t%s\trefused\n", G.name.c_str(), G.l(), L, pw.c_str(),
        pref.c_str());
      if (deco)
        fprintf(deco, "{\"graph\": %s, \"value\": \"refused\"}\n", quoted(G.name).c_str());
      continue;
    }
    if (R.selfloops_vanish && has_selfloop(G)) {
      ++nzero;
      fprintf(sum, "%s\t%d\t%d\t-\t-\t-\t%s\t%s\tzero\n", G.name.c_str(), G.l(), L, pw.c_str(),
        pref.c_str());
      if (deco) fprintf(deco, "{\"graph\": %s, \"value\": \"zero\"}\n", quoted(G.name).c_str());
      continue;
    }
    std::vector<TPart> parts;
    if (!find_parts(G, R, parts, &err)) {
      fprintf(stderr, "rebar-temper.forests: %s: %s\n", G.name.c_str(), err.c_str());
      return 1;
    }
    dot_configurations(G.l(), K.dots, cfg, mult);
    Forests F(G, parts, R);
    unsigned long long nf = 0;
    try {
      for (const auto &d : cfg) {
        const uint64_t a = method == "walk" ? F.count_walk(d) : F.count(d);
        if (method == "both") {
          const uint64_t b = F.count_walk(d);
          if (a != b) {
            fprintf(stderr, "rebar-temper.forests: %s: %llu forests by the laminar recursion, %llu "
              "walked\n", G.name.c_str(), (unsigned long long)a, (unsigned long long)b);
            return 1;
          }
        }
        nf += a;
      }
    } catch (const Error &e) {
      fprintf(stderr, "rebar-temper.forests: %s: %s\n", G.name.c_str(), e.what());
      return 1;
    }
    total += nf;
    if (nf > maxf) { maxf = nf; maxname = G.name; }
    fprintf(sum, "%s\t%d\t%d\t%zu\t%zu\t%llu\t%s\t%s\t-\n", G.name.c_str(), G.l(), L, parts.size(),
      cfg.size(), nf, pw.c_str(), pref.c_str());
    if (!deco) continue;
    std::string s = "{\"graph\": " + quoted(G.name) + ", \"value\": \"terms\", \"vertices\": "
      + std::to_string(G.V) + ", \"lines\": [";
    for (int e = 0; e < G.l(); ++e)
      s += (e ? ",[" : "[") + std::to_string(G.eu[e]) + "," + std::to_string(G.ev[e]) + "]";
    s += "], \"legs\": " + ints(G.ext) + ", \"loops\": " + std::to_string(L) + ", \"power\": " + pw
      + ", \"prefactor\": " + pref + ", \"parts\": [";
    for (size_t p = 0; p < parts.size(); ++p) {
      const TPart &P = parts[p];
      s += std::string(p ? ", " : "") + "{\"lines\": " + mask_list(P.S) + ", \"vertices\": "
        + mask_list(P.Vm) + ", \"legs\": " + std::to_string(P.legs);
      if (P.a >= 0) s += ", \"ends\": [" + std::to_string(P.a) + "," + std::to_string(P.b) + "]";
      s += "}";
    }
    s += "], \"configurations\": [";
    fputs(s.c_str(), deco);
    for (size_t c = 0; c < cfg.size(); ++c) {
      std::vector<int> ord;
      F.orders(cfg[c], ord);
      fprintf(deco, "%s{\"dots\": %s, \"multiplicity\": %ld, \"orders\": %s, \"forests\": [",
        c ? ", " : "", ints(cfg[c]).c_str(), mult[c], ints(ord).c_str());
      bool first = true;
      F.each(cfg[c], [&](const std::vector<int> &f) {
        fputs(first ? "" : ",", deco);
        fputs(ints(f).c_str(), deco);
        first = false;
      });
      fputs("]}", deco);
    }
    fprintf(deco, "], \"forests\": %llu}\n", nf);
  }
  const std::chrono::duration<double> secs = std::chrono::steady_clock::now() - t0;
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  fprintf(stderr, "rebar-temper.forests: %zu graphs (%ld zero, %ld refused), kind %s, rule %s: "
    "%llu forests, at most %llu (%s); %.2f s, %.1f MB\n", gs.size(), nzero, nrefused,
    K.name.c_str(), R.name.c_str(), total, maxf, maxname.c_str(), secs.count(),
    ru.ru_maxrss / 1024.0);
  if (sum != stdout) fclose(sum);
  if (deco && deco != stdout) fclose(deco);
  return 0;
}

/*
    forge_main.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    forge: the graphs of a correlation function of a theory, or of the
    pieces described as data, with their exact weights (forge.h), the
    compiled counterpart of the core of theories/forge.py:
      rebar-forge.graphs THEORY.json FUNCTION ORDER [--group GROUPFILE]
          [--1pi [--topologies-from LIST]]
    writes the graphs of the function (an entry of the section
    "functions" of the theory file) at the order, one per line,
    "identifier TAB weight" sorted by identifier, as forge.py does; with
    --group every weight is multiplied by the group factor of the graph
    from the strand engine (groups/src/strands.h) with the group file,
    projected on its basis (symmetrized if the basis says so): one line
    per graph, "identifier TAB weight x coefficient" for a basis of one
    structure, "identifier TAB name=... TAB name=..." otherwise. Every
    vertex that is not a point of a source of the function is the
    vertex of Nickel indices of the group file, every source point an
    external leg. With --1pi a function whose selection is 1PI and whose
    sources have one leg each takes its topologies already irreducible,
    the legs as colours (topologies -i, the generator of the stored
    lists), and attaches one source vertex per leg: the same graphs and
    weights, the internal vertices alone counting for the limit of
    twelve, and the enumeration faster (the summary counts the
    irreducible topologies only); --topologies-from reads them from a
    stored list of graphs/lists instead (GAU strings, the legs implied
    by the valence), the same graphs in another labelling. When every
    element and source of the function has one point and no links (as
    in phi^4), the graph of an identifier is its bare topology, so that
    two topologies never share an identifier: with --1pi the graphs of
    every topology are then written as they are made and sorted on disk
    at the end (LC_ALL=C sort with a buffer of 256 MB, in TMPDIR, equal
    identifiers summed when read back), and the memory does not grow
    with the order.
      rebar-forge.graphs --pieces DESCRIPTION.json [-o OUT.json]
    writes the term list (rebar-terms 3, the format of
    instanton/topological/topogen.py) of the pieces of a description:
    the theory file, the index rule ("components": the group rule of the
    theory, or "none"), the decoration of the translation-invariant
    graphs, the element to mutate, and per piece its name, order,
    sources [instance, source of the theory, external index or null]
    and bilocal links [instance, instance, colour]; as topogen.py
    --describe writes it.
    The bare topologies come from graphs/bin/topologies
    (REBAR_TOPOLOGIES overrides it). A summary goes to standard error;
    exit status 1 on an error.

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

#include "forge.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <unistd.h>
#include "json.h"
#include "../../groups/src/strands.h"

using namespace rebar;

static const char *USAGE =
  "usage: rebar-forge.graphs THEORY.json FUNCTION ORDER [--group GROUPFILE]\n"
  "         [--1pi [--topologies-from LIST]]\n"
  "       rebar-forge.graphs --pieces DESCRIPTION.json [-o OUT.json]\n";

// graphs/bin/topologies: REBAR_TOPOLOGIES, else beside this program
// (theories/bin/rebar-forge.graphs).
static std::string topologies_bin() {
  if (const char *e = getenv("REBAR_TOPOLOGIES")) return e;
  char buf[4096];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
  std::string exe = n > 0 ? std::string(buf, n) : std::string("theories/bin/rebar-forge.graphs");
  for (int k = 0; k < 3; ++k) exe = exe.substr(0, exe.find_last_of('/'));
  return exe + "/graphs/bin/topologies";
}

// The vertices (colours) and edges (i, j, colour) of an identifier.
static bool parse_identifier(const std::string &s, std::vector<std::string> &vs,
    std::vector<std::array<std::string, 3>> &es) {
  if (s.size() < 4 || s.compare(0, 3, "[V=") || s.back() != ']') return false;
  std::vector<std::string> secs(1);
  for (size_t k = 1; k + 1 < s.size(); ++k)
    if (s[k] == ';') secs.emplace_back();
    else secs.back() += s[k];
  auto split = [](const std::string &x) {
    std::vector<std::string> out(1);
    for (const char c : x)
      if (c == ',') out.emplace_back();
      else out.back() += c;
    return out;
  };
  if (secs[0].size() > 2)
    for (const auto &v : split(secs[0].substr(2))) vs.push_back(v.substr(0, v.find('/')));
  for (size_t k = 1; k < secs.size(); ++k) {
    if (secs[k].compare(0, 2, "E=")) continue;
    for (const auto &e : split(secs[k].substr(2))) {
      const size_t d = e.find('-'), c = e.find(':');
      if (d == std::string::npos || c == std::string::npos) return false;
      es.push_back({e.substr(0, d), e.substr(d + 1, c - d - 1), e.substr(c + 1)});
    }
  }
  return true;
}

// The group factor of the graph of an identifier: its coefficients on the basis of the group file.
static bool group_factor(const strands::Group &gr, const std::string &id,
    const std::set<std::string> &legs_colours, strands::Contractor &C, strands::Projector &P,
    int *basis, std::vector<Poly> &coefs, std::string *err) {
  std::vector<std::string> vs;
  std::vector<std::array<std::string, 3>> es;
  if (!parse_identifier(id, vs, es)) { *err = "bad identifier"; return false; }
  if (gr.nickel < 0) { *err = "the group file names no vertex for Nickel indices"; return false; }
  const int nlegs = (int)gr.tensors[gr.nickel].legs.size();
  std::vector<int> inner(vs.size(), -1), used;
  strands::Graph G;
  for (size_t v = 0; v < vs.size(); ++v)
    if (!legs_colours.count(vs[v])) {
      inner[v] = (int)G.vertices.size();
      G.vertices.push_back(gr.nickel);
      used.push_back(0);
    }
  auto slot = [&](int v) {
    if (used[inner[v]] == nlegs)
      throw Error("a vertex of more than " + std::to_string(nlegs) + " lines");
    return strands::End(inner[v], used[inner[v]]++);
  };
  try {
    for (const auto &e : es) {
      const int i = atoi(e[0].c_str()), j = atoi(e[1].c_str());
      if (inner[i] >= 0 && inner[j] >= 0) {
        const strands::End a = slot(i);
        G.lines.emplace_back(a, slot(j));
      } else if (inner[i] >= 0 || inner[j] >= 0) G.external.push_back(slot(inner[i] >= 0 ? i : j));
      else throw Error("a line between two external points");
    }
    for (const int u : used)
      if (u != nlegs) throw Error("a vertex of fewer than " + std::to_string(nlegs) + " lines");
  } catch (const Error &x) {
    *err = x.what();
    return false;
  }
  std::vector<int> legs;
  strands::TensorMap tensor;
  strands::Stats st;
  if (!C.contract(gr, G, legs, tensor, st, err)) return false;
  if (!P.project(gr, legs, tensor, basis, coefs, err)) return false;
  if (*basis < 0) { *err = "no basis of the group file has the legs of the graph"; return false; }
  return true;
}

static int function_mode(const std::string &path, const std::string &fn, int order,
    const std::string &groupfile, bool direct, const std::string &from) {
  Theory th;
  std::string err;
  if (!th.load(path, &err)) { fprintf(stderr, "rebar-forge.graphs: %s\n", err.c_str()); return 1; }
  const auto it = th.functions.find(fn);
  if (it == th.functions.end()) {
    fprintf(stderr, "rebar-forge.graphs: no function %s in %s\n", fn.c_str(), path.c_str());
    return 1;
  }
  std::vector<std::array<std::string, 3>> sources;
  std::set<std::string> legs_colours;
  for (const auto &s : it->second.sources) {
    sources.push_back({s, s, ""});
    for (const auto &p : th.sources[s].points) legs_colours.insert(p);
  }
  Forge f;
  f.topologies_bin = topologies_bin();
  f.cache_topologies = false;
  f.direct = direct;
  f.topologies_from = from;
  if (!f.setup(th, sources, {}, false, "", "", &err)) {
    fprintf(stderr, "rebar-forge.graphs: %s\n", err.c_str());
    return 1;
  }
  strands::Group gr;
  if (!groupfile.empty() && !gr.load(groupfile, {}, &err)) {
    fprintf(stderr, "rebar-forge.graphs: %s: %s\n", groupfile.c_str(), err.c_str());
    return 1;
  }
  strands::Contractor C;
  strands::Projector P;
  long ngraphs = 0;
  // The weight of a graph, a number.
  auto number = [](const Poly &p) {
    if (!p.zero() && (p.t.size() != 1 || !p.t.begin()->first.empty()))
      throw Error("a weight that is not a number: " + p.str());
    return p.zero() ? rat(0) : p.t.begin()->second;
  };
  // One line of the output: the weight, or with the group file the weight times the coefficients.
  auto emit = [&](const std::string &id, const Rat &w) {
    ++ngraphs;
    if (groupfile.empty()) {
      printf("%s\t%s\n", id.c_str(), rat_str(w).c_str());
      return true;
    }
    int b;
    std::vector<Poly> coefs;
    if (!group_factor(gr, id, legs_colours, C, P, &b, coefs, &err)) {
      fprintf(stderr, "rebar-forge.graphs: %s: %s\n", id.c_str(), err.c_str());
      return false;
    }
    printf("%s", id.c_str());
    for (size_t s = 0; s < coefs.size(); ++s) {
      const std::string v = (coefs[s] * Poly::constant(w)).str();
      if (coefs.size() == 1) printf("\t%s", v.c_str());
      else printf("\t%s=%s", gr.tensors[gr.bases[b].structures[s]].name.c_str(), v.c_str());
    }
    printf("\n");
    return true;
  };
  if (!(direct && f.streamable())) {
    if (!f.run(order, 24, &it->second, &err)) {
      fprintf(stderr, "rebar-forge.graphs: %s\n", err.c_str());
      return 1;
    }
    try {
      for (const auto &x : f.result())
        if (!emit(x.first, number(x.second))) return 1;
    } catch (const Error &e) {
      fprintf(stderr, "rebar-forge.graphs: %s\n", e.what());
      return 1;
    }
  } else {
    // The graphs of every bare topology written as they are made, sorted on disk (LC_ALL=C sort
    // with a bounded buffer, in TMPDIR; every identifier ends at its only ']', so the order of the
    // lines is that of the identifiers) and read back, equal identifiers summed.
    const char *td = getenv("TMPDIR");
    const std::string dir = td && *td ? td : "/tmp", unsorted = dir + "/forge.XXXXXX";
    std::vector<char> name(unsorted.begin(), unsorted.end());
    name.push_back(0);
    const int fd = mkstemp(name.data());
    FILE *uf = fd < 0 ? nullptr : fdopen(fd, "w");
    if (!uf) {
      fprintf(stderr, "rebar-forge.graphs: cannot write in %s\n", dir.c_str());
      return 1;
    }
    const std::string raw = name.data(), sorted = raw + ".sorted";
    f.sink = [&](const std::string &id, const Poly &p) {
      fprintf(uf, "%s\t%s\n", id.c_str(), rat_str(number(p)).c_str());
    };
    const bool ok = f.run(order, 24, &it->second, &err);
    fclose(uf);
    const std::string cmd = "LC_ALL=C sort -S 256M -T '" + dir + "' -o '" + sorted + "' '" + raw
      + "'";
    if (!ok || system(cmd.c_str()) != 0) {
      fprintf(stderr, "rebar-forge.graphs: %s\n",
        ok ? ("cannot sort " + raw).c_str() : err.c_str());
      unlink(raw.c_str());
      unlink(sorted.c_str());
      return 1;
    }
    unlink(raw.c_str());
    std::ifstream in(sorted);
    std::string line, id;
    Rat w;
    bool fine = true;
    try {
      while (fine && std::getline(in, line)) {
        const size_t tab = line.find('\t');
        const std::string k = line.substr(0, tab);
        const Rat x = parse_rat(line.substr(tab + 1), sorted);
        if (k == id) {
          w = w + x;
          continue;
        }
        if (!id.empty()) fine = emit(id, w);
        id = k;
        w = x;
      }
      if (fine && !id.empty()) fine = emit(id, w);
    } catch (const Error &e) {
      fprintf(stderr, "rebar-forge.graphs: %s\n", e.what());
      fine = false;
    }
    unlink(sorted.c_str());
    if (!fine) return 1;
  }
  fprintf(stderr, "%ld graphs from %ld topologies of %ld\n", ngraphs, f.kept, f.topologies);
  return 0;
}

// The text of a JSON string (the names and identifiers of the term lists need no escapes).
static std::string quoted(const std::string &s) { return "\"" + s + "\""; }

static int pieces_mode(const std::string &desc, const std::string &outfile) {
  std::string err, src;
  try {
    if (!read_file(desc, src)) throw Error("cannot read " + desc);
    const Json d = json_parse(src);
    std::string rules = *text(*member(d, "rules", desc), desc);
    if (!rules.empty() && rules[0] != '/' && desc.find('/') != std::string::npos)
      rules = desc.substr(0, desc.find_last_of('/') + 1) + rules;
    Theory th;
    if (!th.load(rules, &err)) throw Error(err);
    const std::string rule = *text(*member(d, "rule", desc), desc);
    if (rule != "components" && rule != "none") throw Error("rule " + rule);
    std::string decoration, mutate;
    if (const Json *x = d.get("decoration"))
      if (x->kind == Json::STR) decoration = x->s;
    if (const Json *x = d.get("mutate"))
      if (x->kind == Json::STR) mutate = x->s;
    int maxpoints = 12;
    if (const Json *x = d.get("maxpoints")) maxpoints = atoi(x->s.c_str());
    // Per piece its orders, in the order met: {piece: {order: {identifier: polynomial}}}.
    std::vector<std::string> names;
    std::map<std::string, std::vector<std::pair<int, std::map<std::string, Poly>>>> res;
    std::map<std::string, std::vector<std::pair<int, std::pair<long, long>>>> counts;
    Arrangements shared;
    for (const auto &p : *array(*member(d, "pieces", desc), desc)) {
      const std::string name = *text(*member(p, "piece", desc), desc);
      const int order = atoi(member(p, "order", desc)->s.c_str());
      std::vector<std::array<std::string, 3>> sources, bilocal;
      for (const auto &s : *array(*member(p, "sources", desc), desc)) {
        const auto &x = *array(s, desc);
        if (x.size() != 3) throw Error(desc + ": a source is [instance, source, index]");
        sources.push_back({x[0].s, x[1].s, x[2].kind == Json::STR ? x[2].s : ""});
      }
      if (const Json *bl = p.get("bilocal"))
        for (const auto &b : *array(*bl, desc)) {
          const auto &x = *array(b, desc);
          if (x.size() != 3) throw Error(desc + ": a bilocal link is [instance, instance, colour]");
          bilocal.push_back({x[0].s, x[1].s, x[2].s});
        }
      const auto t0 = std::chrono::steady_clock::now();
      Forge f;
      f.topologies_bin = topologies_bin();
      f.shared = &shared;
      if (!f.setup(th, sources, bilocal, rule == "components", decoration, mutate, &err)
          || !f.run(order, maxpoints, nullptr, &err))
        throw Error(name + " order " + std::to_string(order) + ": " + err);
      if (!res.count(name)) names.push_back(name);
      res[name].emplace_back(order, f.result());
      counts[name].emplace_back(order, std::make_pair(f.topologies, f.decorations));
      const std::chrono::duration<double> secs = std::chrono::steady_clock::now() - t0;
      fprintf(stderr, "%-5s eps^%d: %6ld topologies, %8ld labelled decorations, %6zu integrands, "
        "%.1f s\n", name.c_str(), order, f.topologies, f.decorations,
        res[name].back().second.size(), secs.count());
    }
    // The term list, written as topogen.py write_list writes it.
    std::string s = "{\"format\": \"rebar-terms 3\", "
      "\"generator\": \"theories/bin/rebar-forge.graphs\", \"rules\": " + quoted(th.name)
      + ", \"rotgauss\": false, \"counts\": {";
    for (size_t k = 0; k < names.size(); ++k) {
      s += (k ? ", " : "") + quoted(names[k]) + ": {";
      const auto &cs = counts[names[k]];
      for (size_t o = 0; o < cs.size(); ++o)
        s += (o ? ", " : "") + quoted(std::to_string(cs[o].first)) + ": {\"topologies\": "
          + std::to_string(cs[o].second.first) + ", \"decorations\": "
          + std::to_string(cs[o].second.second) + "}";
      s += "}";
    }
    s += "}, \"terms\": {";
    for (size_t k = 0; k < names.size(); ++k) {
      s += (k ? "," : "") + std::string("\n ") + quoted(names[k]) + ": {";
      const auto &os = res[names[k]];
      for (size_t o = 0; o < os.size(); ++o) {
        s += (o ? "," : "") + std::string("\n  ") + quoted(std::to_string(os[o].first)) + ": [";
        bool first = true;
        for (const auto &t : os[o].second) {
          if (t.second.zero()) continue;
          s += (first ? "" : ",") + std::string("\n   {\"id\": ") + quoted(t.first)
            + ", \"coeff\": " + coef_json(t.second) + "}";
          first = false;
        }
        s += first ? "]" : "\n  ]";
      }
      s += "\n }";
    }
    s += "\n}}\n";
    FILE *f = outfile.empty() ? stdout : fopen(outfile.c_str(), "w");
    if (!f) throw Error("cannot write " + outfile);
    fputs(s.c_str(), f);
    if (f != stdout) fclose(f);
  } catch (const Error &e) {
    fprintf(stderr, "rebar-forge.graphs: %s\n", e.what());
    return 1;
  }
  return 0;
}

int main(int argc, char **argv) {
  if (argc >= 3 && !strcmp(argv[1], "--pieces")) {
    std::string out;
    if (argc == 5 && !strcmp(argv[3], "-o")) out = argv[4];
    else if (argc != 3) { fputs(USAGE, stderr); return 2; }
    return pieces_mode(argv[2], out);
  }
  if (argc < 4) { fputs(USAGE, stderr); return 2; }
  std::string groupfile, from;
  bool direct = false;
  for (int a = 4; a < argc; ++a)
    if (!strcmp(argv[a], "--group") && a + 1 < argc) groupfile = argv[++a];
    else if (!strcmp(argv[a], "--topologies-from") && a + 1 < argc) from = argv[++a];
    else if (!strcmp(argv[a], "--1pi")) direct = true;
    else { fputs(USAGE, stderr); return 2; }
  if (!from.empty() && !direct) {
    fprintf(stderr, "rebar-forge.graphs: --topologies-from needs --1pi\n%s", USAGE);
    return 2;
  }
  return function_mode(argv[1], argv[2], atoi(argv[3]), groupfile, direct, from);
}

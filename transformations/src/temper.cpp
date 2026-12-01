/*
    temper.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Implementation of temper.h.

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

#include "temper.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>

namespace rebar {
int TGraph::legs() const {
  int n = 0;
  for (const int x : ext) n += x;
  return n;
}

// The members of an object, an unknown key an error (a misprint must not drop a statement).
static void known_keys(const Json &j, const std::vector<std::string> &keys,
    const std::string &where) {
  for (const auto &kv : *object(j, where))
    if (std::find(keys.begin(), keys.end(), kv.first) == keys.end())
      throw Error(where + ": unknown key '" + kv.first + "'");
}

// An integer of a JSON value (a number, or a string of digits).
static int integer(const Json &j, const std::string &where) {
  const std::string &s = *text(j, where);
  char *end = nullptr;
  const long v = strtol(s.c_str(), &end, 10);
  if (s.empty() || *end) throw Error(where + ": '" + s + "' is not an integer");
  return (int)v;
}

static bool boolean(const Json &j, const std::string &where) {
  if (j.kind != Json::BOOL) throw Error(where + ": not true or false");
  return j.b;
}

static std::string str(const Json &j, const std::string &where) {
  if (j.kind != Json::STR) throw Error(where + ": not a string");
  return j.s;
}

static Json load_json(const std::string &path) {
  std::string src;
  if (!read_file(path, src)) throw Error("cannot read " + path);
  try {
    return json_parse(src);
  } catch (const Error &e) {
    throw Error(path + ": " + e.what());
  }
}

bool TheoryNames::load(const std::string &path, std::string *err) {
  try {
    const Json t = load_json(path);
    name = str(*member(t, "theory", path), path);
    for (const auto &s : *object(*member(t, "sources", path), path + " sources")) {
      const auto &pts = *array(*member(s.second, "points", path + " " + s.first), path);
      const auto &lg = *array(*member(s.second, "legs", path + " " + s.first), path);
      if (pts.size() != 1 || lg.size() != 1) continue;
      leg_points.push_back(str(pts[0], path));
      const std::string field = str((*array(lg[0], path))[0], path);
      const Json &f = *member(*member(t, "fields", path), field.c_str(), path + " fields");
      leg_line = str(*member(f, "line", path + " field " + field), path);
    }
    for (const auto &e : *object(*member(t, "elements", path), path + " elements"))
      for (const auto &p : *array(*member(e.second, "points", path + " " + e.first), path))
        if (std::find(inner_points.begin(), inner_points.end(), p.s) == inner_points.end())
          inner_points.push_back(str(p, path));
    for (const auto &l : *object(*member(t, "lines", path), path + " lines"))
      lines.push_back(l.first);
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  return true;
}

static int vlabel(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'A' && c <= 'Z') return 10 + c - 'A';
  if (c >= 'a' && c <= 'z' && c != 'e') return 10 + c - 'a';
  return -1;
}

bool parse_nickel(const std::string &s0, TGraph &G, std::string *err) {
  std::vector<std::string> secs(1);
  for (const char c : s0)
    if (c == '|') secs.emplace_back();
    else if (!isspace((unsigned char)c)) secs.back() += c;
  if (secs.back().empty()) secs.pop_back();
  G = TGraph();
  G.name = s0;
  G.V = (int)secs.size();
  G.ext.assign(G.V, 0);
  if (G.V > 32) { *err = "more than 32 vertices in " + s0; return false; }
  for (int i = 0; i < G.V; ++i)
    for (const char c : secs[i]) {
      if (c == 'e') { ++G.ext[i]; continue; }
      const int j = vlabel(c);
      if (j < 0 || j >= G.V) {
        *err = "bad vertex label '" + std::string(1, c) + "' in " + s0;
        return false;
      }
      G.eu.push_back(i);
      G.ev.push_back(j);
      G.colour.push_back(0);
    }
  if (G.l() > 32) { *err = "more than 32 lines in " + s0; return false; }
  if (G.V == 0) { *err = "an empty Nickel index"; return false; }
  return true;
}

bool parse_identifier(const std::string &s, const std::vector<std::string> &leg_points,
    std::vector<std::string> &colours, TGraph &G, std::string *err) {
  G = TGraph();
  G.name = s;
  if (leg_points.empty()) {
    *err = "the colours of the leg points are not known (the theory file, --theory)";
    return false;
  }
  if (s.size() < 4 || s.compare(0, 3, "[V=") || s.back() != ']') {
    *err = "not an identifier: " + s;
    return false;
  }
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
  std::vector<int> inner;
  std::vector<char> leg;
  for (const auto &p : split(secs[0].substr(2))) {
    const std::string c = p.substr(0, p.find('/'));
    const bool is_leg = std::find(leg_points.begin(), leg_points.end(), c) != leg_points.end();
    leg.push_back(is_leg);
    inner.push_back(is_leg ? -1 : G.V++);
  }
  G.ext.assign(G.V, 0);
  std::vector<int> leg_lines(leg.size(), 0);
  for (size_t k = 1; k < secs.size(); ++k) {
    if (secs[k].compare(0, 2, "E=")) {
      *err = "a section other than V and E in " + s + " (decorations are not read)";
      return false;
    }
    for (const auto &e : split(secs[k].substr(2))) {
      const size_t d = e.find('-'), c = e.find(':');
      if (d == std::string::npos || c == std::string::npos) {
        *err = "bad line '" + e + "' in " + s;
        return false;
      }
      const int i = atoi(e.substr(0, d).c_str()), j = atoi(e.substr(d + 1, c - d - 1).c_str());
      const std::string col = e.substr(c + 1);
      if (i < 0 || j < 0 || i >= (int)leg.size() || j >= (int)leg.size()) {
        *err = "bad point in '" + e + "' in " + s;
        return false;
      }
      if (leg[i] && leg[j]) { *err = "a line between two legs in " + s; return false; }
      if (leg[i] || leg[j]) {
        ++leg_lines[leg[i] ? i : j];
        ++G.ext[inner[leg[i] ? j : i]];
        continue;
      }
      int cid = (int)(std::find(colours.begin(), colours.end(), col) - colours.begin());
      if (cid == (int)colours.size()) colours.push_back(col);
      G.eu.push_back(std::min(inner[i], inner[j]));
      G.ev.push_back(std::max(inner[i], inner[j]));
      G.colour.push_back(cid);
    }
  }
  for (size_t p = 0; p < leg.size(); ++p)
    if (leg[p] && leg_lines[p] != 1) {
      *err = "a leg point with " + std::to_string(leg_lines[p]) + " lines in " + s;
      return false;
    }
  if (G.l() > 32 || G.V > 32) { *err = "more than 32 lines or vertices in " + s; return false; }
  return true;
}

bool read_list(const std::string &path, const std::vector<std::string> &leg_points,
    std::vector<std::string> &colours, std::vector<TGraph> &out, std::string *err) {
  std::ifstream f;
  if (path != "-") {
    f.open(path);
    if (!f) { *err = "cannot read " + path; return false; }
  }
  std::istream &in = path == "-" ? std::cin : f;
  std::string line;
  long n = 0;
  while (std::getline(in, line)) {
    ++n;
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ss(line);
    std::vector<std::string> fs;
    for (std::string t; ss >> t;) fs.push_back(t);
    size_t k = 0;
    while (k < fs.size() && fs[k].compare(0, 3, "[V=") && fs[k].find('|') == std::string::npos)
      ++k;
    if (k == fs.size()) continue;
    TGraph G;
    const bool ok = fs[k][0] == '['
      ? parse_identifier(fs[k], leg_points, colours, G, err) : parse_nickel(fs[k], G, err);
    if (!ok) {
      *err = path + ":" + std::to_string(n) + ": " + *err;
      return false;
    }
    if (k + 1 < fs.size()) G.weight = fs[k + 1];
    out.push_back(G);
  }
  return true;
}

int SumRule::order(int legs, int k) const {
  const auto it = degree.find(legs);
  if (it == degree.end() || k >= (int)it->second.size()) return -1;
  return it->second[k];
}

bool RuleFile::load(const std::string &p, std::string *err) {
  path = p;
  try {
    const Json t = load_json(p);
    known_keys(t, {"format", "name", "theory", "statement", "form", "lines", "rules", "implemented",
      "notes"}, p);
    if (str(*member(t, "format", p), p) != "rebar-transformation 1")
      throw Error(p + ": not of the format rebar-transformation 1");
    name = str(*member(t, "name", p), p);
    theory = str(*member(t, "theory", p), p);
    form = str(*member(t, "form", p), p);
    if (form != "decoration" && form != "materialized")
      throw Error(p + ": form '" + form + "' (decoration or materialized)");
    if (const Json *ls = t.get("lines"))
      for (const auto &l : *object(*ls, p + " lines")) {
        const std::string w = p + " line " + l.first;
        known_keys(l.second, {"definition", "zero_dimensional", "description"}, w);
        new_lines[l.first] = str(*member(l.second, "zero_dimensional", w), w);
      }
    for (const auto &r : *object(*member(t, "rules", p), p + " rules")) {
      const std::string w = p + " rule " + r.first;
      const Json &j = r.second;
      std::string kind = form == "decoration" ? "sum" : "choose";
      if (const Json *k = j.get("kind")) kind = str(*k, w);
      if (kind == "sum") {
        if (form != "decoration")
          throw Error(w + ": a rule of the kind sum in the materialized form");
        known_keys(j, {"kind", "subgraphs", "legs", "degree", "forests", "selfloops",
          "description"}, w);
        SumRule R;
        R.name = r.first;
        R.subgraphs = str(*member(j, "subgraphs", w), w);
        if (R.subgraphs != "none" && R.subgraphs != "1PI" && R.subgraphs != "sunsets")
          throw Error(w + ": subgraphs '" + R.subgraphs + "' (none, 1PI or sunsets)");
        if (R.subgraphs != "none") {
          for (const auto &x : *array(*member(j, "legs", w), w)) R.legs.push_back(integer(x, w));
          for (const auto &d : *object(*member(j, "degree", w), w)) {
            std::vector<int> ord;
            for (const auto &x : *array(d.second, w)) ord.push_back(integer(x, w));
            R.degree[atoi(d.first.c_str())] = ord;
          }
          for (const int l : R.legs)
            if (!R.degree.count(l))
              throw Error(w + ": no degree for " + std::to_string(l) + " legs");
          const std::string f = str(*member(j, "forests", w), w);
          if (f == "nested-or-vertex-disjoint") R.vertex_disjoint = true;
          else if (f == "nested-or-line-disjoint") R.vertex_disjoint = false;
          else throw Error(w + ": forests '" + f + "'");
        }
        if (const Json *s = j.get("selfloops")) {
          if (str(*s, w) != "vanish") throw Error(w + ": selfloops '" + s->s + "' (vanish)");
          R.selfloops_vanish = true;
        }
        if (const Json *d = j.get("description")) R.description = str(*d, w);
        sums[r.first] = R;
      } else if (kind == "choose") {
        if (form != "materialized")
          throw Error(w + ": a rule of the kind choose in the decoration form");
        known_keys(j, {"kind", "pattern", "replacement", "compatibility", "strategies",
          "side_condition", "description"}, w);
        ChooseRule C;
        C.name = r.first;
        const Json &pt = *member(j, "pattern", w);
        known_keys(pt, {"cycle", "colour"}, w + " pattern");
        C.pattern_cycle = integer(*member(pt, "cycle", w), w);
        C.pattern_colour = str(*member(pt, "colour", w), w);
        const Json &rp = *member(j, "replacement", w);
        known_keys(rp, {"line"}, w + " replacement");
        C.line = str(*member(rp, "line", w), w);
        if (!new_lines.count(C.line)) throw Error(w + ": the line " + C.line + " is not defined");
        C.zero_dim = new_lines[C.line];
        C.compatibility = str(*member(j, "compatibility", w), w);
        if (C.compatibility != "no-common-line" && C.compatibility != "no-common-vertex")
          throw Error(w + ": compatibility '" + C.compatibility + "'");
        for (const auto &s : *array(*member(j, "strategies", w), w))
          C.strategies.push_back(str(s, w));
        if (const Json *sc = j.get("side_condition")) {
          known_keys(*sc, {"rules", "rule", "statement"}, w + " side_condition");
          C.side_file = str(*member(*sc, "rules", w), w);
          C.side_rule = str(*member(*sc, "rule", w), w);
        }
        if (const Json *d = j.get("description")) C.description = str(*d, w);
        chooses[r.first] = C;
      } else throw Error(w + ": kind '" + kind + "' (sum or choose; collect is not implemented)");
    }
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  return true;
}

bool KindsFile::load(const std::string &p, std::string *err) {
  path = p;
  try {
    const Json t = load_json(p);
    known_keys(t, {"format", "name", "theory", "transformation", "statement", "accepts", "dots",
      "power", "prefactor", "kinds", "implemented"}, p);
    if (str(*member(t, "format", p), p) != "rebar-integrator 1")
      throw Error(p + ": not of the format rebar-integrator 1");
    name = str(*member(t, "name", p), p);
    theory = str(*member(t, "theory", p), p);
    transformation = str(*member(t, "transformation", p), p);
    power = str(*member(t, "power", p), p);
    prefactor = str(*member(t, "prefactor", p), p);
    for (const auto &r : *array(*member(*member(t, "accepts", p), "rules", p), p))
      accepts.push_back(str(r, p));
    for (const auto &k : *object(*member(t, "kinds", p), p + " kinds")) {
      const std::string w = p + " kind " + k.first;
      known_keys(k.second, {"legs", "dots", "derivative", "rule", "min_loops", "max_loops",
        "description"}, w);
      Kind K;
      K.name = k.first;
      K.legs = integer(*member(k.second, "legs", w), w);
      K.dots = integer(*member(k.second, "dots", w), w);
      K.derivative = boolean(*member(k.second, "derivative", w), w);
      K.rule = str(*member(k.second, "rule", w), w);
      if (const Json *x = k.second.get("min_loops")) K.min_loops = integer(*x, w);
      if (const Json *x = k.second.get("max_loops")) K.max_loops = integer(*x, w);
      if (const Json *x = k.second.get("description")) K.description = str(*x, w);
      if (std::find(accepts.begin(), accepts.end(), K.rule) == accepts.end())
        throw Error(w + ": the rule " + K.rule + " is not one the integrator accepts");
      kinds[k.first] = K;
    }
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  return true;
}

namespace {
// The recursive descent of eval_formula.
struct Formula {
  const std::string &s;
  const std::map<std::string, long double> &vars;
  size_t i = 0;
  char peek() {
    while (i < s.size() && isspace((unsigned char)s[i])) ++i;
    return i < s.size() ? s[i] : 0;
  }
  [[noreturn]] void fail(const std::string &what) {
    throw Error("formula '" + s + "': " + what + " at " + std::to_string(i));
  }
  long double expr() {
    long double v = term();
    for (char c = peek(); c == '+' || c == '-'; c = peek()) {
      ++i;
      const long double t = term();
      v = c == '+' ? v + t : v - t;
    }
    return v;
  }
  long double term() {
    long double v = unary();
    for (char c = peek(); c; c = peek())
      if (c == '*' || c == '/') {
        ++i;
        const long double t = unary();
        v = c == '*' ? v * t : v / t;
      } else if (isalnum((unsigned char)c) || c == '(' || c == '.') v *= unary();
      else break;
    return v;
  }
  long double unary() {
    const char c = peek();
    if (c == '-') { ++i; return -unary(); }
    if (c == '+') { ++i; return unary(); }
    const long double b = atom();
    if (peek() == '^') {
      ++i;
      return powl(b, unary());
    }
    return b;
  }
  long double atom() {
    const char c = peek();
    if (c == '(') {
      ++i;
      const long double v = expr();
      if (peek() != ')') fail("expected ')'");
      ++i;
      return v;
    }
    if (isdigit((unsigned char)c) || c == '.') {
      const size_t st = i;
      while (i < s.size() && (isdigit((unsigned char)s[i]) || s[i] == '.')) ++i;
      return strtold(s.substr(st, i - st).c_str(), nullptr);
    }
    if (isalpha((unsigned char)c) || c == '_') {
      const size_t st = i;
      while (i < s.size() && (isalnum((unsigned char)s[i]) || s[i] == '_')) ++i;
      const std::string id = s.substr(st, i - st);
      if (id == "Gamma") {
        if (peek() != '(') fail("Gamma without '('");
        return tgammal(atom());
      }
      if (id == "pi") return 3.141592653589793238462643383279502884L;
      const auto it = vars.find(id);
      if (it == vars.end()) fail("unknown name '" + id + "'");
      return it->second;
    }
    fail("unexpected character");
  }
};
} // namespace

bool eval_formula(const std::string &f, const std::map<std::string, long double> &vars,
    long double *out, std::string *err) {
  try {
    Formula F{f, vars};
    *out = F.expr();
    if (F.peek()) F.fail("trailing text");
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  return true;
}

uint32_t vertex_mask(const TGraph &G, uint32_t S) {
  uint32_t m = 0;
  for (uint32_t T = S; T; T &= T - 1) {
    const int e = __builtin_ctz(T);
    m |= (1u << G.eu[e]) | (1u << G.ev[e]);
  }
  return m;
}

bool connected(const TGraph &G, uint32_t S) {
  if (!S) return false;
  const uint32_t all = vertex_mask(G, S);
  uint32_t reach = 1u << G.eu[__builtin_ctz(S)];
  for (bool grew = true; grew;) {
    grew = false;
    for (uint32_t T = S; T; T &= T - 1) {
      const int e = __builtin_ctz(T);
      const uint32_t m = (1u << G.eu[e]) | (1u << G.ev[e]);
      if ((m & reach) && (m & ~reach)) { reach |= m; grew = true; }
    }
  }
  return reach == all;
}

bool bridgeless(const TGraph &G, uint32_t S) {
  // Tarjan's low-link on the multigraph of S: a line other than a self-loop is a bridge if the
  // subtree below it reaches no vertex above it through another line.
  int disc[32], low[32], nadj[32], adj[32][64], via[32][64];
  for (int v = 0; v < G.V; ++v) { disc[v] = 0; nadj[v] = 0; }
  for (uint32_t T = S; T; T &= T - 1) {
    const int e = __builtin_ctz(T), a = G.eu[e], b = G.ev[e];
    if (a == b) continue;
    adj[a][nadj[a]] = b; via[a][nadj[a]++] = e;
    adj[b][nadj[b]] = a; via[b][nadj[b]++] = e;
  }
  int timer = 0;
  bool ok = true;
  std::function<void(int, int)> dfs = [&](int u, int pe) {
    disc[u] = low[u] = ++timer;
    for (int k = 0; k < nadj[u] && ok; ++k) {
      const int w = adj[u][k], e = via[u][k];
      if (e == pe) continue;
      if (!disc[w]) {
        dfs(w, e);
        low[u] = std::min(low[u], low[w]);
        if (low[w] > disc[u]) ok = false;
      } else low[u] = std::min(low[u], disc[w]);
    }
  };
  const uint32_t vm = vertex_mask(G, S);
  for (uint32_t T = vm; T && ok; T &= T - 1)
    if (!disc[__builtin_ctz(T)]) dfs(__builtin_ctz(T), -1);
  return ok;
}

int legs_of(const TGraph &G, uint32_t S) {
  const uint32_t vm = vertex_mask(G, S);
  int n = 0;
  for (int v = 0; v < G.V; ++v)
    if ((vm >> v) & 1u) n += G.ext[v];
  for (int e = 0; e < G.l(); ++e)
    if (!((S >> e) & 1u)) n += (int)((vm >> G.eu[e]) & 1u) + (int)((vm >> G.ev[e]) & 1u);
  return n;
}

bool has_selfloop(const TGraph &G) {
  for (int e = 0; e < G.l(); ++e)
    if (G.eu[e] == G.ev[e]) return true;
  return false;
}

// The ends of the legs of a part, by vertex, as many times as it has legs there.
static void leg_ends(const TGraph &G, TPart &P) {
  std::vector<int> t;
  for (int v = 0; v < G.V; ++v) {
    if (!((P.Vm >> v) & 1u)) continue;
    int d = G.ext[v];
    for (int e = 0; e < G.l(); ++e)
      if (!((P.S >> e) & 1u)) d += (G.eu[e] == v) + (G.ev[e] == v);
    for (int k = 0; k < d; ++k) t.push_back(v);
  }
  if (t.size() == 2) { P.a = t[0]; P.b = t[1]; }
}

bool find_parts(const TGraph &G, const SumRule &R, std::vector<TPart> &out, std::string *err) {
  out.clear();
  const int l = G.l();
  if (R.subgraphs == "none") return true;
  if (G.V > 30) { *err = "more than 30 vertices"; return false; }
  auto add = [&](uint32_t S) {
    TPart P;
    P.S = S;
    P.Vm = vertex_mask(G, S);
    P.legs = legs_of(G, S);
    leg_ends(G, P);
    out.push_back(P);
  };
  if (R.subgraphs == "sunsets") {
    for (int u = 0; u < G.V; ++u)
      for (int v = u + 1; v < G.V; ++v) {
        uint32_t S = 0;
        for (int e = 0; e < l; ++e)
          if ((G.eu[e] == u && G.ev[e] == v) || (G.eu[e] == v && G.ev[e] == u)) S |= 1u << e;
        if (__builtin_popcount(S) != 3 || S == G.full()) continue;
        const int lg = legs_of(G, S);
        if (std::find(R.legs.begin(), R.legs.end(), lg) != R.legs.end()) add(S);
      }
  } else {
    // 1PI: every set of vertices W whose induced lines I(W) are connected and touch all of W; a
    // subset S of I(W) with the vertices W has D(W) - 2|S| legs (D the degrees, legs included), so
    // that for every number of legs of the rule the lines to drop from I(W) are known in number.
    std::vector<int> deg(G.V, 0);
    for (int v = 0; v < G.V; ++v) deg[v] = G.ext[v];
    for (int e = 0; e < l; ++e) { ++deg[G.eu[e]]; ++deg[G.ev[e]]; }
    const int maxlegs = *std::max_element(R.legs.begin(), R.legs.end());
    for (uint32_t W = 1; W < (1u << G.V); ++W) {
      int D = 0;
      for (uint32_t T = W; T; T &= T - 1) D += deg[__builtin_ctz(T)];
      uint32_t I = 0;
      for (int e = 0; e < l; ++e)
        if (((W >> G.eu[e]) & 1u) && ((W >> G.ev[e]) & 1u)) I |= 1u << e;
      const int nI = __builtin_popcount(I), legs0 = D - 2 * nI;
      if (!I || legs0 > maxlegs || vertex_mask(G, I) != W || !connected(G, I)) continue;
      std::vector<int> idx;
      for (uint32_t T = I; T; T &= T - 1) idx.push_back(__builtin_ctz(T));
      for (const int lg : R.legs) {
        if (lg < legs0 || (lg - legs0) % 2) continue;
        const int k = (lg - legs0) / 2;
        if (k > nI) continue;
        // The subsets of k lines of I(W) to drop, as combinations of positions.
        std::vector<int> c(k);
        for (int a = 0; a < k; ++a) c[a] = a;
        for (;;) {
          uint32_t S = I;
          for (const int a : c) S &= ~(1u << idx[a]);
          if (S && S != G.full() && vertex_mask(G, S) == W && connected(G, S) && bridgeless(G, S))
            add(S);
          int a = k - 1;
          while (a >= 0 && c[a] == nI - k + a) --a;
          if (a < 0) break;
          ++c[a];
          for (int b = a + 1; b < k; ++b) c[b] = c[b - 1] + 1;
        }
      }
    }
  }
  std::sort(out.begin(), out.end(), [](const TPart &x, const TPart &y) {
    const int a = __builtin_popcount(x.S), b = __builtin_popcount(y.S);
    return a != b ? a < b : x.S < y.S;
  });
  return true;
}

void dot_configurations(int l, int n, std::vector<std::vector<int>> &cfg,
    std::vector<long> &mult) {
  cfg.clear();
  mult.clear();
  std::vector<int> cur;
  std::function<void(int)> rec = [&](int from) {
    if ((int)cur.size() == n) {
      long m = 1;
      for (int k = 2; k <= n; ++k) m *= k;
      for (size_t a = 0; a < cur.size();) {
        size_t b = a;
        while (b < cur.size() && cur[b] == cur[a]) ++b;
        for (size_t k = 2; k <= b - a; ++k) m /= (long)k;
        a = b;
      }
      cfg.push_back(cur);
      mult.push_back(m);
      return;
    }
    for (int e = from; e < l; ++e) {
      cur.push_back(e);
      rec(e);
      cur.pop_back();
    }
  };
  rec(0);
}

static uint32_t compress(uint32_t x, uint32_t within) {
  uint32_t r = 0;
  int k = 0;
  for (uint32_t T = within; T; T &= T - 1, ++k)
    if (x & (T & (~T + 1))) r |= 1u << k;
  return r;
}

Forests::Forests(const TGraph &G, const std::vector<TPart> &parts, const SumRule &R) : G_(G),
    parts_(parts), R_(R), np_((int)parts.size()) {
  if (!R_.vertex_disjoint) return;
  for (int x = 0; x <= np_; ++x) {
    const uint32_t S = x < np_ ? parts_[x].S : G_.full();
    const uint32_t Vm = x < np_ ? parts_[x].Vm : (G_.V >= 32 ? ~0u : (1u << G_.V) - 1);
    cn_.push_back(__builtin_popcount(Vm));
    by_low_.emplace_back(cn_.back());
    for (int q = 0; q < np_; ++q) {
      if (q == x || (parts_[q].S & ~S) || parts_[q].S == S) continue;
      const uint32_t cm = compress(parts_[q].Vm, Vm);
      by_low_.back()[__builtin_ctz(cm)].push_back(Inner{q, cm});
    }
  }
}

void Forests::orders(const std::vector<int> &dots, std::vector<int> &out) const {
  out.assign(np_, -1);
  for (int q = 0; q < np_; ++q) {
    int k = 0;
    for (const int d : dots) k += (int)((parts_[q].S >> d) & 1u);
    out[q] = R_.order(parts_[q].legs, k);
  }
}

uint64_t Forests::inside_code(int x, const std::vector<int> &dots) const {
  const uint32_t S = x < np_ ? parts_[x].S : G_.full();
  uint64_t c = 0;
  for (const int d : dots)
    if ((S >> d) & 1u) c = (c << 8) | (uint64_t)(d + 1);
  return ((uint64_t)x << 40) | c;
}

// The number of forests inside the container x for the dots inside it (code: x and those dots, the
// key of the memo).
uint64_t Forests::value(int x, uint64_t code) {
  const auto it = memo_.find(code);
  if (it != memo_.end()) return it->second;
  const int m = cn_[x];
  // The weights of the parts inside x: the number of forests inside each, 0 if it is not a part
  // for these dots.
  std::vector<std::vector<uint64_t>> w(m);
  for (int v = 0; v < m; ++v)
    for (const Inner &in : by_low_[x][v]) {
      int k = 0;
      for (const int d : cur_dots_) k += (int)((parts_[in.q].S >> d) & 1u);
      w[v].push_back(R_.order(parts_[in.q].legs, k) >= 0 ? value(in.q, inside_code(in.q,
        cur_dots_)) : 0);
    }
  // g(U): the weighted sets of pairwise vertex-disjoint parts within the vertices U.
  std::vector<uint64_t> g((size_t)1 << m);
  g[0] = 1;
  for (uint32_t U = 1; U < (1u << m); ++U) {
    const int v = __builtin_ctz(U);
    uint64_t s = g[U & ~(1u << v)];
    const auto &L = by_low_[x][v];
    for (size_t k = 0; k < L.size(); ++k) {
      if (!w[v][k] || (L[k].cm & ~U)) continue;
      uint64_t t;
      if (__builtin_mul_overflow(w[v][k], g[U & ~L[k].cm], &t) || __builtin_add_overflow(s, t, &s))
        throw Error("more than 2^64 forests");
    }
    g[U] = s;
  }
  const uint64_t r = g[(1u << m) - 1];
  memo_[code] = r;
  return r;
}

uint64_t Forests::count(const std::vector<int> &dots) {
  if (!R_.vertex_disjoint) return count_walk(dots);
  if (dots.size() > 5) throw Error("more than five dots");
  cur_dots_ = dots;
  return value(np_, inside_code(np_, dots));
}

void Forests::active(const std::vector<int> &dots, std::vector<int> &idx) const {
  std::vector<int> ord;
  orders(dots, ord);
  idx.clear();
  for (int q = 0; q < np_; ++q)
    if (ord[q] >= 0) idx.push_back(q);
}

namespace {
// The compatible sets of the active parts, walked in lexicographic order: comp[i] holds the active
// parts after i compatible with it.
struct Walk {
  int n = 0, words = 0;
  std::vector<uint64_t> comp;
  void build(const std::vector<TPart> &parts, const std::vector<int> &idx, bool vdisj) {
    n = (int)idx.size();
    words = (n + 63) / 64;
    comp.assign((size_t)n * words, 0);
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j) {
        const TPart &a = parts[idx[i]], &b = parts[idx[j]];
        const bool ok = !(a.S & ~b.S) || !(b.S & ~a.S)
          || (vdisj ? !(a.Vm & b.Vm) : !(a.S & b.S));
        if (ok) comp[(size_t)i * words + j / 64] |= 1ull << (j % 64);
      }
  }
  // Every compatible set that extends path with parts of cand, path itself first.
  template <class F> void walk(std::vector<uint64_t> &cand, std::vector<int> &path, F &f) {
    f(path);
    std::vector<uint64_t> nx(words);
    for (int wd = 0; wd < words; ++wd)
      for (uint64_t T = cand[wd]; T; T &= T - 1) {
        const int j = wd * 64 + __builtin_ctzll(T);
        for (int k = 0; k < words; ++k) nx[k] = cand[k] & comp[(size_t)j * words + k];
        path.push_back(j);
        walk(nx, path, f);
        path.pop_back();
      }
  }
};
} // namespace

uint64_t Forests::count_walk(const std::vector<int> &dots) {
  std::vector<int> idx;
  active(dots, idx);
  Walk W;
  W.build(parts_, idx, R_.vertex_disjoint);
  std::vector<uint64_t> cand(W.words, 0);
  for (int j = 0; j < W.n; ++j) cand[j / 64] |= 1ull << (j % 64);
  uint64_t n = 0;
  std::vector<int> path;
  auto f = [&](const std::vector<int> &) { ++n; };
  W.walk(cand, path, f);
  return n;
}

void Forests::each(const std::vector<int> &dots,
    const std::function<void(const std::vector<int> &)> &f) {
  std::vector<int> idx;
  active(dots, idx);
  Walk W;
  W.build(parts_, idx, R_.vertex_disjoint);
  std::vector<uint64_t> cand(W.words, 0);
  for (int j = 0; j < W.n; ++j) cand[j / 64] |= 1ull << (j % 64);
  std::vector<int> path, out;
  auto g = [&](const std::vector<int> &p) {
    out.clear();
    for (const int j : p) out.push_back(idx[j]);
    f(out);
  };
  W.walk(cand, path, g);
}
} // namespace rebar

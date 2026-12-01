/*
    forge.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Implementation of forge.h, following theories/forge.py (VType,
    element_type, source_type, Topo, piece_valence_multisets, decorate,
    selected) statement by statement where the order of the operations
    matters.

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
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <functional>
#include <set>
#include <sys/wait.h>
#include "json.h"

namespace rebar {
// The rationals of a theory file: "p", "p/q", "d.ddd", with a sign (Python's Fraction of a string).
Rat parse_rat(const std::string &s0, const std::string &where) {
  std::string s = s0;
  s.erase(0, s.find_first_not_of(" \t"));
  s.erase(s.find_last_not_of(" \t") + 1);
  size_t k = 0;
  const bool neg = k < s.size() && s[k] == '-';
  if (k < s.size() && (s[k] == '-' || s[k] == '+')) ++k;
  i128 p = 0, q = 1;
  bool digits = false, slash = false, dot = false;
  i128 d = 0;
  for (; k < s.size(); ++k) {
    const char c = s[k];
    if (isdigit((unsigned char)c)) {
      digits = true;
      if (slash) d = add128(mul128(d, 10), c - '0');
      else {
        p = add128(mul128(p, 10), c - '0');
        if (dot) q = mul128(q, 10);
      }
    } else if (c == '/' && !slash && !dot && digits) {
      slash = true;
      digits = false;
    } else if (c == '.' && !slash && !dot) dot = true;
    else throw Error(where + ": " + s0 + " is not a rational");
  }
  if (!digits || (slash && d == 0)) throw Error(where + ": " + s0 + " is not a rational");
  return rat(neg ? -p : p, slash ? d : q);
}

// A polynomial in N, the list of [power, rational] of a theory file (absent: 1), as a Poly.
static Poly npoly(const Json *j, const std::string &where) {
  if (!j || j->kind == Json::NUL) return Poly::constant(rat(1));
  Poly out;
  std::set<int> seen;
  for (const auto &x : *array(*j, where)) {
    const auto &pk = *array(x, where);
    if (pk.size() != 2 || pk[0].kind != Json::NUM)
      throw Error(where + ": a [power, rational] pair");
    const int k = atoi(pk[0].s.c_str());
    if (k < 0 || !seen.insert(k).second) throw Error(where + ": bad or repeated power");
    Mono m;
    if (k) m.emplace_back(symbol_id("N"), k);
    add_term(out.t, m, parse_rat(*text(pk[1], where), where));
  }
  return out;
}

// The monomial of (symbol, exponent) pairs, by symbol id.
static Mono make_mono(std::vector<std::pair<int, int>> se) {
  std::sort(se.begin(), se.end());
  Mono m;
  for (const auto &x : se)
    if (x.second) m.emplace_back(x.first, x.second);
  return m;
}

int Theory::field_id(const std::string &f) const {
  const auto it = std::find(fields.begin(), fields.end(), f);
  return it == fields.end() ? -1 : (int)(it - fields.begin());
}

bool Theory::load(const std::string &path, std::string *err) {
  try {
    std::string src;
    if (!read_file(path, src)) throw Error("cannot read " + path);
    const Json d = json_parse(src);
    name = *text(*member(d, "theory", path), path);
    for (const auto &kv : *object(*member(d, "fields", path), path)) {
      const std::string where = path + " fields." + kv.first;
      fields.push_back(kv.first);
      lines.push_back(*text(*member(kv.second, "line", where), where));
      const Poly c = npoly(kv.second.get("components"), where);
      indexed.push_back(!(c == Poly::constant(rat(1))));
    }
    auto legs_of = [&](const Json &e, const std::string &where, size_t npts) {
      std::vector<std::pair<int, int>> out;
      if (const Json *l = e.get("legs"))
        for (const auto &x : *array(*l, where)) {
          const auto &fp = *array(x, where);
          const int f = fp.size() == 2 ? field_id(*text(fp[0], where)) : -1;
          const int p = fp.size() == 2 ? atoi(fp[1].s.c_str()) : -1;
          if (f < 0 || p < 0 || p >= (int)npts) throw Error(where + ": bad leg");
          out.emplace_back(f, p);
        }
      return out;
    };
    auto pairs_of = [&](const Json &e, const std::string &where) {
      std::vector<std::pair<int, int>> out;
      if (const Json *l = e.get("pairs"))
        for (const auto &x : *array(*l, where)) {
          const auto &ab = *array(x, where);
          if (ab.size() != 2) throw Error(where + ": bad pair");
          out.emplace_back(atoi(ab[0].s.c_str()), atoi(ab[1].s.c_str()));
        }
      return out;
    };
    auto points_of = [&](const Json &e, const std::string &where) {
      std::vector<std::string> out;
      if (const Json *p = e.get("points"))
        for (const auto &x : *array(*p, where)) out.push_back(*text(x, where));
      return out;
    };
    for (const auto &kv : *object(*member(d, "elements", path), path)) {
      const std::string where = path + " elements." + kv.first;
      Element e;
      e.id = kv.first;
      e.order = atoi(member(kv.second, "order", where)->s.c_str());
      e.points = points_of(kv.second, where);
      e.legs = legs_of(kv.second, where, e.points.size());
      e.pairs = pairs_of(kv.second, where);
      if (const Json *l = kv.second.get("links"))
        for (const auto &x : *array(*l, where)) {
          const auto &abc = *array(x, where);
          if (abc.size() != 3) throw Error(where + ": bad link");
          e.links.emplace_back(std::make_pair(atoi(abc[0].s.c_str()), atoi(abc[1].s.c_str())),
            *text(abc[2], where));
        }
      e.ti = truth(*member(kv.second, "translation_invariant", where));
      if (const Json *g = kv.second.get("generated_by"))
        if (g->kind == Json::STR) e.generated_by = g->s;
      // The factor: rational x sum_k N[k] N^k x prod monomial[s]^e.
      const Json *f = kv.second.get("factor");
      Rat r = rat(1);
      std::vector<std::pair<int, int>> mono;
      Poly nk = Poly::constant(rat(1));
      if (f) {
        if (const Json *x = f->get("rational")) r = parse_rat(*text(*x, where), where);
        nk = npoly(f->get("N"), where);
        if (const Json *m = f->get("monomial"))
          for (const auto &se : *object(*m, where))
            mono.emplace_back(symbol_id(se.first), atoi(se.second.s.c_str()));
      }
      for (const auto &x : nk.t) {
        std::vector<std::pair<int, int>> all = mono;
        for (const auto &se : x.first) all.push_back(se);
        add_term(e.factor.t, make_mono(all), r * x.second);
      }
      elements.push_back(e);
    }
    for (const auto &kv : *object(*member(d, "sources", path), path)) {
      const std::string where = path + " sources." + kv.first;
      Source s;
      s.points = points_of(kv.second, where);
      s.legs = legs_of(kv.second, where, s.points.size());
      s.pairs = pairs_of(kv.second, where);
      const Json *ix = kv.second.get("external_index");
      s.has_index = ix && ix->kind == Json::STR;
      if (s.has_index) s.index = ix->s;
      const Json *bl = kv.second.get("bilocal");
      s.bilocal = bl && bl->kind == Json::ARR;
      if (s.bilocal) {
        const auto &abc = *array(*bl, where);
        if (abc.size() != 3) throw Error(where + ": bad bilocal");
        for (int k = 0; k < 3; ++k) (k < 2 ? s.half[k] : s.link) = *text(abc[k], where);
      } else s.ti = truth(*member(kv.second, "translation_invariant", where));
      sources[kv.first] = s;
    }
    if (const Json *fs = d.get("functions"))
      for (const auto &kv : *object(*fs, path)) {
        const std::string where = path + " functions." + kv.first;
        Function f;
        for (const auto &x : *array(*member(kv.second, "sources", where), where)) {
          f.sources.push_back(*text(x, where));
          if (!sources.count(f.sources.back())) throw Error(where + ": unknown source " + x.s);
        }
        if (const Json *s = kv.second.get("selection")) f.selection = *text(*s, where);
        if (f.selection != "connected" && f.selection != "1PI")
          throw Error(where + ": selection " + f.selection);
        if (const Json *s = kv.second.get("selfloops")) f.selfloops = truth(*s);
        functions[kv.first] = f;
      }
    const Json &sf = *member(d, "symmetry_factor", path);
    if (*text(*member(sf, "convention", path), path) != "labelled-sources"
        || !truth(*member(sf, "sources_distinguishable", path)))
      throw Error(path + ": the symmetry-factor convention is not implemented");
    const Json &g = *member(d, "group", path);
    if (const Json *r = g.get("rule")) components = r->kind == Json::STR && r->s == "components";
    if (g.get("closed_loop")) closed = npoly(g.get("closed_loop"), path + " group.closed_loop");
    if (const Json *os = g.get("open_strand")) {
      same = parse_rat(*text(*member(*os, "same_external_index", path), path), path);
      different = parse_rat(*text(*member(*os, "different_external_indices", path), path), path);
    }
    if (const Json *ds = d.get("decorations"))
      for (const auto &kv : *object(*ds, path)) decorations.push_back(kv.first);
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  return true;
}

// The vertex type of an element or of a source (forge.py element_type, source_type), its
// arrangements still to be made.
static VType make_type(const std::string &name, int order, const Poly &poly,
    const std::vector<std::pair<int, int>> &legs, const std::vector<Label> &points,
    const std::vector<std::pair<int, int>> &pairs, const std::vector<int> &ext,
    const std::vector<std::pair<std::pair<int, int>, std::string>> &links, bool source, bool ti) {
  VType t;
  t.name = name;
  t.order = order;
  t.poly = poly;
  t.valence = (int)legs.size();
  t.source = source;
  t.ti = ti;
  t.constant = poly.t.size() == 1 && poly.t.begin()->first.empty();
  t.legs = legs;
  t.points = points;
  t.pairs = pairs;
  t.ext = ext;
  t.links = links;
  for (const auto &p : points)
    if (std::find(t.labels.begin(), t.labels.end(), p) == t.labels.end()) t.labels.push_back(p);
  for (const auto &l : links)
    if (std::find(t.colours.begin(), t.colours.end(), l.second) == t.colours.end())
      t.colours.push_back(l.second);
  return t;
}

void Forge::arrange(VType &t) {
  if (t.arr) return;
  if (!t.source && shared) {
    const auto it = shared->find(t.name);
    if (it != shared->end()) {
      t.arr = it->second;
      return;
    }
  }
  const int k = t.valence;
  std::vector<int> plab, lcol;
  for (const auto &p : t.points)
    plab.push_back((int)(std::find(t.labels.begin(), t.labels.end(), p) - t.labels.begin()));
  for (const auto &l : t.links)
    lcol.push_back(
      (int)(std::find(t.colours.begin(), t.colours.end(), l.second) - t.colours.begin()));
  // Keyed as forge.py keys them: the fields and points of the positions, the labels of the points,
  // the partners, the links.
  typedef std::tuple<std::vector<int>, std::vector<int>, std::vector<int>, std::vector<int>,
    std::vector<std::array<int, 3>>> Key;
  std::map<Key, long> res;
  std::vector<int> p(k), inv(k), pmap(t.points.size());
  for (int j = 0; j < k; ++j) p[j] = j;
  do {
    for (int j = 0; j < k; ++j) inv[p[j]] = j;
    std::fill(pmap.begin(), pmap.end(), -1);
    int np = 0;
    std::vector<int> pts, fld, legpt, onp(k, -1);
    for (int j = 0; j < k; ++j) {
      const int pt = t.legs[p[j]].second;
      if (pmap[pt] < 0) {
        pmap[pt] = np++;
        pts.push_back(plab[pt]);
      }
      legpt.push_back(pmap[pt]);
      fld.push_back(t.legs[p[j]].first);
    }
    for (size_t pt = 0; pt < t.points.size(); ++pt)
      if (pmap[pt] < 0) {
        pmap[pt] = np++;
        pts.push_back(plab[pt]);
      }
    for (const auto &pr : t.pairs) {
      onp[inv[pr.first]] = inv[pr.second];
      onp[inv[pr.second]] = inv[pr.first];
    }
    for (int l = 0; l < k; ++l)
      if (t.ext[l] >= 0) onp[inv[l]] = -2 - t.ext[l];
    std::vector<std::array<int, 3>> lk;
    for (size_t l = 0; l < t.links.size(); ++l) {
      const int a = pmap[t.links[l].first.first], b = pmap[t.links[l].first.second];
      lk.push_back({std::min(a, b), std::max(a, b), lcol[l]});
    }
    std::sort(lk.begin(), lk.end());
    ++res[Key(fld, legpt, pts, onp, lk)];
  } while (std::next_permutation(p.begin(), p.end()));
  t.arr = std::make_shared<std::vector<VType::Arrangement>>();
  for (const auto &x : res) {
    VType::Arrangement a;
    a.field = std::get<0>(x.first);
    a.point = std::get<1>(x.first);
    a.label = std::get<2>(x.first);
    a.partner = std::get<3>(x.first);
    a.links = std::get<4>(x.first);
    a.count = x.second;
    t.arr->push_back(a);
  }
  if (!t.source && shared) (*shared)[t.name] = t.arr;
}

bool Forge::setup(const Theory &th, const std::vector<std::array<std::string, 3>> &sources,
    const std::vector<std::array<std::string, 3>> &bilocal, bool rule,
    const std::string &ti_decoration, const std::string &mutate, std::string *err) {
  try {
    rule_ = rule;
    ti_decoration_ = ti_decoration;
    bilocal_ = bilocal;
    if (!ti_decoration.empty()
        && std::find(th.decorations.begin(), th.decorations.end(), ti_decoration)
          == th.decorations.end())
      throw Error("the theory declares no decoration " + ti_decoration);
    if (rule && !th.components) throw Error("the group rule of the theory is not 'components'");
    // The element whose factor is multiplied by 101/100.
    std::string mut = mutate;
    if (mut.size() > 1 && mut[0] == 'P' && std::all_of(mut.begin() + 1, mut.end(), ::isdigit)) {
      const int k = atoi(mut.c_str() + 1);
      mut.clear();
      for (const auto &e : th.elements)
        if (e.generated_by == "logdet" && e.order == k) {
          mut = e.id;
          break;
        }
      if (mut.empty()) throw Error("no Jacobian element of order " + mutate.substr(1));
    }
    if (!mut.empty()
        && std::none_of(th.elements.begin(), th.elements.end(),
          [&](const Theory::Element &e) { return e.id == mut; }))
      throw Error("no element " + mut + " in the theory");
    std::vector<std::string> indices;
    auto index_id = [&](const std::string &l) {
      const auto it = std::find(indices.begin(), indices.end(), l);
      if (it != indices.end()) return (int)(it - indices.begin());
      indices.push_back(l);
      return (int)indices.size() - 1;
    };
    for (const auto &e : th.elements) {
      std::vector<Label> pts;
      for (const auto &c : e.points) pts.emplace_back(c, Attrs());
      const Poly f = e.id == mut ? e.factor * Poly::constant(rat(101, 100)) : e.factor;
      types_.push_back(make_type(e.id, e.order, f, e.legs, pts, e.pairs,
        std::vector<int>(e.legs.size(), -1), e.links, false, e.ti));
    }
    // The sources: one type per instance (its name, the source of the theory, its external index).
    for (const auto &s : sources) {
      const auto it = std::find(source_names_.begin(), source_names_.end(), s[0]);
      if (it != source_names_.end()) {
        ++source_need_[it - source_names_.begin()];
        continue;
      }
      const auto st = th.sources.find(s[1]);
      if (st == th.sources.end()) throw Error("no source " + s[1] + " in the theory");
      const Theory::Source &src = st->second;
      Attrs at;
      std::vector<int> ext(src.legs.size(), -1);
      if (!s[2].empty()) {
        at.emplace_back("ext", s[2]);
        std::fill(ext.begin(), ext.end(), index_id(s[2]));
      }
      std::vector<Label> pts;
      for (const auto &c : src.points) pts.emplace_back(c, at);
      types_.push_back(make_type(s[0], 0, Poly::constant(rat(1)), src.legs, pts, src.pairs, ext, {},
        true, src.ti));
      source_names_.push_back(s[0]);
      source_need_.push_back(1);
    }
    // The vocabulary: every point label and every edge colour that a graph can carry.
    for (const auto &t : types_) {
      for (const auto &l : t.labels) voc_.add_label(l);
      for (const auto &c : t.colours) voc_.add_colour(c);
    }
    for (const auto &l : th.lines) voc_.add_colour(l);
    for (const auto &b : bilocal) voc_.add_colour(b[2]);
    voc_.freeze();
    for (auto &t : types_) {
      for (const auto &l : t.labels) t.label_ids.push_back(voc_.label_id(l));
      for (const auto &c : t.colours) t.colour_ids.push_back(voc_.colour_id(c));
    }
    for (const auto &l : th.lines) line_colour_.push_back(voc_.colour_id(l));
    for (const auto &b : bilocal) {
      std::array<int, 3> x = {-1, -1, voc_.colour_id(b[2])};
      for (int k = 0; k < 2; ++k)
        for (size_t t = 0; t < types_.size(); ++t)
          if (types_[t].source && types_[t].name == b[k]) x[k] = (int)t;
      if (x[0] < 0 || x[1] < 0) throw Error("a bilocal link between unknown sources");
      bilocal_ids_.push_back(x);
    }
    indexed_.assign(th.fields.size(), 0);
    if (rule) {
      indexed_ = th.indexed;
      closed_ = th.closed;
      same_ = th.same;
      different_ = th.different;
    }
    closed_pow_.assign(1, Poly::constant(rat(1)));
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  return true;
}

// The topology of a multigraph given by its adjacency (multiplicities, self-loops on the diagonal):
// the lines in the order of forge.py Topo, the half-edges, |Aut| over the half-edges.
static bool build_topo(const std::vector<std::vector<int>> &adj, Topo &t, std::string *err) {
  const int V = (int)adj.size();
  t.V = V;
  t.lines.clear();
  t.he_vertex.clear();
  t.valence.clear();
  i128 f = 1;
  for (int a = 0; a < V; ++a)
    for (int b = a; b < V; ++b) {
      const int m = adj[a][b];
      if (m > 4) { *err = "line-set code " + std::to_string(m); return false; }
      for (int r = 0; r < m; ++r) t.lines.emplace_back(a, b);
      for (int r = 2; r <= m; ++r) f *= r;
      if (a == b) f <<= m;
    }
  t.hes.assign(V, {});
  for (size_t e = 0; e < t.lines.size(); ++e) {
    t.hes[t.lines[e].first].push_back(2 * (int)e);
    t.hes[t.lines[e].second].push_back(2 * (int)e + 1);
    t.he_vertex.push_back(t.lines[e].first);
    t.he_vertex.push_back(t.lines[e].second);
  }
  for (int v = 0; v < V; ++v) t.valence.push_back((int)t.hes[v].size());
  // The vertex automorphisms of the bare multigraph (canon.py aut_count), times the permutations
  // of parallel lines and of the self-loops with their flips.
  CGraph g;
  g.label.assign(V, 0);
  for (const auto &l : t.lines) g.edges.push_back({l.first, l.second, 0});
  std::vector<int> key;
  t.aut = rat(mul128(canonical(g, &key), f));
  return true;
}

// GAU strings (graphs/tools/gaugraph.py parse): 'V(<colours>[self-loops]upper triangle)', every
// list run-length coded ('.k' k zeros, 'v^k' k times v); a negative colour -k is a vertex with k
// legs (graphs/bin/topologies), kept in colours.
bool parse_topo(const std::string &gau, Topo &t, std::string *err) {
  size_t i = 0;
  auto skip = [&]() {
    while (i < gau.size() && isspace((unsigned char)gau[i])) ++i;
  };
  auto integer = [&](int *x) {
    skip();
    size_t j = i + (i < gau.size() && gau[i] == '-');
    const size_t d = j;
    while (j < gau.size() && isdigit((unsigned char)gau[j])) ++j;
    if (j == d) return false;
    *x = atoi(gau.substr(i, j - i).c_str());
    i = j;
    return true;
  };
  auto runs = [&](char close, std::vector<int> &out) {
    for (;;) {
      skip();
      if (i >= gau.size()) return false;
      const char c = gau[i];
      if (c == close) {
        ++i;
        return true;
      }
      int v, n = 1;
      if (c == '.') {
        ++i;
        if (!integer(&n)) return false;
        out.insert(out.end(), n, 0);
        continue;
      }
      if (c == 'a') return false;
      if (!integer(&v) || v == 0) return false;
      skip();
      if (i < gau.size() && gau[i] == '^') {
        ++i;
        if (!integer(&n)) return false;
      }
      out.insert(out.end(), n, v);
    }
  };
  t = Topo();
  int V;
  if (!integer(&V) || V <= 0) { *err = "bad vertex count in " + gau; return false; }
  while (i < gau.size() && gau[i] != '(') ++i;
  if (i++ >= gau.size()) { *err = "no '(' in " + gau; return false; }
  std::vector<int> diag(V, 0), tri;
  skip();
  if (i < gau.size() && gau[i] == '<') {
    ++i;
    if (!runs('>', t.colours) || (int)t.colours.size() != V) {
      *err = "bad colours in " + gau;
      return false;
    }
  }
  skip();
  if (i < gau.size() && gau[i] == '[') {
    ++i;
    diag.clear();
    if (!runs(']', diag) || (int)diag.size() != V) {
      *err = "bad self-loops in " + gau;
      return false;
    }
  }
  if (!runs(')', tri) || (int)tri.size() != V * (V - 1) / 2) {
    *err = "bad upper triangle in " + gau;
    return false;
  }
  std::vector<std::vector<int>> adj(V, std::vector<int>(V, 0));
  for (int a = 0, k = 0; a < V; ++a) {
    adj[a][a] = diag[a];
    for (int b = a + 1; b < V; ++b, ++k) adj[a][b] = adj[b][a] = tri[k];
  }
  if (!build_topo(adj, t, err)) {
    *err += " in " + gau;
    return false;
  }
  return true;
}

// The topology with one more vertex, of valence 1, on every leg: legs[v] at vertex v.
static bool attach_legs(Topo &t, const std::vector<int> &legs, std::string *err) {
  const int V = t.V;
  int E = 0;
  for (const int l : legs) E += l;
  std::vector<std::vector<int>> adj(V + E, std::vector<int>(V + E, 0));
  for (const auto &l : t.lines) {
    ++adj[l.first][l.second];
    if (l.first != l.second) ++adj[l.second][l.first];
  }
  for (int v = 0, k = V; v < V; ++v)
    for (int r = 0; r < legs[v]; ++r, ++k) adj[v][k] = adj[k][v] = 1;
  const std::vector<int> colours = t.colours;
  if (!build_topo(adj, t, err)) return false;
  t.colours = colours;
  return true;
}

std::map<std::string, std::vector<std::string>> Forge::topo_cache_;

size_t Forge::KeyHash::operator()(const std::vector<int> &k) const {
  uint64_t h = 0x9E3779B97F4A7C15ull;
  for (const int x : k) {
    h ^= (uint64_t)(uint32_t)x + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2);
    h *= 0xBF58476D1CE4E5B9ull;
  }
  return (size_t)(h ^ (h >> 31));
}

bool Forge::topologies_of(const std::vector<int> &vals, const std::string &flags,
    const std::function<void(const std::string &)> &each, std::string *err) {
  std::string key = flags + " ";
  for (size_t k = 0; k < vals.size(); ++k) key += (k ? "," : "") + std::to_string(vals[k]);
  const auto it = topo_cache_.find(key);
  if (it != topo_cache_.end()) {
    for (const auto &s : it->second) each(s);
    return true;
  }
  // Its standard error goes with the output: the GAU strings are the lines that start with a digit.
  const std::string cmd = "'" + topologies_bin + "' " + key + " 2>&1";
  FILE *p = popen(cmd.c_str(), "r");
  if (!p) { *err = "cannot run " + topologies_bin; return false; }
  std::string line, msg;
  std::vector<std::string> kept;
  int c;
  try {
    while ((c = fgetc(p)) != EOF)
      if (c != '\n') line += (char)c;
      else {
        line.erase(0, line.find_first_not_of(" \t"));
        line.erase(line.find_last_not_of(" \t\r") + 1);
        if (!line.empty() && isdigit((unsigned char)line[0])) {
          each(line);
          if (cache_topologies) kept.push_back(line);
        } else msg += line + "\n";
        line.clear();
      }
  } catch (...) {
    pclose(p);
    throw;
  }
  if (pclose(p) != 0) {
    *err = "topologies " + key + ": " + msg;
    return false;
  }
  if (cache_topologies) topo_cache_[key] = kept;
  return true;
}

// The valence lists (internal and sources) that can carry a connected graph of this order
// (forge.py piece_valence_multisets).
static std::vector<std::vector<int>> valence_lists(const std::vector<VType> &types,
    const std::vector<int> &srcval, int order, int maxpoints) {
  std::set<std::pair<int, int>> cs;
  for (const auto &t : types)
    if (!t.source && t.order <= order) cs.insert(std::make_pair(t.valence, t.order));
  const std::vector<std::pair<int, int>> classes(cs.begin(), cs.end());
  std::set<std::vector<int>> out;
  std::vector<int> chosen;
  std::function<void(size_t, int)> rec = [&](size_t i, int left) {
    if (left == 0) {
      std::vector<int> vals = chosen;
      vals.insert(vals.end(), srcval.begin(), srcval.end());
      int sum = 0;
      for (const int v : vals) sum += v;
      if (vals.empty() || sum % 2) return;
      if (sum / 2 < (int)vals.size() - 1 || (int)vals.size() > maxpoints) return;
      std::sort(vals.rbegin(), vals.rend());
      out.insert(vals);
      return;
    }
    if (i == classes.size()) return;
    const int v = classes[i].first, o = classes[i].second;
    const size_t n0 = chosen.size();
    for (int k = 0; k * o <= left; ++k) {
      rec(i + 1, left - k * o);
      chosen.push_back(v);
    }
    chosen.resize(n0);
  };
  rec(0, order);
  return std::vector<std::vector<int>>(out.begin(), out.end());
}

// The selection of a function on a bare topology whose vertices of valence 1 are its sources
// (forge.py selected).
static bool selected(const Topo &t, const Theory::Function &fn) {
  std::vector<char> src(t.V, 0);
  for (int v = 0; v < t.V; ++v) src[v] = t.valence[v] == 1;
  std::vector<std::pair<int, int>> ls;
  for (const auto &l : t.lines)
    if (!src[l.first] && !src[l.second]) ls.push_back(l);
  if (!fn.selfloops)
    for (const auto &l : ls)
      if (l.first == l.second) return false;
  if (fn.selection == "connected") return true;
  std::vector<int> inner;
  for (int v = 0; v < t.V; ++v)
    if (!src[v]) inner.push_back(v);
  auto connected = [&](long skip) {
    if (inner.empty()) return false;
    std::vector<int> par(t.V);
    for (int v = 0; v < t.V; ++v) par[v] = v;
    std::function<int(int)> find = [&](int x) { return par[x] == x ? x : par[x] = find(par[x]); };
    for (size_t k = 0; k < ls.size(); ++k)
      if ((long)k != skip) par[find(ls[k].first)] = find(ls[k].second);
    for (const int v : inner)
      if (find(v) != find(inner[0])) return false;
    return true;
  };
  if (!connected(-1)) return false;
  for (size_t k = 0; k < ls.size(); ++k)
    if (!connected((long)k)) return false;
  return true;
}

bool Forge::streamable() const {
  if (!bilocal_ids_.empty()) return false;
  for (const auto &t : types_)
    if (t.points.size() != 1 || !t.links.empty()) return false;
  return true;
}

void Forge::flush() {
  // The graphs of one bare topology: those with the same identifier summed, as result() does.
  std::map<std::string, Poly> out;
  const std::vector<std::string> none, dec(1, ti_decoration_);
  for (const auto &x : acc_) {
    if (x.second.zero()) continue;
    const bool ti = x.first.back() == 1;
    const std::vector<int> key(x.first.begin(), x.first.end() - 1);
    out[identifier_text(key, voc_, ti && !ti_decoration_.empty() ? dec : none)] += x.second;
  }
  acc_.clear();
  for (const auto &x : out) sink(x.first, x.second);
}

bool Forge::run(int order, int maxpoints, const Theory::Function *select, std::string *err) {
  try {
    std::vector<int> srcval;
    for (size_t s = 0; s < source_names_.size(); ++s)
      for (const auto &t : types_)
        if (t.source && t.name == source_names_[s])
          srcval.insert(srcval.end(), source_need_[s], t.valence);
    bool src1 = false, el1 = false;
    for (const auto &t : types_) {
      src1 = src1 || (t.source && t.valence == 1);
      el1 = el1 || (!t.source && t.valence == 1);
    }
    const bool dir = direct && select && select->selection == "1PI";
    if (dir && (el1 || std::any_of(srcval.begin(), srcval.end(), [](int v) { return v != 1; })))
      throw Error("the direct 1PI enumeration needs sources of one leg and no element of one");
    if (!topologies_from.empty() && !dir)
      throw Error("a stored list of topologies needs the direct 1PI enumeration");
    const bool stream = sink && streamable();
    const int E = (int)srcval.size();
    // The valence lists of the order; only the internal valences in the direct enumeration, where
    // the legs are colours of their vertices.
    const int maxv = dir ? maxpoints + E : maxpoints;
    std::vector<std::vector<int>> lists;
    for (const auto &all : valence_lists(types_, srcval, order, maxv)) {
      lists.emplace_back();
      for (const int v : all)
        if (!dir || v != 1) lists.back().push_back(v);
    }
    // The graph of a GAU string: in the direct enumeration its legs (its negative colours, or the
    // valence of its vertices less their lines, valence 0 if not known) attached as sources; then
    // selected and decorated.
    auto each = [&](const std::string &s, int valence) {
      Topo t;
      std::string e;
      if (!parse_topo(s, t, &e)) throw Error(e);
      if (dir) {
        std::vector<int> legs(t.V, 0), inner(t.V);
        for (int v = 0; v < t.V; ++v) {
          if (!t.colours.empty()) legs[v] = t.colours[v] < 0 ? -t.colours[v] : 0;
          else if (valence > 0) legs[v] = valence - t.valence[v];
          else throw Error("legs not given in " + s);
          inner[v] = t.valence[v] + legs[v];
        }
        std::sort(inner.rbegin(), inner.rend());
        int nl = 0;
        for (const int l : legs) nl += l;
        if (nl != E || std::find(lists.begin(), lists.end(), inner) == lists.end())
          throw Error("a graph of another order: " + s);
        if (!attach_legs(t, legs, &e)) throw Error(e + " in " + s);
      }
      ++topologies;
      if (select) {
        if (!src1 && std::count(t.valence.begin(), t.valence.end(), 1)) return;
        if (!selected(t, *select)) return;
      }
      ++kept;
      decorate(t, order);
      if (stream) flush();
    };
    // The valence of every internal vertex when all the lists have one.
    auto uniform = [](const std::vector<int> &vals) {
      return !vals.empty() && std::count(vals.begin(), vals.end(), vals[0]) == (long)vals.size()
        ? vals[0] : 0;
    };
    if (!topologies_from.empty()) {
      int valence = lists.empty() ? 0 : uniform(lists[0]);
      for (const auto &l : lists)
        if (uniform(l) != valence) valence = 0;
      std::ifstream in(topologies_from);
      if (!in) throw Error("cannot read " + topologies_from);
      std::string line;
      while (std::getline(in, line)) {
        line.erase(0, line.find_first_not_of(" \t"));
        line.erase(line.find_last_not_of(" \t\r") + 1);
        if (!line.empty() && isdigit((unsigned char)line[0])) each(line, valence);
      }
      return true;
    }
    for (const auto &vals : lists) {
      int sum = 0;
      for (const int v : vals) sum += v;
      std::string flags;
      if (dir) {
        if ((int)vals.size() > 12) throw Error("more than 12 vertices for graphs/bin/topologies");
        flags = std::string("-i ") + (select->selfloops ? "-t " : "") + "-l "
          + std::to_string((sum - E) / 2 - (int)vals.size() + 1);
      } else flags = "-t -l " + std::to_string(sum / 2 - (int)vals.size() + 1);
      const int valence = uniform(vals);
      if (!topologies_of(vals, flags, [&](const std::string &s) { each(s, valence); }, err))
        return false;
    }
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  return true;
}

void Forge::decorate(const Topo &t, int order) {
  const int V = t.V, nhe = 2 * (int)t.lines.size(), ns = (int)source_names_.size();
  i128 srcfact = 1;
  for (const int c : source_need_)
    for (int r = 2; r <= c; ++r) srcfact = mul128(srcfact, r);
  // The vertex order: from the vertex of largest valence, breadth first, the neighbours in order.
  int start = 0;
  for (int v = 1; v < V; ++v)
    if (t.valence[v] > t.valence[start]) start = v;
  std::vector<std::set<int>> nbrs(V);
  for (const auto &l : t.lines) {
    nbrs[l.first].insert(l.second);
    nbrs[l.second].insert(l.first);
  }
  std::vector<int> vorder(1, start);
  std::vector<char> seen(V, 0);
  seen[start] = 1;
  for (size_t k = 0; k < vorder.size(); ++k)
    for (const int w : nbrs[vorder[k]])
      if (!seen[w]) {
        seen[w] = 1;
        vorder.push_back(w);
      }
  std::vector<int> source_of(types_.size(), -1);
  for (size_t ty = 0; ty < types_.size(); ++ty)
    if (types_[ty].source)
      source_of[ty] = (int)(std::find(source_names_.begin(), source_names_.end(), types_[ty].name)
        - source_names_.begin());
  // The options of every vertex: (type, arrangement).
  std::vector<std::vector<std::pair<int, int>>> opts(V);
  for (int i = 0; i < V; ++i)
    for (size_t ty = 0; ty < types_.size(); ++ty) {
      VType &tp = types_[ty];
      if (tp.valence != t.valence[vorder[i]] || tp.order > order) continue;
      arrange(tp);
      for (size_t a = 0; a < tp.arr->size(); ++a) opts[i].emplace_back((int)ty, (int)a);
    }
  std::vector<int> colour(nhe, -1), on(nhe), srccount(ns, 0), offset(V);
  std::vector<std::pair<int, int>> assign(V, std::make_pair(-1, -1));
  std::vector<char> visited(nhe);
  std::vector<int> pt(nhe);
  CGraph g;
  std::vector<int> key;
  auto leaf = [&]() {
    Rat coef = rat(srcfact) * rat(1, 1);
    coef = coef * Rat{t.aut.q, t.aut.p};
    Poly poly;
    bool has_poly = false, ti = true;
    g.label.clear();
    for (int v = 0; v < V; ++v) {
      const VType &tp = types_[assign[v].first];
      const VType::Arrangement &ar = (*tp.arr)[assign[v].second];
      offset[v] = (int)g.label.size();
      for (const int l : ar.label) g.label.push_back(tp.label_ids[l]);
      coef = coef * rat(ar.count);
      if (tp.constant) coef = coef * tp.poly.t.begin()->second;
      else if (!has_poly) {
        poly = tp.poly;
        has_poly = true;
      } else poly = poly * tp.poly;
      ti = ti && tp.ti;
      for (size_t j = 0; j < t.hes[v].size(); ++j) {
        const int op = ar.partner[j], he = t.hes[v][j];
        on[he] = op == -1 ? -1 : op <= -2 ? op : t.hes[v][op];
      }
    }
    // The index strands of the indexed fields: open between two external indices, or closed.
    int nloops = 0;
    if (rule_) {
      std::fill(visited.begin(), visited.end(), 0);
      for (int he = 0; he < nhe; ++he)
        if (indexed_[colour[he]] && on[he] <= -2 && !visited[he]) {
          const int lab = on[he];
          for (int cur = he;;) {
            const int m = cur ^ 1;
            visited[cur] = visited[m] = 1;
            const int nx = on[m];
            if (nx <= -2) {
              const Rat &f = nx == lab ? same_ : different_;
              if (f.p == 0) return;
              coef = coef * f;
              break;
            }
            if (nx < 0) throw Error("an index strand ends on a leg without a partner");
            cur = nx;
          }
        }
      for (int he = 0; he < nhe; ++he)
        if (indexed_[colour[he]] && !visited[he]) {
          for (int cur = he;;) {
            const int m = cur ^ 1;
            visited[cur] = visited[m] = 1;
            cur = on[m];
            if (cur < 0) throw Error("an index strand ends on a leg without a partner");
            if (cur == he) break;
          }
          ++nloops;
        }
    }
    Poly w = has_poly ? poly * Poly::constant(coef) : Poly::constant(coef);
    while ((int)closed_pow_.size() <= nloops) closed_pow_.push_back(closed_pow_.back() * closed_);
    if (nloops) w = w * closed_pow_[nloops];
    if (w.zero()) return;
    // The graph: points, links, lines, bilocal links.
    g.edges.clear();
    for (int v = 0; v < V; ++v) {
      const VType &tp = types_[assign[v].first];
      const VType::Arrangement &ar = (*tp.arr)[assign[v].second];
      for (size_t j = 0; j < t.hes[v].size(); ++j) pt[t.hes[v][j]] = offset[v] + ar.point[j];
      for (const auto &l : ar.links)
        g.edges.push_back({offset[v] + l[0], offset[v] + l[1], tp.colour_ids[l[2]]});
    }
    for (int e = 0; e < nhe / 2; ++e)
      g.edges.push_back({pt[2 * e], pt[2 * e + 1], line_colour_[colour[2 * e]]});
    for (const auto &b : bilocal_ids_) {
      std::vector<int> ps;
      for (int k = 0; k < 2; ++k)
        for (int v = 0; v < V; ++v)
          if (types_[assign[v].first].name == types_[b[k]].name) ps.push_back(offset[v]);
      g.edges.push_back({ps[0], ps[1], b[2]});
    }
    canonical(g, &key);
    key.push_back(ti ? 1 : 0);
    acc_[key] += w;
    ++decorations;
  };
  std::function<void(int, int)> rec = [&](int i, int used) {
    if (i == V) {
      if (used == order && srccount == source_need_) leaf();
      return;
    }
    const int v = vorder[i];
    for (const auto &o : opts[i]) {
      const VType &tp = types_[o.first];
      if (used + tp.order > order) continue;
      const int si = source_of[o.first];
      if (si >= 0 && srccount[si] >= source_need_[si]) continue;
      const VType::Arrangement &ar = (*tp.arr)[o.second];
      const auto &hes = t.hes[v];
      for (size_t j = 0; j < hes.size(); ++j) colour[hes[j]] = ar.field[j];
      bool ok = true;
      for (size_t j = 0; j < hes.size() && ok; ++j) {
        const int m = hes[j] ^ 1, w = t.he_vertex[m];
        if ((assign[w].first >= 0 || w == v) && colour[m] != colour[hes[j]]) ok = false;
      }
      if (ok) {
        assign[v] = o;
        if (si >= 0) ++srccount[si];
        rec(i + 1, used + tp.order);
        if (si >= 0) --srccount[si];
        assign[v] = std::make_pair(-1, -1);
      }
      for (const int he : hes) colour[he] = -1;
    }
  };
  rec(0, 0);
}

std::map<std::string, Poly> Forge::result() const {
  std::map<std::string, Poly> out;
  const std::vector<std::string> none, dec(1, ti_decoration_);
  for (const auto &x : acc_) {
    if (x.second.zero()) continue;
    const bool ti = x.first.back() == 1;
    const std::vector<int> key(x.first.begin(), x.first.end() - 1);
    out[identifier_text(key, voc_, ti && !ti_decoration_.empty() ? dec : none)] += x.second;
  }
  return out;
}

std::string coef_json(const Poly &p) {
  // forge.py coef_to_json: the monomials as sorted (symbol, exponent) lists, in their order.
  std::vector<std::pair<std::vector<std::pair<std::string, int>>, Rat>> ts;
  for (const auto &x : p.t) {
    std::vector<std::pair<std::string, int>> m;
    for (const auto &se : x.first) m.emplace_back(symbol_name(se.first), se.second);
    std::sort(m.begin(), m.end());
    ts.emplace_back(m, x.second);
  }
  std::sort(ts.begin(), ts.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
  std::string s = "[";
  for (size_t k = 0; k < ts.size(); ++k) {
    s += k ? ", [[" : "[[";
    for (size_t q = 0; q < ts[k].first.size(); ++q)
      s += (q ? ", [\"" : "[\"") + ts[k].first[q].first + "\", "
        + std::to_string(ts[k].first[q].second) + "]";
    s += "], \"" + rat_str(ts[k].second) + "\"]";
  }
  return s + "]";
}
} // namespace rebar

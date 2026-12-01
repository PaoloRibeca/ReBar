/*
    strands.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Implementation of strands.h: exact rationals and Laurent polynomials,
    the expression parser, a small JSON reader, the group files, graphs
    from Nickel indices and from the forms of theories/strands.py, the
    transfer and the projection on the bases of a group.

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
#include <cctype>
#include <cstring>
#include <fstream>
#include <functional>
#include <new>
#include <set>
#include <sstream>
#include <unordered_map>
#include "../../theories/src/json.h"

namespace strands {
using namespace rebar;

static std::vector<std::string> split_ws(const std::string &s) {
  std::vector<std::string> out;
  std::istringstream is(s);
  std::string w;
  while (is >> w) out.push_back(w);
  return out;
}

// Group files.
int Group::field_id(const std::string &s) const {
  const auto it = field_ids_.find(s);
  return it == field_ids_.end() ? -1 : it->second;
}

int Group::tensor_id(const std::string &s) const {
  const auto it = tensor_ids_.find(s);
  return it == tensor_ids_.end() ? -1 : it->second;
}

bool Group::load(const std::string &path,
    const std::vector<std::pair<std::string, std::string>> &settings, std::string *err) {
  try {
    std::string src;
    if (!read_file(path, src)) throw Error("cannot read " + path);
    const Json d = json_parse(src);
    object(d, path);
    const Json *nm = d.get("name");
    name = nm && nm->kind == Json::STR ? nm->s : path.substr(path.find_last_of('/') + 1);
    auto poly = [&](const std::string &t) {
      Poly p;
      std::string e;
      if (!parse_poly(t, constants, p, &e)) throw Error(e);
      return p;
    };
    std::vector<std::pair<std::string, std::string>> rest = settings;
    if (const Json *c = d.get("constants"))
      for (const auto &kv : *object(*c, "constants")) {
        std::string t = *text(kv.second, "constant " + kv.first);
        for (auto it = rest.begin(); it != rest.end(); ++it)
          if (it->first == kv.first) {
            t = it->second;
            rest.erase(it);
            break;
          }
        constants[kv.first] = poly(t);
      }
    for (const auto &kv : rest) constants[kv.first] = poly(kv.second);
    std::map<std::string, int> space_ids;
    for (const auto &kv : *object(*member(d, "spaces", path), "spaces")) {
      Space s;
      s.name = kv.first;
      const std::string &dim = *text(*member(kv.second, "dimension", "space " + kv.first),
        "dimension");
      const Json *lp = kv.second.get("loop");
      s.dimension = poly(dim);
      s.loop = poly(lp ? *text(*lp, "loop") : dim);
      const Json *o = kv.second.get("oriented");
      s.oriented = o && truth(*o);
      space_ids[kv.first] = (int)spaces.size();
      spaces.push_back(s);
    }
    for (const auto &kv : *object(*member(d, "fields", path), "fields")) {
      Field f;
      f.name = kv.first;
      for (const auto &sj : *array(*member(kv.second, "strands", "field " + kv.first), "strands")) {
        const auto &sv = *array(sj, "field " + kv.first);
        if (sv.size() < 2) throw Error("field " + kv.first + ": a strand without a space");
        Strand st;
        st.name = *text(sv[0], "strand");
        const std::string &sp = *text(sv[1], "strand");
        if (!space_ids.count(sp)) throw Error("field " + kv.first + ": unknown space " + sp);
        st.space = space_ids[sp];
        if (spaces[st.space].oriented) {
          if (sv.size() != 3 || (*text(sv[2], "strand") != "in" && *text(sv[2], "strand") != "out"))
            throw Error("field " + kv.first + ": a strand of the oriented space " + sp
                + " needs 'in' or 'out'");
          st.dir = *text(sv[2], "strand") == "out" ? 1 : -1;
        } else if (sv.size() != 2)
          throw Error("field " + kv.first + ": no direction in the unoriented space " + sp);
        f.strands.push_back(st);
      }
      field_ids_[kv.first] = (int)fields.size();
      fields.push_back(f);
    }
    auto compatible = [&](int f, int g) {
      const auto &a = fields[f].strands, &b = fields[g].strands;
      if (a.size() != b.size()) return false;
      for (size_t i = 0; i < a.size(); ++i)
        if (a[i].space != b[i].space || a[i].dir != b[i].dir) return false;
      return true;
    };
    const Json &raw = *member(d, "tensors", path);
    object(raw, "tensors");
    std::set<std::string> maps;
    if (const Json *e = d.get("external"))
      for (const auto &kv : *object(*e, "external")) maps.insert(*text(kv.second, "external"));
    std::vector<std::string> stack;
    std::function<int(const std::string &)> build = [&](const std::string &tn) -> int {
      const int known = tensor_id(tn);
      if (known >= 0) return known;
      if (std::find(stack.begin(), stack.end(), tn) != stack.end())
        throw Error("tensor " + tn + " defined through itself");
      const Json *spec = raw.get(tn);
      if (!spec) throw Error("unknown tensor " + tn);
      const bool map_mode = maps.count(tn) > 0;
      Tensor T;
      T.name = tn;
      for (const auto &fj : *array(*member(*spec, "legs", "tensor " + tn), "legs")) {
        const int f = field_id(*text(fj, "legs"));
        if (f < 0) throw Error("tensor " + tn + ": unknown field " + fj.s);
        T.legs.push_back(f);
      }
      std::set<End> allends;
      for (size_t l = 0; l < T.legs.size(); ++l)
        for (size_t s = 0; s < fields[T.legs[l]].strands.size(); ++s) allends.insert(End(l, s));
      std::vector<std::pair<Poly, Partition>> pairs;
      auto end_of = [&](const std::string &x) {
        size_t q = 0;
        while (q < x.size() && isdigit((unsigned char)x[q])) ++q;
        if (!q || q > 6 || (q < x.size() && x[q] != '.') || q + 1 == x.size())
          throw Error("tensor " + tn + ": bad end '" + x + "'");
        const int leg = atoi(x.substr(0, q).c_str());
        if (leg >= (int)T.legs.size())
          throw Error("tensor " + tn + ": no leg " + std::to_string(leg));
        const auto &sts = fields[T.legs[leg]].strands;
        if (q == x.size()) {
          if (sts.size() != 1)
            throw Error("tensor " + tn + ": end '" + x + "' needs a strand name");
          return End(leg, 0);
        }
        const std::string sn = x.substr(q + 1);
        for (char c : sn)
          if (!isalnum((unsigned char)c) && c != '_')
            throw Error("tensor " + tn + ": bad end '" + x + "'");
        for (size_t s = 0; s < sts.size(); ++s)
          if (sts[s].name == sn) return End(leg, s);
        throw Error("tensor " + tn + ": leg " + std::to_string(leg) + " has no strand " + sn);
      };
      if (const Json *terms = spec->get("terms"))
        for (const auto &tj : *array(*terms, "tensor " + tn)) {
          const auto &tv = *array(tj, "tensor " + tn);
          if (tv.size() != 2)
            throw Error("tensor " + tn + ": a term is not [coefficient, pattern]");
          const Poly c = poly(*text(tv[0], "tensor " + tn));
          Partition blocks;
          std::set<End> seen;
          for (const auto &bj : *array(tv[1], "tensor " + tn)) {
            const std::string &b = *text(bj, "tensor " + tn);
            std::vector<End> block;
            for (const auto &x : split_ws(b)) block.push_back(end_of(x));
            std::sort(block.begin(), block.end());
            if (block.size() == 1)
              throw Error("tensor " + tn + ": a block of one end, '" + b + "'");
            std::set<int> sps;
            for (const auto &e : block) sps.insert(fields[T.legs[e.first]].strands[e.second].space);
            if (sps.size() > 1)
              throw Error("tensor " + tn + ": block '" + b + "' joins different spaces");
            if (!block.empty() && spaces[*sps.begin()].oriented) {
              std::vector<int> dirs;
              for (const auto &e : block)
                dirs.push_back(fields[T.legs[e.first]].strands[e.second].dir
                  * (map_mode && e.first == 1 ? -1 : 1));
              std::sort(dirs.begin(), dirs.end());
              if (dirs != std::vector<int>{-1, 1})
                throw Error("tensor " + tn + ": block '" + b + "' of an oriented space does not "
                  "join an 'out' end to an 'in' end");
            }
            for (size_t q = 0; q < block.size(); ++q)
              if (seen.count(block[q]) || (q && block[q] == block[q - 1]))
                throw Error("tensor " + tn + ": an end used twice");
            seen.insert(block.begin(), block.end());
            if (!block.empty()) blocks.push_back(block);
          }
          if (seen != allends) throw Error("tensor " + tn + ": a pattern leaves ends free");
          std::sort(blocks.begin(), blocks.end());
          pairs.emplace_back(c, blocks);
        }
      if (const Json *sum = spec->get("sum"))
        for (const auto &tj : *array(*sum, "tensor " + tn)) {
          const auto &tv = *array(tj, "tensor " + tn);
          if (tv.size() != 2)
            throw Error("tensor " + tn + ": a sum entry is not [coefficient, tensor]");
          const Poly c = poly(*text(tv[0], "tensor " + tn));
          stack.push_back(tn);
          const int o = build(*text(tv[1], "tensor " + tn));
          stack.pop_back();
          const Tensor &U = tensors[o];
          bool fit = U.legs.size() == T.legs.size();
          for (size_t l = 0; fit && l < T.legs.size(); ++l) fit = compatible(T.legs[l], U.legs[l]);
          if (!fit) throw Error("tensor " + tn + ": the legs of " + U.name + " do not fit");
          for (const auto &x : U.terms) pairs.emplace_back(c * x.coef, x.blocks);
        }
      // Merged by pattern, sorted, no zero coefficient.
      std::map<Partition, Poly> merged;
      for (const auto &x : pairs) merged[x.second] += x.first;
      for (const auto &x : merged)
        if (!x.second.zero()) T.terms.push_back(Term{x.second, x.first});
      tensor_ids_[tn] = (int)tensors.size();
      tensors.push_back(T);
      return (int)tensors.size() - 1;
    };
    for (const auto &kv : raw.o) build(kv.first);
    auto tensor_of_name = [&](const std::string &tn) {
      const int t = tensor_id(tn);
      if (t < 0) throw Error("unknown tensor " + tn);
      return t;
    };
    std::vector<int> vertices;
    if (const Json *v = d.get("vertices"))
      for (const auto &x : *array(*v, "vertices"))
        vertices.push_back(tensor_of_name(*text(x, "vertices")));
    if (const Json *p = d.get("propagators"))
      for (const auto &x : *array(*p, "propagators")) {
        const int t = tensor_of_name(*text(x, "propagators"));
        const Tensor &T = tensors[t];
        if (T.legs.size() != 2) throw Error("propagator " + T.name + ": not two legs");
        for (int sw = 0; sw < 2; ++sw) {
          const std::pair<int, int> key(T.legs[sw], T.legs[1 - sw]);
          const auto it = propagators.find(key);
          if (it != propagators.end() && it->second.first != t)
            throw Error("two propagators for the fields " + fields[key.first].name + " and "
              + fields[key.second].name);
          if (it == propagators.end()) propagators[key] = std::make_pair(t, sw == 1);
        }
      }
    if (const Json *e = d.get("external"))
      for (const auto &kv : e->o) {
        const int f = field_id(kv.first), t = tensor_of_name(kv.second.s);
        if (f < 0) throw Error("external projector " + kv.second.s + ": unknown field " + kv.first);
        const Tensor &T = tensors[t];
        if (T.legs.size() != 2 || !compatible(f, T.legs[0]) || !compatible(f, T.legs[1]))
          throw Error("external projector " + T.name + " does not fit the field " + kv.first);
        external[f] = t;
      }
    if (const Json *b = d.get("bases"))
      for (const auto &bj : *array(*b, "bases")) {
        Basis B;
        std::string joined;
        for (const auto &x : *array(*member(bj, "structures", "basis"), "structures")) {
          B.structures.push_back(tensor_of_name(*text(x, "structures")));
          joined += (joined.empty() ? "" : "+") + x.s;
        }
        if (B.structures.empty()) throw Error("a basis without structures");
        const Json *bn = bj.get("name");
        B.name = bn ? *text(*bn, "basis") : joined;
        for (const int s : B.structures)
          if (tensors[s].legs != tensors[B.structures[0]].legs)
            throw Error("basis " + B.name + ": the structures have different legs");
        const Json *sy = bj.get("symmetrize");
        B.symmetrize = sy && truth(*sy);
        bases.push_back(B);
      }
    if (const Json *n = d.get("nickel"))
      if (n->kind != Json::NUL) nickel = tensor_of_name(*text(*n, "nickel"));
    // A Nickel vertex with legs of several fields: its arrangements, per sequence of its fields on
    // the slots the mean of its terms placed by the permutations of its legs that give it.
    const Tensor *nv = nickel < 0 ? nullptr : &tensors[nickel];
    if (nv && !nv->legs.empty()
        && std::count(nv->legs.begin(), nv->legs.end(), nv->legs[0]) < (long)nv->legs.size()) {
      const Tensor V = *nv;
      const int nl = (int)V.legs.size();
      for (const int f : V.legs) {
        const auto &a = fields[f].strands, &b = fields[V.legs[0]].strands;
        bool same = a.size() == b.size();
        for (size_t s = 0; same && s < a.size(); ++s) same = a[s].space == b[s].space;
        if (!same)
          throw Error("nickel vertex " + V.name + ": the fields " + fields[f].name + " and "
            + fields[V.legs[0]].name + " have strands in different spaces");
      }
      std::map<std::vector<int>, std::pair<int, std::map<Partition, Poly>>> arr;
      std::vector<int> p(nl);
      for (int k = 0; k < nl; ++k) p[k] = k;
      do {
        std::vector<int> seq(nl);
        for (int k = 0; k < nl; ++k) seq[p[k]] = V.legs[k];
        auto &x = arr[seq];
        ++x.first;
        for (const auto &t : V.terms) {
          Partition q = t.blocks;
          for (auto &b : q) {
            for (auto &e : b) e.first = p[e.first];
            std::sort(b.begin(), b.end());
          }
          std::sort(q.begin(), q.end());
          x.second[q] += t.coef;
        }
      } while (std::next_permutation(p.begin(), p.end()));
      for (const auto &x : arr) {
        Tensor T;
        T.name = V.name + "[";
        for (int k = 0; k < nl; ++k) T.name += (k ? " " : "") + fields[x.first[k]].name;
        T.name += "]";
        T.legs = x.first;
        const Poly w = Poly::constant(rat(1, x.second.first));
        for (const auto &y : x.second.second)
          if (!y.second.zero()) T.terms.push_back(Term{y.second * w, y.first});
        arrangements.push_back((int)tensors.size());
        tensors.push_back(T);
      }
      // The exchange of two fields: every arrangement to one with the same terms, and every
      // propagator between them, its legs placed on the ends of a line, to one with the same terms.
      std::vector<int> two(V.legs);
      std::sort(two.begin(), two.end());
      two.erase(std::unique(two.begin(), two.end()), two.end());
      auto cj = [&](int f) { return f == two[0] ? two[1] : two[0]; };
      auto placed = [&](int f, int h) {
        TensorMap m;
        const auto it = propagators.find(std::make_pair(f, h));
        if (it != propagators.end())
          for (const auto &t : tensors[it->second.first].terms) {
            Partition q = t.blocks;
            for (auto &b : q) {
              for (auto &e : b) e.first ^= (int)it->second.second;
              std::sort(b.begin(), b.end());
            }
            std::sort(q.begin(), q.end());
            m[q] += t.coef;
          }
        return m;
      };
      conjugate = two.size() == 2;
      for (const int a : arrangements) {
        std::vector<int> seq = tensors[a].legs;
        for (int &f : seq) f = cj(f);
        bool found = false;
        for (const int b : arrangements)
          if (tensors[b].legs == seq) {
            const auto &x = tensors[a].terms, &y = tensors[b].terms;
            found = x.size() == y.size();
            for (size_t k = 0; found && k < x.size(); ++k)
              found = x[k].coef == y[k].coef && x[k].blocks == y[k].blocks;
          }
        conjugate = conjugate && found;
      }
      for (int f = 0; conjugate && f < 2; ++f)
        for (int h = 0; h < 2; ++h)
          conjugate = conjugate && placed(two[f], two[h]) == placed(cj(two[f]), cj(two[h]))
            && propagators.count(std::make_pair(two[f], two[h]))
              == propagators.count(std::make_pair(cj(two[f]), cj(two[h])));
    }
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  return true;
}

// Graphs.
// The checks of theories/strands.py (Graph): every slot on one line at most, the external legs the
// free slots (by vertex and slot unless given).
static void check_graph(const Group &g, Graph &G, bool have_external) {
  std::set<End> used;
  for (const auto &l : G.lines)
    for (const End &x : {l.first, l.second}) {
      if (used.count(x))
        throw Error("slot " + std::to_string(x.first) + "." + std::to_string(x.second)
          + " on two lines");
      used.insert(x);
    }
  std::vector<End> free;
  for (size_t v = 0; v < G.vertices.size(); ++v)
    for (size_t s = 0; s < g.tensors[G.vertices[v]].legs.size(); ++s)
      if (!used.count(End(v, s))) free.push_back(End(v, s));
  for (const End &x : used)
    if (x.first < 0 || x.first >= (int)G.vertices.size() || x.second < 0
        || x.second >= (int)g.tensors[G.vertices[x.first]].legs.size())
      throw Error("no slot " + std::to_string(x.first) + "." + std::to_string(x.second));
  if (!have_external) G.external = free;
  std::vector<End> a = G.external;
  std::sort(a.begin(), a.end());
  if (a != free) throw Error("the external legs are not the free slots");
}

bool nickel_graph(const Group &g, const std::string &nk, Graph &G, std::string *err) {
  try {
    if (g.nickel < 0) throw Error("the group file names no vertex for Nickel indices");
    size_t a = 0, b = nk.size();
    while (a < b && isspace((unsigned char)nk[a])) ++a;
    while (b > a && isspace((unsigned char)nk[b - 1])) --b;
    std::vector<std::string> parts(1);
    for (size_t i = a; i < b; ++i)
      if (nk[i] == '|') parts.emplace_back();
      else parts.back() += nk[i];
    if (parts.back().empty()) parts.pop_back();
    const int V = (int)parts.size();
    std::vector<int> nslot(V, 0);
    G = Graph();
    G.vertices.assign(V, g.nickel);
    G.arranged = !g.arrangements.empty();
    for (int i = 0; i < V; ++i)
      for (char ch : parts[i]) {
        if (ch == 'e') {
          G.external.push_back(End(i, nslot[i]++));
          continue;
        }
        const int j = isdigit((unsigned char)ch) ? ch - '0' : isalpha((unsigned char)ch)
            ? 10 + tolower((unsigned char)ch) - 'a' : -1;
        if (j < i || j >= V) throw Error("bad Nickel index '" + nk + "'");
        const End x(i, nslot[i]++);
        G.lines.emplace_back(x, End(j, nslot[j]++));
      }
    const size_t n = g.tensors[g.nickel].legs.size();
    for (int i = 0; i < V; ++i)
      if (nslot[i] != (int)n)
        throw Error("Nickel index '" + nk + "': a vertex without " + std::to_string(n) + " legs");
    std::sort(G.external.begin(), G.external.end());
    check_graph(g, G, true);
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  return true;
}

static End slot_of(const std::string &t) {
  size_t a = 0, b = t.size();
  while (a < b && isspace((unsigned char)t[a])) ++a;
  while (b > a && isspace((unsigned char)t[b - 1])) --b;
  const std::string s = t.substr(a, b - a);
  const size_t dot = s.find('.');
  bool ok = dot != std::string::npos && dot > 0 && dot + 1 < s.size() && dot < 7
    && s.size() - dot < 8;
  for (size_t i = 0; ok && i < s.size(); ++i) ok = i == dot || isdigit((unsigned char)s[i]);
  if (!ok) throw Error("bad slot '" + t + "' (vertex.slot)");
  return End(atoi(s.substr(0, dot).c_str()), atoi(s.substr(dot + 1).c_str()));
}

bool parse_graph(const Group &g, const std::string &input, Graph &G, std::string *err) {
  try {
    std::string t = input;
    std::string contents;
    if (read_file(input, contents)) t = contents;
    G = Graph();
    auto vertex = [&](const std::string &name) {
      const int id = g.tensor_id(name);
      if (id < 0) throw Error("no tensor " + name + " in the group file");
      G.vertices.push_back(id);
    };
    size_t p = 0;
    while (p < t.size() && isspace((unsigned char)t[p])) ++p;
    bool have_external = false;
    if (p < t.size() && t[p] == '{') {
      const Json d = json_parse(t);
      for (const auto &x : *array(*member(d, "vertices", "graph"), "vertices"))
        vertex(*text(x, "vertices"));
      if (const Json *l = d.get("lines"))
        for (const auto &x : *array(*l, "lines")) {
          const auto &ab = *array(x, "lines");
          if (ab.size() != 2) throw Error("a line is not two slots");
          G.lines.emplace_back(slot_of(*text(ab[0], "lines")), slot_of(*text(ab[1], "lines")));
        }
      if (const Json *e = d.get("external")) {
        have_external = true;
        for (const auto &x : *array(*e, "external"))
          G.external.push_back(slot_of(*text(x, "external")));
      }
    } else {
      std::vector<std::string> parts(1);
      for (char c : t)
        if (c == ':') parts.emplace_back();
        else parts.back() += c;
      if (parts.size() != 2 && parts.size() != 3)
        throw Error("compact graph: 'TYPE ... : v.s-w.s ... [: v.s ...]'");
      for (const auto &x : split_ws(parts[0])) vertex(x);
      for (const auto &x : split_ws(parts[1])) {
        const size_t dash = x.find('-');
        if (dash == std::string::npos || x.find('-', dash + 1) != std::string::npos)
          throw Error("bad line '" + x + "'");
        G.lines.emplace_back(slot_of(x.substr(0, dash)), slot_of(x.substr(dash + 1)));
      }
      if (parts.size() == 3) {
        have_external = true;
        for (const auto &x : split_ws(parts[2])) G.external.push_back(slot_of(x));
      }
    }
    check_graph(g, G, have_external);
  } catch (const Error &e) {
    *err = e.what();
    return false;
  }
  return true;
}

// The vertex order of groups/src/tensors.cpp and theories/strands.py: from every start vertex,
// greedily the vertex with most lines to the processed ones and fewest to the others; the least
// largest cut, then the least sum. Returns the order, the largest cut in *width.
static std::vector<int> vertex_order(int V, const std::vector<std::pair<End, End>> &lines,
    int *width) {
  std::vector<std::vector<int>> m(V, std::vector<int>(V, 0));
  for (const auto &l : lines)
    if (l.first.first != l.second.first) {
      ++m[l.first.first][l.second.first];
      ++m[l.second.first][l.first.first];
    }
  std::vector<int> deg(V, 0), best;
  for (int a = 0; a < V; ++a)
    for (int b = 0; b < V; ++b) deg[a] += m[a][b];
  int bmax = 0, bsum = 0;
  for (int s0 = 0; s0 < V; ++s0) {
    std::vector<int> order, in(V, 0);
    std::vector<char> done(V, 0);
    int cut = 0, mx = 0, sm = 0;
    for (int t = 0; t < V; ++t) {
      int v = s0;
      if (t) {
        bool any = false;
        int bk = 0;
        for (int w = 0; w < V; ++w)
          if (!done[w]) {
            const int k = 8 * in[w] - (deg[w] - in[w]);
            if (!any || k > bk) {
              any = true;
              bk = k;
              v = w;
            }
          }
      }
      done[v] = 1;
      order.push_back(v);
      cut += deg[v] - 2 * in[v];
      for (int w = 0; w < V; ++w)
        if (!done[w]) in[w] += m[v][w];
      mx = std::max(mx, cut);
      sm += cut;
    }
    if (best.empty() || mx < bmax || (mx == bmax && sm < bsum)) {
      bmax = mx;
      bsum = sm;
      best = order;
    }
  }
  *width = bmax;
  return best;
}

// The transfer.
// One vertex: per space its old open ends (labels in the state), its new ends, the local indices
// (old ends first, then the new ones) of the ends that stay open, and the distinct patterns of the
// terms; per term its pattern in every space and its coefficient class.
struct Step {
  std::vector<int> nold, nnew, maxclose;
  std::vector<std::vector<int>> keep;
  std::vector<std::vector<std::vector<std::vector<int>>>> parts;
  std::vector<std::vector<int>> tpart;
  std::vector<int> tclass;
  // The classes times the common denominator of the step, then as (exponents, integer).
  std::vector<Poly> cpoly;
  std::vector<std::vector<std::pair<std::vector<int>, i128>>> classes;
  int frontier = 0;
  // An arranged graph: the positions among the open slots of a state of the far ends of the lines
  // the vertex completes, whose fields are the signature of the state, and of the slots that stay
  // open. A variant (an arrangement of the vertex and the fields of those far ends) owns a range of
  // the terms and gives the slots it opens their fields (position among the open slots, field).
  // Per signature, the terms of its variants; per term, its variant.
  std::vector<int> fsig, fkeep, tvar;
  std::vector<std::vector<std::pair<int, int>>> opens;
  std::vector<std::vector<int>> bysig;
  // The open slots after the step; with conjugate states, whether the step opens the first ones (of
  // the two conjugate states it makes from one, it keeps one).
  int nslots = 0;
  bool halve = false;
};

struct Plan {
  int ns = 0, bits = 4, nw = 1, nsym = 0, imag = -1, maxn = 1;
  // An arranged graph: the fields an open slot may take, the bits of one in the keys, after the
  // labels; the external leg of each slot open at the end.
  std::vector<int> sfields, finslots;
  int fb = 0;
  // Conjugate states (Group::conjugate): a state stands for itself and for its conjugate, the one
  // whose first open slot is of the first field; the steps that close every open slot, after which
  // the one state left stands for two.
  bool conj = false;
  int doubles = 0;
  // The symbol ids of the exponents of the coefficient monomials.
  std::vector<int> syms;
  std::vector<Step> steps;
  // Per space: whether its loop value is kept as a formal power until the end, else its integer
  // value.
  std::vector<char> formal;
  std::vector<i128> loopc;
  std::vector<Poly> loop;
  i128 scale = 1;
  // Per space: the external ends (leg, strand) open at the end, in the order of their labels.
  std::vector<std::vector<End>> fin;
};

static void make_plan(const Group &g, const Graph &G, std::map<std::vector<int>, Coefs> &cache,
    Plan &P, Stats &st) {
  const int V = (int)G.vertices.size(), ns = (int)g.spaces.size();
  if (!V) throw Error("a graph without vertices");
  auto field = [&](const End &x) { return g.tensors[G.vertices[x.first]].legs[x.second]; };
  auto nstr = [&](const End &x) { return (int)g.fields[field(x)].strands.size(); };
  // The strand ends: base[v][slot] + strand.
  std::vector<std::vector<int>> base(V);
  std::vector<int> espace;
  std::vector<End> eslot;
  std::vector<int> estrand;
  for (int v = 0; v < V; ++v)
    for (size_t l = 0; l < g.tensors[G.vertices[v]].legs.size(); ++l) {
      const auto &sts = g.fields[g.tensors[G.vertices[v]].legs[l]].strands;
      base[v].push_back((int)espace.size());
      for (size_t s = 0; s < sts.size(); ++s) {
        espace.push_back(sts[s].space);
        eslot.push_back(End(v, l));
        estrand.push_back((int)s);
      }
    }
  const int ne = (int)espace.size();
  auto eid = [&](const End &x, int s) { return base[x.first][x.second] + s; };
  std::vector<std::vector<int>> at(V);
  for (size_t li = 0; li < G.lines.size(); ++li) {
    at[G.lines[li].first.first].push_back((int)li);
    if (G.lines[li].second.first != G.lines[li].first.first)
      at[G.lines[li].second.first].push_back((int)li);
  }
  std::map<End, int> extleg;
  for (size_t k = 0; k < G.external.size(); ++k) extleg[G.external[k]] = (int)k;
  st.order = vertex_order(V, G.lines, &st.cut_lines);
  P = Plan();
  P.ns = ns;
  // An arranged graph: the fields of its Nickel vertex, 1, 2 or 4 bits per open slot.
  if (G.arranged) {
    const auto &nl = g.tensors[g.nickel].legs;
    P.sfields.assign(nl.begin(), nl.end());
    std::sort(P.sfields.begin(), P.sfields.end());
    P.sfields.erase(std::unique(P.sfields.begin(), P.sfields.end()), P.sfields.end());
    const int nf = (int)P.sfields.size();
    P.fb = nf <= 2 ? 1 : nf <= 4 ? 2 : 4;
    if (nf > 16) throw Error("more than 16 fields on the Nickel vertex");
    P.conj = g.conjugate;
  }
  std::vector<char> done(V, 0), closing(ne);
  std::vector<int> cur, vends, keep, local(ne);
  // The open slots, in the order of their fields in the keys (an arranged graph).
  std::vector<End> slots;
  std::set<int> symset;
  int maxlab = 0, maxtot = 0, maxslots = 0;
  // A tensor of a step and the slots of its legs: the vertex, or a propagator on its line.
  struct Choice {
    const Tensor *T;
    End sides[2];
  };
  for (const int v : st.order) {
    Step S;
    auto end_id = [&](const Choice &c, const End &e) {
      return c.sides[0].first < 0 ? eid(End(v, e.first), e.second)
          : eid(c.sides[e.first], e.second);
    };
    // The lines the vertex completes, to processed vertices or to itself, and their slots.
    std::vector<int> lv;
    std::set<End> lslots;
    std::fill(closing.begin(), closing.end(), 0);
    for (const int li : at[v]) {
      const End a = G.lines[li].first, b = G.lines[li].second;
      const int other = a.first == v ? b.first : a.first;
      if (other != v && !done[other]) continue;
      lv.push_back(li);
      lslots.insert(a);
      lslots.insert(b);
      for (const End &x : {a, b})
        for (int s = 0; s < nstr(x); ++s) closing[eid(x, s)] = 1;
    }
    // An arranged graph: the far ends of the lines to processed vertices, read from the state, and
    // the slots open after the step.
    std::vector<End> far, nslots;
    if (G.arranged) {
      for (const int li : lv) {
        const End a = G.lines[li].first, b = G.lines[li].second;
        if (a.first == v && b.first == v) continue;
        far.push_back(a.first == v ? b : a);
        S.fsig.push_back((int)(std::find(slots.begin(), slots.end(), far.back()) - slots.begin()));
      }
      for (size_t j = 0; j < slots.size(); ++j)
        if (!lslots.count(slots[j])) {
          S.fkeep.push_back((int)j);
          nslots.push_back(slots[j]);
        }
      for (size_t l = 0; l < base[v].size(); ++l)
        if (!lslots.count(End(v, l))) nslots.push_back(End(v, l));
      S.nslots = (int)nslots.size();
      S.halve = P.conj && slots.empty() && !nslots.empty();
      P.doubles += P.conj && !slots.empty() && nslots.empty();
    }
    vends.clear();
    keep.clear();
    for (size_t l = 0; l < base[v].size(); ++l)
      for (int s = 0; s < nstr(End(v, l)); ++s) vends.push_back(base[v][l] + s);
    for (const int e : cur)
      if (!closing[e]) keep.push_back(e);
    for (const int e : vends)
      if (!closing[e]) keep.push_back(e);
    std::fill(local.begin(), local.end(), -1);
    S.nold.assign(ns, 0);
    S.nnew.assign(ns, 0);
    S.keep.assign(ns, {});
    S.parts.assign(ns, {});
    for (int s = 0; s < ns; ++s) {
      int n = 0;
      for (const int e : cur)
        if (espace[e] == s) local[e] = n++;
      S.nold[s] = n;
      for (const int e : vends)
        if (espace[e] == s) local[e] = n++;
      S.nnew[s] = n - S.nold[s];
      for (const int e : keep)
        if (espace[e] == s) S.keep[s].push_back(local[e]);
      S.maxclose.push_back((n - (int)S.keep[s].size()) / 2);
      maxlab = std::max(maxlab, std::max(S.nold[s], (int)S.keep[s].size()));
      P.maxn = std::max(P.maxn, n + 1);
    }
    maxtot = std::max(maxtot, std::max((int)cur.size(), (int)keep.size()));
    maxslots = std::max(maxslots, std::max((int)slots.size(), (int)nslots.size()));
    // The variants of the step: the vertex, or each of its arrangements, with each choice of the
    // fields of the far ends; a variant whose lines have no propagator vanishes.
    const std::vector<int> alts = G.arranged ? g.arrangements : std::vector<int>(1, G.vertices[v]);
    const int nfar = (int)far.size(), nsf = std::max(1, (int)P.sfields.size());
    int ncombo = 1;
    for (int k = 0; k < nfar; ++k) ncombo *= nsf;
    S.bysig.assign((size_t)1 << (P.fb * nfar), {});
    std::vector<const Coefs *> vcf;
    std::vector<int> vt0;
    for (int var = 0; var < (int)alts.size() * ncombo; ++var) {
      const int A = alts[var / ncombo];
      std::map<End, int> ff;
      int sig = 0;
      for (int k = 0, r = var % ncombo; k < nfar; ++k, r /= nsf) {
        ff[far[k]] = P.sfields[r % nsf];
        sig |= (r % nsf) << (P.fb * k);
      }
      auto fld = [&](const End &x) {
        return x.first == v ? g.tensors[A].legs[x.second] : G.arranged ? ff.at(x) : field(x);
      };
      std::vector<Choice> choices(1, Choice{&g.tensors[A], {End(-1, 0), End(-1, 0)}});
      std::vector<int> ckey(1, A);
      bool joined = true;
      for (const int li : lv) {
        const End a = G.lines[li].first, b = G.lines[li].second;
        const auto it = g.propagators.find(std::make_pair(fld(a), fld(b)));
        if (it == g.propagators.end() && !G.arranged)
          throw Error("no propagator joins the fields " + g.fields[field(a)].name + " and "
            + g.fields[field(b)].name);
        if (it == g.propagators.end()) {
          joined = false;
          break;
        }
        ckey.push_back(it->second.first);
        choices.push_back(Choice{&g.tensors[it->second.first], {it->second.second ? b : a,
          it->second.second ? a : b}});
      }
      if (!joined) continue;
      // Every combination of the terms of the vertex and of the propagators it completes, in the
      // order of an odometer; their coefficients are computed once per group of tensors.
      bool empty = false;
      for (const auto &c : choices)
        if (c.T->terms.empty()) empty = true;
      auto next = [&](std::vector<size_t> &idx) {
        size_t k = choices.size();
        while (k > 0 && ++idx[k - 1] == choices[k - 1].T->terms.size()) idx[--k] = 0;
        return k > 0;
      };
      auto cit = cache.find(ckey);
      if (cit == cache.end()) {
        Coefs cf;
        std::vector<size_t> idx(choices.size(), 0);
        for (bool more = !empty; more; more = next(idx)) {
          Poly c = Poly::constant(rat(1));
          for (size_t k = 0; k < choices.size(); ++k) c = c * choices[k].T->terms[idx[k]].coef;
          int tc = -1;
          for (size_t q = 0; q < cf.classes.size() && tc < 0 && !c.zero(); ++q)
            if (cf.classes[q] == c) tc = (int)q;
          if (tc < 0 && !c.zero()) {
            tc = (int)cf.classes.size();
            cf.classes.push_back(c);
          }
          cf.combo.push_back(tc);
        }
        // Integer arithmetic: every coefficient of the step times the common denominator.
        for (const auto &c : cf.classes)
          for (const auto &x : c.t)
            cf.den = mul128(cf.den / gcd128(cf.den, x.second.q), x.second.q);
        for (auto &c : cf.classes) c = c * Poly::constant(rat(cf.den));
        cit = cache.emplace(ckey, cf).first;
      }
      const Coefs &cf = cit->second;
      const int w = (int)vcf.size();
      vcf.push_back(&cf);
      vt0.push_back((int)S.tclass.size());
      S.opens.emplace_back();
      for (size_t q = S.fkeep.size(); q < nslots.size(); ++q)
        S.opens.back().emplace_back((int)q, (int)(std::lower_bound(P.sfields.begin(),
          P.sfields.end(), fld(nslots[q])) - P.sfields.begin()));
      // The pattern of every combination in every space (its blocks in local indices, sorted),
      // found among the distinct ones met so far (a few) or added.
      std::vector<size_t> idx(choices.size(), 0);
      size_t ci = 0;
      for (bool more = !empty; more; more = next(idx)) {
        const int tc = cf.combo[ci++];
        if (tc < 0) continue;
        std::vector<std::vector<std::vector<int>>> per(ns);
        for (size_t k = 0; k < choices.size(); ++k)
          for (const auto &blk : choices[k].T->terms[idx[k]].blocks) {
            auto &pb = per[espace[end_id(choices[k], blk[0])]];
            pb.emplace_back();
            pb.back().reserve(blk.size());
            for (const End &e : blk) pb.back().push_back(local[end_id(choices[k], e)]);
          }
        std::vector<int> tp(ns);
        for (int s = 0; s < ns; ++s) {
          std::sort(per[s].begin(), per[s].end());
          auto &ps = S.parts[s];
          tp[s] = (int)(std::find(ps.begin(), ps.end(), per[s]) - ps.begin());
          if (tp[s] == (int)ps.size()) ps.push_back(std::move(per[s]));
        }
        S.bysig[sig].push_back((int)S.tclass.size());
        S.tvar.push_back(w);
        S.tpart.push_back(std::move(tp));
        S.tclass.push_back(tc);
      }
    }
    if (vcf.empty()) throw Error("no arrangement of the fields joins the lines of a vertex");
    // The coefficient classes of the variants on their common denominator.
    i128 den = 1;
    for (const Coefs *c : vcf) den = mul128(den / gcd128(den, c->den), c->den);
    for (size_t w = 0; w < vcf.size(); ++w) {
      std::vector<int> to;
      for (const auto &c : vcf[w]->classes) {
        const Poly x = den == vcf[w]->den ? c : c * Poly::constant(rat(den / vcf[w]->den));
        const size_t q = std::find(S.cpoly.begin(), S.cpoly.end(), x) - S.cpoly.begin();
        if (q == S.cpoly.size()) S.cpoly.push_back(x);
        to.push_back((int)q);
      }
      const int t1 = w + 1 < vcf.size() ? vt0[w + 1] : (int)S.tclass.size();
      for (int t = vt0[w]; t < t1; ++t) S.tclass[t] = to[S.tclass[t]];
    }
    P.scale = mul128(P.scale, den);
    for (const auto &c : S.cpoly)
      for (const auto &x : c.t)
        for (const auto &se : x.first) symset.insert(se.first);
    S.frontier = (int)keep.size();
    P.steps.push_back(std::move(S));
    cur = keep;
    slots = nslots;
    done[v] = 1;
  }
  // The exponent vectors of the coefficient monomials.
  P.syms.assign(symset.begin(), symset.end());
  P.nsym = (int)P.syms.size();
  for (int k = 0; k < P.nsym; ++k)
    if (P.syms[k] == IMAG) P.imag = k;
  for (auto &S : P.steps)
    for (const auto &c : S.cpoly) {
      S.classes.emplace_back();
      for (const auto &x : c.t) {
        std::vector<int> e(P.nsym, 0);
        for (const auto &se : x.first)
          e[std::lower_bound(P.syms.begin(), P.syms.end(), se.first) - P.syms.begin()] = se.second;
        S.classes.back().emplace_back(e, x.second.p);
      }
    }
  P.bits = maxlab <= 16 ? 4 : 8;
  if (maxlab > 256) throw Error("more than 256 open strand ends in one space");
  P.nw = std::max(1, (maxtot * P.bits + maxslots * P.fb + 63) / 64);
  for (int s = 0; s < ns; ++s) {
    const Poly &lp = g.spaces[s].loop;
    P.loop.push_back(lp);
    const bool integer = !lp.has_symbols() && (lp.zero() || lp.t.begin()->second.q == 1);
    P.formal.push_back(!integer);
    P.loopc.push_back(integer && !lp.zero() ? lp.t.begin()->second.p : 0);
  }
  P.fin.assign(ns, {});
  for (const int e : cur) P.fin[espace[e]].push_back(End(extleg.at(eslot[e]), estrand[e]));
  for (const End &x : slots) P.finslots.push_back(extleg.at(x));
}

template <class Z>
static inline bool fits(i128 x, Z *z) {
  *z = (Z)x;
  return (i128)*z == x;
}

static inline uint64_t hash_key(const uint64_t *k, int nw) {
  uint64_t h = 0x9E3779B97F4A7C15ull;
  for (int i = 0; i < nw; ++i) {
    h ^= k[i] + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2);
    h *= 0xBF58476D1CE4E5B9ull;
  }
  return h ^ (h >> 31);
}

static inline bool same_key(const uint64_t *a, const uint64_t *b, int nw) {
  for (int i = 0; i < nw; ++i)
    if (a[i] != b[i]) return false;
  return true;
}

// da[map[j]] += c sa[j] over the nonzero sa[j], j < n (map null: the identity); with CHECK, true if
// the arithmetic overflows.
template <class Z, bool CHECK>
static inline bool axpy(Z *da, const Z *sa, Z c, int n, const int *map) {
  bool ovf = false;
  auto add = [&](Z &d, Z x) {
    if constexpr (CHECK) {
      Z p;
      ovf |= __builtin_mul_overflow(c, x, &p);
      ovf |= __builtin_add_overflow(d, p, &d);
    } else d += c * x;
  };
  if (!map) {
    for (int j = 0; j < n; ++j)
      if (sa[j]) add(da[j], sa[j]);
  } else
    for (int j = 0; j < n; ++j)
      if (sa[j]) add(da[map[j]], sa[j]);
  return ovf;
}

// Saturating arithmetic for the bounds of the transfer.
typedef unsigned __int128 u128;
static const u128 SATURATED = (u128)1 << 126;

static inline u128 sat_add(u128 a, u128 b) { return a + b > SATURATED ? SATURATED : a + b; }

static inline u128 sat_mul(u128 a, u128 b) {
  return a && b > SATURATED / a ? SATURATED : std::min(a * b, SATURATED);
}

static inline u128 abs128(i128 x) { return x < 0 ? (u128)-x : (u128)x; }

// The transfer on integers of type Z: 0, or 1 if they overflow.
template <class Z>
int Contractor::run(const Plan &P, Arranged &out, Stats &st, std::string *) {
  const int ns = P.ns, nw = P.nw, bits = P.bits, K = P.nsym, fb = P.fb;
  const uint64_t lmask = (1ull << bits) - 1, fmask = (1ull << fb) - 1;
  // The spaces with a formal loop value, their index among them.
  std::vector<int> fs, fidx(ns, -1);
  for (int s = 0; s < ns; ++s)
    if (P.formal[s]) {
      fidx[s] = (int)fs.size();
      fs.push_back(s);
    }
  const int nf = (int)fs.size();
  // The states: keys (nw words each), values (a row per coefficient monomial, each over the box of
  // the formal loop counts).
  std::vector<uint64_t> &kin = keys_[0], &kout = keys_[1];
  std::vector<Z> vin(1, 1), vout;
  std::vector<std::vector<int>> cin(1, std::vector<int>(K, 0)), cout;
  std::vector<int> jin(nf, 1), jtop(nf, 0);
  kin.assign(nw, 0);
  long nin = 1;
  st.frontier = 0;
  st.states = 1;
  bool ovf = false;
  // The sum of the absolute values of the input.
  u128 l1 = 1;
  std::vector<int> par(P.maxn), lab(P.maxn), nl(P.maxn);
  std::vector<uint32_t> mark(P.maxn, 0);
  uint32_t gen = 0;
  std::vector<uint64_t> key(nw), fkey(nw), vmask, cmask;
  std::vector<std::pair<int, int>> nzr;
  std::vector<std::unordered_map<uint64_t, size_t>> jcache(ns);
  std::vector<std::vector<uint64_t>> jk(ns);
  std::vector<std::vector<int>> jc(ns);
  std::vector<uint64_t *> pks(ns);
  std::vector<int *> pcs(ns);
  for (const Step &S : P.steps) {
    // The bit offsets of the fields of the open slots in the keys, after the labels, and per
    // variant the fields of the slots it opens.
    int fi = 0, fo = 0;
    for (int s = 0; s < ns; ++s) {
      fi += bits * S.nold[s];
      fo += bits * (int)S.keep[s].size();
    }
    vmask.assign(S.opens.size() * nw, 0);
    for (size_t w = 0; w < S.opens.size(); ++w)
      for (const auto &o : S.opens[w]) {
        const int bit = fo + fb * o.first;
        vmask[w * nw + (bit >> 6)] |= (uint64_t)o.second << (bit & 63);
      }
    // Conjugate states: the mask that exchanges the two fields of the open slots.
    cmask.assign(nw, 0);
    for (int q = 0; P.conj && q < S.nslots; ++q) cmask[(fo + q) >> 6] |= 1ull << ((fo + q) & 63);
    // The rows of the output and the table (input row, class) -> [(output row, coefficient)].
    const int nci = (int)cin.size(), ncl = (int)S.classes.size();
    std::map<std::vector<int>, int> cidx;
    cout.clear();
    std::vector<int> toff((size_t)ncl * nci + 1, 0);
    std::vector<std::pair<int, Z>> tab;
    std::vector<int> e(K);
    for (int c = 0; c < ncl; ++c)
      for (int a = 0; a < nci; ++a) {
        toff[(size_t)c * nci + a] = (int)tab.size();
        for (const auto &mc : S.classes[c]) {
          i128 x = mc.second;
          for (int k = 0; k < K; ++k) e[k] = cin[a][k] + mc.first[k];
          if (P.imag >= 0 && e[P.imag] == 2) {
            e[P.imag] = 0;
            x = -x;
          }
          const auto it = cidx.find(e);
          int row;
          if (it == cidx.end()) {
            row = (int)cout.size();
            cidx.emplace(e, row);
            cout.push_back(e);
          } else row = it->second;
          Z z;
          if (!fits(x, &z)) ovf = true;
          tab.emplace_back(row, z);
        }
      }
    toff[(size_t)ncl * nci] = (int)tab.size();
    if (ovf) return 1;
    // The loop box of the output: room for the loops this step can close.
    std::vector<int> jout(nf), so(nf);
    int jbin = 1, jbout = 1;
    for (int f = 0; f < nf; ++f) {
      jout[f] = jtop[f] + S.maxclose[fs[f]] + 1;
      jbin *= jin[f];
      so[f] = jbout;
      jbout *= jout[f];
    }
    std::vector<int> jmap(jbin);
    for (int b = 0; b < jbin; ++b) {
      int r = b, o = 0;
      for (int f = 0; f < nf; ++f) {
        o += (r % jin[f]) * so[f];
        r /= jin[f];
      }
      jmap[b] = o;
    }
    const int ncout = (int)cout.size(), ain = nci * jbin, aout = ncout * jbout;
    const int jlen = nf == 1 ? jtop[0] + 1 : jbin;
    // The integer loop values to the powers a step can close.
    std::vector<std::vector<Z>> cpow(ns);
    for (int s = 0; s < ns; ++s) {
      i128 x = 1;
      for (int k = 0; k <= S.maxclose[s]; ++k) {
        Z z;
        if (!fits(x, &z)) ovf = true;
        cpow[s].push_back(z);
        if (k < S.maxclose[s] && !P.formal[s]) x = mul128(x, P.loopc[s]);
      }
    }
    if (ovf) return 1;
    // No value of the output exceeds the sum of the absolute values of the input times the largest
    // growth of the step, W: when that fits, the arithmetic needs no checks.
    u128 W = 0, cmax = 1;
    for (int s = 0; s < ns; ++s)
      if (!P.formal[s])
        for (int k = 0; k < S.maxclose[s]; ++k)
          cmax = sat_mul(cmax, std::max((u128)1, abs128(P.loopc[s])));
    for (const int tc : S.tclass)
      for (const auto &mc : S.classes[tc]) W = sat_add(W, abs128(mc.second));
    W = sat_mul(W, cmax);
    const u128 limit = (u128)1 << (sizeof(Z) == 8 ? 62 : 125);
    const bool safe = !W || l1 <= limit / W;
    // Bit offsets of the spaces in the keys.
    std::vector<int> ioff(ns), ooff(ns);
    for (int s = 0, i = 0, o = 0; s < ns; ++s) {
      ioff[s] = i;
      ooff[s] = o;
      i += bits * S.nold[s];
      o += bits * (int)S.keep[s].size();
    }
    // Per space, the joins of its patterns with the labels of a state in that space (keys, closed
    // components), cached by those labels when there are several spaces, which states share.
    for (int s = 0; s < ns; ++s) {
      jcache[s].clear();
      jk[s].clear();
      jc[s].clear();
    }
    size_t cap = 16;
    while (cap < 2 * (size_t)nin) cap <<= 1;
    slots_.assign(cap, -1);
    kout.clear();
    vout.clear();
    long nout = 0;
    for (long x = 0; x < nin; ++x) {
      const uint64_t *k0 = &kin[(size_t)x * nw];
      for (int s = 0; s < ns; ++s) {
        const int no = S.nold[s], np = (int)S.parts[s].size(), len = bits * no;
        size_t slot = 0;
        if (ns > 1 && len <= 64) {
          uint64_t sub = 0;
          if (len) {
            const int sh = ioff[s] & 63;
            sub = k0[ioff[s] >> 6] >> sh;
            if (sh && sh + len > 64) sub |= k0[(ioff[s] >> 6) + 1] << (64 - sh);
            if (len < 64) sub &= (1ull << len) - 1;
          }
          const auto it = jcache[s].find(sub);
          if (it != jcache[s].end()) {
            pks[s] = jk[s].data() + it->second * np * nw;
            pcs[s] = jc[s].data() + it->second * np;
            continue;
          }
          slot = jcache[s].size();
          jcache[s].emplace(sub, slot);
        }
        jk[s].resize((slot + 1) * np * nw);
        jc[s].resize((slot + 1) * np);
        pks[s] = jk[s].data() + slot * np * nw;
        pcs[s] = jc[s].data() + slot * np;
        int kk = 0;
        for (int i = 0; i < no; ++i) {
          const int bit = ioff[s] + bits * i;
          lab[i] = (int)((k0[bit >> 6] >> (bit & 63)) & lmask);
          kk = std::max(kk, lab[i] + 1);
        }
        const int nn = kk + S.nnew[s];
        auto node = [&](int l) { return l < no ? lab[l] : kk + l - no; };
        auto find = [&](int y) {
          while (par[y] != y) y = par[y] = par[par[y]];
          return y;
        };
        // The closed components are the roots left without an open end: nn minus the unions made,
        // minus the labels given (labels are valid where mark holds the current generation).
        for (int p = 0; p < np; ++p) {
          for (int y = 0; y < nn; ++y) par[y] = y;
          int unions = 0;
          for (const auto &blk : S.parts[s][p]) {
            const int r0 = find(node(blk[0]));
            for (size_t q = 1; q < blk.size(); ++q) {
              const int r = find(node(blk[q]));
              if (r != r0) {
                par[r] = r0;
                ++unions;
              }
            }
          }
          if (++gen == 0) {
            std::fill(mark.begin(), mark.end(), 0);
            gen = 1;
          }
          uint64_t *pk = pks[s] + (size_t)p * nw;
          std::fill(pk, pk + nw, 0);
          int nb = 0;
          const auto &kp = S.keep[s];
          for (size_t q = 0; q < kp.size(); ++q) {
            const int r = find(node(kp[q]));
            if (mark[r] != gen) {
              mark[r] = gen;
              nl[r] = nb++;
            }
            const int bit = ooff[s] + bits * (int)q;
            pk[bit >> 6] |= (uint64_t)nl[r] << (bit & 63);
          }
          pcs[s][p] = nn - unions - nb;
        }
      }
      // The nonzero rows of the state, each with the length of its nonzero part.
      const Z *src = &vin[(size_t)x * ain];
      nzr.clear();
      for (int a = 0; a < nci; ++a) {
        const Z *sa = src + (size_t)a * jbin;
        int l = jlen;
        while (l > 0 && !sa[l - 1]) --l;
        if (l) nzr.emplace_back(a, l);
      }
      // An arranged graph: the fields of the far ends of the lines completed, the signature that
      // picks the variants of the step, and those of the slots that stay open.
      int sig = 0;
      if (fb) {
        std::fill(fkey.begin(), fkey.end(), 0);
        for (size_t k = 0; k < S.fsig.size(); ++k) {
          const int bit = fi + fb * S.fsig[k];
          sig |= (int)((k0[bit >> 6] >> (bit & 63)) & fmask) << (fb * k);
        }
        for (size_t q = 0; q < S.fkeep.size(); ++q) {
          const int bit = fi + fb * S.fkeep[q], obit = fo + fb * (int)q;
          fkey[obit >> 6] |= ((k0[bit >> 6] >> (bit & 63)) & fmask) << (obit & 63);
        }
      }
      for (const int t : S.bysig[sig]) {
        if (fb) {
          const uint64_t *vm = &vmask[(size_t)S.tvar[t] * nw];
          for (int w = 0; w < nw; ++w) key[w] = fkey[w] | vm[w];
          // Conjugate states: the one whose first open slot is of the first field.
          if (P.conj && S.nslots && ((key[fo >> 6] >> (fo & 63)) & 1)) {
            if (S.halve) continue;
            for (int w = 0; w < nw; ++w) key[w] ^= cmask[w];
          }
        } else std::fill(key.begin(), key.end(), 0);
        int shift = 0;
        Z cm = 1;
        for (int s = 0; s < ns; ++s) {
          const int p = S.tpart[t][s], c = pcs[s][p];
          const uint64_t *pk = pks[s] + (size_t)p * nw;
          for (int w = 0; w < nw; ++w) key[w] |= pk[w];
          if (fidx[s] >= 0) shift += c * so[fidx[s]];
          else if (c) ovf |= __builtin_mul_overflow(cm, cpow[s][c], &cm);
        }
        if (!cm) continue;
        // The output state.
        size_t pos = hash_key(key.data(), nw) & (cap - 1);
        int id;
        for (;;) {
          id = slots_[pos];
          if (id < 0) {
            id = (int)nout++;
            slots_[pos] = id;
            kout.insert(kout.end(), key.begin(), key.end());
            vout.resize((size_t)nout * aout, 0);
            break;
          }
          if (same_key(&kout[(size_t)id * nw], key.data(), nw)) break;
          pos = (pos + 1) & (cap - 1);
        }
        if ((size_t)nout * 2 > cap) {
          cap <<= 1;
          slots_.assign(cap, -1);
          for (long y = 0; y < nout; ++y) {
            size_t q = hash_key(&kout[(size_t)y * nw], nw) & (cap - 1);
            while (slots_[q] >= 0) q = (q + 1) & (cap - 1);
            slots_[q] = (int32_t)y;
          }
        }
        // Its values += the factor of the term times the values of the state.
        Z *dst = &vout[(size_t)id * aout + shift];
        const int *map = nf <= 1 ? nullptr : jmap.data();
        const size_t tb = (size_t)S.tclass[t] * nci;
        for (const auto &al : nzr) {
          const Z *sa = src + (size_t)al.first * jbin;
          for (int q = toff[tb + al.first]; q < toff[tb + al.first + 1]; ++q) {
            Z c = tab[q].second;
            Z *da = dst + (size_t)tab[q].first * jbout;
            if (safe) {
              if (cm != 1) c *= cm;
              axpy<Z, false>(da, sa, c, al.second, map);
            } else {
              if (cm != 1) ovf |= __builtin_mul_overflow(c, cm, &c);
              ovf |= axpy<Z, true>(da, sa, c, al.second, map);
            }
          }
        }
      }
      if (ovf) return 1;
    }
    // The states left with a zero polynomial are dropped; the largest loop counts reached.
    std::vector<int> jt(nf, 0);
    long m = 0;
    l1 = 0;
    for (long y = 0; y < nout; ++y) {
      const Z *v = &vout[(size_t)y * aout];
      bool nz = false;
      for (int a = 0; a < ncout; ++a)
        for (int b = 0; b < jbout; ++b)
          if (v[(size_t)a * jbout + b]) {
            nz = true;
            l1 = sat_add(l1, abs128((i128)v[(size_t)a * jbout + b]));
            if (nf == 1) jt[0] = std::max(jt[0], b);
            else
              for (int f = 0, r = b; f < nf; ++f) {
                jt[f] = std::max(jt[f], r % jout[f]);
                r /= jout[f];
              }
          }
      if (!nz) continue;
      if (m != y) {
        std::copy(&kout[(size_t)y * nw], &kout[(size_t)y * nw] + nw, &kout[(size_t)m * nw]);
        std::copy(v, v + aout, &vout[(size_t)m * aout]);
      }
      ++m;
    }
    kout.resize((size_t)m * nw);
    vout.resize((size_t)m * aout);
    kin.swap(kout);
    vin.swap(vout);
    cin.swap(cout);
    jin = jout;
    jtop = jt;
    nin = m;
    st.states = std::max(st.states, m);
    st.frontier = std::max(st.frontier, S.frontier);
  }
  // The tensor: per final state, the partition of the external ends and its polynomial; a loop
  // value that is a monomial multiplies the terms directly.
  std::vector<std::vector<Poly>> lp(nf);
  bool units = true;
  for (int f = 0; f < nf; ++f)
    for (int j = 0; j < jin[f]; ++j) {
      lp[f].push_back(j ? lp[f].back() * P.loop[fs[f]] : Poly::constant(rat(1)));
      units = units && lp[f].back().unit();
    }
  int jbin = 1, fend = 0;
  for (int f = 0; f < nf; ++f) jbin *= jin[f];
  for (int s = 0; s < ns; ++s) fend += bits * (int)P.fin[s].size();
  // An arranged graph: a tensor per sequence of the fields of the external legs.
  std::vector<int> fl(P.finslots.size());
  out.clear();
  for (long x = 0; x < nin; ++x) {
    const uint64_t *k0 = &kin[(size_t)x * nw];
    for (size_t q = 0; q < P.finslots.size(); ++q) {
      const int bit = fend + fb * (int)q;
      fl[P.finslots[q]] = P.sfields[(k0[bit >> 6] >> (bit & 63)) & fmask];
    }
    TensorMap &tensor = out[fl];
    std::map<std::pair<int, int>, std::vector<End>> blocks;
    for (int s = 0, bit = 0; s < ns; ++s)
      for (size_t q = 0; q < P.fin[s].size(); ++q, bit += bits) {
        const int l = (int)((k0[bit >> 6] >> (bit & 63)) & lmask);
        blocks[std::make_pair(s, l)].push_back(P.fin[s][q]);
      }
    Partition part;
    for (auto &b : blocks) {
      std::sort(b.second.begin(), b.second.end());
      part.push_back(b.second);
    }
    std::sort(part.begin(), part.end());
    Poly c;
    for (size_t a = 0; a < cin.size(); ++a) {
      Mono mono;
      for (int k = 0; k < K; ++k)
        if (cin[a][k]) mono.emplace_back(P.syms[k], cin[a][k]);
      for (int b = 0; b < jbin; ++b) {
        const Z z = vin[(x * cin.size() + a) * jbin + b];
        if (!z) continue;
        Mono m = mono;
        Rat r = rat((i128)z, P.scale);
        if (units) {
          for (int f = 0, y = b; f < nf; ++f) {
            const auto &u = *lp[f][y % jin[f]].t.begin();
            int sign;
            m = mono_mul(m, u.first, &sign);
            r = r * (sign < 0 ? -u.second : u.second);
            y /= jin[f];
          }
          add_term(c.t, m, r);
          continue;
        }
        Poly term;
        term.t.emplace(m, r);
        for (int f = 0, y = b; f < nf; ++f) {
          if (y % jin[f]) term = term * lp[f][y % jin[f]];
          y /= jin[f];
        }
        c += term;
      }
    }
    const auto ins = tensor.emplace(part, Poly());
    if (ins.second) ins.first->second = std::move(c);
    else ins.first->second += c;
    if (ins.first->second.zero()) tensor.erase(ins.first);
  }
  for (auto it = out.begin(); it != out.end();) it = it->second.empty() ? out.erase(it) : ++it;
  return 0;
}

static void fold(Arranged &in, std::vector<int> &legs, TensorMap &out);

bool Contractor::contract(const Group &g, const Graph &G, std::vector<int> &legs,
    TensorMap &tensor, Stats &st, std::string *err) {
  try {
    Plan P;
    st = Stats();
    if (group_ != &g) {
      coefs_.clear();
      group_ = &g;
    }
    make_plan(g, G, coefs_, P, st);
    legs.clear();
    for (const End &x : G.external) legs.push_back(g.tensors[G.vertices[x.first]].legs[x.second]);
    Arranged out;
    bool done = !run<int64_t>(P, out, st, err);
    if (!done) {
      st.wide = true;
      done = !run<i128>(P, out, st, err);
    }
    // Conjugate states: the tensor of each final state also on the conjugate external fields, and
    // twice the result for every step that closed all the open slots.
    if (done && P.conj) {
      Arranged both;
      for (auto &x : out) {
        std::vector<int> s = x.first;
        for (int &f : s) f = P.sfields[f == P.sfields[0]];
        for (int k = 0; k < P.doubles; ++k)
          for (auto &y : x.second) y.second = y.second * Poly::constant(rat(2));
        if (s != x.first) both[s] = x.second;
      }
      out.insert(both.begin(), both.end());
    }
    if (done && G.arranged) fold(out, legs, tensor);
    else if (done) {
      tensor.clear();
      if (!out.empty()) tensor.swap(out.begin()->second);
    }
    if (done) return true;
    *err = "integer overflow in the transfer, even on 128 bits";
  } catch (const Error &e) {
    *err = e.what();
  } catch (const std::bad_alloc &) {
    // The graph fails alone: the buffers kept for the next one are released.
    *err = "out of memory";
    std::vector<uint64_t>().swap(keys_[0]);
    std::vector<uint64_t>().swap(keys_[1]);
    std::vector<int32_t>().swap(slots_);
  }
  return false;
}

// The projection.
static TensorMap tensor_of(const Tensor &T) {
  TensorMap out;
  for (const auto &x : T.terms) {
    Poly &c = out[x.blocks];
    c += x.coef;
    if (c.zero()) out.erase(x.blocks);
  }
  return out;
}

static Partition canonical(Partition p) {
  for (auto &b : p) std::sort(b.begin(), b.end());
  std::sort(p.begin(), p.end());
  return p;
}

static void accumulate(TensorMap &t, const Partition &p, const Poly &c) {
  Poly &x = t[p];
  x += c;
  if (x.zero()) t.erase(p);
}

static TensorMap relabel(const TensorMap &t, const std::vector<int> &legmap) {
  TensorMap out;
  for (const auto &x : t) {
    Partition p = x.first;
    for (auto &b : p)
      for (auto &e : b) e.first = legmap[e.first];
    accumulate(out, canonical(p), x.second);
  }
  return out;
}

// The tensor of an arranged graph on its external fields sorted (*legs, kept if it has none): the
// mean over the distinct sequences of those fields on its legs, a multinomial number of them, of
// their tensors (zero for those that do not occur), each relabelled to the sorted legs. Read on a
// basis symmetrized over the legs of equal field, it gives the coefficients of the sum over the
// real components (FORMAT-ADDITION.md).
static void fold(Arranged &in, std::vector<int> &legs, TensorMap &out) {
  if (!in.empty()) legs = in.begin()->first;
  std::sort(legs.begin(), legs.end());
  i128 count = 1;
  for (size_t k = 0, run = 0; k < legs.size(); ++k) {
    run = k && legs[k] == legs[k - 1] ? run + 1 : 1;
    count = count * (i128)(k + 1) / (i128)run;
  }
  const Poly w = Poly::constant(rat(1, count));
  out.clear();
  for (const auto &x : in) {
    std::vector<int> sorted = x.first, legmap(x.first.size());
    std::sort(sorted.begin(), sorted.end());
    if (sorted != legs)
      throw Error("the arrangements of the graph do not all have the same external fields");
    std::vector<char> used(legs.size(), 0);
    for (size_t k = 0; k < x.first.size(); ++k)
      for (size_t q = 0; q < legs.size(); ++q)
        if (!used[q] && legs[q] == x.first[k]) {
          used[q] = 1;
          legmap[k] = (int)q;
          break;
        }
    for (const auto &y : relabel(x.second, legmap)) accumulate(out, y.first, y.second * w);
  }
}

// The tensor with the map P (leg 0 the leg before, leg 1 after) applied to one leg.
static TensorMap attach(const Group &g, const std::vector<int> &legs, const TensorMap &t, int leg,
    const Tensor &P) {
  std::vector<int> base(legs.size() + 1, 0);
  for (size_t l = 0; l < legs.size(); ++l)
    base[l + 1] = base[l] + (int)g.fields[legs[l]].strands.size();
  const int n = base.back(), nl = (int)g.fields[legs[leg]].strands.size();
  std::vector<End> endof(n);
  for (size_t l = 0; l < legs.size(); ++l)
    for (int s = base[l]; s < base[l + 1]; ++s) endof[s] = End(l, s - base[l]);
  // Nodes: the ends of the legs, then the ends of the leg before the map.
  std::vector<int> par(n + nl);
  std::vector<char> used(n + nl);
  auto find = [&](int y) {
    while (par[y] != y) y = par[y] = par[par[y]];
    return y;
  };
  auto join = [&](int a, int b) {
    used[a] = used[b] = 1;
    a = find(a);
    b = find(b);
    if (a != b) par[b] = a;
  };
  TensorMap out;
  for (const auto &x : t)
    for (const auto &term : P.terms) {
      for (int y = 0; y < n + nl; ++y) {
        par[y] = y;
        used[y] = 0;
      }
      auto ren = [&](const End &e) {
        return e.first == leg ? n + e.second : base[e.first] + e.second;
      };
      for (const auto &b : x.first)
        for (size_t q = 0; q < b.size(); ++q) join(ren(b[0]), ren(b[q]));
      for (const auto &b : term.blocks)
        for (size_t q = 0; q < b.size(); ++q) {
          const int a0 = b[0].first == 0 ? n + b[0].second : base[leg] + b[0].second,
            aq = b[q].first == 0 ? n + b[q].second : base[leg] + b[q].second;
          join(a0, aq);
        }
      std::map<int, std::vector<End>> comps;
      std::map<int, int> strand;
      for (int y = 0; y < n + nl; ++y)
        if (used[y]) {
          const int r = find(y);
          if (y < n) comps[r].push_back(endof[y]);
          else strand.emplace(r, y - n);
        }
      Poly coef = x.second * term.coef;
      Partition p;
      for (auto &c : comps) p.push_back(c.second);
      for (const auto &rs : strand)
        if (!comps.count(rs.first))
          coef = coef * g.spaces[g.fields[legs[leg]].strands[rs.second].space].loop;
      accumulate(out, canonical(p), coef);
    }
  return out;
}

// The orbit of a partition under the permutations of the legs that preserve their fields, cached
// (the cache of these legs).
static const std::vector<Partition> &orbit(const std::vector<int> &legs, const Partition &part,
    std::map<Partition, std::vector<Partition>> &cache) {
  const auto it = cache.find(part);
  if (it != cache.end()) return it->second;
  const int n = (int)legs.size();
  std::vector<int> p(n);
  for (int i = 0; i < n; ++i) p[i] = i;
  std::set<Partition> orb;
  do {
    bool ok = true;
    for (int i = 0; i < n && ok; ++i) ok = legs[p[i]] == legs[i];
    if (!ok) continue;
    Partition img = part;
    for (auto &b : img)
      for (auto &e : b) e.first = p[e.first];
    orb.insert(canonical(img));
  } while (std::next_permutation(p.begin(), p.end()));
  const std::vector<Partition> r(orb.begin(), orb.end());
  for (const auto &q : r) cache[q] = r;
  return cache[part];
}

// The means over the orbits of the partitions under the permutations of the legs that preserve
// their fields: (mean, orbit) for every orbit with a nonzero sum of coefficients.
static std::vector<std::pair<Poly, const std::vector<Partition> *>> orbit_means(
    const std::vector<int> &legs, const TensorMap &t,
    std::map<Partition, std::vector<Partition>> &cache) {
  std::map<Partition, std::pair<Poly, const std::vector<Partition> *>> orbits;
  for (const auto &x : t) {
    const std::vector<Partition> &orb = orbit(legs, x.first, cache);
    auto &o = orbits[orb[0]];
    o.first += x.second;
    o.second = &orb;
  }
  std::vector<std::pair<Poly, const std::vector<Partition> *>> out;
  for (auto &o : orbits)
    if (!o.second.first.zero())
      out.emplace_back(o.second.first * Poly::constant(rat(1, (i128)o.second.second->size())),
        o.second.second);
  return out;
}

// The average over the permutations of the legs that preserve their fields: on every orbit of
// partitions the mean of the coefficients.
static TensorMap symmetrize(const std::vector<int> &legs, const TensorMap &t,
    std::map<Partition, std::vector<Partition>> &cache) {
  TensorMap out;
  for (const auto &o : orbit_means(legs, t, cache))
    for (const auto &q : *o.second) out.emplace(q, o.first);
  return out;
}

// The Gauss-Jordan elimination of theories/strands.py (solve: monomial pivots, preferably numbers)
// on the structures of a basis, carried on the identity so that its matrix E is kept: the
// coefficients of a tensor are then the first rows of E times its column, which the other rows must
// annihilate.
static Prepared prepare_basis(const std::vector<TensorMap> &basis) {
  Prepared pr;
  const int n = (int)basis.size();
  std::set<Partition> rs;
  for (const auto &b : basis)
    for (const auto &x : b) rs.insert(x.first);
  pr.rows.assign(rs.begin(), rs.end());
  const size_t R = pr.rows.size();
  std::vector<std::vector<Poly>> M(R, std::vector<Poly>(n + R));
  for (size_t i = 0; i < R; ++i) {
    for (int j = 0; j < n; ++j) {
      const auto it = basis[j].find(pr.rows[i]);
      if (it != basis[j].end()) M[i][j] = it->second;
    }
    M[i][n + i] = Poly::constant(rat(1));
  }
  try {
    size_t r = 0;
    for (int col = 0; col < n; ++col) {
      long piv = -1;
      for (size_t i = r; i < R; ++i)
        if (M[i][col].unit()
            && (piv < 0 || (M[piv][col].has_symbols() && !M[i][col].has_symbols())))
          piv = (long)i;
      if (piv < 0) {
        for (size_t i = r; i < R; ++i)
          if (!M[i][col].zero())
            throw Error("no monomial pivot for structure " + std::to_string(col));
        throw Error("the structures of the basis are not independent");
      }
      std::swap(M[r], M[piv]);
      const Poly inv = M[r][col].inverse();
      for (auto &x : M[r]) x = x * inv;
      for (size_t i = 0; i < R; ++i)
        if (i != r && !M[i][col].zero()) {
          const Poly f = M[i][col];
          for (size_t j = 0; j < n + R; ++j)
            if (!M[r][j].zero()) M[i][j] = M[i][j] - f * M[r][j];
        }
      ++r;
    }
  } catch (const Error &e) {
    pr.error = e.what();
    return pr;
  }
  for (size_t i = 0; i < R; ++i) pr.E.emplace_back(M[i].begin() + n, M[i].end());
  return pr;
}

// The tensor with the external map of each leg's field applied.
static TensorMap prepare(const Group &g, const std::vector<int> &legs, TensorMap t) {
  for (size_t k = 0; k < legs.size(); ++k) {
    const auto it = g.external.find(legs[k]);
    if (it != g.external.end()) t = attach(g, legs, t, (int)k, g.tensors[it->second]);
  }
  return t;
}

bool Projector::project(const Group &g, const std::vector<int> &legs, const TensorMap &tensor,
    int *basis, std::vector<Poly> &coefs, std::string *err) {
  *basis = -1;
  coefs.clear();
  try {
    for (size_t b = 0; b < g.bases.size(); ++b) {
      const Basis &B = g.bases[b];
      const std::vector<int> &blegs = g.tensors[B.structures[0]].legs;
      std::vector<int> x = blegs, y = legs;
      std::sort(x.begin(), x.end());
      std::sort(y.begin(), y.end());
      if (x != y) continue;
      std::vector<int> legmap(legs.size());
      std::vector<char> used(blegs.size(), 0);
      for (size_t k = 0; k < legs.size(); ++k)
        for (size_t q = 0; q < blegs.size(); ++q)
          if (blegs[q] == legs[k] && !used[q]) {
            used[q] = 1;
            legmap[k] = (int)q;
            break;
          }
      // The tensor on the legs of the basis, after the external maps (copied only if they act).
      bool identity = true, maps = false;
      for (size_t k = 0; k < legmap.size(); ++k) identity = identity && legmap[k] == (int)k;
      for (const int f : blegs) maps = maps || g.external.count(f);
      TensorMap R;
      const TensorMap *src = &tensor;
      if (!identity || maps) {
        R = prepare(g, blegs, identity ? tensor : relabel(tensor, legmap));
        src = &R;
      }
      auto &orbits = orbits_[blegs];
      auto it = prepared_.find((int)b);
      if (it == prepared_.end()) {
        std::vector<TensorMap> T;
        for (const int s : B.structures) {
          T.push_back(prepare(g, blegs, tensor_of(g.tensors[s])));
          if (B.symmetrize) T.back() = symmetrize(blegs, T.back(), orbits);
        }
        it = prepared_.emplace((int)b, prepare_basis(T)).first;
      }
      const Prepared &pr = it->second;
      if (!pr.error.empty()) throw Error(pr.error);
      // The column of the tensor on the rows of the basis (symmetrized: the mean of the orbit of
      // each row); nothing outside them.
      std::vector<const Poly *> col(pr.rows.size(), nullptr);
      auto place = [&](const Partition &q, const Poly *c) {
        const auto r = std::lower_bound(pr.rows.begin(), pr.rows.end(), q);
        if (r == pr.rows.end() || *r != q) {
          const std::string res = c->str();
          throw Error("the tensor is not in the span of the basis (residual " + res + ")");
        }
        col[r - pr.rows.begin()] = c;
      };
      std::vector<std::pair<Poly, const std::vector<Partition> *>> means;
      if (B.symmetrize) {
        means = orbit_means(blegs, *src, orbits);
        for (const auto &o : means)
          for (const auto &q : *o.second) place(q, &o.first);
      } else
        for (const auto &z : *src) place(z.first, &z.second);
      for (size_t i = 0; i < pr.E.size(); ++i) {
        Poly c;
        for (size_t k = 0; k < col.size(); ++k) {
          const Poly &e = pr.E[i][k];
          if (!col[k] || e.zero()) continue;
          if (e.unit() && !e.has_symbols()) {
            const Rat &f = e.t.begin()->second;
            for (const auto &x : col[k]->t) add_term(c.t, x.first, x.second * f);
          } else c += e * *col[k];
        }
        if (i < B.structures.size()) coefs.push_back(c);
        else if (!c.zero())
          throw Error("the tensor is not in the span of the basis (residual " + c.str() + ")");
      }
      *basis = (int)b;
      return true;
    }
  } catch (const Error &e) {
    *err = e.what();
    return false;
  } catch (const std::bad_alloc &) {
    *err = "out of memory";
    return false;
  }
  return true;
}

std::string format_partition(const Group &g, const std::vector<int> &legs, const Partition &p) {
  if (p.empty()) return "(none)";
  std::string out;
  for (size_t b = 0; b < p.size(); ++b) {
    if (b) out += " | ";
    for (size_t q = 0; q < p[b].size(); ++q) {
      const End &e = p[b][q];
      const auto &sts = g.fields[legs[e.first]].strands;
      if (q) out += " ";
      out += std::to_string(e.first) + (sts.size() == 1 ? "" : "." + sts[e.second].name);
    }
  }
  return out;
}
} // namespace strands

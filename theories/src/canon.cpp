/*
    canon.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Implementation of canon.h.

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

#include "canon.h"
#include <algorithm>
#include <tuple>

namespace rebar {
void Vocabulary::freeze() {
  std::sort(labels_.begin(), labels_.end());
  labels_.erase(std::unique(labels_.begin(), labels_.end()), labels_.end());
  std::sort(colours_.begin(), colours_.end());
  colours_.erase(std::unique(colours_.begin(), colours_.end()), colours_.end());
  texts_.clear();
  for (const auto &l : labels_) {
    std::string s = l.first;
    for (const auto &a : l.second) s += "/" + a.first + ":" + a.second;
    texts_.push_back(s);
  }
}

int Vocabulary::label_id(const Label &l) const {
  const auto it = std::lower_bound(labels_.begin(), labels_.end(), l);
  return it == labels_.end() || *it != l ? -1 : (int)(it - labels_.begin());
}

int Vocabulary::colour_id(const std::string &c) const {
  const auto it = std::lower_bound(colours_.begin(), colours_.end(), c);
  return it == colours_.end() || *it != c ? -1 : (int)(it - colours_.begin());
}

// The dense ranks of the signatures, in their order (identifier.py _rank); the number of distinct
// ones in *cells.
template <class Sig>
static std::vector<int> ranks(const std::vector<Sig> &sigs, int *cells) {
  const int n = (int)sigs.size();
  std::vector<int> idx(n), out(n);
  for (int i = 0; i < n; ++i) idx[i] = i;
  std::sort(idx.begin(), idx.end(), [&](int a, int b) { return sigs[a] < sigs[b]; });
  int r = -1;
  for (int k = 0; k < n; ++k) {
    if (k == 0 || sigs[idx[k - 1]] < sigs[idx[k]]) ++r;
    out[idx[k]] = r;
  }
  *cells = r + 1;
  return out;
}

namespace {
// The search of identifier.py canonical on one graph.
struct Search {
  int n = 0;
  const std::vector<int> *label = nullptr;
  std::vector<std::vector<int>> loops, ts;
  // Per vertex its neighbours (j, rank of the colours of the edges to j).
  std::vector<std::vector<std::pair<int, int>>> nb;
  // The pairs of adjacent vertices (a < b) and the rank of the colours of their edges.
  std::vector<std::array<int, 3>> pairs;
  std::vector<int> best, cur;
  long nbest = 0;
  std::vector<int> refine(std::vector<int> col) const {
    int ncells = 0, k = 0;
    {
      std::vector<int> c2 = col;
      std::sort(c2.begin(), c2.end());
      ncells = (int)(std::unique(c2.begin(), c2.end()) - c2.begin());
    }
    std::vector<std::pair<int, std::vector<std::pair<int, int>>>> sigs(n);
    for (;;) {
      for (int i = 0; i < n; ++i) {
        sigs[i].first = col[i];
        auto &s = sigs[i].second;
        s.clear();
        for (const auto &x : nb[i]) s.emplace_back(col[x.first], x.second);
        std::sort(s.begin(), s.end());
      }
      std::vector<int> nw = ranks(sigs, &k);
      if (k == ncells) return nw;
      col.swap(nw);
      ncells = k;
    }
  }
  void encode(const std::vector<int> &col) {
    std::vector<int> perm(n), pos(n);
    for (int i = 0; i < n; ++i) perm[i] = i;
    std::sort(perm.begin(), perm.end(), [&](int a, int b) { return col[a] < col[b]; });
    for (int p = 0; p < n; ++p) pos[perm[p]] = p;
    cur.clear();
    cur.push_back(n);
    for (int p = 0; p < n; ++p) {
      cur.push_back((*label)[perm[p]]);
      for (const int c : loops[perm[p]]) cur.push_back(c + 1);
      cur.push_back(0);
    }
    std::vector<std::array<int, 3>> ed;
    for (const auto &e : pairs)
      ed.push_back({std::min(pos[e[0]], pos[e[1]]), std::max(pos[e[0]], pos[e[1]]), e[2]});
    std::sort(ed.begin(), ed.end());
    for (const auto &e : ed) {
      cur.push_back(e[0]);
      cur.push_back(e[1]);
      for (const int c : ts[e[2]]) cur.push_back(c + 1);
      cur.push_back(0);
    }
    if (nbest == 0 || cur < best) {
      best = cur;
      nbest = 1;
    } else if (cur == best) ++nbest;
  }
  void search(const std::vector<int> &col0) {
    const std::vector<int> col = refine(col0);
    // The target cell: the first smallest one with more than one vertex.
    std::vector<int> size(n, 0);
    for (int i = 0; i < n; ++i) ++size[col[i]];
    int target = -1;
    for (int c = 0; c < n; ++c)
      if (size[c] > 1 && (target < 0 || size[c] < size[target])) target = c;
    if (target < 0) {
      encode(col);
      return;
    }
    std::vector<int> nw(n);
    for (int v = 0; v < n; ++v) {
      if (col[v] != target) continue;
      for (int i = 0; i < n; ++i) nw[i] = 2 * col[i] + (i == v || col[i] != target ? 0 : 1);
      search(nw);
    }
  }
};
} // namespace

long canonical(const CGraph &g, std::vector<int> *key) {
  Search s;
  s.n = (int)g.label.size();
  key->clear();
  if (s.n == 0) {
    key->push_back(0);
    return 1;
  }
  s.label = &g.label;
  s.loops.assign(s.n, {});
  std::vector<std::tuple<int, int, int>> es;
  for (const auto &e : g.edges)
    if (e[0] == e[1]) s.loops[e[0]].push_back(e[2]);
    else es.emplace_back(std::min(e[0], e[1]), std::max(e[0], e[1]), e[2]);
  for (auto &l : s.loops) std::sort(l.begin(), l.end());
  std::sort(es.begin(), es.end());
  // The pairs with the sorted colours of their edges, the colour tuples ranked.
  std::vector<std::pair<std::pair<int, int>, std::vector<int>>> pc;
  for (size_t k = 0; k < es.size(); ++k) {
    const int a = std::get<0>(es[k]), b = std::get<1>(es[k]);
    if (k == 0 || std::get<0>(es[k - 1]) != a || std::get<1>(es[k - 1]) != b)
      pc.emplace_back(std::make_pair(a, b), std::vector<int>());
    pc.back().second.push_back(std::get<2>(es[k]));
  }
  for (const auto &x : pc) s.ts.push_back(x.second);
  std::sort(s.ts.begin(), s.ts.end());
  s.ts.erase(std::unique(s.ts.begin(), s.ts.end()), s.ts.end());
  s.nb.assign(s.n, {});
  for (const auto &x : pc) {
    const int t = (int)(std::lower_bound(s.ts.begin(), s.ts.end(), x.second) - s.ts.begin());
    s.pairs.push_back({x.first.first, x.first.second, t});
    s.nb[x.first.first].emplace_back(x.first.second, t);
    s.nb[x.first.second].emplace_back(x.first.first, t);
  }
  // The first colouring: label, self-loops, the sorted colour tuples of the neighbours.
  std::vector<std::tuple<int, std::vector<int>, std::vector<int>>> sig(s.n);
  for (int i = 0; i < s.n; ++i) {
    std::vector<int> t;
    for (const auto &x : s.nb[i]) t.push_back(x.second);
    std::sort(t.begin(), t.end());
    sig[i] = std::make_tuple(g.label[i], s.loops[i], t);
  }
  int cells;
  s.search(ranks(sig, &cells));
  *key = s.best;
  return s.nbest;
}

std::string identifier_text(const std::vector<int> &key, const Vocabulary &voc,
    const std::vector<std::string> &decorations) {
  const int n = key[0];
  size_t k = 1;
  std::string s = "[V=";
  std::vector<std::array<int, 3>> edges;
  for (int i = 0; i < n; ++i) {
    if (i) s += ",";
    s += voc.label_text(key[k++]);
    for (; key[k]; ++k) edges.push_back({i, i, key[k] - 1});
    ++k;
  }
  while (k < key.size()) {
    const int i = key[k], j = key[k + 1];
    for (k += 2; key[k]; ++k) edges.push_back({i, j, key[k] - 1});
    ++k;
  }
  std::sort(edges.begin(), edges.end());
  for (size_t e = 0; e < edges.size(); ++e)
    s += (e ? "," : ";E=") + std::to_string(edges[e][0]) + "-" + std::to_string(edges[e][1]) + ":"
      + voc.colour_text(edges[e][2]);
  for (size_t d = 0; d < decorations.size(); ++d) s += (d ? "," : ";D=") + decorations[d];
  return s + "]";
}
} // namespace rebar

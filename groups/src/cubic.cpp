/*
    cubic.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The weights of the cubic anisotropy, exact in N, by a frontier
    (transfer-matrix) count, with the exact checks of every class.

    Vertex tensor (u = g/8pi as in the ledger): u S_abcd + v d_abcd, with
    S = (d_ab d_cd + d_ac d_bd + d_ad d_bc)/3 and d_abcd = 1 iff
    a = b = c = d. Expanded, every vertex is one of the three pairings of
    its legs (weight u/3) or the star d_abcd (weight v); a choice at all V
    vertices joins the half-edges into index components, each closed one
    giving a factor N. With cnt(t, k, j) the number of choices with k
    stars and j closed components whose external legs end in two
    components (t = 0; summed over the labellings of the legs this is S
    with coefficient 1) or in one (t = 1, d_abcd),
      Sym T_G = sum_(k,j) u^(V-k) v^k N^j 3^-(V-k)
                  [cnt(0, k, j) S + cnt(1, k, j) d]               (Gamma4)
      T_G     = sum_(k,j) u^(V-k) v^k N^j 3^-(V-k) cnt(0, k, j) delta_ab
                                                                  (Gamma2)
    so that w(t, k, j) = 3^-(V-k) cnt(t, k, j), and at v = 0 the class
    weight S_G w(0, 0, j) N^j is the ledger's O(N) weight polynomial.

    The count: the vertices in the order of vertex_order; a state is the
    set partition of the cut lines (from processed to unprocessed
    vertices) and of the legs into index components, and carries cnt(k, j)
    so far. Adding a vertex joins its half-edges (old cut lines, new cut
    lines, legs, self-loops) by one of the four choices; a component left
    with no cut line and no leg is closed (j + 1).

    Exact checks of every class: v = 0 gives the ledger's weight
    polynomial; at N = 1 every choice is counted once, sum_(t,j)
    cnt(t, k, j) = binom(V, k) 3^(V-k); at N = 2 the weights obey the
    symmetry (u, v) -> (u + 3v/2, -v) of Carmona, Pelissetto and Vicari,
    PRB 61 (2000) 15136, eq. 2.18: A(u + 3v/2, -v) = A + 3B/2 and
    B(u + 3v/2, -v) = -B for the coefficients A of S and B of d (for the
    two-point graphs, A alone is invariant).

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

// The three pairings of the four half-edges of a vertex.
static const int PAIRINGS[3][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}};

bool CubicCounter::run(const Graph &g, Counts &out, std::string *err) {
  // The closed index components are line-disjoint closed walks: at most l - V + 1 of them.
  const int V = g.V, E = g.E, J = g.l - g.V + 3, A = (V + 1) * J;
  int jtop = 0; // the largest closed count reached so far
  int ord[MAXV];
  const int wmax = vertex_order(g, ord);
  max_width = std::max(max_width, wmax);
  // A state key holds 4 bits per element, cut lines and legs.
  if (wmax + E > 16) { *err = "cut too wide for a 64-bit state"; return false; }
  // The legs get their ids in vertex order.
  int leg0[MAXV], nl = 0;
  for (int v = 0; v < V; ++v) {
    leg0[v] = nl;
    nl += g.ext[v];
  }
  int cutv[16], w = 0; // the unprocessed endpoint of each cut position
  bool done[MAXV] = {false};
  // The initial state: no cut lines, every leg its own block.
  uint64_t key0 = 0;
  for (int e = 0; e < E; ++e) key0 |= (uint64_t)e << (4 * e);
  keys_.assign(1, key0);
  arr_.assign(A, 0);
  arr_[0] = 1;
  for (int t = 0; t < V; ++t) {
    const int v = ord[t];
    done[v] = true;
    // The four half-edges of v, by kind hk: 0 old cut position hx, 1 new line hx, 2 leg hx,
    // 3 self-loop hx.
    int hk[4], hx[4], ns = 0, ncut[16], nw = 0, nnew = 0, nself = 0, keep[16], nkeep = 0;
    for (int p = 0; p < w; ++p)
      if (cutv[p] == v) {
        hk[ns] = 0;
        hx[ns] = p;
        ++ns;
      } else {
        keep[nkeep++] = p;
        ncut[nw++] = cutv[p];
      }
    for (int u = 0; u < V; ++u)
      if (!done[u])
        for (int r = 0; r < g.m[v][u]; ++r) {
          hk[ns] = 1;
          hx[ns] = nnew++;
          ++ns;
          ncut[nw++] = u;
        }
    for (int r = 0; r < g.ext[v]; ++r) {
      hk[ns] = 2;
      hx[ns] = leg0[v] + r;
      ++ns;
    }
    for (int r = 0; r < g.sl[v]; ++r) {
      hk[ns] = 3;
      hx[ns] = nself;
      ++ns;
      hk[ns] = 3;
      hx[ns] = nself;
      ++ns;
      ++nself;
    }
    if (ns != 4 || nw + E > 16) { *err = "inconsistent half-edges or cut too wide"; return false; }
    idx_.clear();
    nkeys_.clear();
    narr_.clear();
    int jnew = jtop;
    const int nst = (int)keys_.size();
    for (int s = 0; s < nst; ++s) {
      const uint64_t key = keys_[s];
      const size_t src = (size_t)s * A;
      // Decoding: the blocks 0..15 of the old elements; fresh blocks 16.. for the new lines, 24..
      // for the self-loops.
      int lab[32];
      for (int p = 0; p < w; ++p) lab[p] = (int)((key >> (4 * p)) & 15);
      for (int e = 0; e < E; ++e) lab[16 + e] = (int)((key >> (4 * (w + e))) & 15);
      int hb[4];
      for (int i = 0; i < 4; ++i)
        hb[i] = hk[i] == 0 ? lab[hx[i]] : hk[i] == 1 ? 16 + hx[i] : hk[i] == 2 ? lab[16 + hx[i]]
            : 24 + hx[i];
      for (int c = 0; c < 4; ++c) {
        int par[32];
        for (int i = 0; i < 32; ++i) par[i] = i;
        auto find = [&](int x) {
          while (par[x] != x) x = par[x] = par[par[x]];
          return x;
        };
        auto join = [&](int a, int b) {
          a = find(a);
          b = find(b);
          if (a != b) par[a] = b;
        };
        if (c < 3) {
          join(hb[PAIRINGS[c][0]], hb[PAIRINGS[c][1]]);
          join(hb[PAIRINGS[c][2]], hb[PAIRINGS[c][3]]);
        } else {
          join(hb[0], hb[1]);
          join(hb[0], hb[2]);
          join(hb[0], hb[3]);
        }
        // The new elements: the kept cut positions, the new lines, the legs.
        int el[16], ne = 0;
        for (int q = 0; q < nkeep; ++q) el[ne++] = find(lab[keep[q]]);
        for (int q = 0; q < nnew; ++q) el[ne++] = find(16 + q);
        for (int e = 0; e < E; ++e) el[ne++] = find(lab[16 + e]);
        // Closed: the roots of v's half-edges that are not among the new elements, once each.
        int closed = 0, seen[4], nseen = 0;
        for (int i = 0; i < 4; ++i) {
          const int r = find(hb[i]);
          bool dup = false;
          for (int q = 0; q < nseen; ++q)
            if (seen[q] == r) dup = true;
          if (dup) continue;
          seen[nseen++] = r;
          bool live = false;
          for (int q = 0; q < ne; ++q)
            if (el[q] == r) { live = true; break; }
          if (!live) ++closed;
        }
        // The canonical key: blocks numbered by first occurrence.
        int map[32], nb = 0;
        for (int i = 0; i < 32; ++i) map[i] = -1;
        uint64_t nk = 0;
        for (int q = 0; q < ne; ++q) {
          if (map[el[q]] < 0) map[el[q]] = nb++;
          nk |= (uint64_t)map[el[q]] << (4 * q);
        }
        int id;
        const auto it = idx_.find(nk);
        if (it == idx_.end()) {
          id = (int)nkeys_.size();
          idx_.emplace(nk, id);
          nkeys_.push_back(nk);
          narr_.resize(narr_.size() + A, 0);
        } else id = it->second;
        const size_t dst = (size_t)id * A;
        const int dk = c == 3 ? 1 : 0;
        if (jtop + closed >= J) {
          *err = "more closed components than the cyclomatic bound";
          return false;
        }
        // Here k is at most the number of vertices processed so far.
        for (int k = 0; k <= t; ++k)
          for (int j = 0; j <= jtop; ++j) {
            const uint64_t x = arr_[src + k * J + j];
            if (x) narr_[dst + (k + dk) * J + j + closed] += x;
          }
        jnew = std::max(jnew, jtop + closed);
      }
    }
    jtop = jnew;
    keys_.swap(nkeys_);
    arr_.swap(narr_);
    w = nw;
    std::copy(ncut, ncut + nw, cutv);
    max_states = std::max(max_states, (int)keys_.size());
  }
  if (w != 0) { *err = "cut lines left after the last vertex"; return false; }
  out.reset(V, J, E);
  for (size_t s = 0; s < keys_.size(); ++s) {
    const uint64_t key = keys_[s];
    int t = 0;
    if (E == 4) {
      const int a = key & 15, b = (key >> 4) & 15, c = (key >> 8) & 15, d = (key >> 12) & 15;
      if (a == b && b == c && c == d) t = 1;
      else {
        // Otherwise two pairs.
        int cnt[4] = {0, 0, 0, 0};
        cnt[a]++;
        cnt[b]++;
        cnt[c]++;
        cnt[d]++;
        for (int i = 0; i < 4; ++i)
          if (cnt[i] != 0 && cnt[i] != 2) { *err = "legs in odd components"; return false; }
      }
    } else if ((key & 15) != ((key >> 4) & 15)) {
      *err = "legs in different components";
      return false;
    }
    for (int k = 0; k <= V; ++k)
      for (int j = 0; j < J; ++j) out.at(t, k, j) += arr_[s * A + k * J + j];
  }
  return true;
}

unsigned cubic_checks(const Counts &c, const std::vector<Q> &wp, const Q &S) {
  const int V = c.V, J = c.J;
  unsigned bad = 0;
  // v = 0: cnt(0, 0, j) = 3^V wp_j / S and cnt(1, 0, j) = 0.
  bool good = (int)wp.size() <= J;
  const i128 p3 = ipow(3, V);
  for (int j = 0; j < J && good; ++j) {
    const Q x = j < (int)wp.size() ? wp[j] : Q();
    if (x.p * S.q * p3 != x.q * S.p * (i128)c.at(0, 0, j) || c.at(1, 0, j)) good = false;
  }
  if (!good) bad |= CHECK_V0;
  // N = 1: every choice counted once.
  for (int k = 0; k <= V; ++k) {
    i128 s = 0;
    for (int t = 0; t < 2; ++t)
      for (int j = 0; j < J; ++j) s += c.at(t, k, j);
    if (s != binom(V, k) * ipow(3, V - k)) bad |= CHECK_ID1;
  }
  // N = 2: with a_k, b_k = 3^V times the coefficients of u^(V-k) v^k of A and B,
  // 2^V A(u + 3v/2, -v) = 2^V A + 3 2^(V-1) B, 2^V B(u + 3v/2, -v) = -2^V B.
  i128 al[MAXV + 1], be[MAXV + 1];
  for (int k = 0; k <= V; ++k) {
    al[k] = be[k] = 0;
    for (int j = 0; j < J; ++j) {
      al[k] += (i128)c.at(0, k, j) << j;
      be[k] += (i128)c.at(1, k, j) << j;
    }
    al[k] *= ipow(3, k);
    be[k] *= ipow(3, k);
  }
  for (int m = 0; m <= V; ++m) {
    i128 la = 0, lb = 0;
    for (int k = 0; k <= m; ++k) {
      const i128 f = (k % 2 ? -1 : 1) * binom(V - k, m - k) * ipow(3, m - k) * ipow(2, V - (m - k));
      la += al[k] * f;
      lb += be[k] * f;
    }
    if (la != al[m] * ipow(2, V) + 3 * be[m] * ipow(2, V - 1) || lb != -be[m] * ipow(2, V))
      bad |= CHECK_ID2;
  }
  return bad;
}

void cubic_weights(const Counts &c, std::vector<long double> &w) {
  const int V = c.V, J = c.J;
  w.assign((size_t)2 * (V + 1) * J, 0);
  for (int t = 0; t < 2; ++t)
    for (int k = 0; k <= V; ++k) {
      const long double d = powl(3.0L, V - k);
      for (int j = 0; j < J; ++j)
        w[((size_t)t * (V + 1) + k) * J + j] = (long double)c.at(t, k, j) / d;
    }
}

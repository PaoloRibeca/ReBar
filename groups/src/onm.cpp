/*
    onm.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The weights of the O(n) x O(m) model (the bifundamental, n spin
    components times m flavours; m = 2 for the frustrated magnets), exact
    in n for a fixed integer m, by a frontier count, with the exact checks
    of every class.

    Vertex tensor (Pelissetto, Rossi and Vicari, PRB 63 (2001) 140414;
    u, v = g/8pi as in the ledger): u E_u + v E_v, with E_u the S of
    O(nm), E_u = (1/3) sum_P d^s_P d^f_P, and E_v = B - E_u,
    B = (1/6) sum_(P != Q) d^s_P d^f_Q, P and Q pairings of the four legs
    on the spin and flavour indices. Every vertex is then a pair (P, Q),
    with weight (u - v)/3 if P = Q (diagonal) and v/6 if not. The spin and
    flavour strands are followed separately, as two perfect matchings of
    the cut lines and the legs; a closed spin loop gives n, a closed
    flavour loop m. cnt(t, o, j) counts the choices with o off-diagonal
    vertices and j closed spin loops, the factor m^(flavour loops)
    included, by the external structure: for the four-point graphs t = 0
    if the spin and flavour pairings of the legs agree (symmetrised: E_u),
    t = 1 if they differ (B = E_u + E_v); t = 0 for the two-point graphs.
    Expanding ((u - v)/3)^(V-o) (v/6)^o, the coefficient of u^(V-r) v^r is
      w(t', r, j) = sum_(o<=r) X(t', o, j) 2^(V-o) binom(V-o, r-o)
                    (-1)^(r-o) / 6^V
    with X(0) = cnt(0) + cnt(1) for E_u (t' = 0) and X(1) = cnt(1) for E_v
    (t' = 1).

    Exact checks of every class: v = 0 (o = 0) gives the ledger's O(nm)
    weight polynomial at N = nm; at n = 1, where E_v vanishes, the sum
    over the structures is u^V times the O(m) weight.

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

// The three pairings of the four half-edges of a vertex.
static const int PAIRINGS[3][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}};

bool OnmCounter::run(const Graph &g, int m, Counts &out, std::string *err) {
  const int V = g.V, E = g.E, J = g.l - g.V + 3, A = (V + 1) * J;
  uint64_t mpow[32];
  mpow[0] = 1;
  for (int i = 1; i < 32; ++i) mpow[i] = mpow[i - 1] * (uint64_t)m;
  int ord[MAXV];
  const int wmax = vertex_order(g, ord);
  max_width = std::max(max_width, wmax);
  if (wmax + E > 15) { *err = "cut too wide for a 64-bit matching"; return false; }
  int leg0[MAXV], nl = 0;
  for (int v = 0; v < V; ++v) {
    leg0[v] = nl;
    nl += g.ext[v];
  }
  int cutv[16], w = 0; // the unprocessed endpoint of each cut position
  bool done[MAXV] = {false};
  // The key, per strand type (spin in the low 64 bits, flavour in the high ones): 4 bits per
  // element (cut positions, then legs), its partner's index, 15 for a leg not reached yet.
  uint64_t k0 = 0;
  for (int e = 0; e < E; ++e) k0 |= (uint64_t)15 << (4 * e);
  keys_.assign(1, ((unsigned __int128)k0 << 64) | k0);
  arr_.assign(A, 0);
  arr_[0] = 1;
  int jtop = 0;
  for (int t = 0; t < V; ++t) {
    const int v = ord[t];
    done[v] = true;
    // Ids of v's half-edges: old cut positions p, new lines 16 + q (their far halves 20 + q), legs
    // 24 + r, self-loops 28 + 2r and 29 + 2r.
    int hid[4], ns = 0, ncut[16], nw = 0, nnew = 0, nself = 0, keep[16], nkeep = 0, nleg = 0;
    for (int p = 0; p < w; ++p)
      if (cutv[p] == v) hid[ns++] = p;
      else {
        keep[nkeep++] = p;
        ncut[nw++] = cutv[p];
      }
    for (int u = 0; u < V; ++u)
      if (!done[u])
        for (int r = 0; r < g.m[v][u]; ++r) {
          hid[ns++] = 16 + nnew++;
          ncut[nw++] = u;
        }
    for (int r = 0; r < g.ext[v]; ++r) hid[ns++] = 24 + nleg++;
    for (int r = 0; r < g.sl[v]; ++r) {
      hid[ns++] = 28 + 2 * nself;
      hid[ns++] = 29 + 2 * nself;
      ++nself;
    }
    if (ns != 4 || nw + E > 15) { *err = "inconsistent half-edges or cut too wide"; return false; }
    // The new index of every element: kept positions, far halves of the new lines, then the legs.
    int posmap[40];
    for (int i = 0; i < 40; ++i) posmap[i] = -1;
    for (int q = 0; q < nkeep; ++q) posmap[keep[q]] = q;
    for (int q = 0; q < nnew; ++q) posmap[20 + q] = nkeep + q;
    for (int e = 0; e < E; ++e) posmap[w + e] = nw + e;
    idx_.clear();
    nkeys_.clear();
    narr_.clear();
    int jnew = jtop;
    const int nst = (int)keys_.size();
    for (int s = 0; s < nst; ++s) {
      const size_t src = (size_t)s * A;
      uint64_t nk2[2][3];
      int cl[2][3];
      // x = 0 spin, 1 flavour; c the pairing chosen at v for that strand type.
      for (int x = 0; x < 2; ++x) {
        const uint64_t key = (uint64_t)(keys_[s] >> (64 * x));
        for (int c = 0; c < 3; ++c) {
          int par[40];
          for (int i = 0; i < 40; ++i) par[i] = -1;
          for (int i = 0; i < w + E; ++i) {
            const int y = (int)((key >> (4 * i)) & 15);
            if (y != 15) par[i] = y;
          }
          for (int q = 0; q < nnew; ++q) {
            par[16 + q] = 20 + q;
            par[20 + q] = 16 + q;
          }
          for (int r = 0; r < nleg; ++r) {
            const int e = leg0[v] + r;
            par[24 + r] = w + e;
            par[w + e] = 24 + r;
          }
          for (int r = 0; r < nself; ++r) {
            par[28 + 2 * r] = 29 + 2 * r;
            par[29 + 2 * r] = 28 + 2 * r;
          }
          int closed = 0;
          for (int jj = 0; jj < 2; ++jj) {
            const int a = hid[PAIRINGS[c][2 * jj]], b = hid[PAIRINGS[c][2 * jj + 1]], pa = par[a],
              pb = par[b];
            if (pa == b) ++closed;
            else {
              par[pa] = pb;
              par[pb] = pa;
            }
          }
          uint64_t nk = 0;
          for (int q = 0; q < nkeep; ++q) nk |= (uint64_t)posmap[par[keep[q]]] << (4 * q);
          for (int q = 0; q < nnew; ++q) nk |= (uint64_t)posmap[par[20 + q]] << (4 * (nkeep + q));
          for (int e = 0; e < E; ++e) {
            const int y = par[w + e];
            nk |= (uint64_t)(y < 0 ? 15 : posmap[y]) << (4 * (nw + e));
          }
          nk2[x][c] = nk;
          cl[x][c] = closed;
        }
      }
      for (int P = 0; P < 3; ++P)
        for (int Qf = 0; Qf < 3; ++Qf) {
          const unsigned __int128 key = ((unsigned __int128)nk2[1][Qf] << 64) | nk2[0][P];
          int id;
          const auto it = idx_.find(key);
          if (it == idx_.end()) {
            id = (int)nkeys_.size();
            idx_.emplace(key, id);
            nkeys_.push_back(key);
            narr_.resize(narr_.size() + A, 0);
          } else id = it->second;
          const size_t dst = (size_t)id * A;
          const int dk = P != Qf, js = cl[0][P];
          const uint64_t f = mpow[cl[1][Qf]];
          if (jtop + js >= J) {
            *err = "more closed spin loops than the cyclomatic bound";
            return false;
          }
          for (int k = 0; k <= t; ++k)
            for (int j = 0; j <= jtop; ++j) {
              const uint64_t xx = arr_[src + k * J + j];
              if (xx) narr_[dst + (k + dk) * J + j + js] += xx * f;
            }
          jnew = std::max(jnew, jtop + js);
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
    const uint64_t ks = (uint64_t)keys_[s], kf = (uint64_t)(keys_[s] >> 64);
    // The partner of leg 0 (element 0 at the end) in the spin and in the flavour matching.
    const int t = E == 4 && (ks & 15) != (kf & 15) ? 1 : 0;
    for (int k = 0; k <= V; ++k)
      for (int j = 0; j < J; ++j) out.at(t, k, j) += arr_[s * A + k * J + j];
  }
  return true;
}

unsigned onm_checks(const Counts &c, int m, const std::vector<Q> &wp, const Q &S) {
  const int V = c.V, J = c.J;
  unsigned bad = 0;
  // v = 0: cnt(0, 0, j) = 3^V wp_j m^j / S and cnt(1, 0, j) = 0.
  bool good = (int)wp.size() <= J;
  for (int j = 0; j < J && good; ++j) {
    const Q x = j < (int)wp.size() ? wp[j] : Q();
    if (x.p * S.q * ipow(3, V) * ipow(m, j) != x.q * S.p * (i128)c.at(0, 0, j) || c.at(1, 0, j))
      good = false;
  }
  if (!good) bad |= CHECK_V0;
  // n = 1: sum_o C_o 2^(V-o) (u - v)^(V-o) v^o = 6^V T_O(m) u^V, with C_o = sum_(t,j) cnt(t, o, j)
  // and T_O(m) = wp(m) / S.
  Q on;
  for (int j = 0; j < (int)wp.size(); ++j) on = q_add(on, Q{wp[j].p * ipow(m, j), wp[j].q});
  on = q_norm(Q{on.p * S.q, on.q * S.p});
  for (int r = 0; r <= V; ++r) {
    i128 lhs = 0;
    for (int o = 0; o <= r; ++o) {
      i128 C = 0;
      for (int t = 0; t < 2; ++t)
        for (int j = 0; j < J; ++j) C += c.at(t, o, j);
      lhs += C * ipow(2, V - o) * binom(V - o, r - o) * ((r - o) % 2 ? -1 : 1);
    }
    if (r == 0 ? lhs * on.q != ipow(6, V) * on.p : lhs != 0) bad |= CHECK_ID1;
  }
  return bad;
}

void onm_weights(const Counts &c, std::vector<long double> &w) {
  const int V = c.V, J = c.J;
  w.assign((size_t)2 * (V + 1) * J, 0);
  const long double d = (long double)ipow(6, V);
  for (int tp = 0; tp < 2; ++tp)
    for (int r = 0; r <= V; ++r)
      for (int j = 0; j < J; ++j) {
        i128 z = 0;
        for (int o = 0; o <= r; ++o) {
          const i128 X = (i128)c.at(1, o, j) + (tp == 0 ? (i128)c.at(0, o, j) : 0);
          z += X * ipow(2, V - o) * binom(V - o, r - o) * ((r - o) % 2 ? -1 : 1);
        }
        w[((size_t)tp * (V + 1) + r) * J + j] = (long double)z / d;
      }
}

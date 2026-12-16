/*
    wick4.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The Wick contractions of gen3.generate, one multiset of vertices at a
    time, in C++: the eta lines as labelled multigraphs over the points
    with their Wick multiplicity, enumerated lazily; the xi lines matched
    leg by leg and aggregated by edge set and number of closed O(N-1)
    index loops; the connectivity over the vertex instances; and a
    canonical form of every connected labelled graph (points coloured by
    their factors; L, LT, r2 and index-chain links as one code per pair)
    by individualisation-refinement, the minimum certificate over all the
    leaves of the search. The canonical forms are interned as class ids
    for the whole run; the driver (gen4fast.py) maps each class once to
    gen3.canon's key.

      wick4 IN OUT [SAMPLE]
    reads the multisets of IN (written by gen4fast.py) and writes to OUT,
    per multiset, the line "M idx entries contractions labelled ms",
    preceded by "C id k (a b t)^k" for every new class (a representative
    edge list, t = 0 for L, 1 for LT) and followed by its entries
    "id loops weight"; with SAMPLE > 0 every SAMPLE-th labelled graph is
    also written as "S id k (a b t)^k", for the driver to check against
    gen3.canon. Progress goes to stderr.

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

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <sys/resource.h>

typedef __int128 i128;
typedef std::vector<std::pair<int, int>> Edges;

// Bit fields of the code of a pair of points.
static const int SH_L = 0, SH_LT = 4, SH_R2 = 8, SH_CH = 10;

static double now() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static long maxrss_mb() {
  rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  return ru.ru_maxrss / 1024;
}

static void die(const char *where, const char *what) {
  fprintf(stderr, "wick4: %s: %s\n", where, what);
  exit(2);
}

static std::string i128_str(i128 x) {
  if (x == 0) return "0";
  bool neg = x < 0;
  if (neg) x = -x;
  std::string s;
  while (x > 0) {
    s.push_back((char)('0' + (int)(x % 10)));
    x /= 10;
  }
  if (neg) s.push_back('-');
  std::reverse(s.begin(), s.end());
  return s;
}

// A multiset as written by the driver.
struct Problem {
  long idx = 0;
  int n = 0, nv = 0;
  std::vector<int> col, inst, epts, xpt, xpart;
  Edges r2, ch;
};

static bool read_int(FILE *f, long &x) { return fscanf(f, "%ld", &x) == 1; }

static bool read_problem(FILE *f, Problem &P) {
  char tag[4];
  if (fscanf(f, "%3s", tag) != 1) return false;
  if (tag[0] != 'M') die(__func__, "expected M");
  long a, b, n, nv;
  if (!read_int(f, P.idx) || !read_int(f, n) || !read_int(f, nv)) die(__func__, "bad header");
  P.n = (int)n;
  P.nv = (int)nv;
  P.col.assign(n, 0);
  P.inst.assign(n, 0);
  for (int i = 0; i < n; ++i) {
    if (!read_int(f, a)) die(__func__, "bad colours");
    P.col[i] = (int)a;
  }
  for (int i = 0; i < n; ++i) {
    if (!read_int(f, a)) die(__func__, "bad instances");
    P.inst[i] = (int)a;
  }
  long k;
  if (!read_int(f, k)) die(__func__, "bad eta count");
  P.epts.assign(k, 0);
  for (int i = 0; i < k; ++i) {
    if (!read_int(f, a)) die(__func__, "bad eta legs");
    P.epts[i] = (int)a;
  }
  if (!read_int(f, k)) die(__func__, "bad xi count");
  P.xpt.assign(k, 0);
  P.xpart.assign(k, 0);
  for (int i = 0; i < k; ++i) {
    if (!read_int(f, a) || !read_int(f, b)) die(__func__, "bad xi legs");
    P.xpt[i] = (int)a;
    P.xpart[i] = (int)b;
  }
  for (Edges *E : {&P.r2, &P.ch}) {
    if (!read_int(f, k)) die(__func__, "bad pair count");
    E->clear();
    for (int i = 0; i < k; ++i) {
      if (!read_int(f, a) || !read_int(f, b)) die(__func__, "bad pairs");
      E->emplace_back((int)a, (int)b);
    }
  }
  return true;
}

// Canonical form.
// Colour refinement to an equitable partition (cells ordered by their signatures, so the result
// does not depend on the labelling), then an exhaustive search over the first non-singleton cell;
// the form is the minimum leaf certificate (n, colours, diagonal codes, upper triangle of the codes
// in the leaf order).
static const int MAXN = 32;

struct Canon {
  int n = 0;
  uint16_t rel[MAXN][MAXN];
  int col[MAXN], deg[MAXN], nbr[MAXN][MAXN];
  uint16_t best[2 + 2 * MAXN + MAXN * MAXN];
  int head = 0, len = 0;
  bool have = false;
  long leaves = 0;
  // A partition: the points in cell order, and for each position the position where its cell
  // starts.
  struct Part {
    int lab[MAXN], start[MAXN];
  };
  bool sig_less(const uint32_t *a, int na, const uint32_t *b, int nb) const {
    return std::lexicographical_compare(a, a + na, b, b + nb);
  }
  void refine(Part &P) {
    int cellof[MAXN];
    uint32_t sig[MAXN][MAXN];
    for (;;) {
      for (int i = 0; i < n; ++i) cellof[P.lab[i]] = P.start[i];
      bool changed = false;
      for (int s = 0; s < n;) {
        int e = s + 1;
        while (e < n && P.start[e] == s) ++e;
        if (e - s > 1) {
          for (int i = s; i < e; ++i) {
            int p = P.lab[i];
            for (int k = 0; k < deg[p]; ++k)
              sig[p][k] = (uint32_t)cellof[nbr[p][k]] << 16 | rel[p][nbr[p][k]];
            std::sort(sig[p], sig[p] + deg[p]);
          }
          auto less = [&](int a, int b) { return sig_less(sig[a], deg[a], sig[b], deg[b]); };
          std::sort(P.lab + s, P.lab + e, less);
          int cs = s;
          for (int i = s; i < e; ++i) {
            if (i > s && less(P.lab[i - 1], P.lab[i])) {
              cs = i;
              changed = true;
            }
            P.start[i] = cs;
          }
        }
        s = e;
      }
      if (!changed) return;
    }
  }
  void leaf(const Part &P) {
    ++leaves;
    int k = head, cmp = have ? 0 : -1;
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j) {
        uint16_t v = rel[P.lab[i]][P.lab[j]];
        if (cmp == 0) {
          if (v < best[k])
            cmp = -1;
          else if (v > best[k])
            return;
        }
        if (cmp < 0) best[k] = v;
        ++k;
      }
    have = true;
  }
  void search(const Part &P) {
    int s = 0;
    while (s < n - 1 && P.start[s + 1] != s) ++s;
    if (s >= n - 1) {
      leaf(P);
      return;
    }
    int e = s + 1;
    while (e < n && P.start[e] == s) ++e;
    for (int i = s; i < e; ++i) {
      Part Q = P;
      std::swap(Q.lab[s], Q.lab[i]);
      for (int k = s + 1; k < e; ++k) Q.start[k] = s + 1;
      refine(Q);
      search(Q);
    }
  }
  // rel and col set: the canonical form in best[0 .. len).
  void run() {
    for (int p = 0; p < n; ++p) {
      deg[p] = 0;
      for (int q = 0; q < n; ++q)
        if (q != p && rel[p][q]) nbr[p][deg[p]++] = q;
    }
    Part P;
    for (int p = 0; p < n; ++p) P.lab[p] = p;
    auto key = [&](int p) { return std::make_pair(col[p], (int)rel[p][p]); };
    std::sort(P.lab, P.lab + n, [&](int a, int b) { return key(a) < key(b); });
    for (int i = 0; i < n; ++i)
      P.start[i] = i > 0 && key(P.lab[i]) == key(P.lab[i - 1]) ? P.start[i - 1] : i;
    best[0] = (uint16_t)n;
    for (int i = 0; i < n; ++i) {
      best[1 + i] = (uint16_t)col[P.lab[i]];
      best[1 + n + i] = rel[P.lab[i]][P.lab[i]];
    }
    head = 1 + 2 * n;
    len = head + n * (n - 1) / 2;
    have = false;
    leaves = 0;
    refine(P);
    search(P);
  }
};

// The xi lines of a multiset: edge sets (sorted point pairs) with their (loops, number of
// matchings).
struct XGroup {
  Edges xe;
  std::vector<std::pair<int, long>> loops;
};

static void xi_groups(const Problem &P, std::vector<XGroup> &out) {
  int nx = (int)P.xpt.size();
  std::map<Edges, std::map<int, long>> agg;
  std::vector<int> prop(nx, -1), rem;
  for (int i = 0; i < nx; ++i) rem.push_back(i);
  std::vector<char> seen(nx);
  // Leaf: count the closed index loops exactly as gen3.generate does.
  auto leaf = [&]() {
    std::fill(seen.begin(), seen.end(), 0);
    int loops = 0;
    for (int i = 0; i < nx; ++i) {
      if (seen[i]) continue;
      bool closed = true;
      int x = i;
      for (;;) {
        seen[x] = 1;
        int y = prop[x];
        seen[y] = 1;
        int z = P.xpart[y];
        if (z < 0) {
          closed = false;
          break;
        }
        if (z == i) break;
        x = z;
      }
      if (!closed) {
        int z = P.xpart[i];
        while (z >= 0) {
          seen[z] = 1;
          int y = prop[z];
          seen[y] = 1;
          z = P.xpart[y];
        }
      }
      if (closed) ++loops;
    }
    Edges xe;
    for (int i = 0; i < nx; ++i)
      if (i < prop[i]) {
        int a = P.xpt[i], b = P.xpt[prop[i]];
        xe.emplace_back(std::min(a, b), std::max(a, b));
      }
    std::sort(xe.begin(), xe.end());
    ++agg[xe][loops];
  };
  // Perfect matchings of the legs still unmatched (the first one with each of the others).
  std::vector<char> used(nx, 0);
  std::function<void()> rec;
  rec = [&]() {
    int a = -1;
    for (int i = 0; i < nx; ++i)
      if (!used[i]) {
        a = i;
        break;
      }
    if (a < 0) {
      leaf();
      return;
    }
    used[a] = 1;
    for (int b = a + 1; b < nx; ++b)
      if (!used[b]) {
        used[b] = 1;
        prop[a] = b;
        prop[b] = a;
        rec();
        used[b] = 0;
      }
    used[a] = 0;
  };
  rec();
  out.clear();
  for (auto &kv : agg) {
    XGroup g;
    g.xe = kv.first;
    for (auto &lc : kv.second) g.loops.emplace_back(lc.first, lc.second);
    out.push_back(std::move(g));
  }
}

// The eta lines: labelled multigraphs (self-loops allowed) with the given degrees, and their Wick
// weight prod deg! / (prod_{p<q} m_pq! prod_p m_pp! 2^m_pp), enumerated as gen3.multigraphs does.
struct EtaEnum {
  std::vector<int> pts, rem;
  Edges edges;
  i128 num = 1;
  std::vector<i128> fact;
  std::function<void(const Edges &, i128)> cb;
  void rec(size_t p, i128 den) {
    while (p < pts.size() && rem[p] == 0) ++p;
    if (p == pts.size()) {
      if (num % den) die(__func__, "non-integer Wick weight");
      cb(edges, num / den);
      return;
    }
    int r = rem[p];
    for (int s = r / 2; s >= 0; --s) {
      rem[p] = 0;
      for (int i = 0; i < s; ++i) edges.emplace_back(pts[p], pts[p]);
      distribute(r - 2 * s, p, p + 1, den * fact[s] * ((i128)1 << s));
      for (int i = 0; i < s; ++i) edges.pop_back();
      rem[p] = r;
    }
  }
  void distribute(int k, size_t p, size_t q, i128 den) {
    if (k == 0) {
      rec(p + 1, den);
      return;
    }
    while (q < pts.size() && rem[q] == 0) ++q;
    if (q == pts.size()) return;
    int r = rem[q];
    for (int m = std::min(k, r); m >= 0; --m) {
      rem[q] = r - m;
      for (int i = 0; i < m; ++i) edges.emplace_back(pts[p], pts[q]);
      distribute(k - m, p, q + 1, den * fact[m]);
      for (int i = 0; i < m; ++i) edges.pop_back();
    }
    rem[q] = r;
  }
};

struct Run {
  FILE *out = nullptr;
  long sample = 0, nlab_total = 0, ncomb_total = 0, maxleaves = 0;
  std::unordered_map<std::string, int> classes;
  void edges_line(char tag, int id, const Edges &ee, const Edges &xe) {
    fprintf(out, "%c %d %d", tag, id, (int)(ee.size() + xe.size()));
    for (auto &e : ee) fprintf(out, " %d %d 0", e.first, e.second);
    for (auto &e : xe) fprintf(out, " %d %d 1", e.first, e.second);
    fputc('\n', out);
  }
  void process(const Problem &P) {
    double t0 = now();
    int n = P.n;
    if (n > MAXN) die(__func__, "too many points");
    std::vector<uint16_t> base(n * n, 0);
    auto bump = [&](std::vector<uint16_t> &rel, int a, int b, int sh) {
      int v = (rel[a * n + b] >> sh) & 15;
      if (v >= (sh == SH_R2 || sh == SH_CH ? 3 : 15)) die("process", "pair code overflow");
      rel[a * n + b] += (uint16_t)(1 << sh);
      if (a != b) rel[b * n + a] += (uint16_t)(1 << sh);
    };
    for (auto &e : P.r2) bump(base, e.first, e.second, SH_R2);
    for (auto &e : P.ch) bump(base, e.first, e.second, SH_CH);
    std::vector<XGroup> xg;
    xi_groups(P, xg);
    std::map<int, int> edeg;
    for (int p : P.epts) ++edeg[p];
    EtaEnum E;
    E.fact.assign(40, 1);
    for (int i = 1; i < 40; ++i) E.fact[i] = E.fact[i - 1] * i;
    for (auto &kv : edeg) {
      E.pts.push_back(kv.first);
      E.rem.push_back(kv.second);
      E.num *= E.fact[kv.second];
    }
    std::map<std::pair<int, int>, i128> acc;
    long nlab = 0, ncomb = 0;
    static Canon C;
    C.n = n;
    for (int p = 0; p < n; ++p) C.col[p] = P.col[p];
    std::vector<int> par(P.nv);
    std::function<int(int)> find = [&](int x) {
      while (par[x] != x) {
        par[x] = par[par[x]];
        x = par[x];
      }
      return x;
    };
    std::vector<uint16_t> rel;
    E.cb = [&](const Edges &ee, i128 w) {
      for (auto &g : xg) {
        for (int i = 0; i < P.nv; ++i) par[i] = i;
        for (auto &e : ee) par[find(P.inst[e.first])] = find(P.inst[e.second]);
        for (auto &e : g.xe) par[find(P.inst[e.first])] = find(P.inst[e.second]);
        int root = find(0);
        bool conn = true;
        for (int i = 1; i < P.nv && conn; ++i)
          if (find(i) != root) conn = false;
        if (!conn) continue;
        rel = base;
        for (auto &e : ee) bump(rel, e.first, e.second, SH_L);
        for (auto &e : g.xe) bump(rel, e.first, e.second, SH_LT);
        for (int p = 0; p < n; ++p)
          for (int q = 0; q < n; ++q) C.rel[p][q] = rel[p * n + q];
        C.run();
        maxleaves = std::max(maxleaves, C.leaves);
        std::string key((const char *)C.best, C.len * sizeof(uint16_t));
        auto it = classes.find(key);
        int id;
        if (it == classes.end()) {
          id = (int)classes.size();
          classes.emplace(std::move(key), id);
          edges_line('C', id, ee, g.xe);
        } else
          id = it->second;
        ++nlab;
        ++nlab_total;
        if (sample > 0 && nlab_total % sample == 0) edges_line('S', id, ee, g.xe);
        for (auto &lc : g.loops) {
          acc[{id, lc.first}] += w * (i128)lc.second;
          ++ncomb;
        }
      }
    };
    E.rec(0, 1);
    ncomb_total += ncomb;
    fprintf(out, "M %ld %d %ld %ld %.3f\n", P.idx, (int)acc.size(), ncomb, nlab,
      1e3 * (now() - t0));
    for (auto &kv : acc)
      fprintf(out, "%d %d %s\n", kv.first.first, kv.first.second, i128_str(kv.second).c_str());
  }
};

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: wick4 IN OUT [SAMPLE]\n");
    return 2;
  }
  FILE *in = fopen(argv[1], "r");
  if (!in) die(__func__, "cannot open the input");
  Run R;
  R.out = fopen(argv[2], "w");
  if (!R.out) die(__func__, "cannot open the output");
  if (argc > 3) R.sample = atol(argv[3]);
  long total = 0;
  if (fscanf(in, "W4 %ld", &total) != 1) die(__func__, "bad input header");
  Problem P;
  double t0 = now(), tlast = t0;
  long done = 0;
  while (read_problem(in, P)) {
    R.process(P);
    ++done;
    double t = now();
    if (t - tlast > 30 || done == total) {
      fprintf(stderr, "wick4: %ld/%ld multisets, %ld labelled graphs, %ld contractions, "
        "%zu classes, max leaves %ld, %.1f s, maxrss %ld MB\n", done, total, R.nlab_total,
        R.ncomb_total, R.classes.size(), R.maxleaves, t - t0, maxrss_mb());
      tlast = t;
    }
  }
  fprintf(R.out, "E %ld %ld %ld %zu\n", done, R.nlab_total, R.ncomb_total, R.classes.size());
  fclose(R.out);
  fclose(in);
  return done == total ? 0 : 1;
}

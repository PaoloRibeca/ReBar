/*
    tensors.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Implementation of the shared part of tensors.h: graphs from Nickel
    indices, the vertex order, exact rationals, the names of the groups,
    the class tables and the sums of an order.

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
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

// Vertex labels of Nickel indices: 0-9, then A-Z.
static int vertex_label(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'A' && c <= 'Z') return 10 + c - 'A';
  return -1;
}

bool parse_nickel(const std::string &s, Graph &G, std::string *err) {
  std::vector<std::string> parts;
  std::string cur;
  for (char c : s) {
    if (c == '|') {
      parts.push_back(cur);
      cur.clear();
    } else if (!isspace((unsigned char)c)) cur += c;
  }
  if (!cur.empty()) parts.push_back(cur);
  G = Graph();
  memset(G.m, 0, sizeof G.m);
  memset(G.sl, 0, sizeof G.sl);
  memset(G.ext, 0, sizeof G.ext);
  G.V = (int)parts.size();
  if (G.V < 1 || G.V > MAXV) { *err = "no vertices or more than MAXV"; return false; }
  for (int i = 0; i < G.V; ++i)
    for (char c : parts[i]) {
      if (c == 'e') { G.ext[i]++; G.E++; continue; }
      const int j = vertex_label(c);
      if (j < 0 || j >= G.V) { *err = std::string("bad vertex label '") + c + "'"; return false; }
      G.l++;
      if (j == i) G.sl[i]++;
      else { G.m[i][j]++; G.m[j][i]++; }
    }
  for (int i = 0; i < G.V; ++i) {
    int d = G.ext[i] + 2 * G.sl[i];
    for (int j = 0; j < G.V; ++j)
      if (j != i) d += G.m[i][j];
    if (d != 4) { *err = "a vertex of degree other than 4"; return false; }
  }
  if (G.E != 2 && G.E != 4) { *err = "neither two nor four legs"; return false; }
  return true;
}

int vertex_order(const Graph &g, int *best) {
  const int V = g.V;
  int bmax = 1 << 30, bsum = 1 << 30;
  for (int s0 = 0; s0 < V; ++s0) {
    int ord[MAXV], in[MAXV] = {0}, deg[MAXV] = {0};
    bool done[MAXV] = {false};
    for (int a = 0; a < V; ++a)
      for (int b = 0; b < V; ++b)
        if (b != a) deg[a] += g.m[a][b];
    int cut = 0, mx = 0, sm = 0;
    for (int t = 0; t < V; ++t) {
      int v = s0;
      if (t) {
        int bk = -(1 << 30);
        for (int w = 0; w < V; ++w)
          if (!done[w]) {
            const int k = 8 * in[w] - (deg[w] - in[w]);
            if (k > bk) { bk = k; v = w; }
          }
      }
      done[v] = true;
      ord[t] = v;
      cut += deg[v] - 2 * in[v];
      for (int w = 0; w < V; ++w)
        if (!done[w]) in[w] += g.m[v][w];
      mx = std::max(mx, cut);
      sm += cut;
    }
    if (mx < bmax || (mx == bmax && sm < bsum)) {
      bmax = mx;
      bsum = sm;
      std::copy(ord, ord + V, best);
    }
  }
  return bmax;
}

static i128 gcd128(i128 a, i128 b) {
  if (a < 0) a = -a;
  if (b < 0) b = -b;
  while (b) {
    const i128 t = a % b;
    a = b;
    b = t;
  }
  return a;
}

Q q_norm(Q x) {
  const i128 g = gcd128(x.p, x.q);
  if (g > 1) { x.p /= g; x.q /= g; }
  if (x.q < 0) { x.p = -x.p; x.q = -x.q; }
  return x;
}

Q q_add(Q a, Q b) { return q_norm(Q{a.p * b.q + b.p * a.q, a.q * b.q}); }

bool q_parse(const std::string &s, Q &r) {
  const size_t sl = s.find('/');
  char *end;
  const std::string a = s.substr(0, sl), b = sl == std::string::npos ? "1" : s.substr(sl + 1);
  r.p = (i128)strtoll(a.c_str(), &end, 10);
  if (a.empty() || *end) return false;
  r.q = (i128)strtoll(b.c_str(), &end, 10);
  if (b.empty() || *end || r.q == 0) return false;
  r = q_norm(r);
  return true;
}

i128 ipow(i128 b, int e) {
  i128 r = 1;
  while (e-- > 0) r *= b;
  return r;
}

i128 binom(int n, int k) {
  if (k < 0 || k > n) return 0;
  i128 r = 1;
  for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i;
  return r;
}

std::string i128_string(i128 x) {
  if (x == 0) return "0";
  const bool neg = x < 0;
  if (neg) x = -x;
  std::string s;
  while (x) {
    s += char('0' + (int)(x % 10));
    x /= 10;
  }
  if (neg) s += '-';
  std::reverse(s.begin(), s.end());
  return s;
}

const char *group_name(Group g) { return g == Group::Cubic ? "cubic" : "onm"; }

bool group_from_string(const std::string &s, Group *g) {
  if (s == "cubic") { *g = Group::Cubic; return true; }
  if (s == "onm") { *g = Group::Onm; return true; }
  return false;
}

bool parse_row(const std::string &line, ClassRow &r, std::string *err) {
  std::vector<std::string> c;
  std::stringstream ss(line);
  std::string tok;
  while (std::getline(ss, tok, '\t')) c.push_back(tok);
  if (c.size() != 4) { *err = "not four fields"; return false; }
  r.nickel = c[0];
  std::stringstream ws(c[1]);
  r.wp.clear();
  r.S = Q();
  while (std::getline(ws, tok, ',')) {
    Q x;
    if (!q_parse(tok, x)) { *err = "bad fraction '" + tok + "'"; return false; }
    r.wp.push_back(x);
    r.S = q_add(r.S, x);
  }
  if (r.wp.empty() || r.S.p == 0) { *err = "empty weight polynomial"; return false; }
  char *end;
  r.value = strtod(c[2].c_str(), &end);
  if (*end || c[2].empty()) { *err = "bad integral"; return false; }
  r.error = strtod(c[3].c_str(), &end);
  if (*end || c[3].empty() || !(r.error >= 0)) { *err = "bad error"; return false; }
  return true;
}

std::string counts_line(const std::string &nickel, const Counts &c) {
  std::string s = nickel + "\t" + std::to_string(c.V) + "\t" + std::to_string(c.E) + "\t";
  bool first = true;
  for (int t = 0; t < 2; ++t)
    for (int k = 0; k <= c.V; ++k) {
      int top = c.J - 1;
      while (top >= 0 && c.at(t, k, top) == 0) --top;
      if (top < 0) continue;
      if (!first) s += ";";
      first = false;
      s += std::to_string(t) + ":" + std::to_string(k) + ":";
      for (int j = 0; j <= top; ++j) {
        if (j) s += ",";
        s += std::to_string(c.at(t, k, j));
      }
    }
  return s + "\n";
}

OrderSums::OrderSums(Group group, int m, const std::string &kind, int L)
    : group_(group), m_(m), L_(L), kind_(kind) {
  V = kind == "b" ? L + 1 : L;
  E = kind == "b" ? 4 : 2;
  J = V + (kind == "b" ? 1 : 2);
  D_ = 2 * (V + 1) * J;
  sum_.assign(D_, 0);
  cov_.assign((size_t)D_ * D_, 0);
  reached_.assign(D_, 0);
}

const char *OrderSums::check_name(int q) const {
  return q == 0 ? "v0" : q == 2 ? "N2" : group_ == Group::Cubic ? "N1" : "n1";
}

void OrderSums::add(const char *prog, long i, const ClassRow &r, const Counts *c,
    const std::string &err) {
  ++classes;
  if (!c) {
    ++failed;
    fprintf(stderr, "%s: class %ld (%s): %s\n", prog, i + 1, r.nickel.c_str(), err.c_str());
    return;
  }
  const unsigned b = group_ == Group::Cubic ? cubic_checks(*c, r.wp, r.S)
      : onm_checks(*c, m_, r.wp, r.S);
  ++checked;
  for (int q = 0; q < 3; ++q)
    if (b & (1u << q)) {
      ++bad[q];
      fprintf(stderr, "%s: class %ld (%s): exact check %d FAILED\n", prog, i + 1,
        r.nickel.c_str(), q + 1);
    }
  if (group_ == Group::Cubic) cubic_weights(*c, w_);
  else onm_weights(*c, w_);
  const long double S = (long double)r.S.p / (long double)r.S.q, val = r.value,
    e2 = (long double)r.error * r.error;
  nz_.clear();
  for (int q = 0; q < D_; ++q)
    if (w_[q] != 0) {
      w_[q] *= S;
      nz_.push_back(q);
      reached_[q] = 1;
    }
  for (const int p : nz_) {
    sum_[p] += w_[p] * val;
    long double *row = &cov_[(size_t)p * D_];
    const long double x = w_[p] * e2;
    for (const int q : nz_) row[q] += x * w_[q];
  }
}

bool OrderSums::write(const std::string &path) const {
  std::vector<int> idx;
  for (int q = 0; q < D_; ++q)
    if (reached_[q]) idx.push_back(q);
  FILE *f = fopen(path.c_str(), "w");
  if (!f) return false;
  fprintf(f, "{\"group\": \"%s\", ", group_name(group_));
  if (group_ != Group::Cubic) fprintf(f, "\"m\": %d, ", m_);
  fprintf(f, "\"kind\": \"%s\", \"L\": %d, \"V\": %d, \"J\": %d, \"classes\": %ld, "
    "\"failed\": %ld, \"checks\": {", kind_.c_str(), L_, V, J, classes, failed);
  for (int q = 0; q < nchecks(); ++q)
    fprintf(f, "%s\"%s\": [%ld, %ld]", q ? ", " : "", check_name(q), checked - bad[q], bad[q]);
  fprintf(f, "},\n \"index\": [");
  for (size_t a = 0; a < idx.size(); ++a) {
    const int q = idx[a], t = q / ((V + 1) * J), k = (q / J) % (V + 1), j = q % J;
    fprintf(f, "%s[%d, %d, %d]", a ? ", " : "", t, k, j);
  }
  fprintf(f, "],\n \"sum\": [");
  for (size_t a = 0; a < idx.size(); ++a) fprintf(f, "%s%.17Lg", a ? ", " : "", sum_[idx[a]]);
  fprintf(f, "],\n \"cov\": [");
  for (size_t a = 0; a < idx.size(); ++a)
    for (size_t b = 0; b < idx.size(); ++b)
      fprintf(f, "%s%.17Lg", a || b ? ", " : "", cov_[(size_t)idx[a] * D_ + idx[b]]);
  fprintf(f, "]}\n");
  fclose(f);
  return true;
}

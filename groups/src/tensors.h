/*
    tensors.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The tensor weights of the graphs of the ledger in quartic theories
    with two couplings, shared by cubic.cpp, onm.cpp, main.cpp and
    strands_main.cpp: graphs from their Nickel indices, a vertex order of
    small cut, exact rationals, the counts of a graph, the interface of
    the two counters, the class tables and the sums of an order.

    The R-bar integral I_G of a class does not depend on the symmetry
    group: the group enters only through the weight, which the ledger
    gives for O(N) as S_G T_G(N), with S_G = E!/|Aut G| its value at
    N = 1. For the vertex tensor u E1 + v E2 of a theory with two
    couplings (cubic.cpp, onm.cpp), the projection t of the symmetrised
    tensor of a graph on the invariant tensors (t = 0 the coefficient of
    E1 and t = 1 that of E2 for the four-point graphs; t = 0 that of
    delta_ab for the two-point graphs) is
      S_G sum_(k,j) w(t, k, j) u^(V-k) v^k N^j
    with exact rational w(t, k, j); a class adds I_G times this to the sum
    of its order.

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

#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

typedef __int128 i128;
// Vertices of the largest graph (b10 has 11).
static const int MAXV = 12;

struct Graph {
  int V = 0, E = 0, l = 0;
  int m[MAXV][MAXV]; // line multiplicities between distinct vertices
  int sl[MAXV], ext[MAXV]; // self-loops, external legs
};

// Graph of a Nickel index ("ee11|ee|"): false, with the reason in *err, if it is not a phi^4 graph
// with at most MAXV vertices.
bool parse_nickel(const std::string &s, Graph &G, std::string *err);
// Greedy vertex order of small cut (as checks/tools/graphscan.cpp OnCount): most lines into the
// processed set, then fewest out; the start with the smallest largest cut, then the smallest total
// cut. Returns the largest cut.
int vertex_order(const Graph &g, int *ord);

// Exact rationals.
struct Q {
  i128 p = 0, q = 1;
};
Q q_norm(Q x);
Q q_add(Q a, Q b);
bool q_parse(const std::string &s, Q &r);
i128 ipow(i128 b, int e);
i128 binom(int n, int k);
std::string i128_string(i128 x);

// The counts of a graph: cnt(t, k, j) for t = 0, 1, k = 0 .. V, j = 0 .. J - 1 (J bounds the closed
// index loops), whose meaning is the counter's.
struct Counts {
  int V = 0, J = 0, E = 0;
  std::vector<uint64_t> c;
  void reset(int V_, int J_, int E_) {
    V = V_; J = J_; E = E_;
    c.assign((size_t)2 * (V + 1) * J, 0);
  }
  uint64_t &at(int t, int k, int j) { return c[((size_t)t * (V + 1) + k) * J + j]; }
  uint64_t at(int t, int k, int j) const { return c[((size_t)t * (V + 1) + k) * J + j]; }
};

// The groups, as named on the command line and in the output.
enum class Group { Cubic, Onm };
const char *group_name(Group g);
bool group_from_string(const std::string &s, Group *g);

// Exact checks of one class against its O(N) weight polynomial wp (exact fractions, S = wp(1)).
enum CheckBits : unsigned {
  CHECK_V0 = 1, // v = 0 gives the ledger's O(N) weight
  CHECK_ID1 = 2, // cubic: N = 1, every choice counted once; O(n)xO(m): n = 1, E_v = 0
  CHECK_ID2 = 4 // cubic: N = 2, the map (u, v) -> (u + 3v/2, -v) (CPV eq. 2.18)
};

// Cubic anisotropy: the vertex tensor u S_abcd + v d_abcd (cubic.cpp).
class CubicCounter {
 public:
  bool run(const Graph &g, Counts &out, std::string *err);
  int max_states = 0, max_width = 0;
 private:
  std::unordered_map<uint64_t, int> idx_;
  std::vector<uint64_t> keys_, nkeys_, arr_, narr_;
};
unsigned cubic_checks(const Counts &c, const std::vector<Q> &wp, const Q &S);
void cubic_weights(const Counts &c, std::vector<long double> &w);

// O(n) x O(m), the bifundamental: the vertex tensor u E_u + v E_v, m fixed (onm.cpp).
struct U128Hash {
  size_t operator()(const unsigned __int128 &x) const {
    const uint64_t a = (uint64_t)x, b = (uint64_t)(x >> 64);
    return (size_t)((a * 0x9E3779B97F4A7C15ull)
        ^ (b + 0x632BE59BD9B4E019ull + (a << 6) + (a >> 2)));
  }
};
class OnmCounter {
 public:
  bool run(const Graph &g, int m, Counts &out, std::string *err);
  int max_states = 0, max_width = 0;
 private:
  std::unordered_map<unsigned __int128, int, U128Hash> idx_;
  std::vector<unsigned __int128> keys_, nkeys_;
  std::vector<uint64_t> arr_, narr_;
};
unsigned onm_checks(const Counts &c, int m, const std::vector<Q> &wp, const Q &S);
void onm_weights(const Counts &c, std::vector<long double> &w);

// A class of a class table (groups/classes.py): "nickel <TAB> weight polynomial as exact fractions
// <TAB> integral <TAB> its error"; S = the weight polynomial at N = 1.
struct ClassRow {
  std::string nickel;
  std::vector<Q> wp;
  Q S;
  double value = 0, error = 0;
};
// One line of the class table; false, with the reason in *err, if it is malformed.
bool parse_row(const std::string &line, ClassRow &r, std::string *err);
// The counts of a class as one line of --counts.
std::string counts_line(const std::string &nickel, const Counts &c);

// The sums of an order, from the counts of its classes given in table order (groupweights and
// strands, --sums): the exact checks of every class, then
//   sum(t, k, j) = sum_G S_G I_G w_G(t, k, j)
//   cov(q, q') = sum_G S_G^2 err_G^2 w_G(q) w_G(q')
// accumulated in long double, so that they do not depend on how the counts were computed.
class OrderSums {
 public:
  OrderSums(Group group, int m, const std::string &kind, int L);
  // The next class: its counts, or null if it could not be counted (the reason in err); failed
  // classes and checks are reported on stderr after prog.
  void add(const char *prog, long i, const ClassRow &r, const Counts *c, const std::string &err);
  // The JSON of the order; false if path cannot be written.
  bool write(const std::string &path) const;
  int nchecks() const { return group_ == Group::Cubic ? 3 : 2; }
  const char *check_name(int q) const;
  // The vertices and legs of the graphs of the order, the bound of the closed loops.
  int V, E, J;
  long classes = 0, failed = 0, checked = 0, bad[3] = {0, 0, 0};
 private:
  Group group_;
  int m_, L_, D_;
  std::string kind_;
  std::vector<long double> sum_, cov_, w_;
  std::vector<char> reached_;
  std::vector<int> nz_;
};

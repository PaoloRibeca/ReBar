/*
    temper.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The engine of the transformation layer: the graphs of a list, the
    rule files of transformations/ and the kinds file of an integrator
    read as data, and what a rule of the kind sum in the decoration form
    gives a graph: its renormalization parts (sets of lines), its
    configurations of the dots, the parts that apply to every
    configuration with the order of their Taylor subtraction, and the
    forests of those parts (sets that are pairwise nested or disjoint as
    the rule states), counted without being made or listed one by one.
    Nothing of a theory is written in: the class of the subgraphs that
    are parts, their legs, the table of the orders, the compatibility of
    the parts in a forest and what a self-loop does come from the rule
    file; the legs, dots and derivative of a kind and the formulas of
    the power and of the prefactor from the kinds file or the command
    line. At most 32 lines and 32 vertices per graph (bit masks).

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
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>
#include "../../theories/src/json.h"

namespace rebar {
// A graph of a list: its internal vertices, the lines between them with their colours (i == j a
// self-loop) and the external legs of every vertex, with its name and the weight column as read.
struct TGraph {
  std::string name, weight;
  int V = 0;
  std::vector<int> eu, ev, colour, ext;
  int l() const { return (int)eu.size(); }
  int loops() const { return l() - V + 1; }
  int legs() const;
  uint32_t full() const { return l() >= 32 ? ~0u : (1u << l()) - 1; }
};

// What the theory file says about the names of the graphs: the colours of the points that are
// external legs (the point of a source with one leg), of the internal points (the points of the
// elements), of the lines, and of the line that joins a leg point to its vertex (that of the field
// of the leg).
struct TheoryNames {
  std::string name, leg_line;
  std::vector<std::string> leg_points, inner_points, lines;
  bool load(const std::string &path, std::string *err);
};

// A graph from its Nickel index (per vertex 'e' for a leg, then a base-36 digit per line to a
// vertex of label >= its own, '|' after every vertex), all its lines of colour 0.
bool parse_nickel(const std::string &s, TGraph &G, std::string *err);
// A graph from its neutral identifier ([V=...;E=...], theories/IDENTIFIER.md): a point whose
// colour is in leg_points is a leg of the point it is joined to; the colours of the lines are
// numbered in colours, a new one added.
bool parse_identifier(const std::string &s, const std::vector<std::string> &leg_points,
    std::vector<std::string> &colours, TGraph &G, std::string *err);
// The graphs of a list: one per line, the first tab-separated field that holds a '|' (a Nickel
// index) or starts with "[V=" (an identifier), its weight the next field if any; empty lines and
// lines starting with '#' skipped. "-" is the standard input.
bool read_list(const std::string &path, const std::vector<std::string> &leg_points,
    std::vector<std::string> &colours, std::vector<TGraph> &out, std::string *err);

// A rule of the decoration form (kind sum): which subgraphs are parts ("none", "1PI": the proper,
// connected and bridgeless sets of lines; "sunsets": the three lines between two vertices, when
// there are exactly three, the whole graph excepted), with which legs, the order of their Taylor
// subtraction by legs and dots inside (degree[legs][k]; no entry k: not a part), the compatibility
// of two parts in a forest, and whether a graph with a self-loop vanishes.
struct SumRule {
  std::string name, subgraphs = "none", description;
  std::vector<int> legs;
  std::map<int, std::vector<int>> degree;
  bool vertex_disjoint = true, selfloops_vanish = false;
  // The order of a part with these legs and k dots inside, -1 if it is not a part.
  int order(int legs, int k) const;
};

// A rule of the kind choose in the materialized form (rebar-temper.graphs): a pattern, a cycle of
// pattern_cycle lines of colour pattern_colour through as many distinct points, replaced by a line
// of colour line (a cycle of two lines) of zero-dimensional value zero_dim (text); the
// compatibility of two matches ("no-common-line" or "no-common-vertex"); the strategies the file
// names; and optionally the side condition: the rule of a rule file whose parts must each contain
// the match, lie inside it or be vertex-disjoint from it.
struct ChooseRule {
  std::string name, pattern_colour, line, zero_dim = "1", compatibility = "no-common-line";
  std::string description, side_file, side_rule;
  int pattern_cycle = 2;
  std::vector<std::string> strategies;
};

// A rule file of transformations/ (format "rebar-transformation 1").
struct RuleFile {
  std::string path, name, theory, form;
  std::map<std::string, SumRule> sums;
  std::map<std::string, ChooseRule> chooses;
  // The definitions of the new kinds of lines of the materialized form: colour -> zero-dimensional
  // value (text).
  std::map<std::string, std::string> new_lines;
  bool load(const std::string &path, std::string *err);
};

// A kind of an integrator: the legs of its graphs, the dots placed on the lines, the derivative,
// the rule, and the orders at which it is defined (max_loops < 0: no limit).
struct Kind {
  std::string name = "-", rule, description;
  int legs = -1, dots = 0, min_loops = 0, max_loops = -1;
  bool derivative = false;
};

// The kinds file of an integrator (format "rebar-integrator 1"): its kinds, the rules it accepts,
// the formulas of the power and of the prefactor.
struct KindsFile {
  std::string path, name, theory, transformation, power, prefactor;
  std::vector<std::string> accepts;
  std::map<std::string, Kind> kinds;
  bool load(const std::string &path, std::string *err);
};

// The value of a formula of the kinds file ("lines + dots + derivative - 3/2 loops", "Gamma(power)
// pi^(-loops/2)"): numbers (p/q), the variables given, pi, Gamma( ), + - * / ^ and parentheses,
// a product also written as juxtaposition.
bool eval_formula(const std::string &f, const std::map<std::string, long double> &vars,
    long double *out, std::string *err);

// A renormalization part: its lines and vertices, its legs, and for two legs the vertices to
// which they are attached (a == b: a tadpole).
struct TPart {
  uint32_t S = 0, Vm = 0;
  int legs = 0, a = -1, b = -1;
};

// The vertices touched by a set of lines, whether the lines are connected, and bridgeless (a
// self-loop is not a bridge).
uint32_t vertex_mask(const TGraph &G, uint32_t S);
bool connected(const TGraph &G, uint32_t S);
bool bridgeless(const TGraph &G, uint32_t S);
// The legs of a set of lines: the external legs at its vertices and the ends there of the lines
// outside it.
int legs_of(const TGraph &G, uint32_t S);
bool has_selfloop(const TGraph &G);
// The candidate parts of a graph under a rule, by increasing number of lines, then of mask.
bool find_parts(const TGraph &G, const SumRule &R, std::vector<TPart> &out, std::string *err);
// The configurations of n dots on l lines: the multisets of n lines (sorted, in lexicographic
// order), with the number of orderings of each as its multiplicity.
void dot_configurations(int l, int n, std::vector<std::vector<int>> &cfg,
    std::vector<long> &mult);

// The forests of the parts of one graph. Per configuration of the dots, the parts that apply are
// those with an order (SumRule::order of the dots inside them), and a forest is a set of them,
// pairwise nested (as sets of lines) or disjoint (vertex- or line-disjoint, as the rule says), the
// empty one included.
class Forests {
 public:
  Forests(const TGraph &G, const std::vector<TPart> &parts, const SumRule &R);
  // The order of every part for these dots (-1: not a part).
  void orders(const std::vector<int> &dots, std::vector<int> &out) const;
  // The number of forests: by the laminar recursion (vertex-disjoint compatibility; a forest is
  // its maximal parts, pairwise vertex-disjoint, each with a forest of the parts inside it), or by
  // walking them one by one (any compatibility). Error on an overflow of 64 bits.
  uint64_t count(const std::vector<int> &dots);
  uint64_t count_walk(const std::vector<int> &dots);
  // Every forest, as the sorted indices of its parts, in lexicographic order.
  void each(const std::vector<int> &dots, const std::function<void(const std::vector<int> &)> &f);
 private:
  struct Inner {
    int q;
    uint32_t cm;
  };
  uint64_t value(int x, uint64_t code);
  uint64_t inside_code(int x, const std::vector<int> &dots) const;
  void active(const std::vector<int> &dots, std::vector<int> &idx) const;
  const TGraph &G_;
  const std::vector<TPart> &parts_;
  const SumRule &R_;
  int np_;
  // Per container (the parts, then the whole graph) the number of its vertices, and the parts
  // strictly inside it grouped by their lowest vertex in the compressed numbering of its vertices.
  std::vector<int> cn_;
  std::vector<std::vector<std::vector<Inner>>> by_low_;
  std::unordered_map<uint64_t, uint64_t> memo_;
  std::vector<int> cur_dots_;
};
} // namespace rebar

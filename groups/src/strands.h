/*
    strands.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The group factor of a Feynman graph from a group file
    (theories/groups/README.md), the C++ counterpart of
    theories/strands.py and computed by the same transfer: every field
    index is a tuple of strands in index spaces, every vertex and
    propagator a sum of terms (a coefficient times a set partition of its
    strand ends), and the factor of a graph is the tensor over the strand
    ends of its external legs
      {partition of the external strand ends: polynomial}
    obtained over its vertices in the small-cut order of tensors.cpp. The
    state is the partition of the open strand ends, the spaces handled
    separately, and carries a polynomial; a component left with no open
    end is closed and gives the loop value of its space. Coefficients are
    Laurent polynomials in the symbols of the file with rational
    coefficients, i the imaginary unit (i^2 = -1), exact throughout: the
    transfer runs on integers (the common denominator of each step taken
    out), 64-bit and redone on 128 bits if they overflow, with the loop
    values that are not integers kept as formal powers until the end. The
    projection on the bases of the file is that of strands.py.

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
#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../theories/src/exact.h"

namespace strands {
// The exact arithmetic of the theory layer (theories/src/exact.h).
using rebar::Error;
using rebar::IMAG;
using rebar::MAXSYM;
using rebar::Mono;
using rebar::Poly;
using rebar::Rat;
using rebar::i128;
using rebar::i128_str;
using rebar::parse_poly;
using rebar::rat;
using rebar::rat_str;
using rebar::symbol_id;
using rebar::symbol_name;

// A strand end of a tensor (leg, strand), of a graph (external leg, strand); a slot of a graph
// (vertex, leg of its tensor).
typedef std::pair<int, int> End;
// A set partition of ends: sorted blocks, each sorted.
typedef std::vector<std::vector<End>> Partition;
// A tensor over the ends of some legs, {partition: coefficient}, no zero coefficient.
typedef std::map<Partition, Poly> TensorMap;

struct Space {
  std::string name;
  Poly dimension, loop;
  bool oriented = false;
};
struct Strand {
  std::string name;
  int space = 0, dir = 0; // dir: 1 out, -1 in, 0 in an unoriented space
};
struct Field {
  std::string name;
  std::vector<Strand> strands;
};
struct Term {
  Poly coef;
  Partition blocks;
};
struct Tensor {
  std::string name;
  std::vector<int> legs; // field ids
  std::vector<Term> terms; // sorted by pattern, merged, no zero coefficient
};
struct Basis {
  std::string name;
  std::vector<int> structures; // tensor ids
  bool symmetrize = false;
};

// A group file (theories/groups/README.md), read and checked as theories/strands.py does.
class Group {
 public:
  // The file, with the constants of the file overridden by settings (name, expression) and other
  // symbols fixed by them; false, with the reason in *err, if it is unreadable or inconsistent.
  bool load(const std::string &path,
      const std::vector<std::pair<std::string, std::string>> &settings, std::string *err);
  std::string name;
  std::map<std::string, Poly> constants;
  std::vector<Space> spaces;
  std::vector<Field> fields;
  std::vector<Tensor> tensors;
  std::vector<Basis> bases;
  // (field, field) -> (propagator tensor, whether its legs are swapped).
  std::map<std::pair<int, int>, std::pair<int, bool>> propagators;
  // field -> the map applied to its external legs before the projection.
  std::map<int, int> external;
  int nickel = -1;
  // When the legs of the Nickel vertex are of several fields (a complex field: Phibar, Phi, Phibar,
  // Phi), its arrangements: per distinct sequence of those fields on its slots, a tensor with
  // those legs, the mean of the vertex over the permutations of its legs that give it. Empty
  // otherwise.
  std::vector<int> arrangements;
  // The arrangements are of two fields and the exchange of the two maps every arrangement, and the
  // propagators between them, to one with the same terms: a transfer keeps one of every two
  // conjugate states.
  bool conjugate = false;
  int field_id(const std::string &s) const;
  int tensor_id(const std::string &s) const;
 private:
  std::map<std::string, int> field_ids_, tensor_ids_;
};

// A graph: vertices (tensor ids), lines between slots, external legs (slots, in the order of the
// legs).
struct Graph {
  std::vector<int> vertices;
  std::vector<std::pair<End, End>> lines;
  std::vector<End> external;
  // Every vertex is the sum of the arrangements of the group (a Nickel graph of a complex field).
  bool arranged = false;
};
// The phi^4 graph of a Nickel index ('ee12|e22|e|'), every vertex the file's "nickel" vertex, slots
// in the order met, legs in vertex order; summed over the arrangements of its fields if it has
// several.
bool nickel_graph(const Group &g, const std::string &nk, Graph &G, std::string *err);
// A graph from JSON (a file name or the text) or from the compact form
// "TYPE ... : v.s-w.s ... [: v.s ...]".
bool parse_graph(const Group &g, const std::string &text, Graph &G, std::string *err);

struct Stats {
  std::vector<int> order; // the vertex order
  int cut_lines = 0, frontier = 0; // the largest cut in lines and in open strand ends
  long states = 0; // the largest number of states
  bool wide = false; // the transfer was redone on 128-bit integers
};

struct Plan;

// The coefficient classes of a vertex and of the propagators it completes (keyed by their tensor
// ids): per combination of their terms its class, -1 if its coefficient vanishes; the classes
// times den, the common denominator.
struct Coefs {
  std::vector<int> combo;
  std::vector<Poly> classes;
  i128 den = 1;
};

// The tensors of a graph by the fields of its external legs.
typedef std::map<std::vector<int>, TensorMap> Arranged;

// The transfer, with its buffers and the coefficient classes met (one per thread).
class Contractor {
 public:
  // The tensor of G over the ends of its external legs, whose fields are in *legs. For an arranged
  // graph the legs are its external fields sorted, and the tensor is the mean over the
  // arrangements of those fields on its legs of their tensors, each read on the sorted legs. False,
  // with the reason in *err, if it fails, out of memory included (the graph fails alone, its
  // buffers released).
  bool contract(const Group &g, const Graph &G, std::vector<int> &legs, TensorMap &tensor,
      Stats &st, std::string *err);
 private:
  template <class Z>
  int run(const Plan &P, Arranged &out, Stats &st, std::string *err);
  std::vector<uint64_t> keys_[2];
  std::vector<int32_t> slots_;
  const Group *group_ = nullptr;
  std::map<std::vector<int>, Coefs> coefs_;
};

// A basis prepared for the projection: its rows (the partitions its structures reach) and the
// matrix E of the Gauss-Jordan elimination of theories/strands.py on them, so that the coefficients
// are the first rows of E times the tensor and the others must give zero; or the error of the
// elimination.
struct Prepared {
  std::vector<Partition> rows;
  std::vector<std::vector<Poly>> E;
  std::string error;
};

// The projection on the bases of a group, with the bases prepared once (one per thread).
class Projector {
 public:
  // The coefficients of the structures of the first basis whose legs are those of the graph, after
  // the external maps and the symmetrization if the basis asks for it: *basis -1 if no basis fits,
  // false with the reason in *err if the tensor is not in the span of the basis or the memory runs
  // out.
  bool project(const Group &g, const std::vector<int> &legs, const TensorMap &tensor, int *basis,
      std::vector<Poly> &coefs, std::string *err);
 private:
  std::map<int, Prepared> prepared_;
  // The orbits of the partitions under the permutations of legs of equal field, by the fields of
  // the legs.
  std::map<std::vector<int>, std::map<Partition, std::vector<Partition>>> orbits_;
};

// A partition of the external ends as theories/strands.py prints it ("0.s 1.s | 0.f 1.f").
std::string format_partition(const Group &g, const std::vector<int> &legs, const Partition &p);
} // namespace strands

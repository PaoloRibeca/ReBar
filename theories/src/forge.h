/*
    forge.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The core of theories/forge.py in C++: the graphs of a correlation
    function, or of a piece given as data, with their exact weights, from
    the bare topologies of graphs/bin/topologies and the theory file. For
    every list of valences that the elements and the sources can fill at
    the order asked, every connected multigraph with those valences is
    decorated in every way with the elements (an arrangement of their
    legs on the half-edges, the lines coloured by the field of their
    legs); the weight of a labelled decoration is the product of the
    factors of its elements and of the realisations of their legs, times
    m! per m equal sources, over the half-edge automorphisms of the bare
    graph, times the factors of the index strands of the indexed fields
    (a closed strand, an open one between equal or different external
    indices) when a rule is given; equal graphs, named by the neutral
    identifier (canon.h), are summed. Exact throughout (rationals on 128
    bits, an overflow an error).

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
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "canon.h"
#include "exact.h"

namespace rebar {
// The theory file (theories/rules.py), the sections the generator reads.
struct Theory {
  struct Element {
    std::string id, generated_by;
    int order = 0;
    Poly factor;
    std::vector<std::string> points;
    // Legs (field, point), pairs of legs sharing an index, links (point, point, colour).
    std::vector<std::pair<int, int>> legs, pairs;
    std::vector<std::pair<std::pair<int, int>, std::string>> links;
    bool ti = false;
  };
  struct Source {
    std::vector<std::string> points;
    std::vector<std::pair<int, int>> legs, pairs;
    bool has_index = false, bilocal = false, ti = false;
    // The external index; for a bilocal source its two halves and the colour of their link.
    std::string index, half[2], link;
  };
  struct Function {
    std::vector<std::string> sources;
    std::string selection = "connected";
    bool selfloops = true;
  };
  std::string name;
  std::vector<std::string> fields, lines;
  std::vector<char> indexed;
  std::vector<Element> elements;
  std::map<std::string, Source> sources;
  std::map<std::string, Function> functions;
  std::vector<std::string> decorations;
  // The group rule "components": the value of a closed strand, of an open one between equal and
  // between different external indices.
  bool components = false;
  Poly closed;
  Rat same = rat(1), different = rat(1);
  // false, with the reason in *err, if the file cannot be read or is not of the schema.
  bool load(const std::string &path, std::string *err);
  int field_id(const std::string &f) const;
};

// A vertex type of the decoration: an element, or a source with its external index.
struct VType {
  std::string name;
  int order = 0, valence = 0;
  Poly poly;
  bool source = false, ti = false, constant = false;
  // The legs (field, point), the pairs of legs sharing an index, the external index of every leg
  // (-1: none), the points, the links (point, point, colour).
  std::vector<std::pair<int, int>> legs, pairs;
  std::vector<int> ext;
  std::vector<Label> points;
  std::vector<std::pair<std::pair<int, int>, std::string>> links;
  // The distinct labels of the points and colours of the links, in the order met, with their ids
  // in the vocabulary of the generator.
  std::vector<Label> labels;
  std::vector<std::string> colours;
  std::vector<int> label_ids, colour_ids;
  // The distinct arrangements of the legs on the positions 0 .. valence - 1 (forge.py
  // VType.arrangements), with their number of realisations: per position the field, the point and
  // the partner in an index pair (-1 none, -2 - k the external index k); per point its label (an
  // index of labels); the links (point, point, an index of colours). Made when first needed, and
  // shared by the generators of one theory.
  struct Arrangement {
    std::vector<int> field, point, partner, label;
    std::vector<std::array<int, 3>> links;
    long count = 0;
  };
  std::shared_ptr<std::vector<Arrangement>> arr;
};
// The arrangements of the elements, by element, shared by the generators of the pieces of a run.
typedef std::map<std::string, std::shared_ptr<std::vector<VType::Arrangement>>> Arrangements;

// A bare topology (a GAU string of graphs/bin/topologies): the lines, the half-edges of every
// vertex (2e and 2e + 1 the ends of line e), |Aut| over the half-edges.
struct Topo {
  int V = 0;
  std::vector<std::pair<int, int>> lines;
  std::vector<std::vector<int>> hes;
  std::vector<int> he_vertex, valence;
  // The colour section of the GAU string (a negative colour -k: k legs), empty if it has none.
  std::vector<int> colours;
  Rat aut;
};
bool parse_topo(const std::string &gau, Topo &t, std::string *err);

// The generator: the vertex types of a theory, the sources of a function or piece, the
// accumulated graphs.
class Forge {
 public:
  // The decoration "sub" (or another) of the graphs whose elements and sources are all translation
  // invariant (empty: none); whether the index rule of the theory applies; the element whose
  // factor is multiplied by 101/100 (a negative control; 'P<k>' the first Jacobian element of
  // order k).
  bool setup(const Theory &th, const std::vector<std::array<std::string, 3>> &sources,
      const std::vector<std::array<std::string, 3>> &bilocal, bool rule,
      const std::string &ti_decoration, const std::string &mutate, std::string *err);
  // The arrangements of the elements already made (by another generator of the same theory).
  Arrangements *shared = nullptr;
  // Every graph at the order (the sum of the orders of its elements); with select, only those of
  // the selection of a function ("connected" or "1PI", self-loops or not). maxpoints bounds the
  // vertices of a topology.
  bool run(int order, int maxpoints, const Theory::Function *select, std::string *err);
  // The graphs: identifier -> weight, the identifier with the decoration of translation
  // invariance if it applies.
  std::map<std::string, Poly> result() const;
  long topologies = 0, kept = 0, decorations = 0;
  // The command of graphs/bin/topologies; whether its lists are kept in memory for the next runs.
  std::string topologies_bin;
  bool cache_topologies = true;
  // With a selection "1PI" and sources of one leg: the topologies of the internal vertices with the
  // legs as colours, already one-particle irreducible (topologies -i, the generator of the stored
  // lists), one source vertex attached per leg; otherwise, as forge.py, every connected multigraph
  // with the sources as vertices of valence 1, then selected.
  bool direct = false;
  // With direct, the bare graphs of a stored list (graphs/lists: GAU strings, the legs implied by
  // the valence or given as negative colours) in place of graphs/bin/topologies: the same graphs in
  // another labelling.
  std::string topologies_from;
  // Whether the graphs of two different bare topologies can never share an identifier: every
  // element and source of one point and no links, no bilocal link, so that the graph of an
  // identifier is the bare topology itself.
  bool streamable() const;
  // When set with streamable, the graphs of every bare topology are given to it as soon as that
  // topology is decorated, (identifier, weight) in no particular order, instead of being
  // accumulated: result() is then empty.
  std::function<void(const std::string &, const Poly &)> sink;
  const Vocabulary &vocabulary() const { return voc_; }
 private:
  struct KeyHash {
    size_t operator()(const std::vector<int> &k) const;
  };
  // Every bare topology with these valences (and these options of graphs/bin/topologies besides
  // the loops), in the order of the program, given to each as it is read (kept for the next calls
  // if cache_topologies).
  bool topologies_of(const std::vector<int> &vals, const std::string &flags,
      const std::function<void(const std::string &)> &each, std::string *err);
  void arrange(VType &t);
  void decorate(const Topo &t, int order);
  // The graphs accumulated so far given to the sink, and forgotten.
  void flush();
  std::vector<Poly> closed_pow_;
  std::vector<VType> types_;
  std::vector<std::string> source_names_;
  std::vector<int> source_need_;
  std::vector<std::array<std::string, 3>> bilocal_;
  std::vector<std::array<int, 3>> bilocal_ids_;
  std::vector<int> line_colour_;
  std::vector<char> indexed_;
  Poly closed_;
  Rat same_ = rat(1), different_ = rat(1);
  bool rule_ = false;
  std::string ti_decoration_;
  Vocabulary voc_;
  static std::map<std::string, std::vector<std::string>> topo_cache_;
  std::unordered_map<std::vector<int>, Poly, KeyHash> acc_;
};

// The text of a rational as Python prints a Fraction, and of a polynomial as forge.py's
// coef_to_json writes it with json.dumps.
std::string coef_json(const Poly &p);
// The rational of a text ("p", "p/q", "d.ddd", with a sign: Python's Fraction of a string); Error,
// after where, if it is not one.
Rat parse_rat(const std::string &s, const std::string &where);
} // namespace rebar

/*
    canon.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The canonical form of a coloured multigraph of the expansion, that of
    theories/identifier.py (canonical) and theories/canon.py: colour
    refinement on the multisets of the colours of the edges, then the
    individualization of the vertices of the first smallest
    non-singleton cell, the form being the least encoding over all the
    leaves of the search and |Aut| the number of leaves that reach it;
    and its text, the neutral identifier (theories/IDENTIFIER.md).

    The labels of the vertices (a colour and its attributes) and the
    colours of the edges are integers of a vocabulary whose order is that
    of the strings and tuples they stand for, so that every comparison is
    that of Python; the encoding is flattened so that comparing two of
    them as vectors compares the nested tuples of identifier.py (every
    nested sequence written as its elements plus one, then 0).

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
#include <string>
#include <utility>
#include <vector>

namespace rebar {
// The attributes of a vertex: sorted (name, value) pairs.
typedef std::vector<std::pair<std::string, std::string>> Attrs;
// A vertex label: its colour (a product of atoms 'a*b') and its attributes.
typedef std::pair<std::string, Attrs> Label;

// The labels and edge colours met, numbered in the order of Python's comparison.
class Vocabulary {
 public:
  void add_label(const Label &l) { labels_.push_back(l); }
  void add_colour(const std::string &c) { colours_.push_back(c); }
  // Sorts and numbers what was added; after it the ids below are valid.
  void freeze();
  // The id of a label or of a colour, -1 if it was not added.
  int label_id(const Label &l) const;
  int colour_id(const std::string &c) const;
  // The text of a vertex label ("colour/name:value...") and of an edge colour.
  const std::string &label_text(int id) const { return texts_[id]; }
  const std::string &colour_text(int id) const { return colours_[id]; }
 private:
  std::vector<Label> labels_;
  std::vector<std::string> colours_, texts_;
};

// A graph for the canonical form: the label id of every vertex, the edges (i, j, colour id), i == j
// a self-loop, parallel edges repeated.
struct CGraph {
  std::vector<int> label;
  std::vector<std::array<int, 3>> edges;
};

// The canonical encoding of g (identifier.py canonical) in key, flattened: the number of vertices;
// per vertex in the canonical order its label and the colours of its self-loops; per pair of
// adjacent vertices i < j, in order, i, j and the colours of their edges. Returns |Aut|.
long canonical(const CGraph &g, std::vector<int> *key);
// The neutral identifier of an encoding with its decorations (sorted).
std::string identifier_text(const std::vector<int> &key, const Vocabulary &voc,
    const std::vector<std::string> &decorations);
} // namespace rebar

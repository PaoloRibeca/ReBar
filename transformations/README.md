# transformations — rules that turn a list of graphs into another

The middle layer of three:

| Layer | In | Out |
|---|---|---|
| theory (`theories/`) | the bare topologies and a theory file | the graphs of the theory, each with its identifier and its exact coefficient |
| transformation (here) | a list of graphs and a rule file | a list of graphs, or the same graphs decorated |
| integrator (`integrators/tropical/`) | a list of graphs | numbers with their errors |

A transformation is a symbolic manipulation of diagrams that belongs neither to the theory nor to a way of
integrating: replacing a subgraph by a known function (a renormalized sunset, a triangle, a square), combining terms by
identities, or renormalizing. A rule states the pattern (which subgraphs), the replacement, and how the replacements
combine. It takes one of two forms:

- **materialized**: the output list has new kinds of lines or vertices, each with its definition; right when the
  replacement is a known function;
- **decoration**: the graph keeps its lines and carries the marks of what replaces what, to be expanded by whoever
  evaluates it; right for the forest formula, where one graph has thousands of forests.

An integrator states which kinds of lines and which decorations it evaluates, and refuses the others: a
transformation is useful only with an integrator that knows its functions.

## How a rule is applied

A pattern usually matches a graph in several ways, and the matches overlap. What that means depends on the kind of
rule, which the rule file must state.

| Kind | Example | Overlapping matches | What the file states |
|---|---|---|---|
| **choose**: the replacement preserves the value | a one-loop subgraph (bubble, triangle, square) replaced by its known function | every set of compatible matches is correct; the sets differ in cost only | the compatibility of two matches (no common line, or no common vertex) and a *strategy* |
| **sum**: only the whole combination has the right value | the subtraction of a renormalization part | nothing to choose: all the compatible sets are summed, with their signs | the compatibility (forests: nested or vertex-disjoint) |
| **collect**: the rule acts across the graphs of a list | a tadpole cancelling against a counterterm | — | which terms combine; it needs exact coefficients and canonical names |

A strategy picks one set of matches: for instance the set that removes most loops, squares before triangles before
bubbles. The canonical labelling of the graph breaks the ties, so that the same graph is always transformed in the
same way. Which strategy is *good* is not a property of the rule: it depends on what the integrator then finds easy,
and the way to decide is the integrator's own, a pilot of the candidates and the one of least cost for a given error.

Two consequences.

- **A test.** With a rule of the kind *choose*, two strategies must give the same total. Running two and comparing is
  a check of the engine and of the functions it substitutes, and it is exact where the integrals are (in zero and one
  dimension).
- **A side condition when the kinds are mixed.** Replacing a divergent subgraph by its renormalized counterpart, as a
  new kind of line, turns a rule of the kind *sum* into one of the kind *choose*. That is valid only where the sum over
  the forests factorizes around the subgraph: every other renormalization part must contain it, lie inside it or be
  compatible with it. Where another part overlaps it, the subgraph must be left as a decoration. A materialized
  renormalization rule therefore carries this condition, and the program that applies it must check it match by match.

A general program that applies a rule file (a matcher of small coloured patterns, the three kinds, the conditions and
the strategies) is the reference; where speed matters a specialized implementation stays, as the builder of the
integrator is for the forests.

## `phi4-renormalization.json`

The renormalization of $\phi^4$ at zero momentum as three rules, in the form of a decoration:

| Rule | Parts | Subtraction |
|---|---|---|
| `bare` | none | none |
| `zero-momentum` | every proper 1PI subgraph with two or four legs | its Taylor expansion at zero momentum, to order `degree[legs][dots inside]`: 0 for four legs, 2 for two legs, 0 for two legs with a dot inside; a subgraph with more dots inside is not a part |
| `intermediate` | the sunsets only (three lines between two vertices) | at zero momentum; a graph with a self-loop vanishes |

The graph is replaced by the sum over the forests of parts, nested or vertex-disjoint, of the graph with every part of
the forest replaced by minus its Taylor expansion. The integrator of this repository expands the decoration when it
builds a class (`integrators/tropical/src/build.cpp`); its kinds, each with its legs, its dots and one of these rules, are in
[`../integrators/tropical/kinds.json`](../integrators/tropical/kinds.json). Check I5 enumerates the parts and the forests of every class
from the rule alone and compares their numbers, and the power and prefactor of the integrand, with what the integrator
reports; the values of the subtracted integrands are check I1's.

## `rebar-temper.forests` and `rebar-temper.graphs`: a rule file applied to a list

The compiled programs of this layer, the counterpart of `../theories/bin/rebar-forge.graphs`: one engine
(`src/temper.h`) that reads the rule files, the kinds file of an integrator and the theory file as data, and two
front ends named after what they produce. `make` builds them in `bin/`; check I6 tests them.

```
make                                                     # bin/rebar-temper.forests, bin/rebar-temper.graphs
bin/rebar-temper.forests phi4-renormalization.json --kinds ../integrators/tropical/kinds.json --kind b LIST
bin/rebar-temper.forests phi4-renormalization.json --rule zero-momentum --legs 2 --dots 1 --derivative LIST
bin/rebar-temper.forests ... --decoration OUT.jsonl LIST          # the whole decoration
bin/rebar-temper.graphs phi4-bubbles.json --rule bubble --strategy canonical-order LIST
```

A list is one of the integrator's (`../integrators/tropical/data/lists/gamma<legs>_L<L>.txt`: a Nickel index and its
weight per line) or the output of `rebar-forge.graphs` (a neutral identifier and its exact weight); the colours of
the leg points of an identifier come from the theory file that the rule file names (`../theories/<theory>.json`, or
`--theory`).

**What comes from the files.** Nothing of $\phi^4$ is written in the programs.

| From | What |
|---|---|
| a rule of the kind sum | the class of the parts (`subgraphs`: `none`; `1PI`, every proper, connected and bridgeless set of lines; `sunsets`, the three lines between two points when there are exactly three, the whole graph excepted), their `legs`, the orders of the Taylor subtraction `degree[legs][dots inside]` (no entry: not a part), the compatibility of two parts in a forest (`forests`), and `selfloops` (`vanish`: a graph with a self-loop is zero) |
| a kind of the integrator (`--kind`, or `--rule`, `--legs`, `--dots`, `--derivative`) | the legs of the graphs, the dots and the derivative, the rule, `min_loops` and `max_loops` (a graph outside is refused), and the formulas `power` and `prefactor` of the kinds file, which are parsed (numbers, `lines`, `loops`, `dots`, `derivative`, `legs`, `vertices`, `power`, `pi`, `Gamma( )`, `+ - * / ^`, a product also written as juxtaposition) |
| a rule of the kind choose | the pattern (a cycle of `cycle` lines of one `colour` through as many points), the new line that replaces it and its zero-dimensional value, the compatibility of two matches (`no-common-line` or `no-common-vertex`), the strategies it allows, and the side condition |
| the theory file | the colours of the leg points, of the vertices and of the line of a leg, to read and write identifiers |

**What was added to the formats**, only what the programs needed and the files did not state:

- a rule may state its `kind` (`sum` or `choose`; `collect` is refused); without it, `sum` in a file of the
  decoration form and `choose` in one of the materialized form;
- a file of the materialized form has a section `lines`, every new kind of line with its `definition` and its
  `zero_dimensional` value; a rule of the kind choose has `pattern` (`{"cycle": k, "colour": c}`), `replacement`
  (`{"line": name}`), `compatibility`, `strategies`, and optionally `side_condition` (`{"rules": file, "rule": name,
  "statement": ...}`): see [`phi4-bubbles.json`](phi4-bubbles.json);
- `forests` may also be `nested-or-line-disjoint`;
- the dots of a kind are read as the kinds file states them in words for 0, 1 and 2: the multisets of n lines, each
  with the number of its orderings as its multiplicity (for two dots, 1 for a line twice and 2 for two lines).

**The table of `rebar-temper.forests`.** One line per graph, tab-separated: the graph, its lines, loops, candidate
parts, configurations of the dots, forests summed over the configurations (the empty one included), power and
prefactor of its integrand, and its value (`-`; `zero` when the rule makes it vanish; `refused` outside the orders of
the kind). These are the numbers that check I5 computes in Python and that the integrator's `info` reports.

**The decoration** (`--decoration FILE`, format `rebar-decoration 1`, one JSON object per line) is meant to be read
by an integrator instead of enumerating the forests itself: a header (the rule file, the rule and its description,
the kind, the class of the parts, the compatibility, the formulas, the meaning of a term), then one object per
graph:

```
{"graph": "ee12|222||", "value": "terms", "vertices": 3, "lines": [[0,1],[0,2],[1,2],[1,2],[1,2]], "legs": [2,0,0],
 "loops": 3, "power": 2.5, "prefactor": 0.238732414637843,
 "parts": [{"lines": [2,3], "vertices": [1,2], "legs": 4}, ..., {"lines": [2,3,4], "vertices": [1,2], "legs": 2,
           "ends": [1,2]}, ...],
 "configurations": [{"dots": [0], "multiplicity": 1, "orders": [0,0,0,2,-1,-1,-1],
                     "forests": [[],[0],[0,3],[1],[1,3],[2],[2,3],[3]]}, ...],
 "forests": 34}
```

or `{"graph": ..., "value": "zero"}` (`"refused"`). A part is its lines, its vertices, its legs and, for two legs,
the vertices `ends` where they attach (equal: a tadpole); a configuration is its dots, its multiplicity, the order
of the Taylor subtraction of every part (`-1`: not a part for these dots) and its forests, each a list of parts. The
term of a forest F is $(-1)^{|F|}$ times the multiplicity times the graph with every part of F replaced by its
subtraction to its order (for `phi4-renormalization.json` the Taylor expansion at zero momentum), the nesting of
the parts of F that of their lines.

**How it is computed.** The parts of the class `1PI` are found from the sets of vertices, not of lines: a set S of
lines on the vertices W has $D(W)-2|S|$ legs ($D$ the sum of the degrees, legs included), so that for every number
of legs of the rule it is known how many lines of the subgraph induced on W to leave out (none or one for two and
four legs in $\phi^4$): $2^V$ candidates instead of $2^l$. The forests are counted without being made: the maximal
parts of a forest are pairwise vertex-disjoint and every other part lies in one of them, so that the number of
forests inside a part (or the graph) is the sum, over the sets of pairwise vertex-disjoint parts inside it, of the
products of their own numbers, a recursion over the subsets of its vertices; that number depends on the
configuration of the dots only through the dots inside the part, and is kept for the configurations that share
them. `--count walk` walks the forests one by one instead (any compatibility; `--count both` compares the two), as
`--decoration` does to write them. One thread; the memory is mostly the list held in it:

| Kind | Loops | Graphs | Forests | Largest class | Seconds | MB |
|---|---|---|---|---|---|---|
| b | 6 | 660 | 233 938 | 3 016 | 0.1 | 4 |
| b | 7 | 3 986 | 3 146 308 | 14 152 | 0.7 | 5 |
| b | 8 | 26 540 | 42 983 968 | 68 152 | 6.7 | 17 |
| b | 9 | 197 022 | 615 389 494 | 335 096 | 135 | 100 |
| h | 8 | 1 622 | 10 763 202 | 101 362 | 0.8 | 5 |
| h | 9 | 9 184 | 140 684 826 | 514 918 | 6.7 | 9 |
| c | 8 | 1 622 | 26 455 071 | 253 982 | 2.4 | 5 |
| c | 9 | 9 184 | 354 210 685 | 1 311 986 | 27 | 9 |

(one core of a shared 4-core workstation; b at nine loops measured under a load of 8, the others at about half of
it.) The integrator, which builds the parametric term of every forest, takes on one core 207 s for b at seven loops,
about 48 minutes for b at eight and 788 s for h at eight (`survey`, nothing kept); its numbers agree graph by graph
(check I6).

**`rebar-temper.graphs`: the kind choose.** [`phi4-bubbles.json`](phi4-bubbles.json) replaces a one-loop bubble, two
lines G between the same two points, by one line B whose propagator is the bubble itself,
$J(p)=\int d^dk\,G(k)\,G(p-k)$; the weight of the graph, which holds the $1/2$ of the exchange of the two lines, is
carried unchanged. Two bubbles are compatible if they share no line. The strategies: `most-loops-removed` (a largest
compatible set), `canonical-order` (the bubbles one by one, each time the first compatible one in the canonical order
of the graph with the chosen ones marked) and `first-only` (the first one alone); the canonical order is that of the
neutral identifiers of the marked graphs, so that a graph is transformed in the same way whatever its labelling. The
output is a list of graphs over G and B, `identifier TAB weight`, the weights of equal graphs added exactly.

*The zero-dimensional test.* In zero dimensions every propagator and every integral is 1, so that the value of a
graph is its weight and the bubble, two unit propagators with nothing to integrate, is 1: the file gives B the value
1. Every strategy must then give the total weight of the list, and two strategies the same total. In $\phi^4$ two
bubbles share a line only inside three lines between two points, where every choice is the same up to the
automorphisms: `most-loops-removed` and `canonical-order` give the same list, and their equality is an identity.
`first-only` replaces fewer bubbles: its total equals the others' at $B=1$ only, so that the test does fix the value
of the function; and it checks the bookkeeping (every graph mapped once, the new graphs named canonically, the
weights carried and added exactly). It says nothing more: in zero dimensions the function is a number. The test of
the function itself would be the same one in one dimension, where the bubble is $1/(p^2+4)$, a propagator of mass
2, and every integral is exact (not done).

*The side condition.* The rule `bubble-renormalized` replaces a bubble by the line BR, $J(p)-J(0)$, only where the
forests of the rule `zero-momentum` factorize around it: every other candidate part contains it, lies inside it or
is vertex-disjoint from it; otherwise it is left to the decoration. The program evaluates the condition match by
match (a chain of two bubbles fails it: they share a point and neither contains the other). It is a structural
rule: in zero dimensions BR is 0, and no value is claimed for its output.

| Check | What it establishes |
|---|---|
| I6 | `rebar-temper.forests` gives check I5's numbers on every graph of the lists I5 covers (and its whole decoration, set by set, at four loops) and the integrator's on every class it builds (`info` through six loops; `survey`, parts and forests, at seven and eight with `REBAR_I6_FULL=1`); the zero, dropped and refused graphs as the files state; the totals of the strategies of `phi4-bubbles.json` in zero dimensions, the same graphs covered, the side condition |

Not here yet: the reductions and the regrouping of the expansion around the instanton, which are transformations of
the materialized form; the kind collect; and a test of the kind choose in one dimension, where the bubble is a
propagator of mass 2 and every integral is exact.

# A theory as data, and the graphs that follow from it

A theory is described here by a file, and the programs of this directory turn that file into the graphs of its
correlation functions, each with its name and its exact coefficient. Nothing in them knows how the graphs will be
integrated.

| File | What it is |
|---|---|
| [`phi4-zm.json`](phi4-zm.json) | the massive $\phi^4$ theory at zero momentum: the theory of the ten-loop computation |
| [`groups/`](groups/README.md) | the index structure of a theory as data: $O(N)$, the cubic model, $O(n)\times O(m)$, $U(n)\times U(m)$, and two test files of the format |
| [`instanton-ON.json`](instanton-ON.json), [`instanton-ON-reduced.json`](instanton-ON-reduced.json) | the expansion around the $O(N)$ instanton to relative order $t^4$ ([`../instanton/`](../instanton/README.md)): the elements of the fluctuation action and of the Jacobian, the sources, the conventions; and the colours of its reduced and regrouped lists |
| [`SCHEMA.md`](SCHEMA.md), [`IDENTIFIER.md`](IDENTIFIER.md) | every key of a theory file, on the instance of the instanton; the grammar and the algorithm of the name of a graph |
| `rules.py` | the reader of a theory file: it checks every key, rejects the unknown ones, and converts the rationals and the polynomials (`python3 rules.py FILE` prints a summary) |
| `forge.py`, `src/`, `Makefile` | the generator of the graphs, in Python and in C++ (`make` builds `bin/rebar-forge.graphs`) |
| `strands.py` | the group factor of a graph from a group file (its C++ counterpart is `../groups/build/rebar-forge.groups`) |
| `identifier.py`, `canon.py` | the name of a graph: a canonical text form of a coloured multigraph, and the conversion from and to the Nickel index |
| `drawgraph.py` | a graph drawn from its name, with the symbols of the theory file |

## 1. Three layers

| Layer | In | Out |
|---|---|---|
| theory (here) | the bare topologies and a theory file | the graphs, each with its name and its exact coefficient |
| transformation ([`../transformations/`](../transformations/README.md)) | a list of graphs and a rule file | a list of graphs over more kinds of lines, or the same graphs decorated |
| integrator ([`../integrators/tropical/`](../integrators/tropical/README.md)) | a list of graphs | numbers with their errors |

The first layer can be reused with any way of evaluating the graphs: the interface is the list of graphs. What
belongs to a way of computing, the renormalization for instance, is in the other two.

## 2. A theory file

A graph is a coloured multigraph. Its vertices are **points**, each with a point colour; its edges are **lines**, each
with a line colour; and it may carry **decorations**. The **elements** of the theory are the local patterns placed on a
graph: an element has points, legs (a field on a point), a factor and an order in the expansion parameter. The
**sources** are the ends of the functions that are generated. A theory file states what every colour means, what every
element contributes, and with which conventions the coefficients are to be read. It is JSON; rationals are strings
`"p/q"`, never floating-point numbers; an unknown key is an error, so that a misprint cannot silently drop a factor.

| Section | Role |
|---|---|
| `symbols` | every symbol a coefficient may contain |
| `expansion` | the expansion parameter and how the orders are counted |
| `fields` | the fields: their components and the colour of the line that joins two of their legs |
| `points`, `lines` | the colours, which are also the vocabulary of the names of the graphs |
| `elements` | the vertices: order, factor, points, legs, the pairs of legs that share an index, the links between its points |
| `sources` | the ends of the functions: an external leg, an insertion |
| `functions` | the correlation functions to generate: their sources and the selection of their graphs |
| `symmetry_factor` | the normalization of the coefficient of a graph (Sec. 3) |
| `group` | the internal symmetry, in words; the rule itself is a group file (Sec. 5) |
| `decorations` | the marks a graph may carry |
| `identifier` | which name the lists of the theory carry (Sec. 4) |
| `glyphs` | the symbols with which the graphs are drawn (Sec. 7) |
| `implementations`, `notes`, `todo` | where the conventions are implemented, the conventions in words, notes |

The $\phi^4$ file in short: one field, `phi`, with $N$ components, whose line has the colour `G`; three point colours,
the quartic vertex `g4`, the insertion `m2` of $\frac12\phi^2$, and the end `ext` of an external leg; one element,

```
"g4": {"order": 1, "factor": {"rational": "-1/24"}, "points": ["g4"],
       "legs": [["phi", 0], ["phi", 0], ["phi", 0], ["phi", 0]], ...}
```

two sources, the leg and the insertion; and two functions,

```
"Gamma4": {"sources": ["ext", "ext", "ext", "ext"], "selection": "1PI", "selfloops": false},
"Gamma2": {"sources": ["ext", "ext"], "selection": "1PI", "selfloops": false}
```

A selection is `connected`, or `1PI`: the graph without its sources stays connected when any one line is removed.

## 3. The coefficient of a graph

The convention `labelled-sources`: the coefficient of a graph is the sum over the Wick contractions of the elements,
with $1/m!$ for $m$ equal elements and with the sources distinguishable, each graph counted once. For $E$ sources this
is the product of the factors of the elements times $E!/\lvert\mathrm{Aut}\,G\rvert$, the automorphisms acting on
half-lines: the permutations of the vertices that preserve the graph, $m!$ for $m$ parallel lines and $2^m m!$ for $m$
self-loops at a vertex. With the factor $-1/4!$ of the quartic vertex, a $\phi^4$ graph with $V$ vertices has the
coefficient $(-1)^V E!/\lvert\mathrm{Aut}\,G\rvert$: $\frac32$ for the one-loop graph of $\Gamma^{(4)}$, $\frac16$ for
the sunset of $\Gamma^{(2)}$. These are the weights of the lists of the ten-loop computation.

## 4. The name of a graph

A graph is named by a canonical text form of its coloured multigraph, which depends neither on the theory nor on the
program that produced it:

```
[V=<colour of every point>;E=<lines as i-j:colour>;D=<decorations>]
```

in a canonical labelling of the points (colour refinement, then the least encoding over the remaining choices;
`identifier.py`). An empty section is omitted. The one-loop graph of $\Gamma^{(4)}$ and the sunset of $\Gamma^{(2)}$:

```
[V=ext,ext,ext,ext,g4,g4;E=0-4:G,1-4:G,2-5:G,3-5:G,4-5:G,4-5:G]
[V=ext,ext,g4,g4;E=0-2:G,1-3:G,2-3:G,2-3:G,2-3:G]
```

The lists of $\phi^4$ carry the Nickel index (`ee11|ee|`, `e111|e|`), which is shorter and standard for that theory;
`identifier.py` converts in both directions.

## 5. The group factor

The factor that the internal symmetry gives a graph is computed from a **group file** ([`groups/`](groups/README.md)),
not from the theory file: the index of a field is a tuple of strands, a vertex is a sum of patterns that join the strand
ends of its legs with polynomial coefficients, and the factor of a graph is a product of matrices with polynomial
entries over the partitions of the open strand ends. `strands.py` is the reference implementation;
`../groups/build/rebar-forge.groups` is the one in C++ that produces the weights of the cubic and $O(n)\times O(2)$
models.

```
python3 strands.py groups/ON.json --nickel 'ee11|ee|'
python3 strands.py groups/OnxOm.json --nickel 'ee12|e22|e|' --set m=2
```

## 6. The generator

For a function of a theory file and an order (the sum of the orders of its elements), the generator takes the bare
topologies with the valences that the elements and the sources can fill from `../graphs/bin/topologies`, decorates
each in every way with the elements and the sources, gives a decoration its weight (Sec. 3), names the graph (Sec. 4)
and adds the weights of equal graphs.

```
make                                                       # bin/rebar-forge.graphs
bin/rebar-forge.graphs phi4-zm.json Gamma4 3                            # one line per graph: name <TAB> coefficient
bin/rebar-forge.graphs phi4-zm.json Gamma4 3 --group groups/ON.json     # the coefficient times the group factor
bin/rebar-forge.graphs phi4-zm.json Gamma4 9 --1pi                      # the 1PI topologies asked of the enumerator directly
bin/rebar-forge.graphs phi4-zm.json Gamma4 11 --1pi --topologies-from ../graphs/lists/10-loop-4
python3 forge.py phi4-zm.json Gamma4 3                     # the reference implementation, the same output
python3 forge.py check 6                                   # the lists of phi^4 regenerated through six loops
```

- Without `--1pi` every connected multigraph with the valences is enumerated and the selection of the function is
  applied afterwards. This is general, and slow at high orders: seven loops of $\Gamma^{(4)}$ take about a minute.
- With `--1pi`, for a function whose sources have one leg each, the one-particle-irreducible graphs are taken from the
  enumerator directly, as for the stored lists, and the output is written as it is produced and sorted on disk at the
  end. Nine loops of $\Gamma^{(4)}$ take three and a half minutes and 350 MB, nearly all of it the enumeration.
- With `--topologies-from` the bare graphs are read from a stored list instead of enumerated. The ten-loop list of
  $\Gamma^{(4)}$, whose enumeration needs several GB, is decorated in seven minutes and 270 MB.
- `bin/rebar-forge.graphs --pieces DESCRIPTION.json` generates the pieces of a theory whose functions need more than the
  section `functions` states (sources at two points, an index rule followed by the generator), from a description
  written as data.

What has been compared: the graphs and coefficients of $\Gamma^{(4)}$ at one to ten loops and of $\Gamma^{(2)}$ at two
to ten are those of the lists of the ten-loop computation (1 593 254 graphs at ten loops), and with the group file of
$O(N)$ the weight polynomials are those of the ledger's classes; the graphs of the expansion around the instanton
generated from `instanton-ON.json` are those of its Wick generator, term by term (checks L14 and L21). The enumeration
of the bare graphs is shared with the program that made the lists.

## 7. Glyphs and automatic drawing

The section `glyphs` of a theory file associates every line colour with a line style and every point colour with a
symbol, in the terms of the FeynCAD macros of `../papers/feyncad`. `drawgraph.py` draws a graph from its name with
these symbols and no hand-placed coordinate: the points on a circle in the order of the name, parallel lines bowed
symmetrically, self-loops pointing outwards, an external leg as a stub.

```
python3 drawgraph.py --rules phi4-zm.json '[V=ext,ext,g4,g4;E=0-2:G,1-3:G,2-3:G,2-3:G,2-3:G]' --out sunset.mp
python3 drawgraph.py --rules phi4-zm.json --styles         # one FeynCAD macro per colour of the file
```

## 8. Checks

| Check | What it establishes |
|---|---|
| G6 | the conventions of the $\phi^4$ file give the symmetry factors of the lists, by direct Wick contraction and through the automorphisms |
| G7 | the group factors from the group files: the $O(N)$ weights of the ledger's classes, the cubic and $O(n)\times O(2)$ weights of the two programs with those models written in, and 23 group factors in closed form |
| G8 | the generator in C++ prints what the one in Python prints; its graphs and coefficients are those of the lists; with the group file of $O(N)$ it gives the ledger's weight polynomials |
| T7 | the strand engine in C++ prints what the one in Python prints, and its per-order sums are those of the two earlier programs, file for file |
| I5 | the integrator builds its kinds of integrand as its file and the renormalization rules state ([`../transformations/`](../transformations/README.md)) |
| I6 | the programs of the transformation layer apply the rule files as I5's reference and the integrator do ([`../transformations/`](../transformations/README.md)) |
| L14, L21 | the graphs of the expansion around the instanton generated from `instanton-ON.json` and the bare topologies (`../instanton/topological/`) are those of the Wick generator, term by term in the neutral identifier, to relative order $t^3$ and $t^4$ |

They are run by `make -C ../checks G6 G7 G8 T7 I5 I6 L14 L21`.

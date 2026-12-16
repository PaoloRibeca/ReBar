# The neutral identifier of a graph

A canonical text form of a coloured multigraph with coloured vertices, coloured edges (parallel edges and
self-loops allowed) and decorations, independent of the theory and of the program that generated the graph: the
same string names the same graph in the Wick generator's lists (`../instanton/higher/`), in the topological generator's
(`topogen.py`) and in the paper. It generalises `canon.py` (colour refinement, then individualisation), and this
document gives its grammar, the algorithm that fixes the canonical labelling, how the legacy keys map onto it, and
how it relates to the canonical form of `graphs/topologies` (the colour section of the compact format) and to the
Nickel indices of the $\phi^4$ lists. The vocabulary of colours comes from the rules file of the theory
([`README.md`](README.md)).

Implemented by [`identifier.py`](identifier.py) (the canonical form, the text, the parser, the validation against a
rules file, the mappings) and tested by [`idcheck.py`](../instanton/topological/idcheck.py) on every list
(Sec. 7).

## 1. The object

A graph $G=(V,E,D)$:

* $V$: vertices $0,\dots,n-1$, each with a **colour**, a non-empty product of **atoms** (the point colours of the
  rules file: `1`, `Phi`, `ddPhi`, `dPhi`, `x2`, ...; a reduced list's point carries a product, `Phi*xdPhi`), and
  optional **attributes** `name:value` (today one: the external index `ext:a` of a transverse source);
* $E$: a multiset of edges $\{i,j,c\}$ with $i\le j$ ($i=j$ a self-loop) and a colour $c$ (the line colours of the
  rules file: propagators `L`, `T`, `G0`, `H`, `HT`, ...; links `mu`, `X2`; composite `R`, `Y.L.L.T`, ...);
  edges are undirected;
* $D$: a set of global decorations (today one: `sub`).

Legs do not exist: a source is a vertex (weight-1 point with one leg, Sec. 5 for the $\phi^4$ legs). The
coefficient, the piece and the order are not part of the identifier: they belong to the term.

One exception to "a vertex is a point": a point of a reduced list that carries **two or more indexed atoms**
(`ddPhi*xxdPhi`, `Phi*xxdPhi*xxdPhi`, ...) is written as a vertex with its non-indexed atoms (or `1`) plus one
**satellite** vertex per indexed atom, of colour that atom, joined to the point by a link of colour `at`; the `mu`
links then enter the satellites and say which atom they contract (Sec. 4.1). A point with at most one indexed atom
carries it in its colour, as the unreduced lists do.

## 2. Grammar

```
identifier  = "[" "V=" vertices [ ";E=" edges ] [ ";D=" decorations ] "]"
vertices    = [ vertex { "," vertex } ]            ; vertex k of the canonical labelling, k = 0, 1, ...
vertex      = colour { "/" attribute }
colour      = atom { "*" atom }                    ; atoms in ascending code-point order, repeats kept
atom        = id
attribute   = id ":" id                            ; attributes in ascending order of (name, value)
edges       = edge { "," edge }                    ; ascending (i, j, colour); parallel edges repeated
edge        = index "-" index ":" colour           ; i <= j; i = j a self-loop
decorations = id { "," id }                        ; ascending
id          = [A-Za-z0-9_] { [A-Za-z0-9_.] }
index       = "0" | [1-9] { [0-9] }
```

A section is written if and only if it is non-empty, V always, so that every graph has one text; `=` opens a
section, `;` separates the sections, `:` gives a line its colour and an attribute its value, and the brackets
delimit the identifier, so that identifiers can be listed (`[...],[...]`) and embedded in text unambiguously.

Whitespace is not allowed. Comparison of ids is by code point (so `1` < `Phi` < `ddPhi` < `x2`). The composite
line colours of `regroup3.py` (`Y:L.L.LT`, `W:L.L.L.L`, `regroup3.py:137-153`) are written with the first `:`
replaced by `.` (`Y.L.L.LT`), an invertible renaming (the colour before the first `.` is the kind, the rest the
`.`-joined types); the regrouped lists' one-point factors `M:a:b:c` (`regroup3.py:163`) are the atoms `M.a.b.c`;
the Wick lists' `LT` is written `T` (`compare.py:129`). Examples (canonical labellings computed with
`identifier.py canon`):

```
[V=1,1;E=0-1:L;D=sub]                                F2 = iint (L - G0), the two sources joined by one line
[V=1,1,Phi,Phi;E=0-1:L,0-1:L,0-2:L,0-3:L,1-2:L,1-2:L,3-3:H]
                                                     the integral 1020 of the multi-point list of d3 (its key
                                                     4|1;1;Phi;Phi|0-1L,0-1L,0-2L,0-2L,1-2L,1-3L,3-3H||0)
[V=ddPhi,ddPhi;E=0-0:L,0-1:mu,0-1:mu,1-1:L]          tr B^2 with both insertions self-contracted
[V=1,1,dPhi,dPhi;E=0-2:T,1-3:T,2-3:mu]               c c^T between two transverse sources
[V=1/ext:a,1/ext:a,1/ext:b,1/ext:b;E=...]            four transverse sources with two external indices (K4ab)
[V=Phi,ddPhi*xdPhi,xxdPhi,xxdPhi;E=0-2:at,0-3:at,1-2:mu,1-3:mu,2-2:mu,3-3:mu]
                                                     a reduced term: the point Phi x_mu d_nu Phi x_rho d_sigma Phi
                                                     with its two xxdPhi atoms as satellites (0-2:at, 0-3:at)
[V=]                                                 the empty graph: a term reduced to a constant
```

## 3. The canonical labelling

The identifier is the serialisation of the **least encoding** of the graph over the labellings that the search
below visits, where the encoding of a labelling is the pair

```
( ( (colour_0, attributes_0, sorted self-loop colours of 0), ..., (colour_{n-1}, ...) ),
  ( (i, j, sorted multiset of the colours of the edges between i and j) for i < j, ascending ) )
```

compared lexicographically with ids by code point and integers numerically (`canon.py:67-74` `encode`: `lab`
then `ed`). Self-loops are compared inside the vertex entry, as `canon.py` does, and written as edges `i-i:c`
in the text; the text is a one-to-one serialisation of the encoding, not the object compared.

The search is `canon.py`'s (`canonical`, `canon.py:38-105`), unchanged in shape:

1. **Initial colouring** by (vertex colour with attributes, self-loop colours, the sorted tuple of the edge-colour
   multisets towards every neighbour) (`canon.py:55`).
2. **Refinement** (1-WL): the signature of a vertex is (its colour, the sorted multiset of (neighbour's colour,
   edge-colour multiset)); repeat until the number of cells is stable (`canon.py:57-65`). Cells are ordered by the
   ranks of the signatures.
3. **Individualisation**: if a cell has more than one vertex, take the first smallest non-singleton cell, give each
   of its vertices in turn a colour of its own just above the cell, refine, recurse; the leaves are discrete
   colourings (`canon.py:80-100`). The least leaf encoding is the canonical form; the number of leaves that attain
   it is $\lvert{\rm Aut}\,G\rvert$ (vertex automorphisms preserving colours and edge multisets, `canon.py:102-110`
   `want_aut`, `aut_count`).

What `identifier.py` generalises (`canonical`, `identifier.py`): (a) vertex labels are (colour, attributes)
tuples of strings, so that the encoding and the text agree across programs; (b) edge labels are strings of the
rules' vocabulary; (c) decorations are appended outside the search (they are global and do not affect the
labelling); (d) `to_text(encoding, decorations)` serialises, `from_text(s)` parses (the grammar enforced:
sorted atoms, attributes and edges, `i <= j`), `validate(g, rules)` checks every colour, attribute and decoration
against the rules file (`theories/rules.py`; the families `Phi<k>`, `M.<a>.<b>.<c>`, `Y.<types>`, `W.<types>` by
pattern); (e) the automorphism count comes with the encoding (`canonical(g)[1]`, for the topological weights,
`topogen.py:254`, and $S_G$).

Correctness: two graphs get the same encoding iff they are isomorphic as coloured multigraphs with attributes
(the search visits a leaf for every discrete refinement of the initial colouring, so an isomorphism maps leaves
to leaves with equal encodings, and the least leaf is an invariant; the converse holds because the encoding is a
complete description). Cost: for the graphs of these lists (at most 6 points in the unreduced lists at relative
order $t^3$, 9 vertices with the satellites of the reduced lists; 16 points at $t^4$) refinement leaves at most a
few symmetric cells: `idcheck.py` canonicalises the 6670 terms of `terms3.json` in 24 s, every list and test of
Sec. 7 in 3.5 min. The pathological case of large cells (e.g. $q^8$: eight `Phi` points each with one `e` leg)
has $8!$ leaves without pruning; `canon.py` and `identifier.py` have no automorphism pruning, and no list has needed
it, the vacuum part at relative order $t^4$ (`X:8`, generated by `topogen.py --tmax 4` in check L21) included.

## 4. The legacy keys and their mapping

### 4.1 The Wick key (`gen.py:250-282`, `gen3.py:179-261`; the lists of `termio.py:27-37`)

`key = (desc, edges, r2, chains)`: `desc` the points as sorted tuples of factor names, `edges` `(i, j, "L"|"LT")`,
`r2` the pairs joined by $(x-y)^2$, `chains` the spatial-index chains, `("P", seq)` open and `("C", seq)` closed,
each `seq` a sequence of `(point, factor name)` (`gen.py:189-247`). `gen.canon` minimises over all permutations
within the classes of an invariant (`gen.py:262-282`), `gen3.canon` over the leaves of a refinement search
(`gen3.py:206-261`): same format, labellings not guaranteed equal, so the mapping below re-canonicalises.

Mapping to the identifier (`identifier.from_wick_key`, as `compare.py:118-142` does it for the unreduced lists):

| Wick key | identifier |
|---|---|
| point `()` | vertex colour `1` |
| point `("Phi",)`, `("x2",)`, ... | colour = the atoms joined by `*` in sorted order (a single atom as is; `M:a:b:c` as `M.a.b.c`) |
| point `("LapPhi",)` | colour `ddPhi` with a self-loop `mu` (`compare.py:126-127`) |
| point with two or more indexed atoms | its other atoms (or `1`), plus a satellite vertex per indexed atom joined by `at` |
| edge `(i, j, "L")` / `"LT"` / `"Y:..."` | `i-j:L` / `i-j:T` / `i-j:Y....` |
| `r2` pair `(i, j)` | `i-j:X2` |
| chain `("C", [p_0..p_{k-1}])` | edges `v_t-v_{t+1 mod k}:mu`, $v_t$ the vertex of the step (the point, or its satellite) |
| chain `("P", [p_0..p_{k-1}])` | edges `v_t-v_{t+1}:mu`, $t<k-1$ |
| `subG0` true | decoration `sub` |
| transverse source: a point `()` whose only line end is an `LT` | attribute `ext:a` on its vertex (the Wick lists have one label, `"FIX"`, `gen.py:171`; `identifier.EXT`); `to_wick` drops the attribute |

The chain-to-`mu` mapping is lossless when every point carries **at most one indexed atom**, which is true of the
unreduced lists (the five factor tuples of `compare.py:54-55`; a point with two slots has degree 2 in the `mu`
multigraph and a one-slot point degree 1, so the paths and cycles are recovered uniquely). The reduced and regrouped
lists have points with several indexed atoms (counted by `idcheck.py`: 761 of the 6440 terms of `terms3-red.json`, 175
of the 5422 of `regrouped3-d3.json`, 4 of the 286 components of `data/d2-terms-d3.json.xz`; 23 kinds of such points,
from `ddPhi*xxdPhi` and `dPhi*xPhi` to `xxdPhi*xxdPhi*xxdPhi*xxdPhi`), and there a plain `mu` edge at the point would
not say which atom it enters: two distinct terms of `X` at $\epsilon^6$,
$x_\mu\partial_\nu\Phi\,\partial_\mu\partial_\nu\Phi\cdot x_\rho\partial_\sigma \Phi\,x_\rho\partial_\sigma\Phi$ and the
ring $x_\mu\partial_\nu\Phi\,\partial_\nu\partial_\rho\Phi\,x_\rho\partial_\sigma \Phi\,x_\sigma\partial_\mu\Phi$ over
the same two points, collapse onto one identifier (20 such collisions in `terms3-red.json`). The **satellite** rule
resolves it: a chain's visit to `(point, name)` is one whole atom of that name (a two-slot atom when the chain passes
through, a one-slot atom at the end of an open chain), so the visits are matched to the satellites of that name in turn,
and since identical atoms at a point are interchangeable every matching gives the same graph. With it the mapping is
lossless on every stored list (Sec. 7): key → identifier → `to_wick` → `gen3.canon` gives the key back for every term of
every list `generate.py` writes today.

The stored `data/d2-terms-d3.json.xz` is the exception in labelling only: 86 of its 286 component keys come back
in another labelling than their own (they were canonicalised by an earlier `gen3.canon`), and a brute-force
relabelling shows each pair to be the same graph (`../instanton/topological/idcheck.py`).

Inverse: identifier → Wick key is `identifier.to_wick` (the satellites merged back into their points, the `mu`
links turned into index labels on the atoms' slots, `ddPhi` with a self-loop back to `LapPhi`, the `ext`
attribute dropped) followed by `gen3.canon`. This is how the term lists are read since format `rebar-terms 2`
(`../higher/termio.py`): a list carries the identifier of every term and no key; `load_terms` rebuilds the key of
`gen3.canon` from the identifier (`termio.term_key`), so that every consumer of the lists (`regroup3.py`,
`classify3.py`, `cost3.py`, `multipoint.py`, `export3.py`, `tropical/tools/*`, check L9) keeps working on the key
it always used, and the generator keeps its internal keys and emits the identifier (`termio.term_id`).

### 4.2 topogen's graphs

`topogen.py` builds every graph as an `identifier.Graph` (the points with the colours and attributes
of the rules file's elements and sources, the lines coloured by their field, the links of the elements) and
canonicalises it with `identifier.canonical`, so its output is a term list in the same format as the Wick
generator's, named by the same identifiers: there is no second key. A transverse source carries `ext=<label>`
from the piece's definition (`a`, and `b` for the second index of `K4ab`), which is what `from_wick_key` gives the
Wick lists' transverse sources (4.1); so `K4ab`'s graphs are told apart from `K4T`'s by the identifier itself.
`compare.py` compares the two lists graph by graph in the identifier (missing, extra, different coefficient), and
`idcheck.py` finds the identifiers of `build/pieces.json` equal, piece by piece and order by order, to those of
`terms3.json` (28 of 28; `K4ab` has no Wick counterpart).

### 4.3 The spec text of `classify3.py` and the paper's `\exKey`

`4|1;1;Phi;Phi|0-1L,0-1L,0-2L,0-2L,1-2L,1-3L,3-3H||0` (`example.mp:28`, `paper.py:679`) is a third text form with
the same content (points; lines; `r2`; chains). The paper's worked example names its integral by the neutral
identifier; the spec text is an internal format of `classify3.py`.

## 5. Relation to `graphs/topologies` and to the Nickel indices

### 5.1 What `topologies` canonicalises

`topologies` knows a **bare** graph: vertices with a valence, a number of legs and a number of self-loops, and
uncoloured lines with multiplicities (`topologies.cpp:141-147` the key: per vertex valence less one and self-loops,
then the upper triangle, bit-packed; `297-300`: the initial colouring by (valence, legs, self-loops)). Its
canonical form is colour refinement on the multiplicity signatures towards each cell (`230-265`), individualisation
of the smallest non-singleton cell (`280-296`), least key over the leaves (`284`), with the automorphism count
as the number of leaves attaining it (`284`, `naut`): the same algorithm as `canon.py`, on different data. The
colour section of the compact format (`V(<colours>[self-loops]upper triangle)`, `475-490`) carries only the legs,
as negative colours (`colour -k` = $k$ legs, written only when some valence differs from 4, `486`); positive
colours, GAU's vertex types, are rejected on reading (`593`). So today `topologies` has no vertex or line colours
beyond valence and legs, and its canonical form is that of the **shape** of a graph.

### 5.2 The mapping: forget the colours

Define $\beta(G)$, the **shape** of an identifier: every vertex (satellites included) keeps its degree (valence =
number of incident edge ends, self-loops counting twice), legs 0 (a source is a vertex, not a leg), every edge
colour (`L`, `T`, `mu`, `X2`, `at`, ...) becomes one line, decorations dropped (`identifier.bare`: the
plain-integer form `V`, self-loops per vertex, upper triangle, `topologies.cpp:578-585`, read by `topologies -r -x`,
`-x` for no legs, `110`, which prints the canonical key of the shape in hexadecimal, `772-787`). The shape is
**not** the bare topology that `topogen.py` decorated into $G$: a multi-point element (a Jacobian trace, the
bilocal source) is one vertex of that topology but several points of $G$, and the integrand does not say which
points formed an element (a `Phi` point with one `e` leg is `L1` or a $q$ of a Jacobian element alike; the
coefficients of both are summed into one term). The topology is a contraction of the shape that the identifier
does not determine, so the mapping tested is between the two canonical forms **on the same objects**:

* **shapes**: for every list, the terms partitioned by `topologies -r -x` of $\beta(G)$ and by the identifier of
  the uncoloured graph (`identifier.uncoloured`: every colour `1`/`l`) must be the same partition, i.e. the two
  canonical forms agree as equivalence relations on the shapes. They do on every list (Sec. 7: 431 shapes for
  the 6670 terms of `terms3.json`, 448 for the reduced lists, 314 for the regrouped one, 431 for `pieces.json`).
* **topologies of a piece**: a term whose elements are all local vertices (no `mu`, no `X2`) and whose point
  graph is connected has $\beta(G)$ equal to the topology it came from; its key must be among the keys of the
  topologies `topologies -t -l` generated for the piece's valence lists (`piece_valence_multisets`,
  `topogen.py:267-291`). It is, for every piece and order; the terms whose point graph is disconnected are the
  $q^m$ Jacobian elements (one vertex of the topology, $m$ points without links): 109 of the 1542 local-only terms
  of `X` at $\epsilon^6$. The topologies without such a decoration are a count, not an error (18 of the 260 of
  `X` at $\epsilon^6$: their valence lists need a Jacobian element).

The two canonical forms need not agree in **labelling** (different tie-breaking, different encodings); they agree
as **equivalence relations**, which is all the mapping needs. Decoration stays in Python (`topogen.py`): it takes 30
s at relative order $t^3$ and about three minutes at $t^4$ (`topogen.py --tmax 4`). For `topologies` to carry the
colours itself (a colour section with positive colours for vertex types and a line-type matrix for edge colours,
i.e. the GAU `colours` and line-set codes that `gaugraph.py` already parses, `gaugraph.py:33-40`, `198-238`), so that
its general mode generated coloured graphs directly, it would need a colour-aware refinement in `topologies.cpp` (the
signature `WEIGHT[x] * popcount(nb[x][i] & cm[c])`, `239`, would take a per-colour neighbour mask) and a canonical
form that includes the colours, which then **is** the neutral identifier's encoding in another serialisation.

### 5.3 The Nickel index

For the $\phi^4$ lists every vertex has one colour (the quartic vertex; the $\phi^2$ insertion a second one) and
every line one colour, and the external legs are explicit: the Nickel index (`topologies.cpp:624-684`,
`gaugraph.py:519-570`) is the least, over the numberings of the vertices, of the string that lists for each vertex
`e` per leg then the labels $\ge$ its own of its neighbours once per line (`|` separating vertices, `|` < `e` <
digits < letters). It is a complete invariant for that class, hence a canonical text form in its own right. The
mapping to the neutral identifier (`identifier.from_gau`, `from_nickel`, `to_nickel`): a leg becomes a 1-valent
vertex of colour `ext` (the rules file's source), a vertex of the graph the colour `g4` (or `m2`), a line `G`;
the neutral identifier and the Nickel index are then two serialisations of the same isomorphism class, and
`gaugraph.py nickel` / `from_nickel()` (`683-705`) convert in both directions. The $\phi^4$ rules file
(`theories/phi4-zm.json`) declares `"identifier": {"form": "nickel"}`: its lists (the integrator's,
`integrators/tropical/data/lists`) keep the Nickel index. Tested (Sec. 7): on `graphs/lists/<L>-loop-2` ($L\le6$) and
`<L>-loop-4` ($L\le5$) the identifiers are distinct, partition each list as `topologies -r` does, and the Nickel
index computed through the identifier equals `gaugraph`'s; on the integrator's `gamma2_L1..L6` (with and without
self-loops) and `gamma4_L1..L5` Nickel → identifier → Nickel is the identity. The $\phi^4$ lists do not carry the
neutral text.

## 6. Summary of the conventions fixed here

1. Vertices are points; sources are vertices; no legs; a point with two or more indexed atoms carries them as
   satellite vertices joined by `at`.
2. Vertex colour = sorted product of atoms, with sorted attributes; edge colour = one id; decorations global.
3. Canonical labelling = `canon.py`'s least leaf (refinement + individualisation of the first smallest cell) on
   the encoding ((colour, attributes, self-loops) per vertex; (i, j, colour multiset) per pair).
4. Text = `[V=...;E=...;D=...]`, the serialisation of that encoding, self-loops as `i-i:c`, parallel edges repeated.
5. Legacy mappings: Wick key by the table of 4.1 (lossless on every list); topogen key by 4.2 (identity up to
   the source labels); `topologies` by forgetting colours on the shape (5.2); Nickel by legs → `ext` vertices (5.3).

## 7. Implementation and tests

| File | What it does |
|---|---|
| `identifier.py` | `Graph`, `canonical` (encoding and automorphism count), `to_text`, `from_text`, `identifier`, `validate` (against `theories/rules.py`'s reading of a rules file), `from_wick_key`, `to_wick`, `from_topogen_key`, `bare`, `uncoloured`, `from_gau`, `from_nickel`, `to_nickel`; `identifier.py canon TEXT...` and `identifier.py nickel NICKEL...` on the command line |
| `idcheck.py` | the tests below; `--higher DIR` the lists of `../higher/generate.py all`, `--pieces FILE` topogen's output, `--loops L2,L4` the $\phi^4$ range; exit status 0 iff every test passes (`make idcheck` runs it on `build/`) |

Results of `idcheck.py` on the lists regenerated by `generate.py all` and `topogen.py` (2026-11-08, 3.5 min):

| List | Terms | Tests |
|---|---|---|
| `terms3.json`, `terms3-rotgauss.json`, `terms3rg.json` | 6670, 7134, 7172 | colours declared; text round trip; key → identifier → key the identity; identifiers distinct within each piece and order; 431 shapes, the same partition by `topologies -r -x` and by the uncoloured identifier |
| `terms3-red.json`, `terms3rg-red.json` | 6440, 6586 (761, 764 with satellites; up to 9 vertices) | the same; 448 shapes (12, 15 graphs beyond `topologies`' limits of valence 8 skipped) |
| `regrouped3-d3.json` | 5422 (175 with satellites) | the same; 314 shapes |
| `data/d2-terms-d3.json.xz` (components) | 286 (4 with satellites) | the same, except that 86 keys come back in `gen3.canon`'s present labelling (the same graphs by brute force) |
| `build/pieces.json` | 6672 | the same; identifiers equal to `terms3.json`'s for the 28 pieces and orders (`K4ab` has none); the connected local-only terms of every piece and order on shapes among the piece's topologies |
| `theories/instanton-ON.json` | 35 Jacobian elements to $\epsilon^6$ | ids, orders, factors and points equal to `gen3.jacobian_terms(6)` |
| `graphs/lists/1..6-loop-2`, `1..5-loop-4` | 1, 2, 5, 17, 68, 313; 1, 2, 8, 27, 129 | identifiers distinct, the same partition as `topologies -r`, Nickel through the identifier = `gaugraph` |
| `integrators/tropical/data/lists/gamma2_L1..6[_with_selfloops]`, `gamma4_L1..5` | 1..75; 1..129 | Nickel → identifier → Nickel the identity, identifiers distinct |

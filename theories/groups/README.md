# theories/groups — the index structure of a theory as data

A group file describes how the internal indices of a theory flow through its graphs, so that
`theories/strands.py` can compute the group factor of any graph of the theory: every field index is a tuple
of **strands**, each in an index space, and every vertex or propagator is a sum of terms, a coefficient
times a **pattern** that joins the strand ends of its legs. The factor of a graph is then a polynomial
in the dimensions, in their inverses where needed, and in the couplings, exact (rational arithmetic).

```
strands.py theories/groups/ON.json --nickel 'ee12|e22|e|'
strands.py theories/groups/QCD.json --graph 'qqg qqg : 0.1-1.0 0.2-1.2'
0 1	1/2*N - 1/2*N^-1
# basis quark two-point
delta_q	1/2*N - 1/2*N^-1
```

## 1. Format

A JSON object with the keys below (`name`, `statement` and `implemented` are text for the reader).

* `constants`: `{name: expression}`, substituted when the file is read (QCD: `"T_F": "1/2"`).
  `--set NAME=VALUE` overrides a constant or fixes any other symbol, e.g. `--set m=2` for the
  O(n) x O(2) model, `--set v=0`.
* `spaces`: `{name: {"dimension": expr, "loop": expr, "oriented": bool}}`. `loop` is the value of a
  closed strand (default: the dimension; `-N` gives the Sp(N) sign convention). In an `oriented` space
  (the fundamental of U(N) or SU(N), the flavour of a fermion) every strand end has a direction.
* `fields`: `{name: {"strands": [[strand, space], ...]}}`; in an oriented space
  `[strand, space, "in" | "out"]`, the direction of the arrow as seen from the vertex. A field may have
  no strand (the photon). Examples: the O(N) vector `[["a", "V"]]`; the O(n) x O(m) bifundamental
  `[["s", "S"], ["f", "F"]]`; the quark `[["c", "F", "in"]]` and the antiquark `[["c", "F", "out"]]`;
  the gluon `[["o", "F", "out"], ["i", "F", "in"]]`, the two indices of the generator (T^a)_i^j.
* `tensors`: `{name: {"legs": [field, ...], "terms": [[coefficient, [block, ...]], ...]}}`. A block is
  a string of strand ends, `"leg.strand"` (`"0.s 1.s"`) or just `"leg"` for a field of one strand
  (`"0 1"`); every end of every leg is in exactly one block; a block has at least two ends, all in one
  space (a pair is a delta, four ends the cubic d_abcd); in an oriented space every block is a pair that
  joins an `out` end to an `in` end. Instead of `terms`, `"sum": [[coefficient, tensor], ...]` combines
  tensors whose legs carry the same strands (the field names may differ: the ghost vertex is `f` on the
  legs ghbar, gh, g).
* Coefficients are expressions: integers, symbols, `+ - * / ^`, parentheses; a divisor must be a
  monomial, so the results are Laurent polynomials (`1/N`, `N^-2`); `i` is the imaginary unit
  (`i^2 = -1`), which the strand form of f^abc needs.
* `vertices`: the vertices of the theory (any tensor of the file may be a vertex of a graph);
  `nickel`: the vertex of every vertex of a Nickel index (phi^4 graphs). If the legs of the `nickel` tensor
  are of several fields (a complex field and its conjugate, `["Phibar", "Phi", "Phibar", "Phi"]`), a Nickel
  graph, whose lines have no direction, is the sum over the **arrangements** of those fields on the slots of
  every vertex: per distinct sequence of fields on the slots (six for two Phi and two Phibar), the mean of the
  tensor over the permutations of its legs that give it. A line takes the propagator of the fields at its two
  ends, and an arrangement that puts on a line two fields without one (Phi with Phi) vanishes. The fields must
  have their strands in the same spaces, in the same order (their directions may differ, as they should in an
  oriented space).
* `propagators`: two-leg tensors; a line between legs of the fields f and g takes the propagator whose
  legs are (f, g) or (g, f). A propagator may be a sum of terms (the gluon: T_F (delta delta - (1/N)
  delta delta)).
* `external`: `{field: tensor}`, a map applied to every external leg of that field before the
  projection, read with leg 0 the leg of the graph and leg 1 the same leg after the map (both with the
  directions seen from the graph, so that the identity is `"0.o 1.o", "0.i 1.i"`). QCD uses the
  projector on traceless matrices for the adjoint legs, which removes the parts of the strand tensor
  that a traceless generator does not see.
* `bases`: `[{"name", "structures": [tensor, ...], "symmetrize": bool}]`, the external structures on
  which a graph is read: the first basis whose legs are those of the graph. With `symmetrize` the graph
  (and the structures) are averaged over the permutations of the legs of equal field: the phi^4
  four-point graphs on the coupling tensors (S; S and d; E_u and E_v), the two-point graphs on delta. A Nickel
  graph of several fields gives a tensor per sequence of fields on its external legs, and is read as their
  mean over the k!/(k_1! k_2! ...) sequences of those fields (an absent one zero), each relabelled to the legs
  sorted by field (in the order of the file): with `symmetrize`, the coefficients are those of the same theory
  in real components (`UnxUm.json` and `UnxUm-real.json`).

## 2. Graphs

`--nickel NICKEL` (phi^4: per vertex its legs `e` and its lines to vertices of equal or higher label,
`0-9` then `A-Z`; the legs in vertex order). `--graph` takes the compact form
`TYPE TYPE ... : v.s-w.s ... [: v.s ...]` (the vertex types, then the lines between slots, vertex.slot,
the slots of a vertex being the legs of its tensor in order, then optionally the order of the external
legs) or JSON `{"vertices": [...], "lines": [["v.s", "w.s"], ...], "external": ["v.s", ...]}`. Every
slot that is not on a line is external, by vertex and slot unless `external` gives the order. A Nickel graph
of several fields is printed after a line `# legs ...`, the sorted fields of the legs it is read on; `--graph`
takes its vertices as written (no arrangements).

## 3. The computation

The vertices are taken in an order of small cut (the greedy order of `groups/src/tensors.cpp`, from
every start vertex). The state is the set partition of the open strand ends, those of the cut lines at
their processed end and of the external legs met so far, into index components, and it carries a
polynomial. Adding a vertex applies every term of its tensor and of the propagators of the lines it
completes (self-loops included), joins the ends, and every component left with no open end is closed,
multiplying by the loop value of its space; the spaces are handled separately, and the arithmetic is on
integers with the common denominator of each step. The result is `{partition of the external strand
ends: polynomial}`; the projection on a basis applies the `external` maps, symmetrizes if asked, and
solves for the coefficients of the structures exactly (Gauss–Jordan with monomial pivots), checking that
the tensor lies in their span (otherwise an error).

A Nickel graph of several fields: the state also carries the field of every open slot (the processed end of
a cut line, an external leg met so far). Adding a vertex applies each arrangement whose lines to the
processed vertices, the fields of their far ends read from the state, and self-loops have propagators; the
slots it opens take its fields. States with the same partitions and fields merge, so that the sum over the
orientations of the lines is done inside the sweep; at the end there is a tensor per sequence of the fields
of the external legs. With 2p open slots the states are at most (2p)!, against ((2p - 1)!!)^3 for the same
theory in real components (a third strand of dimension 2) and ((2p - 1)!!)^2 for O(n) x O(m). When the
exchange of the two fields maps every arrangement, and the propagators between them, to one with the same
terms (`UnxUm.json`), `groups/src/strands.cpp` keeps one of every two conjugate states (the one whose first
open slot is of the first field, the result doubled when a step closes every slot), which halves its states;
`theories/strands.py` keeps both, so that check T7 compares the two (twice the states).

## 4. The files

| file | theory | read on | checked by G7 against |
|---|---|---|---|
| `ON.json` | O(N), u S_abcd | S; delta | the ledger's O(N) weight polynomials, b1–b6, h2–h6, c1–c6 |
| `cubic.json` | u S_abcd + v d_abcd | S, d; delta | groupweights (cubic) on the same classes |
| `OnxOm.json` | O(n) x O(m), u E_u + v E_v, m symbolic | E_u, E_v; delta | groupweights (onm, m = 2); at v = 0, O(N) with N = n m |
| `QCD.json` | SU(N), quarks, gluons, ghosts, T_F = 1/2 | delta_q; delta_g; T; f, d; vacuum | C_F, C_A, T_F, two-loop self-energies, vertex corrections, f f, d d, quartic Casimirs |
| `QED.json` | U(1), n_f flavours of equal charge e | delta_psi; photon; vertex; four photons; vacuum | n_f per fermion loop |
| `UnxUm.json` | U(n) x U(m), a complex n x m matrix: u (Tr Phi^+ Phi)^2 + v Tr (Phi^+ Phi)^2 on the fields Phi, Phibar | E_u, E_v; delta | `UnxUm-real.json`; at m = 1, O(2n) with u + v; n <-> m (b1–b4, h2–h5, c1–c5); T7: the C++ engine to five loops |
| `UnxUm-real.json` | the same in real components, three strands (n, m, 2): the reference of the checks, unusable beyond six loops | E_u, E_v; delta | (the reference) |

SU(N) structure constants are not primitive: f^abc = -(i/T_F) Tr([T^a, T^b] T^c) and d^abc =
(1/T_F) Tr({T^a, T^b} T^c) are written as traces of generators in strands, the gluon line is the
completeness relation, and the four-gluon vertex is the sum of its three colour structures f f, each
with a symbol (K_s, K_t, K_u) that stands for its Lorentz structure.

## 5. Limits

Group factors only: no signs of closed fermion or ghost loops, no symmetry factors (multiply by S_G),
no Lorentz structure. The cost grows with the number of partitions of the frontier, so with the cut of
the graph and the number of strands per field (the two-strand O(n) x O(m) model is the slowest of the
files, `UnxUm.json` apart: about 1.5 times its time and twice its states and memory). A complex field
belongs in its own file as Phi and Phibar, not in real components: the strand of the real and imaginary
parts pairs independently of the others (`UnxUm-real.json` needs more than 1.5 GB on some six-loop
graphs). The arrangements of a Nickel graph must all have the same external fields (true when the vertex
conserves the charge); at most sixteen fields on the Nickel vertex. A field of several charges (QED with
flavours of different charges) needs one field per charge.

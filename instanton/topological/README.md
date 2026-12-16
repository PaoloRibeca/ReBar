# The graphs of the expansion around the instanton, generated from the bare topologies

The expansion around the $O(N)$ instanton is a series in $t$, the coupling of the saddle-point expansion ($t=-g_0/6$ in
units of the mass, the $s$ of the Letter); its terms are counted in powers of $\epsilon$, $t=\epsilon^2$, and relative
order $t^r$ gives the correction $d_r$ of the large-order behaviour ($r+1$ loops around the instanton). It is organised
in *pieces*: the vacuum part $X$ and the connected correlation functions of the sources, the insertions of the external
fields $\int\ell$, $\int\tau_a$, $\int x^2\ell$, $\iint(x-y)^2\ell(x)\ell(y)$ and $\iint(x-y)^2\tau_a(x)\tau_a(y)$,
with $\ell$ and $\tau_a$ the longitudinal and transverse fluctuations of the Letter (the code's $\eta$ and $\xi_a$;
this $\eta$ is not the anomalous dimension) ($T$, $S$, $F_2$, $F_{2T}$, $Q$, $Q_T$, $K_3$, $K_{3T}$,
$K_4$, $K_{4a}$, $K_{4T}$, $K_{4ab}$: thirteen in all with $X$, listed in the docstring of `topogen.py`); at relative
order $t^r$ a piece with $k$ sources has the order $\epsilon^{2r-k}$. This directory is an independent generation of
every piece to relative $O(t^3)$ (the corrections $d_1$, $d_2$, $d_3$), and with `--tmax 4` to $O(t^4)$ ($d_4$), from
the rules file of the theory, [`../../theories/instanton-ON.json`](../../theories/README.md) (the elements of $-S$ and
of $\ln\lvert\det J\rvert$ with their factors, the sources, the symmetry-factor convention, the $O(N)$ rule), and the
bare topologies of [`../../graphs`](../../graphs/), without the code of the Wick-contraction generator of
[`../higher/`](../higher/), whose output it is compared with graph by graph in the neutral identifier
([IDENTIFIER.md](../../theories/IDENTIFIER.md)).

    make check    # ../../graphs/bin/topologies, build/pieces.json, build/terms3-wick.json, toycheck.py, compare.py (3 min)

By default `topogen.py` generates the orders needed for $d_1$ to $d_3$. With `--tmax 4` it also generates the next order
of every piece, needed for $d_4$, in about three minutes and 760 MB on one core, most of them for the vacuum graphs ($X$
at $\epsilon^8$: two minutes, 720 MB). Check L21 compares twelve of the thirteen pieces of that order with the Wick
generator (`../higher/gen4fast.py`), which has no counterpart of $K_{4ab}$. To relative $O(t^3)$ this route is the
generator of the lists from which $d_1$ to $d_3$ are computed: `../higher/generate.py delta` takes its list
(`pieces.json`, its piece names mapped onto those of `gen3.QUANTITIES`) as the term list that is reduced, regrouped and
integrated, and the Wick-contraction generator is its check (`generate.py wick`, compared here graph by graph; check
L14). The regrouped integrals of relative order $t^4$ from which $d_4$ was computed are stored with the ledger
(`../ledger/d4/inputs/`). The lists in the Gaussian rotation gauges, used only by the checks in $d=0$ and $d=1$, come
from the Wick generator.

| File | What it does |
|---|---|
| `topogen.py` | For each piece (`X`, `T`, `S`, `F2`, `F2T`, `Q`, `QT`, `K3`, `K3T`, `K4`, `K4a`, `K4T`, `K4ab`) and order: the lists of vertex valences the elements of the rules can fill, the connected graphs with those valences and no legs from `../../graphs/bin/topologies -t`, every decoration of their vertices with an element of that valence (the rules' `elements` and `sources`: points, legs, pairs, links, factor, order) and an arrangement of its legs on the half-edges, the colour of the lines from the field of their legs ($L$, $L_T$), the weight $\prod(\text{factor}\times\text{leg realisations})\prod_s m_s!/\lvert\mathrm{Aut}\,T\rvert$ of a labelled decoration (the `symmetry_factor` convention; $\lvert\mathrm{Aut}\,T\rvert$: vertex permutations, permutations of parallel lines, self-loop permutations and flips), the $O(N)$ factors on the index strands (the `group` rule), the links as coloured edges, the decoration `sub` when every element is translation invariant; the graphs canonicalised by `identifier.py` → `build/pieces.json`, a term list in the format of `../higher/termio.py` (`rebar-terms 3`) |
| `jacobian.py` | $\ln\lvert\det J\rvert=(N-1)\ln(1+\epsilon q/I_2)+\mathrm{tr}\ln(1+b-k)$ from the Schur complement of the rotation block, expanded into patterns of insertions ($B$, $q$, $c$) with their index links and coefficients, to $\epsilon^6$: the independent derivation of the Jacobian elements of the rules file for $d_1$ to $d_3$, which `idcheck.py` compares with them (graphs and factors); those of $\epsilon^7$ and $\epsilon^8$, which $d_4$ needs, are tested by the formal model of `toycheck.py` (check L21) |
| `../../theories/canon.py` | The canonical form of a small coloured multigraph (colour refinement, then individualisation); `topogen.py` uses its automorphism count on the bare topologies |
| `toycheck.py` | The pieces against the direct Laplace expansion of the literal $d=0$ model ($N=1\ldots4$, with and without counterterms) and of a formal $d=0$ model with one random rational per ingredient (the determinant exact by the matrix determinant lemma), exactly; `--quick`: the formal model at one point |
| `compare.py` | Two term lists (`build/pieces.json` and the unreduced list of the Wick generator, `../higher/generate.py wick`, `terms3-wick.json`; both read as plain JSON) graph by graph in the neutral identifier: missing, extra and different coefficients; the piece names of the two generators aliased (`F2` = `K00`, ...) |
| `../../theories/identifier.py` | The neutral identifier of a graph ([IDENTIFIER.md](../../theories/IDENTIFIER.md)): the canonical form of a coloured multigraph with attributes (`canon.py`'s algorithm), its text `[V=...;E=...;D=...]`, the parser, the validation against a rules file, the mappings from and to the Wick key (used by `../higher/termio.py` to write and read the term lists), to the bare shape read by `topologies -r -x`, and from and to the Nickel index of the $\phi^4$ lists |
| `idcheck.py` | The identifier tested on every list: canonical texts, identifier → key → identifier lossless, distinct identifiers, the shapes partitioned as `topologies -r -x` partitions them, the pieces equal to those of the list of the Wick generator (`terms3-wick.json`), the components of `../data/d2-terms-d3.json.xz` key → identifier → key, the Jacobian elements of the rules file against `gen3` and against `jacobian.py`, the $\phi^4$ lists through the Nickel index (`make idcheck`) |

`topogen.py --mutate NAME` multiplies the factor of one element of the rules by 101/100 (an element id, or the
first Jacobian element of order $k$, `Pk`): a negative control, which `toycheck.py` must detect. Check L14 of
[`../../checks/`](../../checks/) runs the chain and six such controls.

What it certifies: the list of graphs and their weights (combinatorics, $O(N)$ factors, the Jacobian elements, the
subtraction) as the rules file states them. The $d=0$ checks test the rules from first principles where they
survive in zero dimensions. The reduction, the regrouping, the composition and the integrals are tested by checks
L9–L13, L15–L17 and L28 to relative order $t^3$, and by L22, L23, L26, L33, L35 and L36 at relative order $t^4$ and in
the assembly of $d_4$.

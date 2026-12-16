# The schema of a theory file in full, with the instanton as its worked instance

The detailed reference behind [`README.md`](README.md): every key of a theory file, written around the file of the
expansion around the instanton.

One file per theory, `theories/<theory>.json`, read by every generator of graphs, by the generator of the paper's
tables and by the drawing macros, so that the paper, the code and the figures cannot drift: the rules file is the
single source. This document is the schema of such a file and its worked instance, `instanton-ON.json`, the elements
of the graphs of the expansion around the $O(N)$ instanton to relative order $t^4$, with the
symmetry-factor and $O(N)$ conventions as the two generators of that expansion implement them today
(`instanton/higher/gen.py`, `gen3.py`: Wick contraction; `instanton/topological/topogen.py`, `jacobian.py`: the
bare topologies of `graphs/bin/topologies` decorated). The grammar of the neutral identifier that names a graph
whatever generated it is in [`IDENTIFIER.md`](IDENTIFIER.md).

Files: [`instanton-ON.json`](instanton-ON.json) (the instance below), its companion
[`instanton-ON-reduced.json`](instanton-ON-reduced.json) (the derived colours of the reduced and regrouped lists, Sec.
2.16), [`phi4-zm.json`](phi4-zm.json) (Sec. 7), [`rules.py`](rules.py) (the reader: `rules.load(path)` checks the schema
key by key, rejects unknown keys and undeclared symbols, converts the rationals and the polynomials in $N$;
`python3 rules.py FILE` prints a summary). Consumers today:
`instanton/elements.py` (the table of the elements, Sec. 8), `instanton/topological/topogen.py` (the topological
generator, Sec. 8 D), `theories/identifier.py` (the colours of a graph validated against the file) and
`theories/drawgraph.py` (the symbols of the figures, Sec. 6).

## 1. What a rules file is

A graph of the expansion is a coloured multigraph: its **vertices are points** (positions integrated over all space),
each carrying a **point colour** (the background weight at that point: $1$, $\Phi$, $\partial\partial\Phi$, $x^2$, ...);
its **edges are lines** between points, each with a **line colour** (the propagator: $L$, $L_T$, ...; also the
non-propagator links of a multi-point element, a contracted translation index $\mu$ or the weight $(x-y)^2$); and it may
carry **decorations** (today one: `sub`, the subtraction of the perturbative normalisation,
$\prod(\text{lines})-\prod G_0$). The **elements** of the Feynman rules (the rows of the table of the elements) are the
local patterns that the generators place on a graph: an element has one or more points with their colours, legs (a field
on a point), inner links (the thin double link of the glyph), a coefficient, and an order in the expansion parameter. A
term of a list is a graph with a coefficient; the rules file says what every colour means, what every element
contributes and with which conventions the coefficients are to be read.

Three layers, then, all in one file:

| Layer | Section of the file | Role |
|---|---|---|
| point and line colours | `points`, `lines` | the vocabulary of the neutral identifier (`IDENTIFIER.md`) |
| elements | `elements`, `sources`, `constants` | the rows of the table of the elements: factor, order, $N$-polynomial, glyph, how the element sits on points and lines |
| conventions | `expansion`, `symmetry_factor`, `group`, `identifier` | how coefficients are normalised and compared |

## 2. Schema

JSON, UTF-8, one object. Rationals are strings `"p/q"` (or `"p"`), never floats. Polynomials in $N$ are lists of
`[power, "rational"]` pairs in ascending power. Every id (colour, element, symbol) matches
`[A-Za-z0-9_][A-Za-z0-9_.]*`. Unknown keys are an error for the readers (so that a typo cannot silently drop a
factor). Python 3.6 standard library (`json`, `fractions`) reads it.

```
{
  "format":    "rebar-rules 1",
  "theory":    "<id>",                      the file's own name, e.g. "instanton-ON"
  "title":     "<one line>",
  "reference": "<paper, section, table>",   e.g. "the table of the elements"
  "symbols":   { "<id>": "<meaning>", ... }, every symbol a coefficient may contain (see 2.1)
  "expansion": { ... },                     the expansion parameter and its bookkeeping (2.2)
  "fields":    { "<id>": { ... }, ... },    the fluctuation fields: name, components, line style (2.3)
  "points":    { "<id>": { ... }, ... },    the point colours (2.4)
  "lines":     { "<id>": { ... }, ... },    the line colours (2.5)
  "elements":  { "<id>": { ... }, ... },    the vertices of the weight (2.6)
  "sources":   { "<id>": { ... }, ... },    the insertions of the generated functions (2.7)
  "constants": { "leading": {...}, "terms": [ ... ] },   the field-independent terms of the weight (2.8)
  "formulas":  { "<id>": { ... } },         the formulas that generate elements (the Jacobian, 2.15)
  "symmetry_factor": { ... },               the normalisation of the coefficient of a graph (2.9)
  "group":     { ... },                     the internal-symmetry rule (2.10)
  "decorations": { "<id>": { ... } },       the global flags a graph may carry (2.11)
  "identifier": { ... },                    which identifier the lists of this theory carry (2.12)
  "glyphs":    { ... },                     the drawing table (2.13)
  "implementations": [ ... ],               where the conventions are implemented today, for the checks (2.14)
  "notes":     [ "<text>", ... ],           the conventions in words
  "todo":      [ "...", ... ]              notes on the file (a "todo" string is allowed in every section too)
}
```

### 2.1 `symbols`

Every symbol a coefficient monomial may contain, with its meaning; a reader rejects a coefficient with a symbol not
listed. For the instanton: `N`, `c1` ... `c5` (the mass counterterm $\delta m^2=\sum_k c_k g^k$), `A`, `I2`
(instanton constants, negative exponents allowed), and `eps` (the expansion parameter, kept apart in `order`).

### 2.2 `expansion`

```
"expansion": { "parameter": "eps", "relative_order": { "symbol": "t", "power_of_parameter": 2, "sign": -1 },
               "max_order": 8 }
```
The order of an element is a power of `parameter`; the relative order $t^k$ of a correction is
`power_of_parameter` $\times k$ powers of it. For the instanton $t=-g=\epsilon^2$ and relative order $t^4$ is
$\epsilon^8$ (the table's "expanded to $\epsilon^8$"; `gen3.py:151` `vertices(maxorder=6)` is $t^3$,
`topogen.py:155` `jacobian_patterns(6)` likewise).

### 2.3 `fields`

```
"fields": { "e": { "name": "eta", "components": "1",   "line": "L", "style": "solid"  },
            "x": { "name": "xi",  "components": "N-1", "line": "T", "style": "dashed" } }
```
A leg of an element is a field; the line that contracts two legs of the same field has the colour `line`. The
one-letter ids are those of the generators (`gen.py:81` `"e"`/`"x"`, `topogen.py:143-149` `'eee'`, `'exx'`).

### 2.4 `points`

```
"points": { "<id>": { "weight": "<TeX>", "description": "...", "indexed": 0|1|2, "shape": "<shape>",
                      "label": "<TeX>", "reduced": true, "family": "Phi<k>", "label_template": "...",
                      "definition": "..." } }
```
`shape` is the glyph of the point (`filled-dot`, `open-dot`, `cross`, `square`, `diamond`), `label` the text
drawn beside it, `reduced` marks the colours that only the reduced and regrouped lists use (they live in the
companion file, Sec. 2.16, which sets the flag), `family` the pattern of a parametrised colour (`Phi<k>`,
`M.<a>.<b>.<c>`; the identifier's validator matches `<k>` to digits), `label_template` how the drawing tool
writes a member of the family (`drawgraph.family_label`: `Phi3` as $\Phi^3$, `M.1.1.1` as
$\Phi\,(x\cdot\nabla\Phi)$) and `definition` the colour in terms of the rules' objects.
`indexed` is the number of spatial-index slots of the weight (`gen.py:64` `INDEXED = {"ddPhi": 2, "dPhi": 1,
"xPhi": 1, "xxdPhi": 2}`); a point whose colour is a product of several atoms (the reduced lists:
`x2[Phi*xdPhi]` in `instanton/data/d2-terms-d3.json.xz`) is written `atom*atom` in sorted order, see
`IDENTIFIER.md`. The instanton's unreduced lists use exactly `1`, `Phi`, `ddPhi`, `dPhi`, `x2` (the table
`compare.py:54-55`, which raises on anything else; `LapPhi` is `ddPhi` with both slots contracted together, a `mu`
self-loop, `compare.py:126-127`); the reduced and regrouped lists add `LapPhi`, `xPhi`, `xdPhi`, `xxdPhi` and
products (`reduce.py:102-112`, `129-131`).

### 2.5 `lines`

```
"lines": { "<id>": { "kind": "propagator" | "link" | "composite", "field": "<field id>" | null, "weight": "<TeX>",
                     "description": "...", "glyph": <page>, "style": "solid|dashed|dotted|grey|double", "label": "<TeX>",
                     "table": "<row of the table of the elements>", "reduced": true, "family": "Y.<types>", "expansion": [...],
                     "definition": "..." } }
```
`propagator` lines contract two legs; `link` lines join the points of one multi-point element and are not propagators
(they do not count for connectedness in the Wick generator, `gen.py:353-354`: the `r2` pairs; the index chains are kept
as links between components, `gen.py:304-309`); `composite` lines are the regrouped lists' combinations of propagators
(`R`, `Y.<types>`, `W.<types>`). A line with a `table` field is a row of the table of the elements.

### 2.6 `elements`

```
"elements": {
  "<id>": {
    "glyph":   <page of figures/elements.pdf>,
    "shape":   "<shape>",                          the glyph of a 1-valent point when the element decides it (Sec. 6)
    "order":   <power of the expansion parameter>,
    "factor":  { "rational": "p/q", "N": [[0, "p/q"], [1, "p/q"], ...], "monomial": { "<symbol>": <exponent> } },
    "points":  [ "<point colour>", ... ],          one entry per point of the element, in the element's own order
    "legs":    [ [ "<field>", <point index> ], ... ],
    "pairs":   [ [<leg>, <leg>], ... ],            legs contracted on the internal index (xi.xi, c c^T)
    "links":   [ [<point>, <point>, "<line colour>"], ... ],   the inner links (mu chains, (x-y)^2)
    "translation_invariant": true | false,         no background weight: the graph may carry `sub`
    "generated_by": "<formula id>" | null,         for the elements a formula generates (the Jacobian)
    "word": "<letters>", "q": <m>,                 for those: the word of the trace and the power of q
    "implemented": [ "<file>:<lines>", ... ],      where the generators define it today
    "todo": "..."
  } }
```
The coefficient of the element is `rational` $\times$ `N`(as a polynomial) $\times\prod$ `symbol^exponent` $\times$
`parameter^order`; `rational` defaults to 1, `N` to 1, `monomial` to the empty product; the $\Phi$ dependence is in the
point colours, not in the factor. `pairs` is the $O(N)$ structure within the element: the two legs of a pair carry the
same transverse index (`gen.py:149-152` the labels `"a"`, `"b"`; `topogen.py:146-149` `on=[(1, 2)]`, `[(0, 1), (2, 3)]`;
`jacobian.py:103` `on.append((i, i+1))`). There is no `table` TeX on an element: the generator of the table of the
elements renders every row from these fields (Sec. 8), so that a changed factor changes the Table.

### 2.7 `sources`

Like elements, with `order` 0 and no factor, plus `"external_index": "<label>" | null` for a transverse source
(its leg's $O(N)$ index is fixed, not summed: `gen.py:171` `"FIX"`, `topogen.py:170-171` `ext={0: 'a'}`,
`ext={0: 'b'}`), and `"bilocal": [<source id>, <source id>, "<link colour>"]` for a pair of sources joined by a
weight (`gen.py:181-182`, `384-385`; `topogen.py:194`, `386-388`).

### 2.8 `constants`

```
"constants": { "leading": { "table": "<TeX>", "description": "...", "implemented": [...] },
               "terms": [ { "order": <k>, "factor": { ... }, "implemented": [...] }, ... ] }
```
The field-independent terms of the weight beyond the leading exponential (`gen.py:163-166`, `gen3.py:173-175`);
they enter the vacuum part by multiplication, not as graphs (compose, not generate). `leading` is the
$-A/t+\frac12c_1I_2$ outside the expansion, as TeX (the only TeX the Table takes as data besides the lines'
definitions).

### 2.9 `symmetry_factor`

```
"symmetry_factor": { "convention": "labelled-sources", "statement": "...",
                     "sources_distinguishable": true, "repeated_elements": "1/m!",
                     "equals": "E!/|Aut G| for E distinguishable sources", "implemented": [ ... ] }
```
The statement of the convention is Sec. 4 below.

### 2.10 `group`

```
"group": { "name": "O(N)", "rule": "components", "closed_loop": [[0, "-1"], [1, "1"]],
           "open_strand": { "same_external_index": "1", "different_external_indices": "0" },
           "polynomial_variable": "N", "statement": "...", "implemented": [ ... ] }
```
Sec. 5 below. The phi^4 rules file has instead `"rule": "symmetrised-tensor"` (Sec. 7).

### 2.11 `decorations`

```
"decorations": { "sub": { "description": "the integrand is prod(lines) - prod(G0): the subtraction of Z_pert",
                          "applies_when": "every point has colour 1 (no background weight, no x^2)" } }
```
`gen.py:388` (`ti = all(v.ti for v in insts)`, the flag `subG0`), `topogen.py:441-448` (`ti`, true when every type of
the decoration is translation invariant, the `translation_invariant` field of the elements and sources of this file),
501 and 562 (the decoration `sub` of the identifier). The table of the elements: "A graph whose points are all open dots
or diamonds without $x^2$ comes with the same graph with $G_0$ lines subtracted".

### 2.12 `identifier`

```
"identifier": { "form": "neutral" | "nickel", "points_are": "...", "notes": "..." }
```
`neutral` is the grammar of `IDENTIFIER.md`; `nickel` says the lists of this theory carry the Nickel index, with
the documented conversion (the phi^4 case, Sec. 7).

### 2.13 `glyphs`

```
"glyphs": { "file": "papers/large-order/figures/glyphs.mp", "description": "...",
            "lines":  { "<line colour>":  { "feyncad": "<FeynCADLine style string>", "label": "<TeX>|index|colour" } },
            "points": { "<point colour>": { "feyncad": "<FeynCADVertex decoration string>" | null,
                                            "label": "<TeX>|weight|colour" } },
            "roles":  { "source": { "applies_to": "...", "feyncad": "..." }, "linear": { ... } },
            "labels": { "vertex": "...", "point": "...", "product": "...", "line": "...",
                        "index_letters": [ "\\mu", "\\nu", ... ], "size": "\\scriptstyle", "decorations": "..." },
            "todo": "..." }
```
The association of every colour with a FeynCAD primitive (Sec. 6): a line colour with the style string of `FeynCADLine`
(`plain,width=1thin,foreground=black,rubout=1`), a point colour with the decoration string of `FeynCADVertex`
(`decoration.shape=circle,decoration.size=2.4thin,...`; `null` for no decoration, the end of a $\phi^4$ leg); `label`
the text written beside a point or at the middle of a line (`weight`: the point's weight TeX; `colour`: the colour text
itself, for the families; `index`: one index letter per such line, for `mu`). The keys of `lines` and `points` are
colours of the file (a family by its id, `Y`, `W`, `M`); `roles` are the symbols decided by the place of a point in a
graph rather than by its colour (Sec. 6). The glyph pages of the table of the elements are the `glyph` fields of the
elements, sources and lines (`elements.mp`'s `beginchar(k, ...)`; `rules.load` collects them in `_pages`). The drawing
tool (`theories/drawgraph.py`) takes every symbol from here and nothing else, and `drawgraph.py --styles` writes `file`,
the macro of every colour, which `elements.mp` reads.

### 2.14 `implementations`

A list of `{ "program": "<path>", "role": "...", "reads_rules": true | false }`: every program that implements or will
read the file, for check L8 (the Table) and L14 (the two generators). The Wick generator carries its own tables
(`gen3.py:151-175`); the rules file agrees with them line by line, which the generator of the table of the elements,
`idcheck.py`'s comparison of the Jacobian elements with `gen3.jacobian_terms` and `compare.py` test (Sec. 8).

### 2.15 `formulas`

```
"formulas": { "<id>": { "statement": "<the formula in words>",
                        "insertions": { "<letter>": { "point": "<colour>", "leg": "<field>", "slots": <n>, "sign": 1|-1 } },
                        "matrix": [ { "word": "<letter>", "order": <k>, "atoms": [ "<insertion>", ... ], "pair": [i, j],
                                      "factor": { ... }, "q_series": true } ],
                        "scalar": { "N": [...], "series": "ln(1+x)", "argument_factor": { ... }, "argument_point": "q" },
                        "implemented": [ ... ] } }
```
The data of $\ln|\det J|=$ `scalar.N` $\ln(1+x)+{\rm tr}\ln(1+M)$, $x=$ `argument_factor` $\times$ the
`argument_point` insertion, $M=\sum$ `matrix` entries, an entry a letter of the word with its atoms (the
insertions it is made of; `pair` the two paired on the internal index), its factor and, with `q_series`, the
factor $(1+x)^{-1}$. `instanton/elements.py` (`logdet_elements`) expands it: the elements of order $k$ are the
words up to rotation and reversal, their factors accumulated over the words of a class, named
`J<k>_<word>[q<m>]` as `gen3.py` names them (`J1_B`, `J1_q1`, `J2_BB`, `J2_C`, `J2_q2`, `J3_BC`, `J3_Cq1`, ...),
with the sign of $B$ folded in; the elements an instance lists with `generated_by` must equal this expansion (the
generator of the table of the elements stops otherwise).

### 2.16 The companion file `<theory>-reduced.json`

The reduced lists (`instanton/higher/reduce.py`, the identities of the propagators on the instanton) and the regrouped
lists (`regroup3.py`, the tadpoles and zero-momentum sunsets cancelled against the counterterms) name colours that are
not rules of the theory but results of those operations: the point colours `xPhi`, `xxdPhi`, `xdPhi`, `LapPhi`,
`gradPhi2`, `Phi<k>` and `M.<a>.<b>.<c>`, the link `at` and the composite lines `R`, `Y.<types>`, `W.<types>`. They live
in a companion file beside the rules, `<theory>-reduced.json` (`instanton-ON-reduced.json`), with the sections `format`,
`theory`, `title`, `description`, `points`, `lines` (the keys of 2.4 and 2.5, plus `label_template`, `definition` and,
for a composite line, `expansion`: the propagators it stands for, a list, or `"<types>"` when the identifier's family
spells them) and `glyphs` (`points` and `lines` of 2.13). `rules.load` reads the companion when it exists next to the
rules file, marks its entries `"reduced": true` and merges them into `points`, `lines` and `glyphs` (a colour defined in
both files is an error), and records the path in `companion`; every consumer thus sees one vocabulary, while the rules
file itself holds the theory alone. `drawgraph.py` draws a composite line as the lines of its `expansion` bowed side by
side (`expand_composites`), and a family member with its `label_template` (`family_label`).

## 3. The worked instance: `instanton-ON.json`

Conventions (`gen.py:31-48`, `topogen.py:40-48`): $S=\int\frac12(\partial\phi)^2
+\frac12(1+\delta m^2)\phi\cdot\phi+\frac g4(\phi\cdot\phi)^2$, $g=-t=-\epsilon^2$,
$\delta m^2=\sum_{k\ge1}c_kg^k$, $\phi=(\Phi/\epsilon+\eta)n+\sum_a\xi_ae_a$, $\rho=\eta^2+\xi\cdot\xi$; Gaussian
gauge for the translations, $\delta$ gauge for the rotations; the weight is $e^{-A/t+c_1I_2/2}$ times the Gaussian
measure of $\eta$ (propagator $L$) and $\xi_a$ ($\delta_{ab}L_T$) times $\exp$ of the elements below (every term of
$-S_{\rm eff}$ beyond the quadratic part), times the constants.

The signs of the counterterm elements follow from $\delta m^2=\sum_kc_k(-1)^k\epsilon^{2k}$:
$-\frac12\delta m^2\int\rho$ gives $\frac12(\epsilon^2c_1-\epsilon^4c_2+\epsilon^6c_3-\epsilon^8c_4)\int\rho$,
$-\delta m^2\int\Phi\eta/\epsilon$ gives $(\epsilon c_1-\epsilon^3c_2+\epsilon^5c_3-\epsilon^7c_4)\int\Phi\eta$ and
$-\frac12\delta m^2I_2/\epsilon^2$ the constants: every entry of the Table is this pattern, and the generators
implement it to $c_3$ ($c_4$ in the constant).

### 3.1 Fields, points, lines

| id | kind | meaning | glyph | where |
|---|---|---|---|---|
| `e` | field | $\eta$, 1 component, solid | — | `gen.py:81`; `topogen.py:384-385` (the line colour and the indexed fields, from this file) |
| `x` | field | $\xi_a$, $N-1$ components, dashed | — | same |
| `1` | point | weight 1 (open dot; a source is a weight-1 point too) | — | `identifier.py:306`, `311` (a point with no weight); `topogen.py:226-231` (the points of an element, from this file) |
| `Phi` | point | $\Phi(x)$ (filled dot) | — | `gen.py:147` `P = [("Phi",)]` |
| `ddPhi` | point | $\partial_\mu\partial_\nu\Phi$, two index slots (square) | — | `gen.py:89`; `identifier.py:60` `INDEXED`, `301-303` (`LapPhi` = `ddPhi` with a `mu` self-loop) |
| `dPhi` | point | $\partial_\mu\Phi$, one slot (square) | — | `gen.py:95`; `identifier.py:60` |
| `x2` | point | $x^2$ (diamond marked $x^2$) | — | `gen.py:172`; `topogen.py:234-241` (the points of a source, from this file) |
| `L` | line, propagator of `e` | $L(x,y)=(M+\sum_\mu\lvert\chi_\mu\rangle\langle\chi_\mu\rvert)^{-1}$ | 1 | `gen.py:457` `"L"`; `topogen.py:384`, `496` (the field's line colour) |
| `T` | line, propagator of `x` | $\delta_{ab}L_T(x,y)$ (`LT` in the Wick keys, `T` in the identifier) | 2 | `gen.py:458` `"LT"`; `identifier.py:61-62` `WICK_LINES` |
| `H` | line | $H=L-G_0$ (grey): in the lists only at coincident points, the self-loop of the regrouped lists, where $c_1$ has cancelled the $G_0(0)$ of $L(x,x)=H(x)+G_0(0)$ (an `L` self-loop in the unreduced lists) | 20 | `regroup3.py:63` `HOF = {"L": "H", "LT": "HT"}` |
| `HT` | line | $H_T=L_T-G_0$ (grey, dashed): the transverse self-loop of the regrouped lists | 21 | same |
| `G0` | line | $G_0=(-\Delta+1)^{-1}$ (dotted), only in the subtractions (`sub`, $H$, $H_T$, the sunsets, $R$); an edge colour of the regrouped lists | 18 | `regroup3.py:36-41` |
| `mu` | link | a contracted translation index between two points of a Jacobian element | thin double line, label $\mu\nu$ | `identifier.py:303`, `332`, `373`; `topogen.py:230` (`links`, from this file) |
| `X2` | link | the weight $(x-y)^2$ of the bilocal source | thin double line, label $(x-y)^2$ | `identifier.py:320`, `388`; `topogen.py:257-283`, `497-500` |
| `at` | link | reduced lists: joins an indexed atom, written as a satellite vertex, to the point it sits at, when the point carries two or more indexed atoms (`IDENTIFIER.md` 4.1) | — | `identifier.py` |
| `R`, `Y.<types>`, `W.<types>` | lines of the regrouped lists | the subtracted sunset $G_0^3-k_0\delta$, $\prod K-G_0^3$, $\prod K-G_0^4-G_0^3\sum H$ | — | `regroup3.py:36-41`, `137-153` (written `Y:` / `W:` there; `.` in the identifier) |

The point colours of the reduced lists (`xPhi`, `xxdPhi`, `xdPhi`, `LapPhi`, `gradPhi2`, `Phi<k>`, `M.a.b.c`) and
the lines of the regrouped lists that are not propagators of the theory (`at`, `R`, `Y.*`, `W.*`) live in the
companion `instanton-ON-reduced.json` (Sec. 2.16); `H`, `HT` and `G0` are lines of the theory and stay in the
rules file.

### 3.2 Elements: local vertices

Factor = rational $\times$ $N$-polynomial $\times$ monomial; order = power of $\epsilon$; `ti` = translation
invariant (may carry `sub`). Lines of `gen.py`, `gen3.py`, `topogen.py` where the element is defined today; the
coefficients are identical in the three (checked by reading them side by side; L14 checks them by running).

| id | term of $-S$ | glyph | order | factor | points / legs / pairs | ti | gen.py | gen3.py | topogen.py |
|---|---|---|---|---|---|---|---|---|---|
| `V3a` | $\epsilon\int\Phi\eta^3$ | 4 | 1 | 1 | `Phi`; e e e | no | 148 | 153 | 145 |
| `V3b` | $\epsilon\int\Phi\eta\,\xi\cdot\xi$ | 5 | 1 | 1 | `Phi`; e x x; pair (1,2) | no | 149 | 154 | 146 |
| `V4a` | $\frac{\epsilon^2}4\int\eta^4$ | 6 | 2 | 1/4 | `1`; e e e e | yes | 150 | 155 | 147 |
| `V4b` | $\frac{\epsilon^2}2\int\eta^2\xi\cdot\xi$ | 7 | 2 | 1/2 | `1`; e e x x; pair (2,3) | yes | 151 | 156 | 148 |
| `V4c` | $\frac{\epsilon^2}4\int(\xi\cdot\xi)^2$ | 8 | 2 | 1/4 | `1`; x x x x; pairs (0,1), (2,3) | yes | 152 | 157 | 149 |
| `C1a` | $\frac{\epsilon^2}2c_1\int\eta^2$ | 9 | 2 | $\frac12c_1$ | `1`; e e | yes | 153 | 158 | 150-152 |
| `C1b` | $\frac{\epsilon^2}2c_1\int\xi\cdot\xi$ | 9 (dashed legs) | 2 | $\frac12c_1$ | `1`; x x; pair (0,1) | yes | 154 | 159 | 150-153 |
| `C2a`, `C2b` | $-\frac{\epsilon^4}2c_2\int\rho$ | 9 | 4 | $-\frac12c_2$ | as `C1a`, `C1b` | yes | 155-156 | 160-161 | 150-153 |
| `C3a`, `C3b` | $+\frac{\epsilon^6}2c_3\int\rho$ | 9 | 6 | $+\frac12c_3$ | as `C1a`, `C1b` | yes | — | 162-163 | 150-153 |
| `C4a`, `C4b` | $-\frac{\epsilon^8}2c_4\int\rho$ | 9 | 8 | $-\frac12c_4$ | as `C1a`, `C1b` | yes | — | — | — |
| `L1` | $\epsilon c_1\int\Phi\eta$ (the $c_1\Phi$ of $j_1$) | 10 | 1 | $c_1$ | `Phi`; e | no | 157 | 164 | 154 |
| `L3` | $-\epsilon^3c_2\int\Phi\eta$ | 10 | 3 | $-c_2$ | `Phi`; e | no | 158 | 165 | 154 |
| `L5` | $+\epsilon^5c_3\int\Phi\eta$ | 10 | 5 | $+c_3$ | `Phi`; e | no | — | 166 | 154 |
| `L7` | $-\epsilon^7c_4\int\Phi\eta$ | 10 | 7 | $-c_4$ | `Phi`; e | no | — | — | — |

`C4a`, `C4b`, `L7` (and the $c_5$ constant, 3.5) are the relative-order-$t^4$ entries of the Table: they follow
the sign pattern above and are implemented, with the Jacobian elements of orders 7 and 8, by `topogen.py --tmax 4`
and by the Wick generator of that order (`instanton/higher/gen4.py`), compared by check L21.

The paper's `generate.py --mutate`-style negative controls (L14) alter `V4b`, `C3b`, `L5` and three Jacobian
orders, `checks/L14_topological.py:52`.

### 3.3 Elements: the Jacobian

$\ln\lvert\det J\rvert-\ln[(A/\epsilon)^d(I_2/\epsilon)^{N-1}]=(N-1)\ln(1+\epsilon q/I_2)+{\rm tr}\ln[1+\epsilon
B/A-\epsilon^2cc^T/(AI_2)\,(1+\epsilon q/I_2)^{-1}]$, with $B_{\mu\nu}=-\int\partial_\mu\partial_\nu\Phi\,\eta$,
$q=\int\Phi\eta$, $c_{\mu b}=\int\partial_\mu\Phi\,\xi_b$ (paper Eq. (detJ); `jacobian.py:26-36`; `gen3.py:30-32`).
Every insertion is one point with one leg and one power of $\epsilon$: $B$ a `ddPhi` point with an `e` leg and two
index slots, $q$ a `Phi` point with an `e` leg, $c$ a `dPhi` point with an `x` leg and one slot (`gen.py:85-99`
`atom`, with the sign $-1$ of $B$ folded into the coefficient at `gen.py:107`; `topogen.py:156-157`). An element of
order $k$ is a power $q^m$ times at most one trace of a word in $B$ and $cc^T$: its `mu` links form the cyclic chain
of the trace (`jacobian.py:104`, `gen3.py:122-129`), its `pairs` the $\delta_{bb'}$ of each $cc^T$
(`jacobian.py:103`). The three programs generate the same list:

| order $\epsilon^k$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| elements | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 23 |

(run: `gen3.jacobian_terms(8)` and `jacobian.jacobian_patterns(8)` give these counts for every order; the table of the
elements quotes 4, 6, 8, 12, 16 and 23 for $k=3$ to 8; `gen.py:117-142` lists the orders 1-4 by hand, with the
Gaussian-rotation-gauge `v` terms that vanish in the $\delta$ gauge, `gen.py:112`.) The rules file lists the generating
formula (`"generated_by": "logdet"` with the formula as data: the two logarithms, the matrix
$M=\epsilon B/A-\epsilon^2cc^T/(AI_2)(1+\epsilon q/I_2)^{-1}$) **and** the expanded elements to $\epsilon^8$, so that a
reader without the formula can place them; the generator of the table of the elements checks that the expansion of the
formula reproduces the listed elements.

The elements of orders 1 and 2, as the Table and the code have them:

| id | term | glyph | order | factor | points / legs / links | gen.py | gen3.py | jacobian.py |
|---|---|---|---|---|---|---|---|---|
| `J1_B` | $-\frac\epsilon A\int\Delta\Phi\,\eta$ (the $-\Delta\Phi/A$ of $j_1$) | 10 | 1 | $-A^{-1}$ | `ddPhi`; e; link (0,0,`mu`) = `LapPhi` | 119 (`J1_trB`) | 95, 101 | 74-106 (`L=1`, word `b`) |
| `J1_q1` | $\frac{\epsilon(N-1)}{I_2}\int\Phi\eta$ (the $(N-1)\Phi/I_2$ of $j_1$) | 10 | 1 | $(N-1)I_2^{-1}$ | `Phi`; e | 120 | 113-115 | 72-73 |
| `J2_BB` | $-\frac{\epsilon^2}{2A^2}\sum B_{\mu\nu}B_{\nu\mu}$ | 11 | 2 | $-\frac12A^{-2}$ | `ddPhi`, `ddPhi`; e, e; links (0,1,`mu`) twice | 122 | 95-112 | 74-106 (`bb`) |
| `J2_q2` | $-\frac{\epsilon^2(N-1)}{2I_2^2}q^2$ | 12 | 2 | $-\frac12(N-1)I_2^{-2}$ | `Phi`, `Phi`; e, e | 123 | 113-115 | 72-73 |
| `J2_C` | $-\frac{\epsilon^2}{AI_2}\sum c_{\mu b}c_{\mu b}$ | 13 | 2 | $-A^{-1}I_2^{-1}$ | `dPhi`, `dPhi`; x, x; link (0,1,`mu`); pair (0,1) | 124 | 96-98 | 76-106 (`k`) |
| `J3_*` ... `J8_*` | the 4, 6, 8, 12, 16, 23 terms of orders 3-8 | 14 | $k$ | from the formula | $m$ `Phi` points + the ring of the trace | 127-142 (to 4) | 92-132 | 60-111 |

Ids: the rules file names a Jacobian element as `gen3.py:130` does, by its order, its word in `B` and `C`
($=cc^T$, canonical up to rotation and reversal) and its power of $q$: `J1_B`, `J1_q1`, `J2_BB`, `J2_C`, `J2_q2`,
`J3_BBB`, `J3_BC`, `J3_Cq1`, `J3_q3`, ..., `J8_BBBBBBBB` (topogen's `J%d_%s_%d` with a running index,
`topogen.py:158`, is private). The 74 elements to $\epsilon^8$ are listed in the file (one line each) and
`instanton/elements.py` checks them against the expansion of the formula (2.15); `idcheck.py` checks the 35 to
$\epsilon^6$ against `gen3.jacobian_terms` (ids, orders, factors, points).
The table of the elements draws the two order-1 Jacobian terms under the cross of $j_1$ (glyph 10), while the
generators keep them as Jacobian elements; the rules file gives `J1_B`, `J1_q1` glyph 10 and `"shape": "cross"`.

### 3.4 Sources

| id | term | glyph | points / legs | external index | gen.py | topogen.py |
|---|---|---|---|---|---|---|
| `Se` | $\int\eta$ | 15 | `1`; e | — | 170 | 86-104 (`PIECES`), 234-241 (`source_type`, from this file) |
| `Sx` | $\int\xi_a$ | 15 (dashed) | `1`; x | `a` (and `b` for a second independent index) | 171 (`"FIX"`, one label only) | 86-104 (`PIECES`: `Sx`, and `Sx:b` for the second index), 234-241 |
| `Sx2` | $\int x^2\eta$ | 16 | `x2`; e | — | 172 | 86-104 (`PIECES`), 234-241 |
| `Q` | $\iint(x-y)^2\eta(x)\eta(y)$ | 17 | two `Se` joined by `X2` | — | 181, 384-385 | 96 (`PIECES`), 257-283 (`piece_sources`: the two halves and their `X2` link), 497-500 |
| `QT` | the same for $\xi_a$ | 17 (dashed) | two `Sx` joined by `X2` | `a` | 182 | 97 (`PIECES`), 257-283, 497-500 |

The generated functions (the pieces) are the connected cumulants of these sources: `gen3.py:57-70` `QUANTITIES`,
`topogen.py` `PIECES` (source instances of this file's `sources`, with `:b` for a second external index), the names
aliased by `compare.py` (`F2` = `K00`, `F2T` = `KTT`, `K3` = `K000`, `K3T` = `K0TT`, `K4` = `K0000`, `K4a` = `K00TT`,
`K4T` = `KTTTT`). A piece is not part of the rules file (it is a request to a generator: sources, order); each
generator keeps its names in its term lists.

### 3.5 Constants

$-\frac At+\frac12c_1I_2-\frac12(\epsilon^2c_2-\epsilon^4c_3+\epsilon^6c_4-\epsilon^8c_5)I_2$: the orders
2, 4, 6 as `gen.py:166` and `gen3.py:175` ($-\frac12c_2I_2$, $+\frac12c_3I_2$, $-\frac12c_4I_2$); order 8,
$+\frac12c_5I_2$, is the $t^4$ entry. The leading $-A/t+\frac12c_1I_2$ is the
`"leading"` entry, outside the graphs.

## 4. The symmetry-factor convention

Both generators compute the weight of a graph as the Wick expansion of $\exp(\sum\text{elements})$ with
**distinguishable sources** normalises it:

* **Wick generator.** A multiset of elements of total order $k$ gets $\prod(\text{coefficients})\times\prod_{\rm
  types}1/m!$ for $m$ repeated copies of a type (`gen.py:364-372`, `gen3.py:343-351`), then every perfect matching
  of the labelled legs is summed (`gen.py:402-404`; in `gen3.py` the $\eta$ legs as labelled multigraphs with the
  Wick multiplicity $\prod_pk_p!/(\prod m_{pq}!\prod m_{pp}!\,2^{m_{pp}})$, `gen3.py:265-268`, and the $\xi$ legs
  still matching by matching, `gen3.py:390-422`), each matching's graph brought to canonical form and the
  coefficients accumulated per form (`gen.py:459-469`, `gen3.py:443-459`). The sources are placed as instances
  without a $1/m!$ (`gen.py:359`, `364-366`: `mult` runs over `ms`, the vertices, only): $\langle\int\eta\int\eta
  \rangle_c$ has two **labelled** sources.
* **Topological generator.** For a bare topology $T$ (vertices and lines, no colours), every labelled decoration
  (a type and an arrangement of its legs on the half-edges at every vertex) gets
  $\prod(\text{coefficient}\times\text{realisations of the arrangement})\times\prod_{\rm
  sources}m_s!\,/\,\lvert{\rm Aut}\,T\rvert$ (`topogen.py:440`: `poly = {(): Fraction(srcfact, topo.aut)}`;
  `srcfact` at 402-404, the realisations at 185-225, `VType.arrangements`), with $\lvert{\rm Aut}\,T\rvert$ the
  half-edge automorphism group of the bare topology: vertex automorphisms (`canon.py:108` `aut_count`) times
  $\prod m_{ij}!$ over parallel lines times $\prod m_{ii}!\,2^{m_{ii}}$ over self-loops (`topogen.py:317-348`,
  `Topo.aut`, cross-checked against `gaugraph.automorphisms()`, line 347 and 555-556). Summed over the labelled
  decorations this is $\sum_D\prod(\text{coefficient}\times\text{leg realisations})/\lvert{\rm Aut}\,D\rvert$ over
  the decorated graphs $D$ (docstring, `topogen.py:36-39`).

The two agree because both are the same sum over labelled Wick contractions, counted once per labelled contraction
and divided by the labelled multiplicities ($m!$ of the repeated types, the half-edge automorphisms of the bare
topology): that is what L14 verifies term by term (6670 terms, equal coefficients). In the rules file:

```
"symmetry_factor": {
  "convention": "labelled-sources",
  "statement": "coefficient of a graph = sum over the Wick contractions of exp(sum of elements) that produce it,
                each counted once, with 1/m! per m repeated copies of an element and the sources distinguishable;
                equivalently prod(element coefficients x leg realisations) x prod_sources m_s! / |Aut_he T| summed
                over the labelled decorations of the bare topology T, |Aut_he T| its half-edge automorphisms (vertex
                permutations x m! per parallel lines x 2^m m! per self-loops), i.e. sum_D prod(coefficient x leg
                realisations)/|Aut_he D| over decorated graphs D",
  "sources_distinguishable": true, "repeated_elements": "1/m!",
  "equals": "E!/|Aut G| of graphs/ (S_G, graphs/README.md: 'S_G = E!/|Aut G| throughout') when the E legs are E
             distinguishable sources and Aut G permutes legs freely: the phi^4 convention is this one",
  "implemented": ["instanton/higher/gen.py:359-372,402-404,459-469", "instanton/higher/gen3.py:265-268,343-351,
                  390-459", "instanton/topological/topogen.py:185-225 (arrangements: the leg realisations), 317-348
                  (Topo.aut: the half-edge automorphisms, cross-checked with gaugraph at 347 and 555-556), 402-404
                  (srcfact), 440 (srcfact/aut)"]
}
```

The phrase for the phi^4 file. `gaugraph.weight()` (`graphs/tools/gaugraph.py:400-424`, GAU's
`globalSymmetryFactor`) is $E!\,{\rm link}(A)/((4!)^V\lvert{\rm Aut}_V\rvert)$ and the integrator's lists carry
$S_G=E!/\lvert{\rm Aut}\,G\rvert$ (`topologies.cpp:692-693`, `715`): the two are equal (the $4!$ of the vertex and
the link factors are the leg realisations of this statement), and check G6 verifies that equality on the lists.

## 5. The $O(N)$ convention

The instanton rules split $\phi$ into one longitudinal component and $N-1$ transverse ones, so the internal
symmetry enters as **index strands** of the transverse legs, not as a tensor at each vertex:

* every `pair` of an element joins two `x` legs with the same index (3.2, 3.3); every `T` line joins the indices of
  its two ends ($\delta_{ab}$);
* a strand closed on itself is a factor $N-1$ (`gen.py:418-456`: `loops`, `ofac = (N - 1) ** loops`;
  `gen3.py:396-420`, `459`; `topogen.py:364-374`: `nloops`, `mono(n=nloops)` with `n = N-1`, line 48);
* a strand that ends on two external sources is 1 if they carry the same external index and 0 otherwise
  (`topogen.py`: `open_strand` of this file, `R.same`/`R.different`); the Wick generator gives every transverse
  source the one label `"FIX"` (`gen.py:171`, `392-401`, `425-453`), written `ext:a` in the identifier
  (`IDENTIFIER.md` 4.1), so it never generates the `a`/`b` cumulant `K4ab` of topogen's `PIECES`, whose graphs
  carry `ext:a` and `ext:b` and are compared with nothing (check L21 compares the other twelve pieces); `K4ab`
  enters none of the functions computed here;
* coefficients are polynomials in $N$ and the symbols of this file in both lists (`poly.py`, symbol `N`;
  `topogen.py` `factor_poly`, the `closed_loop` polynomial), compared as such by `compare.py`.

```
"group": { "name": "O(N)", "rule": "components",
           "statement": "phi = (Phi/eps + eta) n + xi_a e_a; a closed strand of transverse indices is N-1, an
                         open strand between two sources with the same external index 1, with different indices 0;
                         pairs within an element and T lines join indices",
           "closed_loop": [[0, "-1"], [1, "1"]],
           "open_strand": { "same_external_index": "1", "different_external_indices": "0" },
           "polynomial_variable": "N",
           "implemented": ["instanton/higher/gen.py:392-401,418-456", "instanton/higher/gen3.py:377-422,459",
                           "instanton/topological/topogen.py:126-131,348-374"] }
```

The phi^4 file states the other rule: every quartic vertex carries
$S_{abcd}=(\delta_{ab}\delta_{cd}+\delta_{ac}\delta_{bd}+\delta_{ad}\delta_{bc})/3$, every closed index loop
gives $N$ (`gaugraph.py:426-477` `on_factor`, GAU's `symmetrizedONPolynomial`; `graphs/tools/sumrules.py`).

## 6. Glyphs and automatic drawing

The `glyphs` table of the rules file (2.13) is the one place where a colour of the rules meets a symbol on paper: for
every line colour the style string of `FeynCADLine`, for every point colour the decoration string of
`FeynCADVertex`, both of `papers/feyncad/FeynCAD.mp`, in units of `thin`. Two programs read it and nothing else:

* `theories/drawgraph.py --styles` writes `papers/large-order/figures/glyphs.mp`, one macro per colour and role
  (`line_L`, `line_T`, `line_Gzero`, `line_mu`, ...; `point_one`, `point_Phi`, `point_ddPhi`, `point_xtwo`, ...;
  `role_source`, `role_linear`: a digit of a colour is spelled out, MetaPost reading a trailing digit as a subscript),
  which the hand-placed glyphs of the table of the elements (`elements.mp`) use through its aliases `Ln`, `Lt`, `Lg`,
  `Li`, `VF`, `VE`, `VX`, `VS`, `VD`; `make -C instanton paper` writes it and check L8 regenerates it.
* `theories/drawgraph.py IDENTIFIER...` draws any graph of a list from its neutral identifier, one page
  (`beginfig`) per identifier, with no hand-placed coordinate; `instanton/paper.py` draws the figures of the large-order
  paper (`figures/example.mp`) through it from the identifier of the worked example, and check L8 regenerates it.

The instance of `instanton-ON.json`:

| colour | FeynCAD | reads as |
|---|---|---|
| `L` | `plain,width=1thin,foreground=black,rubout=1` | solid black line |
| `T` | `dashes,width=1thin,foreground=black,rubout=1` | dashed black line |
| `H`, `R`, `Y.*`, `W.*` | `plain,width=1thin,foreground=0.55white,rubout=1` | grey line: the objects with $G_0$ subtracted ($H=L-G_0$, the subtracted sunset $R$, the composites) |
| `HT` | `dashes,width=1thin,foreground=0.55white,rubout=1` | grey dashed line: $H_T=L_T-G_0$ |
| `G0` | `dots,width=0.9thin,foreground=black,rubout=1` | dotted line: the free propagator itself |
| `mu`, `X2` | `dbl_plain,width=0.6thin,foreground=black,rubout=1` | thin double link; `mu` labelled with one index letter per link ($\mu,\nu,\rho,\dots$, `labels.index_letters`), `X2` with $(x-y)^2$ |
| `at` | `dbl_plain,width=0.6thin,foreground=black,rubout=1` | the same thin double link, for a satellite atom (IDENTIFIER.md 4.1) |
| `1` | `decoration.shape=circle,decoration.size=2.4thin,decoration.border=0.8thin,decoration.fill=0,...` | open dot |
| `Phi` | `decoration.shape=circle,decoration.size=2.4thin,decoration.border=1thin,decoration.fill=1,...` | filled dot |
| `ddPhi`, `dPhi`, `LapPhi` | `decoration.shape=square,decoration.size=2.8thin,...` | square |
| `x2` | `decoration.shape=diamond,decoration.size=3.8thin,...`, label $x^2$ | diamond marked $x^2$ |
| `xPhi`, `xxdPhi`, `xdPhi`, `gradPhi2`, `Phi<k>` | open dot, label `weight` | open dot with the weight written beside it ($x_\mu\Phi$, $\Phi^2$, ...) |
| `M.a.b.c` | open dot, label `colour` | open dot marked with the colour |
| role `source` | the diamond | a vertex of colour `1` whose only line end is one propagator or composite line |
| role `linear` | `decoration.shape=cross,decoration.size=4.2thin,decoration.angle=45,...` | the table of the elements only: the cross of $\epsilon\int j_1\eta$ and the counterterm linear terms |

The roles decide the symbol of a one-leg point (a source and a linear element are both one): in a graph of a list the
linear elements sit on `Phi` or `ddPhi` points and are drawn by their colour (a filled dot or a square with one line),
so the only 1-valent weight-1 point of a list is a source, drawn as a diamond by the rule above with no knowledge of the
piece; the cross exists only in the table of the elements, whose glyphs are hand-placed. A product colour
(`ddPhi*xdPhi`) is an open dot with the weights of its atoms written beside it, a satellite (`xxdPhi` joined by `at`)
likewise.

**The layout rule** (`drawgraph.py`, `--layout circle`, the default): the $n$ vertices of the identifier on a circle of
radius $\max(6, 1.12n)$ mm, as a polygon with a horizontal bottom side (where legs are drawn), symmetric about the
vertical axis, vertex 0 at its lower left ($270^\circ-180^\circ/n$) and the others clockwise in the order of the
identifier (two vertices side by side, one at the centre); the bounding box symmetric about the centre of the circle, so
that drawings of different sizes centred side by side (`\vcenter`) align on their centres; $m$ parallel lines between
two vertices as arcs bowed symmetrically about the chord ($\pm18^\circ$ for two, $0,\pm18^\circ$ for three, $14^\circ$
apart beyond), one line straight, the colours in a symmetric order wherever they allow one (half the lines of every
colour on each side of the chord, in sorted order from the outside in, and the odd ones out in the middle: $L_T$, $L$,
$L_T$ for a sunset of $L$ and two $L_T$), so that the drawing is its own mirror image in the chord; a self-loop as a
loop of 3.6 mm pointing away from the centre, several at one vertex $60^\circ$ apart around that direction; in a graph
of one vertex, which has no such direction, the label at the right of the vertex ($0^\circ$) and the first self-loop at
its left ($-180^\circ$), opposite to the label, the others at equal angles from the first in the sorted order of their
colours ($-180^\circ$ and $0^\circ$ for two, the label then past the second; $-180^\circ$, $-60^\circ$ and $60^\circ$
for three; $-180^\circ+360^\circ k/m$ for $m$); the name $x_k$ of every vertex outside the circle on its ray, 1.5 mm
from the vertex (when the vertex has self-loops beyond them, 1 mm from their tip), anchored on the side away from the
vertex (the octant of the ray), so that it grows away from it, followed by the point's label in brackets (`x_1 [x^2]`),
a transverse source's external index after a comma (`x_0,a`), and any `--mark` text, in brackets too (`x_0 [f]` for a
radial table), the parts a medium space apart (`\;`), so that an italic mark cannot touch the subscript of the name; the
label of a link at the middle of its arc on the side away from the centre. `--layout spring` starts from the circle and
relaxes the positions by a deterministic force-directed iteration (300 steps), for graphs too dense for the circle; the
names then follow the ray from the centroid and may collide with the graph (there is no label-placement pass).
Decorations (`sub`) are not drawn: the caption says what they mean.

The strings are those of the table of the elements (the $G_0$-subtracted propagators $H$ and $H_T$ grey, $G_0$ dotted,
every link a thin double line; `glyphs.conventions` in the file). Changing a string in the table changes `elements.mp`,
the figures and every drawn graph at once; the captions follow by hand.

### 6.1 The pages of the table of the elements (`figures/elements.pdf`, `elements.mp`)

| page | element(s) | page | element(s) |
|---|---|---|---|
| 1 | `L` | 10 | `L1`, `L3`, `L5`, `L7`, `J1_B`, `J1_q` (the cross: $\epsilon\int j_1\eta$ and the counterterm linear terms) |
| 2 | `T` | 11 | `J2_BB` |
| 3 | an `L` self-loop, $L(x,x)$ (drawn, no longer a row of the table) | 12 | `J2_qq` |
| 4 | `V3a` | 13 | `J2_cc` |
| 5 | `V3b` | 14 | `J3_*` ... `J8_*` (the ring, drawn as ${\rm tr}(Bcc^T)$) |
| 6 | `V4a` | 15 | `Se` (dashed leg: `Sx`) |
| 7 | `V4b` | 16 | `Sx2` |
| 8 | `V4c` | 17 | `Q` (dashed: `QT`) |
| 9 | `C1a`..`C4b` ($c_k$; dashed legs for the `b` ones) | 18 | `G0` (dotted) |
| 19 | an `H` self-loop, $H(x)$, grey (drawn, no longer a row of the table) | 20 | `H` (grey) |
| | | 21 | `HT` (grey, dashed) |

The coordinates of these glyphs are placed by hand in `elements.mp`; every style comes from `glyphs.mp` (above).
The rows of the table (`generated/elements.tex`) are the five propagators `L`, `T`, `H`, `HT`, `G0` with one
symbol each, whether between two points or at one, the Jacobian, the
constant, the local vertices and the sources.
The exceptions of the table of the integrals of $d_1$ (a square marked $\mu\mu$ for ${\rm tr}B$, an open dot
marked $\Phi^2$) are drawn by `diagrams.mp` by hand with its own copies of the styles, until that table is generated
(one
row per graph of the relative-order-$t$ lists, drawn by `drawgraph.py` from its identifier).

## 7. The second instance, `phi4-zm.json`

The zero-momentum massive $\phi^4$ of the RG functions: the field `phi` ($N$ components, one line `G`), one
element `g4` (the quartic vertex; factor $-1/4!$ as the ten-loop paper writes the action; check G6 verifies that it
gives the weights of the lists, Sec. 4), the $\phi^2$ insertion
as a 2-valent source `m2` (order 0 in $g$), the legs as 1-valent `ext` sources,
`"symmetry_factor": {"convention": "labelled-sources", "equals": "S_G = E!/|Aut G|"}`,
`"group": {"rule": "symmetrised-tensor", "tensor": "S_abcd = ..."}`, `"identifier": {"form": "nickel"}` with the
conversion of `IDENTIFIER.md` Sec. 5.3 (tested on the lists by `idcheck.py`). Its lists are the Nickel-index lists
of `integrators/tropical/data/lists` and stay unchanged.

## 8. Checks

* **The table of the elements**: written from `instanton-ON.json` by `instanton/elements.py`, which checks the
  Jacobian elements it lists against the expansion of the formula it states.
* **The identifier**: `IDENTIFIER.md`'s canon (`theories/identifier.py`) on every list, the mapping to
  `topologies -r` keys as an equivalence relation on the shapes, the Nickel conversion on the $\phi^4$ lists
  (`idcheck.py`, results in `IDENTIFIER.md` Sec. 7).
* **The term lists**: format `rebar-terms 3` / `rebar-regrouped 3` (`instanton/higher/termio.py`): every
  term carries its identifier and no key; the key of `gen3.canon` is rebuilt from the identifier when a list is
  read, so the consumers (`regroup3.py`, `classify3.py`, `cost3.py`, `multipoint.py`, `export3.py`,
  `tropical/tools/*`, L9) are unchanged; `instanton/topological/idcheck.py` tests key → identifier → key on the
  components of `instanton/data/d2-terms-d3.json.xz` (the same graphs).
* **The topological generator**: `instanton/topological/topogen.py` reads this file (every element and source with its
  points, legs, pairs, links and factor; the symmetry-factor convention; the group rule; the decoration `sub`), names
  its graphs by the identifier and writes a term list of format `rebar-terms 3`; `compare.py` compares two such lists
  graph by graph; L14 runs the chain (6670 terms, 28 pieces and orders matched with equal coefficients). `topogen.py`
  does not import `jacobian.py`: the Jacobian elements are those of this file, which `idcheck.py` compares with
  `jacobian.py`'s patterns and with `gen3.jacobian_terms`, and which `toycheck.py` tests from first principles in $d=0$.
* **The drawings**: `theories/drawgraph.py IDENTIFIER` draws any graph from the `glyphs` table (Sec. 6);
  `drawgraph.py --styles` writes `glyphs.mp`, whose macros `elements.mp` uses for the hand-placed glyphs of the table
  of the elements; `instanton/paper.py` draws the figures of its graphs from their identifiers.

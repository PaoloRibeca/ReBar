#!/usr/bin/env python3
# phi4rules.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The weights of the phi^4 graphs from the rules file theories/phi4-zm.json, by two routes independent of the programs
# that wrote the lists, and the generated parts of the companion note on the Feynman rules of the ten-loop paper
# (theories/notes/phi4-zm.tex).
# the rules file of the theory associates with its colours (the "glyphs" table of theories/<theory>.json), without
# hand-placed coordinates; also writes the macro table of those symbols (glyphs.mp) that the hand-drawn glyphs of
# Table I of the large-order paper read, so that the paper's figures and tables take every symbol from one place.
#
# This program was designed and developed by the author(s),
# with the assistance of the following AI tool(s):
#   2026 Claude (Anthropic).
# The final logic and implementation were reviewed and verified in
# their entirety by the author(s).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""phi4rules.py -- the phi^4 rules file against the lists, and the generated parts of the note on the rules.

usage: phi4rules.py note [--out DIR] [--figures DIR]
       phi4rules.py check [LMAX]

As a library:
  wick_weights(rules, V, E)   the weight of every graph with V quartic vertices and E legs by direct Wick contraction:
                              the E legs are distinguishable one-valent sources, the 4 V + E half-lines are paired
                              in every way, the pairings are grouped by the isomorphism class of the graph they
                              form, and the number of pairings of a class is multiplied by |factor|^V / V!, with
                              the factor of the element g4 of the rules file (1/4!) -> {identifier: Fraction};
  aut_weight(g)               E!/|Aut G| of a graph in the neutral form (the legs as vertices of colour ext), with
                              |Aut G| counted on half-lines: the vertex automorphisms found by the canonical search
                              of the identifier, times m! per m parallel lines and 2^m m! per m self-loops (the
                              formula of the topological generator of the instanton graphs);
  read_list(E, L, loops)      the integrator's list: [(Nickel index, S at N = 1, one-vertex reducible)].
The two must equal the third column of the lists (the convention "labelled-sources" of the rules file: S_G =
E!/|Aut G|).

note   writes DIR/rulesnote.tex (default theories/notes/phi4-zm): the rows of the note's table of the lowest
       orders, one per graph of Gamma^(4) at one to three loops and of Gamma^(2) at two to four, with its page of
       the figure, its Nickel index, E!/|Aut G| and its O(N) factor T_G(N), and the counts as macros; the excerpts
       of the rules file (rulesnote-*.txt); and FIGURES/rulesnote.mp (default the same directory): one page
       per graph, drawn from its neutral identifier by theories/drawgraph.py with the glyphs of the rules
       file, then the pages of the examples.  It stops if a weight of the table differs from the list's.
check  both routes on the lists: Wick contraction for V <= 3 vertices, the automorphisms for every list through
       LMAX loops (default 8) that carries the weight (the Phi4tools files, at six and seven loops, do not);
       prints what it finds and exits 1 on a difference.
"""
import collections
import json
import math
import os
import sys
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "theories"))
import identifier as ID  # noqa: E402
import sumrules as SR  # noqa: E402

RULES = os.path.join(ROOT, "theories", "phi4-zm.json")
LISTS = os.path.join(ROOT, "integrators", "tropical", "data", "lists")
PAPER = os.path.join(ROOT, "papers", "ten-loop")
TABLE = ((4, 1), (4, 2), (4, 3), (2, 2), (2, 3), (2, 4))    # (legs, loops) of the note's table
EXCERPTS = (("elements", ("fields", "points", "lines", "elements", "sources")),
            ("conventions", ("symmetry_factor", "group", "identifier")))
DROP = ("implemented", "todo", "description", "statement", "equals", "shape", "notes", "style")


def read_list(E, L, selfloops=False):
    name = "gamma%d_L%d%s.txt" % (E, L, "_with_selfloops" if selfloops else "")
    out = []
    with open(os.path.join(LISTS, name)) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and "|" in p[1] and not line.startswith("#"):
                if not any(x.startswith("1VR=") for x in p):
                    return None                          # a Phi4tools file: its third column is not the weight
                out.append((p[1], Fr(p[2]).limit_denominator(10 ** 6), "1VR=1" in p))
    return out


def aut_weight(g):
    E = sum(1 for c, a in g.vertices if c == "ext")
    aut = ID.canonical(g)[1]
    for (i, j), m in collections.Counter((i, j) for i, j, c in g.edges).items():
        aut *= math.factorial(m) * (2 ** m if i == j else 1)
    return Fr(math.factorial(E), aut)


def wick_weights(rules, V, E):
    el = rules["elements"]["g4"]
    assert [f for f, p in el["legs"]] == ["phi"] * 4 and rules["symmetry_factor"]["convention"] == "labelled-sources"
    factor = abs(el["factor"].rational)
    owner = [v for v in range(V) for _ in range(4)] + [V + k for k in range(E)]   # the vertex of every half-line
    count = collections.Counter()

    def pair(free, edges):
        if not free:
            count[tuple(sorted(edges))] += 1
            return
        a = free[0]
        for k in range(1, len(free)):
            b = free[k]
            i, j = sorted((owner[a], owner[b]))
            pair(free[1:k] + free[k + 1:], edges + ((i, j),))

    pair(tuple(range(len(owner))), ())
    verts = [("g4", ())] * V + [("ext", ())] * E
    out = collections.Counter()
    for edges, n in count.items():
        g = ID.Graph(verts, [(i, j, "G") for i, j in edges], ())
        out[ID.identifier(g)] += n
    norm = factor ** V / math.factorial(V)
    return {k: n * norm for k, n in out.items()}


def on_tex(nk):
    """T_G(N) of a Nickel index as TeX, a polynomial over its common denominator"""
    V, ext, edges = SR.parse(nk)
    p = SR.on_factor(V, ext, edges)
    den = 1
    for c in p.values():
        den = den * c.denominator // math.gcd(den, c.denominator)
    parts = []
    for k in sorted(p, reverse=True):
        c = p[k] * den
        m = "N" if k == 1 else "N^%d" % k if k else ""
        parts.append(("+" if parts else "") + ("%d" % c if c != 1 or not m else "") + m)
    return "\\tfrac{%s}{%d}" % ("".join(parts), den) if den != 1 else "".join(parts)


def frac_tex(q):
    return "%d" % q.numerator if q.denominator == 1 else "\\tfrac{%d}{%d}" % (q.numerator, q.denominator)


def check(lmax=8):
    import rules as RL
    rules = RL.load(RULES)
    ok = True
    for V, E in ((2, 4), (3, 4), (1, 2), (2, 2), (3, 2)):
        L = V + 1 - E // 2
        w = wick_weights(rules, V, E)
        lst = read_list(E, L, selfloops=(E == 2))
        bad = [nk for nk, S, r in lst if w.get(ID.identifier(ID.from_nickel(nk))) != S]
        ok = ok and not bad
        print("Wick contraction, %d vertices, %d legs: %d classes of graphs; the %d of the %d-loop list have the "
              "list's weights: %s" % (V, E, len(w), len(lst), L, "yes" if not bad else "NO (%s)" % bad[:3]))
    n = 0
    for E in (4, 2):
        for L in range(1 if E == 4 else 2, lmax + 1):
            for sl in ((False, True) if E == 2 and L <= 5 else (False,)):
                if not os.path.exists(os.path.join(LISTS, "gamma%d_L%d%s.txt" % (E, L, "_with_selfloops" if sl else ""))):
                    continue
                lst = read_list(E, L, sl)
                if lst is None:
                    print("Gamma^(%d) at %d loops: the list is the Phi4tools file, which does not carry the weight: "
                          "skipped" % (E, L))
                    continue
                bad = [nk for nk, S, r in lst if aut_weight(ID.from_nickel(nk)) != S or
                       ID.to_nickel(ID.from_nickel(nk)) != nk]
                ok = ok and not bad
                n += len(lst)
                print("E!/|Aut G| through the identifier, Gamma^(%d) at %d loops%s: %d graphs, %s" % (
                    E, L, " with self-loops" if sl else "", len(lst), "all equal" if not bad else "DIFFERENT (%s)" % bad[:3]))
    print("%d graphs in all: %s" % (n, "every weight reproduced" if ok else "DIFFERENCES"))
    return ok, n


def note(out, figures):
    import drawgraph as DG
    import rules as RL
    rules = DG.load_rules(RULES)
    full = RL.load(RULES)
    L = ["% generated/rulesnote.tex -- the rows of the table of the lowest orders of notes/feynman-rules.tex.",
         "% WRITTEN BY graphs/tools/phi4rules.py note (make -C graphs note) from integrators/tropical/data/lists and",
         "% theories/phi4-zm.json: do not edit by hand.  \\rg{k} is page k of figures/rulesnote.pdf."]
    pages, rows, k = [], {4: [], 2: []}, 0
    wick = {}
    for E, Lp in TABLE:
        lst = read_list(E, Lp)
        V = Lp - 1 + E // 2
        if V <= 3:
            wick[E, Lp] = wick_weights(full, V, E)
        rows[E].append("\\multicolumn{5}{l}{$\\Gamma^{(%d)}$ at %s: %d graph%s}\\\\" % (
            E, ("one loop", "two loops", "three loops", "four loops")[Lp - 1], len(lst), "" if len(lst) == 1 else "s"))
        for nk, S, red in lst:
            k += 1
            g = ID.from_nickel(nk)
            ident = ID.identifier(g)
            if aut_weight(g) != S or ((E, Lp) in wick and wick[E, Lp].get(ident) != S):
                raise SystemExit("phi4rules.py: the weight of %s is not the list's" % nk)
            pages.append(DG.page(k, g, rules, names=False, comment="%d: %s  %s" % (k, nk, ident), centred="y"))
            rows[E].append("\\rg{%d} & \\texttt{%s} & $%s$ & $%s$ & %s\\\\" % (
                k, nk, frac_tex(S), on_tex(nk), "vanishes" if red else ""))
        rows[E].append("\\hline")
    L.append("\\newcommand*{\\rnGraphs}{%d}%% the graphs of the table" % k)
    examples = (("exLine", "[V=ext,ext;E=0-1:G]"), ("exVertex", "[V=ext,ext,ext,ext,g4;E=0-4:G,1-4:G,2-4:G,3-4:G]"),
                ("exInsertion", "[V=ext,ext,m2;E=0-2:G,1-2:G]"),
                ("exBubble", ID.identifier(ID.from_nickel("ee11|ee|"))),
                ("exSunset", ID.identifier(ID.from_nickel("e111|e|"))))
    for name, s in examples:
        k += 1
        g = ID.from_text(s)
        if ID.identifier(g) != s:
            raise SystemExit("phi4rules.py: the example %s is not canonical" % s)
        pages.append(DG.page(k, g, rules, names=False, comment="%d: %s" % (k, s), centred="y"))
        L.append("\\newcommand*{\\rn%s}{%d}%% the page of %s" % (name, k, s))
        L.append("\\newcommand*{\\rn%sId}{\\texttt{%s}}" % (name, s))
    for E, name in ((4, "Four"), (2, "Two")):
        L.append("\\newcommand{\\rnrows%s}{%%" % name)
        L += rows[E][:-1]
        L.append("}")
    with open(os.path.join(out, "rulesnote.tex"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(figures, "rulesnote.mp"), "w") as fh:
        fh.write(DG.document(pages, rules, "WRITTEN BY graphs/tools/phi4rules.py note from theories/phi4-zm.json: the graphs "
                             "of notes/feynman-rules.tex, one page per graph (the comment above each page)."))
    with open(RULES) as fh:
        raw = json.load(fh)

    def strip(x):
        return {a: strip(b) for a, b in x.items() if a not in DROP} if isinstance(x, dict) else x

    def wrap(line, width=92):
        lines = []
        while len(line) > width:
            cut = line.rfind(" ", 0, width)
            lines.append(line[:cut])
            line = "      " + line[cut + 1:]
        return lines + [line]

    for name, keys in EXCERPTS:
        text = []
        for key in keys:
            text += wrap('"%s": %s%s' % (key, json.dumps(strip(raw[key])), "," if key != keys[-1] else ""))
        with open(os.path.join(out, "rulesnote-%s.txt" % name), "w") as fh:
            fh.write("\n".join(text) + "\n")
    with open(os.path.join(LISTS, "gamma4_L2.txt")) as fh:
        text = fh.read().expandtabs(8)
    with open(os.path.join(out, "rulesnote-list.txt"), "w") as fh:
        fh.write(text)


def main(argv):
    if not argv or argv[0] not in ("note", "check"):
        raise SystemExit(__doc__)
    if argv[0] == "check":
        ok, n = check(int(argv[1]) if len(argv) > 1 else 8)
        sys.exit(0 if ok else 1)
    out = figures = os.path.join(ROOT, "theories", "notes", "phi4-zm")
    it = iter(argv[1:])
    for x in it:
        if x == "--out":
            out = next(it)
        elif x == "--figures":
            figures = next(it)
        else:
            raise SystemExit(__doc__)
    os.makedirs(out, exist_ok=True)
    os.makedirs(figures, exist_ok=True)
    note(out, figures)


if __name__ == "__main__":
    main(sys.argv[1:])

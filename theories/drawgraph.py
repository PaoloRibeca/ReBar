#!/usr/bin/env python3
# drawgraph.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Draws any graph of a term list from its neutral identifier, as MetaPost on the FeynCAD macros, in the symbols that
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
"""drawgraph.py -- the MetaPost (FeynCAD) of any graph of a list from its neutral identifier, in the symbols of the
rules file (theories/README.md, 'Glyphs and automatic drawing'; the identifier: theories/IDENTIFIER.md).

usage: drawgraph.py [--rules FILE] [--out FILE] [--layout circle|spring] [--as-given] [--no-names]
                    [--mark K=TEX ...] [--thin LENGTH] [--radius LENGTH] IDENTIFIER...
       drawgraph.py --styles [--rules FILE] [--out FILE]

    IDENTIFIER      a neutral identifier, [V=...;E=...;D=...]; one page (beginfig) per identifier, numbered from 1,
                    so that the paper's Makefile converts the file like its other figure sources (one EPS per page,
                    merged into one PDF)
    --rules FILE    the rules file whose glyphs table gives the symbols (default theories/phi4-zm.json)
    --out FILE      the MetaPost file (default: standard output)
    --layout        circle (default): the vertices on a circle, in the order of the identifier, as a polygon with a
                    horizontal bottom side, symmetric about the vertical axis, vertex 0 at its lower left and the
                    others clockwise (two vertices: left and right); spring: a force-directed layout from that start, for a large graph
    --as-given      draw the text in its own labelling (default: re-canonicalise it first, so that the names x_k
                    are those of the identifier)
    --no-names      no vertex names (default: x_k outside the circle, on the ray of the vertex)
    --mark K=TEX    a label TEX after the name of vertex K, in brackets like the point labels, e.g. 0=f for a
                    radial table carried by x_0 (x_0 [f])
    --thin LENGTH   the FeynCAD unit of the sizes of the table (default 1pt)
    --radius LENGTH the radius of the circle (default: from the number of vertices)
    --styles        write the macro table instead: one FeynCAD macro per colour and role of the glyphs table
                    (line_<colour>, point_<colour>, role_<role>; digits spelled out: line_Gzero, point_xtwo,
                    point_one), for hand-placed glyphs

The layout rule: the vertices on a circle in canonical order (a vertex without a symbol and with one line, the end
of an external leg, is instead the end of a short line leaving its neighbour away from the centre); m parallel lines between two vertices as arcs bowed
symmetrically about the chord (one line straight); a self-loop a small loop pointing away from the centre, several at
one vertex fanned around that direction; the vertex names and the point labels outside the circle, next to their
vertex, just past its loops when it has some (a bare label without a name, --no-names, beside the loops instead,
which keeps a glyph compact); in a graph of one
vertex, which has no such direction, the label at the right of the vertex (0 degrees) and the first self-loop at
its left (-180 degrees), opposite to the label, the others at equal angles from the first (two: -180 and 0, the
label past the second; three: -180, -60 and 60; m: -180 + 360 k/m); the label of a
link (an index letter per mu link, (x-y)^2) at the middle of the line, on the side away from the centre.  A
composite line (the sunsets R, Y.*, W.* of the regrouped lists) is drawn as the lines of its expansion in the rules
file, side by side.  Parallel lines are drawn in a symmetric order of their colours wherever these allow one, so
that the drawing is its own mirror image in the line joining the two points.  A vertex
of colour 1 whose only line end is a propagator is a source and takes the role 'source' (a diamond); every other
vertex takes the symbol of its point colour, a product colour and a colour of a family (Phi<k>, M.a.b.c) an open dot
with the weight written beside it.  Decorations (sub) are not drawn.  As a library: load_rules(path), page(k, g,
rules, ...) -> the MetaPost of one page, document(pages, rules, header) -> the file, styles(rules) -> glyphs.mp.
"""
import math
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import rules as RU  # noqa: E402
import identifier as ID  # noqa: E402

RULES = os.path.join(ROOT, "theories", "phi4-zm.json")
DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
PREAMBLE = """prologues := 3;
outputtemplate := "%j-%c.eps";
verbatimtex
%&latex
\\documentclass{article}\\usepackage{amsmath,amssymb}\\begin{document}
etex
input FeynCAD;
"""
MARGIN = 8.0            # mm around the circle, for the names and the loops
LOOP = 3.6              # mm, the reach of a self-loop
NAME_OFFSET = 0.4       # mm from the vertex to the anchor of its name, which grows away from it (label.<dir>, which
                        # adds MetaPost's labeloffset of 3 bp: the text starts 1.5 mm from the centre of the vertex)
LABEL_OFFSET = 1.7      # mm, the label of a line beside its middle
LEG = 4.5               # mm, the length of an external leg (a line to a vertex without a symbol)
LEG_FAN = 50.0          # degrees between the legs of one vertex


# ----------------------------------------------------------------------------------------- the glyph table
def load_rules(path=RULES):
    d = RU.load(path)
    if "glyphs" not in d:
        raise SystemExit("drawgraph.py: %s has no glyphs table" % path)
    return d


def mp_name(s):
    """a colour or role id as a MetaPost identifier: digits spelled out, '.' and '*' as '_'"""
    return "".join(DIGITS[int(ch)] if ch.isdigit() else "_" if ch in ".*" else ch for ch in s)


def _family_match(colour, table, rules_section):
    """the id of the family of rules_section (points or lines) that colour belongs to, if it has a glyph"""
    for cid, c in rules_section.items():
        if c.get("family") and cid in table and ID._family_re(c["family"]).match(colour):
            return cid
    return None


def line_glyph(colour, rules):
    """(feyncad string, label kind or None) of a line colour"""
    table = rules["glyphs"].get("lines", {})
    cid = colour if colour in table else _family_match(colour, table, rules["lines"])
    if cid is None:
        raise SystemExit("drawgraph.py: no glyph for the line colour %r in %s" % (colour, rules["theory"]))
    return table[cid]["feyncad"], table[cid].get("label")


def line_expansion(colour, rules):
    """the line colours a composite line is drawn as (the companion's "expansion": a list, or "<types>" for the types
    the colour carries after its kind, Y.L.L.LT -> L, L, T), or None for a plain line"""
    lines = rules["lines"]
    cid = colour if colour in lines else _family_match(colour, lines, lines)
    exp = lines.get(cid, {}).get("expansion") if cid else None
    if exp == "<types>":
        return ["T" if t == "LT" else t for t in colour.split(".")[1:]]
    return list(exp) if exp else None


def symmetric_order(colours):
    """the parallel lines of a pair of vertices in the order in which they are drawn, from one side of the chord to
    the other: a palindrome whenever the colours allow one (at most one colour with an odd number of lines), so
    that the drawing is its own mirror image in the chord (T, L, T for the sunset of L and two T).  Half the lines
    of every colour go on each side, in sorted order from the outside in, and the odd ones out in the middle"""
    kinds = sorted(set(colours))
    half = [c for c in kinds for _ in range(colours.count(c) // 2)]
    return half + [c for c in kinds if colours.count(c) % 2] + half[::-1]


def expand_composites(g, rules):
    """the Graph with every composite line replaced by the lines of its expansion, side by side"""
    edges = []
    for i, j, c in g.edges:
        exp = line_expansion(c, rules)
        edges += [(i, j, x) for x in exp] if exp else [(i, j, c)]
    return ID.Graph(g.vertices, edges, g.decorations) if edges != list(g.edges) else g


def family_label(colour, entry):
    """the TeX weight of a member of a family of point colours, from the family's label_template: Phi<k> -> Phi^k;
    M.<a>.<b>.<c> -> Phi^a r^b Phi'^c, the exponents 1 omitted, the zero factors dropped, r^b Phi'^b as (x.grad Phi)^b"""
    fam = entry.get("family", "")
    if fam.startswith("Phi<"):
        return "\\Phi^{%s}" % colour[3:]
    if fam.startswith("M."):
        a, b, c = (int(x) for x in colour.split(".")[1:])
        def pw(base, e):
            return "" if e == 0 else base if e == 1 else "%s^{%d}" % (base, e)
        parts = [pw("\\Phi", a)]
        if b == c:
            parts.append(pw("(x\\cdot\\nabla\\Phi)", b))
        else:
            parts += [pw("r", b), pw("\\Phi'", c)]
        return "\\,".join(x for x in parts if x) or "1"
    return None


def point_glyph(colour, rules):
    """(feyncad string or None, label TeX or None) of a vertex colour (a product of atoms)"""
    table = rules["glyphs"].get("points", {})
    pts = rules["points"]
    atoms = colour.split("*")
    if len(atoms) == 1 and colour in table:
        gl = table[colour]
        kind = gl.get("label")
        if kind == "weight":
            lab = pts[colour]["weight"]
        elif kind == "colour":
            lab = "\\mathtt{%s}" % colour.replace("_", "\\_")
        else:
            lab = kind
        return gl["feyncad"], lab
    # a product, or a member of a family: an open dot (the glyph of the weight-1 point) with the weights beside it
    weights = []
    for a in atoms:
        if a in pts:
            weights.append(pts[a]["weight"])
        else:
            fam = _family_match(a, table, pts)
            if fam is None:
                raise SystemExit("drawgraph.py: no glyph for the point colour %r in %s" % (a, rules["theory"]))
            lab = family_label(a, pts[fam]) if pts[fam].get("label_template") else None
            weights.append(lab or "\\mathtt{%s}" % a.replace("_", "\\_"))
    plain = table.get("1", {}).get("feyncad")
    if plain is None:
        raise SystemExit("drawgraph.py: the glyphs table needs the point colour 1 for product colours")
    return plain, "\\,".join(w for w in weights if w != "1") or None


# ----------------------------------------------------------------------------------------- the layout
def _circle(n, r):
    if n == 1:
        return [(0.0, 0.0)]
    if n == 2:
        return [(-r, 0.0), (r, 0.0)]
    # a polygon with a horizontal bottom side (where legs are drawn), symmetric about the vertical axis: vertex 0 at its
    # lower left, 270 - 180/n degrees, and the others clockwise
    a0 = 270.0 - 180.0 / n
    return [(r * math.cos(math.radians(a0 - 360.0 * k / n)), r * math.sin(math.radians(a0 - 360.0 * k / n)))
            for k in range(n)]


def _spring(g, n, r):
    """Fruchterman-Reingold from the circle, deterministic, rescaled to the circle's radius"""
    pos = _circle(n, r)
    if n < 3:
        return pos
    adj = {}
    for i, j, _ in g.edges:
        if i != j:
            adj[(i, j)] = adj.get((i, j), 0) + 1
    k = 2.0 * r / math.sqrt(n)
    temp = r / 2
    for _ in range(300):
        disp = [[0.0, 0.0] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                dx, dy = pos[i][0] - pos[j][0], pos[i][1] - pos[j][1]
                d2 = dx * dx + dy * dy or 1e-6
                f = k * k / d2
                disp[i][0] += dx * f
                disp[i][1] += dy * f
                disp[j][0] -= dx * f
                disp[j][1] -= dy * f
        for (i, j), m in adj.items():
            dx, dy = pos[i][0] - pos[j][0], pos[i][1] - pos[j][1]
            d = math.sqrt(dx * dx + dy * dy) or 1e-3
            f = d * d / k * m
            disp[i][0] -= dx / d * f
            disp[i][1] -= dy / d * f
            disp[j][0] += dx / d * f
            disp[j][1] += dy / d * f
        new = []
        for i in range(n):
            dx, dy = disp[i]
            d = math.sqrt(dx * dx + dy * dy) or 1e-6
            s = min(d, temp) / d
            new.append((pos[i][0] + dx * s, pos[i][1] + dy * s))
        pos = new
        temp *= 0.97
    cx = sum(p[0] for p in pos) / n
    cy = sum(p[1] for p in pos) / n
    pos = [(x - cx, y - cy) for x, y in pos]
    scale = r / (max(math.sqrt(x * x + y * y) for x, y in pos) or 1.0)
    return [(x * scale, y * scale) for x, y in pos]


def _mm(x, y):
    return "(%.3fmm, %.3fmm)" % (x, y)


def _tex(s):
    return "btex $%s$ etex" % s


# ----------------------------------------------------------------------------------------- one page
def page(k, g, rules, names=None, marks=None, layout="circle", radius=None, as_given=False, comment=None,
         centred="xy", discs=None, outside=None):
    """The MetaPost of page k (beginfig(k) ... endfig) of the Graph g.  names: None for x_0, x_1, ...; a list of
    TeX strings, one per vertex; or False for no names.  marks: {vertex: TeX} written after the name (in brackets
    beside a name, bare without names).  as_given keeps the labelling of g, and with it the order of the points
    on the polygon, which is then the caller's; otherwise g is re-canonicalised and drawn in the labelling of its
    identifier.  discs: the vertices drawn on a grey disc (the points that a substitution integrates out, Table
    tab:subst of the large-order paper).  outside: the line colours whose label is written outside the polygon,
    anchored beyond the line on the side away from the centre (a link such as X2, the factor (x - y)^2, between two
    points that the caller has placed next to each other on the polygon: its label then lies clear of the lines)."""
    if not as_given:
        g = ID.from_text(ID.identifier(g))
    ID.validate(g, rules)
    g = expand_composites(g, rules)
    n = len(g.vertices)
    if n == 0:
        raise SystemExit("drawgraph.py: the empty graph has no drawing")
    labels = rules["glyphs"].get("labels", {})
    letters = labels.get("index_letters", [])
    size = labels.get("size", "\\scriptstyle")
    # the legs: a vertex with no symbol of its own (a glyph without decoration, the end of an external leg of
    # phi^4) and one line is not placed on the circle; it is the end of a short line that leaves its neighbour
    # away from the centre, the legs of one vertex fanned about that direction
    ends = [0] * n
    for i, j, c in g.edges:
        ends[i] += 1
        ends[j] += 1
    legs = {}
    for i, j, c in g.edges:
        for a, b in ((i, j), (j, i)):
            if a != b and ends[a] == 1 and point_glyph(g.vertices[a][0], rules)[0] is None:
                legs[a] = b
    if len(legs) == n:                                   # nothing but legs (a single line): no stubs
        legs = {}
    core = [i for i in range(n) if i not in legs]
    nc = len(core)
    r = radius if radius is not None else (0.0 if nc == 1 else max(6.0, 1.12 * nc))
    if layout == "circle":
        pc = _circle(nc, r)
        pos = [None] * n
        for q, i in enumerate(core):
            pos[i] = pc[q]
        fans = {}
        for a, b in sorted(legs.items()):
            fans.setdefault(b, []).append(a)
        for b, fan in fans.items():
            x, y = pos[b]
            m = len(fan)
            if nc == 1:
                # one vertex: its legs at equal angles, symmetric about the vertical axis with none on it for an
                # even number: two on a horizontal line (180, 0), four as a cross (135, 45, -45, -135)
                first = 180.0 if m == 1 else 90.0 + 180.0 / m
                dirs = [first - 360.0 * t / m for t in range(m)]
            else:
                a0 = math.degrees(math.atan2(y, x)) if (x, y) != (0.0, 0.0) else 90.0
                dirs = [a0 + (t - (m - 1) / 2.0) * LEG_FAN for t in range(m)]
            for a, t in zip(fan, dirs):
                pos[a] = (x + LEG * math.cos(math.radians(t)), y + LEG * math.sin(math.radians(t)))
    else:
        pos = _spring(g, n, r)
    M = r + MARGIN
    pos = [(x + M, y + M) for x, y in pos]
    cx = cy = M
    out = []
    if comment:
        out.append("% " + comment)
    out.append("beginfig(%d);" % k)
    out.append("  pair v[];")
    for i, (x, y) in enumerate(pos):
        out.append("  v%d := %s;" % (i, _mm(x, y)))
    for i in sorted(discs or ()):
        out.append("  fill fullcircle scaled 4.2mm shifted v%d withcolor 0.85white;" % i)
    styles = {}       # feyncad string -> macro name, defined locally

    def macro(prefix, fc):
        if fc not in styles:
            styles[fc] = prefix + "".join(chr(97 + int(ch)) for ch in str(len(styles)))   # no digits: MetaPost subscripts
            out.append("  def %s(expr p) = %s(\"%s\", p) enddef;" % (styles[fc], "FeynCADLine" if prefix == "ln"
                                                                      else "FeynCADVertex", fc))
        return styles[fc]

    def outward(i):
        x, y = pos[i]
        a = math.degrees(math.atan2(y - cy, x - cx)) if (x, y) != (cx, cy) else 90.0
        return a

    def loop_direction(i, t, m):
        # self-loop t of the m of vertex i.  A graph of one vertex has no outward direction: its first loop points
        # to the left (-180 degrees), opposite to the label of the vertex (at 0 degrees), and the others follow
        # at equal angles (two: -180, 0; three: -180, -60, 60).  Otherwise the loops are fanned 60 degrees apart
        # around the outward direction
        if n == 1:
            return -180.0 + 360.0 * t / m
        return outward(i) + (t - (m - 1) / 2.0) * 60.0

    # the lines: grouped by pair, parallel lines bowed symmetrically and in a symmetric order of their colours
    # (symmetric_order); the self-loops by loop_direction
    pairs, loops = {}, {}
    for i, j, c in g.edges:
        (loops if i == j else pairs).setdefault((i, j), []).append(c)
    labelled = []
    nindex = [0]

    def link_text(lk, c):
        """the label of a link: the next index letter, the colour itself, or the literal label"""
        if lk == "index":
            nindex[0] += 1
            return letters[(nindex[0] - 1) % len(letters)] if letters else "\\mu"
        if lk == "colour":
            return "\\mathtt{%s}" % c.replace("_", "\\_")
        return lk

    for (i, j), cs in sorted(pairs.items()):
        m = len(cs)
        spacing = 36.0 / (m - 1) if 1 < m <= 3 else 14.0
        (xi, yi), (xj, yj) = pos[i], pos[j]
        a = math.degrees(math.atan2(yj - yi, xj - xi))
        d = math.hypot(xj - xi, yj - yi)
        mx, my = (xi + xj) / 2, (yi + yj) / 2
        # the side away from the centre: the sign of the left normal towards the midpoint
        nx, ny = -math.sin(math.radians(a)), math.cos(math.radians(a))
        away = 1.0 if (mx - cx) * nx + (my - cy) * ny >= 0 else -1.0
        for t, c in enumerate(symmetric_order(cs)):
            b = (t - (m - 1) / 2.0) * spacing if m > 1 else 0.0
            fc, lk = line_glyph(c, rules)
            mac = macro("ln", fc)
            if outside and c in outside:
                # a straight line whose label is anchored beyond it on the side away from the centre (the octant of
                # that direction), so that the text grows away from the polygon instead of over its lines
                out.append("  %s(v%d--v%d);" % (mac, i, j))
                if lk:
                    ta = math.degrees(math.atan2(away * ny, away * nx))
                    oct_ = ("rt", "urt", "top", "ulft", "lft", "llft", "bot", "lrt")[int(((ta % 360.0) + 22.5) // 45.0) % 8]
                    labelled.append("  label.%s(%s, %s);" % (oct_, _tex(size + " " + link_text(lk, c)),
                                                             _mm(mx + away * nx * 0.4, my + away * ny * 0.4)))
                continue
            if b == 0.0:
                out.append("  %s(v%d--v%d);" % (mac, i, j))
            else:
                out.append("  %s(v%d{dir %.3f}..{dir %.3f}v%d);" % (mac, i, a + b, a - b, j))
            if lk:
                text = link_text(lk, c)
                sag = (d / 2) * math.tan(math.radians(abs(b) / 2)) * (1.0 if b > 0 else -1.0)
                side = away if m == 1 else (1.0 if b > 0 else -1.0 if b < 0 else away)
                lx = mx + nx * (sag + side * LABEL_OFFSET)
                ly = my + ny * (sag + side * LABEL_OFFSET)
                labelled.append("  label(%s, %s);" % (_tex(size + " " + text), _mm(lx, ly)))
    for (i, _), cs in sorted(loops.items()):
        m = len(cs)
        for t, c in enumerate(sorted(cs)):
            a = loop_direction(i, t, m)
            fc, lk = line_glyph(c, rules)
            mac = macro("ln", fc)
            out.append("  %s(v%d{dir %.3f}..v%d + ((%.3fmm, 0) rotated %.3f){dir %.3f}..{dir %.3f}v%d);"
                       % (mac, i, a - 45, i, LOOP, a, a + 90, a + 225, i))
            if lk:
                text = link_text(lk, c)
                lx = pos[i][0] + (LOOP + LABEL_OFFSET) * math.cos(math.radians(a))
                ly = pos[i][1] + (LOOP + LABEL_OFFSET) * math.sin(math.radians(a))
                labelled.append("  label(%s, %s);" % (_tex(size + " " + text), _mm(lx, ly)))
    # the vertices: the symbol of the point colour, or the role 'source'
    prop_ends = [0] * n
    all_ends = [0] * n
    for i, j, c in g.edges:
        kind = rules["lines"].get(c, {}).get("kind")
        if kind is None:
            fam = _family_match(c, rules["glyphs"].get("lines", {}), rules["lines"])
            kind = rules["lines"][fam]["kind"] if fam else "propagator"
        for v in (i, j):
            all_ends[v] += 1
            if kind != "link":
                prop_ends[v] += 1
    roles = rules["glyphs"].get("roles", {})
    for i, (colour, attrs) in enumerate(g.vertices):
        if colour == "1" and prop_ends[i] == 1 and "source" in roles:
            fc, lab = roles["source"]["feyncad"], None
        else:
            fc, lab = point_glyph(colour, rules)
        if fc is not None:
            out.append("  %s(v%d);" % (macro("vt", fc), i))
        # the name and the labels, outside
        parts = []
        if names is not False:
            name = names[i] if names else "x_%d" % i if i < 10 else "x_{%d}" % i
            ext = [v for a, v in attrs if a == "ext"]
            parts.append(name + ("," + ext[0] if ext else ""))
        if lab:
            parts.append("[%s]" % lab if names is not False else lab)   # brackets only beside a name
        if marks and i in marks:
            parts.append("[%s]" % marks[i] if names is not False else marks[i])   # brackets only beside a name
        if parts:
            a = outward(i)
            if n == 1:
                # a graph of one vertex: the label at the right (0 degrees), opposite to the first self-loop;
                # with an even number of loops one of them points to the right, and the label goes past it,
                # with an odd number above one it clears the two loops beside it
                m = len(loops.get((i, i), ()))
                a, off = 0.0, LOOP if m and m % 2 == 0 else NAME_OFFSET + (0.5 * LOOP if m > 1 else 0.0)
            elif (i, i) in loops and names is False:
                # a bare label (no name) beside a vertex with self-loops: at the clockwise side of the fan of
                # loops, which keeps the glyph compact (past the loops it would double its height)
                a, off = a - 90.0, NAME_OFFSET + 0.4
            else:
                # on the outward ray, next to the vertex; past the self-loops when it has some, anchored at
                # their tip (the labeloffset of MetaPost, 3 bp, is then the gap between the loop and the text)
                off = LOOP if (i, i) in loops else NAME_OFFSET
            lx = pos[i][0] + off * math.cos(math.radians(a))
            ly = pos[i][1] + off * math.sin(math.radians(a))
            # anchored on the side away from the vertex (the octant of the outward direction), so that a longer
            # text (a mark, an index) grows away from the vertex instead of over it
            side = ("rt", "urt", "top", "ulft", "lft", "llft", "bot", "lrt")[int(((a % 360.0) + 22.5) // 45.0) % 8]
            labelled.append("  label.%s(%s, %s);" % (side, _tex("\\;".join(parts)), _mm(lx, ly)))
    out += labelled
    # the bounding box symmetric about the centre of the circle, so that pages placed side by side and centred
    # vertically (\vcenter) align on their centres whatever their sizes; centred="y" keeps the natural width (a
    # glyph in a table column, where a label at one side would otherwise double the width)
    out.append("  pair c_; numeric hx_, hy_; c_ := %s;" % _mm(cx, cy))
    if "x" in centred:
        out.append("  hx_ := max(xpart urcorner currentpicture - xpart c_, xpart c_ - xpart llcorner currentpicture);")
    out.append("  hy_ := max(ypart urcorner currentpicture - ypart c_, ypart c_ - ypart llcorner currentpicture);")
    if "x" in centred:
        out.append("  setbounds currentpicture to (c_ - (hx_, hy_))--(c_ + (hx_, -hy_))--(c_ + (hx_, hy_))--(c_ + (-hx_, hy_))--cycle;")
    else:
        out.append("  setbounds currentpicture to (xpart llcorner currentpicture, ypart c_ - hy_)"
                   "--(xpart urcorner currentpicture, ypart c_ - hy_)--(xpart urcorner currentpicture, ypart c_ + hy_)"
                   "--(xpart llcorner currentpicture, ypart c_ + hy_)--cycle;")
    out.append("endfig;")
    return "\n".join(out) + "\n"


def document(pages, rules, header, thin="1pt"):
    """the MetaPost file: the header comment lines, the FeynCAD preamble, thin, the pages"""
    head = "".join("% " + l + "\n" if l else "%\n" for l in header.split("\n"))
    return head + PREAMBLE + "thin := %s;\n\n" % thin + "\n".join(pages) + "end.\n"


def styles(rules, source):
    """glyphs.mp: one macro per colour and role of the glyphs table"""
    g = rules["glyphs"]
    L = ["%% glyphs.mp -- WRITTEN BY theories/drawgraph.py --styles from %s: do not edit by hand." % source,
         "% One FeynCAD macro per colour and role of the rules file's glyphs table (theories/README.md, 'Glyphs and "
         "automatic drawing'):",
         "% line_<colour>(path), point_<colour>(position), role_<role>(position), the digits of a colour spelled out "
         "(G0: line_Gzero, x2: point_xtwo, 1: point_one).",
         "% Sizes are in units of thin, which the file that inputs this one sets (or leaves at FeynCAD's default)."]
    for c, gl in g.get("lines", {}).items():
        L.append("def line_%s(expr p) = FeynCADLine(\"%s\", p) enddef;" % (mp_name(c), gl["feyncad"]))
    for c, gl in g.get("points", {}).items():
        if gl["feyncad"] is None:
            L.append("def point_%s(expr z) = enddef;  %% no decoration" % mp_name(c))
        else:
            L.append("def point_%s(expr z) = FeynCADVertex(\"%s\", z) enddef;" % (mp_name(c), gl["feyncad"]))
    for rid, r in g.get("roles", {}).items():
        L.append("def role_%s(expr z) = FeynCADVertex(\"%s\", z) enddef;" % (mp_name(rid), r["feyncad"]))
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------- the command
def main(argv):
    rules_path, out, layout, as_given, names, thin, radius, do_styles = RULES, None, "circle", False, None, "1pt", \
        None, False
    marks, idents = {}, []
    it = iter(argv)
    for x in it:
        if x == "--rules":
            rules_path = next(it)
        elif x == "--out":
            out = next(it)
        elif x == "--layout":
            layout = next(it)
            if layout not in ("circle", "spring"):
                raise SystemExit(__doc__)
        elif x == "--as-given":
            as_given = True
        elif x == "--no-names":
            names = False
        elif x == "--mark":
            k, _, tex = next(it).partition("=")
            marks[int(k)] = tex
        elif x == "--thin":
            thin = next(it)
        elif x == "--radius":
            radius = float(re.sub("mm$", "", next(it)))
        elif x == "--styles":
            do_styles = True
        elif x.startswith("-"):
            raise SystemExit(__doc__)
        else:
            idents.append(x)
    rules = load_rules(rules_path)
    source = os.path.relpath(rules_path, ROOT)
    if do_styles:
        text = styles(rules, source)
    else:
        if not idents:
            raise SystemExit(__doc__)
        pages = []
        for k, s in enumerate(idents, 1):
            g = ID.from_text(s)
            pages.append(page(k, g, rules, names=names, marks=marks, layout=layout, radius=radius,
                              as_given=as_given, comment="%d: %s" % (k, s if as_given else ID.identifier(g))))
        text = document(pages, rules, "WRITTEN BY theories/drawgraph.py from %s: one page per identifier "
                        "(the comment above each page)." % source, thin)
    if out:
        with open(out, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main(sys.argv[1:])

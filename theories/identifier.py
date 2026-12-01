#!/usr/bin/env python3
# identifier.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The neutral identifier of a graph of the expansion: a canonical text form of a coloured multigraph with coloured
# vertices, coloured edges (parallel edges and self-loops allowed) and decorations, independent of the theory and of
# the program that generated the graph; the mappings from the legacy keys of the two generators, to the bare form
# read by graphs/bin/topologies and from/to the Nickel index of the phi^4 lists.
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
"""identifier.py -- the neutral identifier of a coloured multigraph (IDENTIFIER.md), a library and a command.

A Graph has vertices [(colour, attributes)], colour a product of atoms 'a*b' and attributes a sorted tuple of
(name, value); edges [(i, j, colour)], i == j a self-loop, parallel edges repeated; and a set of decorations.
  canonical(g)         -> (encoding, |Aut|): the least encoding over the leaves of the refinement-individualisation
                          search of canon.py (the same algorithm, on (colour, attributes) labels)
  to_text(enc, decs), from_text(s), identifier(g) = to_text(canonical(g)[0], g.decorations)
  validate(g, rules)   -> every colour, attribute and decoration declared in the rules file (theories/rules.py)
  from_wick_key(key, sub) / to_wick(g)   the Wick generator's key (instanton/higher/gen3.canon) and back (points with
                                          labelled index slots, edges, r2, for gen3.canon); a point with two or more
                                          indexed atoms is written as its other atoms plus one satellite vertex per
                                          indexed atom, joined to it by an 'at' link, so that the mu links say which
                                          atom they enter (IDENTIFIER.md Sec. 4.1); a transverse source gets ext:a
                                          (topogen.py builds its graphs as Graph objects directly)
  bare(g)              -> the plain-integer line of the uncoloured graph for graphs/bin/topologies -r -x, or None
  uncoloured(g)        -> the identifier of the graph with every colour and attribute forgotten
  from_gau(s), from_nickel(nk), to_nickel(g)   the phi^4 lists (graphs/lists GAU strings, Nickel indices)

    identifier.py canon [TEXT ...]      re-canonicalise identifiers (stdin if none) and print them with |Aut|
    identifier.py nickel [NICKEL ...]   Nickel index -> neutral identifier -> Nickel index
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "graphs", "tools"))

ID = r"[A-Za-z0-9_][A-Za-z0-9_.]*"
_ID = re.compile(ID + "$")
_VERTEX = re.compile(r"(%s(?:\*%s)*)((?:/%s:%s)*)$" % (ID, ID, ID, ID))
_EDGE = re.compile(r"(0|[1-9][0-9]*)-(0|[1-9][0-9]*):(%s)$" % ID)
INDEXED = {"ddPhi": 2, "dPhi": 1, "xPhi": 1, "xxdPhi": 2}       # the Wick generator's index slots (gen.py INDEXED)
WICK_LINES = {"L": "L", "LT": "T"}
WICK_LINES_BACK = {"L": "L", "T": "LT"}
AT = "at"                                                       # the link of a satellite atom to its point
EXT = "a"                                                       # the external index of the Wick lists' transverse sources


class Graph:
    __slots__ = ("vertices", "edges", "decorations")

    def __init__(self, vertices, edges, decorations=()):
        self.vertices = [(c, tuple(sorted(a))) for c, a in vertices]
        self.edges = [(min(i, j), max(i, j), c) for i, j, c in edges]
        self.decorations = frozenset(decorations)

    def __repr__(self):
        return "Graph(%r, %r, %r)" % (self.vertices, self.edges, sorted(self.decorations))


# -- the canonical form ------------------------------------------------------------------------------------------

def _rank(sigs):
    order = sorted(set(sigs))
    pos = {s: i for i, s in enumerate(order)}
    return [pos[s] for s in sigs]


def canonical(g):
    """(encoding, |Aut|): encoding = (((colour, attributes, loops), ...), ((i, j, colours), ...)) in the canonical
    labelling, loops the sorted tuple of the colours of the self-loops of the vertex, colours the sorted tuple of the
    colours of the edges between i < j; |Aut| the number of vertex permutations preserving everything."""
    n = len(g.vertices)
    if n == 0:
        return ((), ()), 1
    labels = g.vertices
    loops = [[] for _ in range(n)]
    tmp = {}
    for i, j, c in g.edges:
        if i == j:
            loops[i].append(c)
        else:
            tmp.setdefault((i, j), []).append(c)
    loops = [tuple(sorted(x)) for x in loops]
    nb = [dict() for _ in range(n)]
    pairs = {}
    for (a, b), cs in tmp.items():
        t = tuple(sorted(cs))
        nb[a][b] = t
        nb[b][a] = t
        pairs[(a, b)] = t
    nbl = [list(d.items()) for d in nb]
    col = _rank([(labels[i], loops[i], tuple(sorted(nb[i].values()))) for i in range(n)])

    def refine(col):
        ncells = len(set(col))
        while True:
            sigs = [(col[i], tuple(sorted((col[j], t) for j, t in nbl[i]))) for i in range(n)]
            new = _rank(sigs)
            k = len(set(new))
            if k == ncells:
                return new
            col, ncells = new, k

    def encode(col):
        perm = sorted(range(n), key=lambda i: col[i])
        pos = [0] * n
        for p, i in enumerate(perm):
            pos[i] = p
        lab = tuple((labels[i][0], labels[i][1], loops[i]) for i in perm)
        ed = tuple(sorted((min(pos[a], pos[b]), max(pos[a], pos[b]), t) for (a, b), t in pairs.items()))
        return (lab, ed)

    best = [None]
    nbest = [0]

    def search(col):
        col = refine(col)
        cells = {}
        for i, c in enumerate(col):
            cells.setdefault(c, []).append(i)
        target = None
        for c in sorted(cells):
            if len(cells[c]) > 1 and (target is None or len(cells[c]) < len(cells[target])):
                target = c
        if target is None:
            e = encode(col)
            if best[0] is None or e < best[0]:
                best[0] = e
                nbest[0] = 1
            elif e == best[0]:
                nbest[0] += 1
            return
        for v in cells[target]:
            search([2 * c + (0 if (i == v or c != target) else 1) for i, c in enumerate(col)])

    search(col)
    return best[0], nbest[0]


# -- the text ----------------------------------------------------------------------------------------------------

def to_text(enc, decorations=()):
    lab, ed = enc
    vs, edges = [], []
    for i, (c, attrs, loops) in enumerate(lab):
        vs.append(c + "".join("/%s:%s" % a for a in attrs))
        edges += [(i, i, lc) for lc in loops]
    for i, j, cs in ed:
        edges += [(i, j, lc) for lc in cs]
    edges.sort()
    # [V=...;E=...;D=...]: a section is written iff it is non-empty, V always (the empty graph is [V=])
    s = "[V=" + ",".join(vs)
    if edges:
        s += ";E=" + ",".join("%d-%d:%s" % e for e in edges)
    if decorations:
        s += ";D=" + ",".join(sorted(decorations))
    return s + "]"


def from_text(s):
    """the Graph in the labelling of the text; a ValueError where the text does not follow the grammar"""
    parts = s[1:-1].split(";") if len(s) >= 2 and s[0] == "[" and s[-1] == "]" else []
    tags = [p[:2] for p in parts]
    if not parts or tags[0] != "V=" or tags[1:] not in ([], ["E="], ["D="], ["E=", "D="]) \
            or any(len(p) == 2 for p in parts[1:]):
        raise ValueError("identifier: '[V=...[;E=...][;D=...]]' expected, empty sections omitted, in %r" % s)
    sec = {p[0]: p[2:] for p in parts}
    vertices = []
    for v in (sec["V"].split(",") if sec["V"] else []):   # [V=] is the empty graph (a reduced constant)
        m = _VERTEX.match(v)
        if not m:
            raise ValueError("identifier: bad vertex %r" % v)
        atoms = m.group(1).split("*")
        if atoms != sorted(atoms):
            raise ValueError("identifier: atoms not sorted in %r" % v)
        attrs = tuple(tuple(a.split(":")) for a in m.group(2).split("/") if a)
        if list(attrs) != sorted(attrs):
            raise ValueError("identifier: attributes not sorted in %r" % v)
        vertices.append((m.group(1), attrs))
    n = len(vertices)
    edges = []
    etext = sec.get("E", "")
    for e in (etext.split(",") if etext else []):
        m = _EDGE.match(e)
        if not m:
            raise ValueError("identifier: bad edge %r" % e)
        i, j, c = int(m.group(1)), int(m.group(2)), m.group(3)
        if not (0 <= i <= j < n):
            raise ValueError("identifier: edge %r out of range or not i <= j" % e)
        edges.append((i, j, c))
    if edges != sorted(edges):
        raise ValueError("identifier: edges not in ascending order in %r" % s)
    decs = []
    if "D" in sec:
        decs = sec["D"].split(",")
        if decs != sorted(decs) or not all(_ID.match(x) for x in decs):
            raise ValueError("identifier: bad decorations in %r" % s)
    return Graph(vertices, edges, decs)


def identifier(g):
    return to_text(canonical(g)[0], g.decorations)


# -- validation against a rules file -----------------------------------------------------------------------------

def _family_re(pattern):
    """'Phi<k>' -> Phi[0-9]+, 'M.<a>.<b>.<c>' -> M\\.[0-9]+..., 'Y.<types>' -> Y\\.[A-Za-z0-9_.]+"""
    out = ""
    for piece in re.split(r"(<[a-z]+>)", pattern):
        if piece.startswith("<"):
            out += "[A-Za-z0-9_.]+" if piece == "<types>" else "[0-9]+"
        else:
            out += re.escape(piece)
    return re.compile(out + "$")


def validate(g, rules):
    """raise ValueError unless every atom, line colour, attribute and decoration of g is declared in the rules"""
    pts = rules["points"]
    fams = [_family_re(p["family"]) for p in pts.values() if p.get("family")]
    for c, attrs in g.vertices:
        for a in c.split("*"):
            if a not in pts and not any(f.match(a) for f in fams):
                raise ValueError("identifier: point colour %r not in the rules of %s" % (a, rules["theory"]))
        for name, value in attrs:
            if name != "ext":
                raise ValueError("identifier: unknown attribute %r" % name)
    lines = rules["lines"]
    lfams = [_family_re(l["family"]) for l in lines.values() if l.get("family")]
    for i, j, c in g.edges:
        if c not in lines and not any(f.match(c) for f in lfams):
            raise ValueError("identifier: line colour %r not in the rules of %s" % (c, rules["theory"]))
    for dc in g.decorations:
        if dc not in rules.get("decorations", {}):
            raise ValueError("identifier: decoration %r not in the rules" % dc)


# -- the Wick generator's key -------------------------------------------------------------------------------------

def _legacy_atom(name):
    """the Wick generator's factor names as atoms: M:a:b:c -> M.a.b.c"""
    return name.replace(":", ".") if name.startswith("M:") else name


def _atom_back(a):
    return "M:" + a[2:].replace(".", ":") if a.startswith("M.") else a


def _legacy_line(t):
    """L -> L, LT -> T, Y:L.L.LT -> Y.L.L.LT, W:... -> W...., the rest as is"""
    if t in WICK_LINES:
        return WICK_LINES[t]
    if t[1:2] == ":" and t[0] in "YW":
        return t[0] + "." + t[2:]
    return t


def _line_back(c):
    if c in WICK_LINES_BACK:
        return WICK_LINES_BACK[c]
    if c[1:2] == "." and c[0] in "YW":
        return c[0] + ":" + c[2:]
    return c


def from_wick_key(key, sub=False):
    """gen3's canonical key (points as sorted tuples of factor names; edges (i, j, 'L'|'LT'|...); r2 pairs; index
    chains ('C'|'P', [(point, factor name), ...])) and its subG0 flag -> Graph.  A point ('LapPhi',) alone is ddPhi
    with a mu self-loop.  A weight-1 point whose only line is LT (a transverse source) carries ext:a (EXT): the Wick
    lists have one external index.  A point with two or more indexed atoms becomes its other atoms (or 1) plus one satellite
    vertex per indexed atom, joined by an 'at' link: every visit of a chain to (point, name) is one whole atom of
    that name (a two-slot atom when the chain passes through, a one-slot atom at the end of an open chain), taken
    from the satellites of that name in turn."""
    pts, eds, r2, chains = key
    vertices, edges = [], []
    sats = {}                                   # (point, name) -> satellites not yet visited
    lines_at = [[] for _ in pts]                # the line ends at every point (a self-loop counts twice)
    for i, j, t in eds:
        lines_at[i].append(t)
        lines_at[j].append(t)
    for i, fs in enumerate(pts):
        names = list(fs)
        # a weight-1 point whose only line end is a transverse propagator is a transverse source: the Wick
        # generator gives every one of them the same external index (gen.py "FIX"), written ext:a
        attrs = (("ext", EXT),) if not names and lines_at[i] == ["LT"] else ()
        if names == ["LapPhi"]:
            names = ["ddPhi"]
            edges.append((i, i, "mu"))
        if sum(1 for nm in names if nm in INDEXED) > 1:
            plain = sorted(_legacy_atom(nm) for nm in names if nm not in INDEXED)
            vertices.append(("*".join(plain) if plain else "1", attrs))
            for nm in sorted(nm for nm in names if nm in INDEXED):
                sats.setdefault((i, nm), []).append(None)       # filled in once the vertices are numbered
        else:
            atoms = sorted(_legacy_atom(nm) for nm in names)
            vertices.append(("*".join(atoms) if atoms else "1", attrs))
    for (i, nm), lst in sorted(sats.items()):
        for k in range(len(lst)):
            lst[k] = len(vertices)
            vertices.append((nm, ()))
            edges.append((i, lst[k], AT))
    for i, j, t in eds:
        edges.append((i, j, _legacy_line(t)))
    for i, j in r2:
        edges.append((i, j, "X2"))
    for kind, seq in chains:
        vs = []
        for p, nm in seq:
            if (p, nm) in sats:
                if not sats[(p, nm)]:
                    raise ValueError("identifier: more visits than atoms %s at point %d" % (nm, p))
                vs.append(sats[(p, nm)].pop(0))
            else:
                vs.append(p)
        nlinks = len(vs) if kind == "C" else len(vs) - 1
        for k in range(nlinks):
            edges.append((vs[k], vs[(k + 1) % len(vs)], "mu"))
    return Graph(vertices, edges, ["sub"] if sub else [])


def to_wick(g):
    """Graph -> (points, edges, r2) in the Wick generator's labelled format (points as lists of tuples (name, index
    labels...), edges (i, j, 'L'|'LT'|...), r2 pairs), for gen3.canon; the inverse of from_wick_key on its image."""
    n = len(g.vertices)
    host = list(range(n))                       # the point a vertex belongs to (itself, or the host of a satellite)
    for i, j, c in g.edges:
        if c == AT:
            ci, cj = g.vertices[i][0], g.vertices[j][0]
            sat, pt = (i, j) if ci in INDEXED and "*" not in ci else (j, i)
            if g.vertices[sat][0] not in INDEXED or host[sat] != sat:
                raise ValueError("identifier: bad 'at' link %d-%d" % (i, j))
            host[sat] = pt
    atoms = {}                                  # vertex -> [names], the satellites merged into their hosts
    for v in range(n):
        c = g.vertices[v][0]
        if host[v] != v:
            atoms.setdefault(host[v], []).append(_atom_back(c))
        else:
            atoms.setdefault(v, []).extend([] if c == "1" else [_atom_back(a) for a in c.split("*")])
    slots = {v: [[] for _ in atoms[v]] for v in atoms}
    # a satellite's atom: the first atom of its name at the host not yet taken (identical atoms are interchangeable)
    sat_atom = {}                               # satellite -> (host, position of its atom)
    taken = set()
    for v in range(n):
        if host[v] == v:
            continue
        h, nm = host[v], _atom_back(g.vertices[v][0])
        for t, a in enumerate(atoms[h]):
            if a == nm and (h, t) not in taken:
                taken.add((h, t))
                sat_atom[v] = (h, t)
                break
    edges, r2 = [], []
    k = 0
    for i, j, c in g.edges:
        if c == AT:
            continue
        if c == "mu":
            lab = "i%d" % k
            k += 1
            for p in (i, j):
                if p in sat_atom:
                    h, t = sat_atom[p]
                else:
                    cand = [t for t, nm in enumerate(atoms[p]) if nm in INDEXED]
                    if len(cand) != 1:
                        raise ValueError("identifier: a mu link at vertex %d, which has %d indexed atoms"
                                         % (p, len(cand)))
                    h, t = p, cand[0]
                if len(slots[h][t]) >= INDEXED[atoms[h][t]]:
                    raise ValueError("identifier: too many mu links on atom %s of point %d" % (atoms[h][t], h))
                slots[h][t].append(lab)
        elif c == "X2":
            r2.append((host[i], host[j]))
        else:
            edges.append((host[i], host[j], _line_back(c)))
    points = []
    renum = {}
    for p in range(n):
        if host[p] != p:
            continue
        renum[p] = len(points)
        fs = []
        for t, nm in enumerate(atoms[p]):
            if nm in INDEXED:
                labs = slots[p][t]
                if len(labs) != INDEXED[nm]:
                    raise ValueError("identifier: atom %s at vertex %d has %d of %d slots contracted"
                                     % (nm, p, len(labs), INDEXED[nm]))
                fs.append(("LapPhi",) if nm == "ddPhi" and labs[0] == labs[1] else tuple([nm] + labs))
            else:
                fs.append((nm,))
        points.append(fs)
    edges = [(renum[i], renum[j], t) for i, j, t in edges]
    r2 = [(renum[i], renum[j]) for i, j in r2]
    return points, edges, r2


# -- the bare shape, for graphs/bin/topologies -------------------------------------------------------------------

def bare(g, maxv=12, maxval=8):
    """'V t_0 .. t_{V-1} m_01 m_02 ...': the vertices with their self-loop counts and the upper triangle of line
    multiplicities, every colour forgotten (the plain-integer input of topologies -r -x), or None when the graph is
    outside the program's limits (vertices, valence, multiplicity)"""
    n = len(g.vertices)
    if n == 0 or n > maxv:
        return None
    loops = [0] * n
    m = [[0] * n for _ in range(n)]
    for i, j, c in g.edges:
        if i == j:
            loops[i] += 1
        else:
            m[i][j] += 1
            m[j][i] += 1
    for i in range(n):
        if 2 * loops[i] + sum(m[i]) > maxval:
            return None
    out = [str(n)] + [str(x) for x in loops]
    for i in range(n):
        for j in range(i + 1, n):
            out.append(str(m[i][j]))
    return " ".join(out)


def uncoloured(g):
    """the identifier of the shape: every vertex colour 1, every edge colour l, no attributes"""
    return identifier(Graph([("1", ()) for _ in g.vertices], [(i, j, "l") for i, j, c in g.edges]))


# -- the phi^4 lists ---------------------------------------------------------------------------------------------

def from_gau_graph(G, vertex_colour=None):
    """a gaugraph.Graph (plain phi^4 lines, legs as colours -k) -> Graph: the vertices by their valence (4: g4,
    2: m2, else vertex_colour(valence)), the legs as 1-valent ext points joined by one G line each"""
    import gaugraph
    V = G.V
    legs = G.legs()
    vertices, edges = [], []
    val = [0] * V
    for i in range(V):
        for j in range(i, V):
            ls = gaugraph.lineset(G.adj[i][j])
            if any(t != 1 for t in ls):
                raise ValueError("identifier: a line with a numerator in %s" % G)
            k = len(ls)
            val[i] += 2 * k if i == j else k
            if i != j:
                val[j] += k
            edges += [(i, j, "G")] * k
    for i in range(V):
        if legs[i] is None:
            raise ValueError("identifier: an effective vertex in %s" % G)
        val[i] += legs[i]
        c = {4: "g4", 2: "m2"}.get(val[i]) if vertex_colour is None else vertex_colour(val[i])
        if c is None:
            raise ValueError("identifier: a vertex of valence %d in %s" % (val[i], G))
        vertices.append((c, ()))
    for i in range(V):
        for _ in range(legs[i]):
            vertices.append(("ext", ()))
            edges.append((i, len(vertices) - 1, "G"))
    return Graph(vertices, edges)


def from_gau(s):
    import gaugraph
    return from_gau_graph(gaugraph.parse(s))


def from_nickel(nk):
    import gaugraph
    return from_gau_graph(gaugraph.from_nickel(nk))


def to_gau_graph(g):
    """Graph (g4/m2 vertices, ext points, G lines) -> gaugraph.Graph with the legs as colours -k"""
    import gaugraph
    inner = [i for i, (c, a) in enumerate(g.vertices) if c != "ext"]
    pos = {v: k for k, v in enumerate(inner)}
    V = len(inner)
    cnt = [[0] * V for _ in range(V)]
    legs = [0] * V
    for i, j, c in g.edges:
        if c != "G":
            raise ValueError("identifier: line %s is not a phi^4 line" % c)
        ei, ej = g.vertices[i][0] == "ext", g.vertices[j][0] == "ext"
        if ei and ej:
            raise ValueError("identifier: a line between two ext points")
        if ei or ej:
            legs[pos[j if ei else i]] += 1
        else:
            a, b = pos[i], pos[j]
            cnt[a][b] += 1
            if a != b:
                cnt[b][a] += 1
    adj = [[gaugraph.code_of([1] * cnt[a][b]) for b in range(V)] for a in range(V)]
    return gaugraph.Graph([-l for l in legs], adj)


def to_nickel(g):
    return to_gau_graph(g).nickel()


# -- command line ------------------------------------------------------------------------------------------------

def main(argv):
    if not argv or argv[0] not in ("canon", "nickel"):
        raise SystemExit(__doc__)
    items = argv[1:] or [l.strip() for l in sys.stdin if l.strip()]
    for it in items:
        if argv[0] == "canon":
            g = from_text(it)
            enc, naut = canonical(g)
            print("%s\t|Aut| = %d" % (to_text(enc, g.decorations), naut))
        else:
            g = from_nickel(it)
            t = identifier(g)
            print("%s\t%s\t%s" % (it, t, to_nickel(from_text(t))))


if __name__ == "__main__":
    main(sys.argv[1:])

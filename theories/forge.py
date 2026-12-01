#!/usr/bin/env python3
# forge.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The graphs of a correlation function of a theory, with their exact weights, from the bare topologies and the
# theory file: the functions to generate, with their sources and the selection of their graphs, are read from the
# file.  A theory whose functions need more than this file states (sources at two points, say) calls the core
# with its own list of pieces.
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
"""forge.py -- the graphs of a correlation function, with their weights, from the topologies and the theory file.

usage: forge.py THEORY.json FUNCTION ORDER      the graphs of FUNCTION at ORDER (the sum of the orders of its
                                                elements): one line per graph, "identifier <TAB> weight"
       forge.py check [LMAX]                    the phi^4 lists regenerated from theories/phi4-zm.json (default: through
                                                4 loops): exit status 1 on a difference

A function is an entry of the section "functions" of the theory file:
    "Gamma4": {"sources": ["ext", "ext", "ext", "ext"], "selection": "1PI", "selfloops": false}
its sources (ids of the section "sources", one per copy), the selection of the graphs ("connected", or "1PI": the
graph without its sources and their lines is connected and stays so when any one line is removed) and whether a
line may start and end on the same vertex.  For every list of valences that the elements can fill at the order
asked, the connected multigraphs with those valences come from graphs/bin/topologies; each is decorated in every
way with the elements and the sources, and the weight of a labelled decoration is the product of the factors of
its elements and of the realisations of their legs, times m! per m equal sources, over the half-line automorphisms
of the bare graph (the convention "labelled-sources" of the file).  Equal graphs, named by the neutral identifier,
are summed.  The group factor is not computed here: it is that of theories/strands.py with the group file.

check: for Gamma4 at 1..LMAX loops and Gamma2 at 2..LMAX the set of the graphs generated equals the set of the
integrator's list (integrators/tropical/data/lists/gamma<E>_L<L>.txt), and the absolute value of every weight is the list's
S_G = E!/|Aut G|; the sign is (-1)^V, from the factor of the vertex.  The Phi4tools files (six and seven loops)
do not carry the weight and are compared as sets.
"""
import json
import os
import subprocess
import sys
from fractions import Fraction
from itertools import permutations
from math import factorial

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GRAPHS = os.path.join(ROOT, "graphs")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(GRAPHS, "tools"))
from canon import aut_count  # noqa: E402
import identifier as ID  # noqa: E402
import rules as RU  # noqa: E402
import gaugraph  # noqa: E402

PHI4 = os.path.join(HERE, "phi4-zm.json")
LISTS = os.path.join(ROOT, "integrators", "tropical", "data", "lists")
TOPOLOGIES = os.environ.get('REBAR_TOPOLOGIES', os.path.join(GRAPHS, 'bin', 'topologies'))


# -- polynomials in N and the symbols of the rules: {monomial: Fraction}, a monomial a sorted tuple of (symbol, exp)

def pmono(**e):
    return tuple(sorted((s, x) for s, x in e.items() if x))


def pmul(p, q):
    out = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            d = dict(m1)
            for s, x in m2:
                d[s] = d.get(s, 0) + x
            m = tuple(sorted((s, x) for s, x in d.items() if x))
            out[m] = out.get(m, 0) + c1 * c2
    return {m: c for m, c in out.items() if c}


def pscale(p, c):
    return {m: x * c for m, x in p.items()} if c else {}


def ppow(p, k):
    out = {(): Fraction(1)}
    for _ in range(k):
        out = pmul(out, p)
    return out


def padd_into(acc, p):
    for m, c in p.items():
        v = acc.get(m, 0) + c
        if v:
            acc[m] = v
        else:
            acc.pop(m, None)


def factor_poly(f):
    """a rules.Factor (rational x polynomial in N x monomial) -> polynomial"""
    out = {}
    for (k, mono), c in f.terms().items():
        d = dict(mono)
        d['N'] = k
        out[pmono(**d)] = c
    return out


def npoly(d):
    """{power: Fraction} (a polynomial in N of the rules file) -> polynomial"""
    return {pmono(N=k): c for k, c in d.items() if c}


def coef_to_json(p):
    return [[[list(sx) for sx in m], str(c)] for m, c in sorted(p.items())]


def coef_from_json(j):
    return {tuple(tuple(sx) for sx in m): Fraction(c) for m, c in j}


# -- elements and sources as vertex types ---------------------------------------------------------------------------

class VType:
    """A vertex type of the decoration: the legs (their field), the point of every leg, the colour of every point
    (with its attributes), the links between points, the pairs of legs sharing an O(N) index, the external index of
    the legs of a source, the factor (a polynomial), the order, translation invariance."""

    def __init__(self, name, order, poly, colours, leg_point, points, links=(), pairs=(), ext=None,
                 source=False, ti=False, attrs=None):
        self.name, self.order, self.poly = name, order, dict(poly)
        self.colours, self.leg_point, self.points = list(colours), list(leg_point), list(points)
        self.links, self.pairs, self.ext = list(links), list(pairs), dict(ext or {})
        self.source, self.ti = source, ti
        self.attrs = list(attrs) if attrs else [()] * len(points)
        self.valence = len(colours)
        self._arr = None

    def arrangements(self):
        """The distinct arrangements of the legs on positions 0..k-1, with their number of realisations:
        (colour per position, point per position, point colours, point attributes, O(N) partner or ('ext', label)
        per position, links as (point, point, colour))."""
        if self._arr is not None:
            return self._arr
        k = self.valence
        res = {}
        for p in permutations(range(k)):  # position j carries leg p[j]
            inv = [0] * k
            for j in range(k):
                inv[p[j]] = j
            pmap = {}
            pts, attrs = [], []
            legpt = []
            for j in range(k):
                pt = self.leg_point[p[j]]
                if pt not in pmap:
                    pmap[pt] = len(pmap)
                    pts.append(self.points[pt])
                    attrs.append(self.attrs[pt])
                legpt.append(pmap[pt])
            for pt in range(len(self.points)):     # points without legs (none in the rules today)
                if pt not in pmap:
                    pmap[pt] = len(pmap)
                    pts.append(self.points[pt])
                    attrs.append(self.attrs[pt])
            onp = [None] * k
            for l1, l2 in self.pairs:
                onp[inv[l1]] = inv[l2]
                onp[inv[l2]] = inv[l1]
            for l, lab in self.ext.items():
                onp[inv[l]] = ('ext', lab)
            links = tuple(sorted((min(pmap[a], pmap[b]), max(pmap[a], pmap[b]), c) for a, b, c in self.links))
            key = (tuple(self.colours[p[j]] for j in range(k)), tuple(legpt), tuple(pts), tuple(attrs), tuple(onp),
                   links)
            res[key] = res.get(key, 0) + 1
        self._arr = [(key, cnt) for key, cnt in sorted(res.items(), key=lambda kv: repr(kv[0]))]
        return self._arr


def element_type(eid, e, mutate=None):
    poly = factor_poly(e['factor'])
    if mutate == eid:
        poly = pscale(poly, Fraction(101, 100))
    return VType(eid, e['order'], poly, [f for f, _ in e['legs']], [p for _, p in e['legs']], e['points'],
                 links=e['links'], pairs=e['pairs'], ti=e['translation_invariant'])


def source_type(name, sid, s, label):
    """a source instance NAME of the rules' source SID with the external index LABEL (None: no index)"""
    ext = {}
    if label is not None:
        ext = {l: label for l in range(len(s['legs']))}
    attrs = [(('ext', label),) if label is not None else () for _ in s['points']]
    return VType(name, 0, {(): Fraction(1)}, [f for f, _ in s['legs']], [p for _, p in s['legs']], s['points'],
                 pairs=s['pairs'], ext=ext, source=True, ti=s['translation_invariant'], attrs=attrs)


def build_types(rules, mutate=None):
    """the element types of the rules file (every element, whatever its order), the mutation applied"""
    if mutate and mutate[0] == 'P' and mutate[1:].isdigit():
        k = int(mutate[1:])
        first = [eid for eid, e in rules['elements'].items() if e.get('generated_by') == 'logdet' and e['order'] == k]
        if not first:
            raise SystemExit('forge.py: no Jacobian element of order %d' % k)
        mutate = first[0]
    if mutate and mutate not in rules['elements']:
        raise SystemExit('forge.py: no element %s in the rules' % mutate)
    return [element_type(eid, e, mutate) for eid, e in rules['elements'].items()]


# -- bare topologies ------------------------------------------------------------------------------------------

_topo_cache = {}
_TOPO_FILE = None


def topo_cache(path):
    """keep the bare topologies in this file between runs: read it now if it exists"""
    global _TOPO_FILE
    _TOPO_FILE = path
    if _TOPO_FILE and os.path.exists(_TOPO_FILE):
        with open(_TOPO_FILE) as f:
            for k, v in json.load(f).items():
                _topo_cache[k] = v


def save_topo_cache():
    if not _TOPO_FILE:
        return
    os.makedirs(os.path.dirname(_TOPO_FILE), exist_ok=True)
    with open(_TOPO_FILE, 'w') as f:
        json.dump(_topo_cache, f, sort_keys=True)


def topologies(valences):
    """The connected graphs with these valences and no legs (self-loops included), as GAU strings."""
    vals = sorted(valences, reverse=True)
    key = ','.join(map(str, vals))
    if key in _topo_cache:
        return _topo_cache[key]
    L = sum(vals) // 2 - len(vals) + 1
    p = subprocess.run([TOPOLOGIES, '-t', '-l', str(L), key], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    if p.returncode != 0:
        raise RuntimeError('topologies %s: %s' % (key, p.stderr))
    out = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    _topo_cache[key] = out
    return out


class Topo:
    def __init__(self, s):
        g = gaugraph.parse(s)
        V = g.V
        self.V = V
        self.s = s
        lines = []
        for i in range(V):
            for j in range(i, V):
                m = g.adj[i][j]
                if m > 4:
                    raise ValueError('line-set code %d in %s' % (m, s))
                lines += [(i, j)] * m
        self.lines = lines
        self.hes = [[] for _ in range(V)]
        self.he_vertex = []
        for e, (i, j) in enumerate(lines):
            self.hes[i].append(2 * e)
            self.hes[j].append(2 * e + 1)
            self.he_vertex += [i, j]
        self.valence = [len(h) for h in self.hes]
        # half-edge automorphisms: vertex automorphisms x parallel lines x self-loop permutations and flips
        edges = [(i, j, 'l') for i, j in lines]
        na = aut_count([0] * V, edges)
        f = 1
        for i in range(V):
            for j in range(i, V):
                m = g.adj[i][j]
                f *= factorial(m) * (2 ** m if i == j else 1)
        self.aut = na * f
        self.gaut = g.automorphisms() * f  # cross-check with gaugraph


# -- decoration ---------------------------------------------------------------------------------------------

def piece_valence_multisets(types, sources, order, maxpoints=12):
    """The valence lists (internal + sources) that can carry a connected graph of this order."""
    classes = sorted(set((t.valence, t.order) for t in types if t.order <= order))
    srcval = [t.valence for _, t in sources]
    out = set()

    def rec(i, left, chosen):
        if left == 0:
            vals = [v for v, _ in chosen] + srcval
            if not vals or sum(vals) % 2:
                return
            if sum(vals) // 2 < len(vals) - 1 or len(vals) > maxpoints:
                return
            out.add(tuple(sorted(vals, reverse=True)))
            return
        if i == len(classes):
            return
        v, o = classes[i]
        k = 0
        while k * o <= left:
            rec(i + 1, left - k * o, chosen + [(v, o)] * k)
            k += 1

    rec(0, order, [])
    return sorted(out)


def decorate(topo, R, types_by_val, sources, order, bilocal, acc, stats):
    """Accumulate into acc[(encoding, sub)] the weights (polynomials) of every labelled decoration of topo."""
    need = {}
    for name, _ in sources:
        need[name] = need.get(name, 0) + 1
    srcfact = 1
    for c in need.values():
        srcfact *= factorial(c)
    V = topo.V
    # vertex order: BFS from the vertex of largest valence, so that lines are checked early
    start = max(range(V), key=lambda v: topo.valence[v])
    seen = [start]
    nbrs = [set() for _ in range(V)]
    for i, j in topo.lines:
        nbrs[i].add(j)
        nbrs[j].add(i)
    k = 0
    while k < len(seen):
        for w in sorted(nbrs[seen[k]]):
            if w not in seen:
                seen.append(w)
        k += 1
    vorder = seen
    opts = []
    for v in vorder:
        o = []
        for t in types_by_val.get(topo.valence[v], []):
            if t.source and t.name not in need:
                continue
            if t.order > order:
                continue
            for arr, cnt in t.arrangements():
                o.append((t, arr, cnt))
        opts.append(o)
    nhe = 2 * len(topo.lines)
    colour = [None] * nhe
    assign = [None] * V
    srccount = dict((s, 0) for s in need)

    def leaf():
        on = [None] * nhe
        offset = [0] * V
        labels, attrs = [], []
        poly = {(): Fraction(srcfact, topo.aut)}
        ti = True
        for v in range(V):
            t, arr, cnt = assign[v]
            offset[v] = len(labels)
            labels += list(arr[2])
            attrs += list(arr[3])
            poly = pmul(poly, pscale(t.poly, cnt))
            ti = ti and t.ti
            for j, he in enumerate(topo.hes[v]):
                op = arr[4][j]
                if op is None:
                    continue
                on[he] = op if isinstance(op, tuple) else topo.hes[v][op]
        # O(N) strands of the indexed fields: open between two external indices, or closed
        visited = [False] * nhe
        nloops = 0
        for he in range(nhe):
            if colour[he] in R.indexed and isinstance(on[he], tuple) and not visited[he]:
                lab = on[he][1]
                cur = he
                while True:
                    m = cur ^ 1
                    visited[cur] = visited[m] = True
                    nx = on[m]
                    if isinstance(nx, tuple):
                        f = R.same if nx[1] == lab else R.different
                        if f == 0:
                            return
                        poly = pscale(poly, f)
                        break
                    cur = nx
        for he in range(nhe):
            if colour[he] in R.indexed and not visited[he]:
                cur = he
                while True:
                    m = cur ^ 1
                    visited[cur] = visited[m] = True
                    cur = on[m]
                    if cur == he:
                        break
                nloops += 1
        if nloops:
            poly = pmul(poly, ppow(R.closed, nloops))
        if not poly:
            return
        # the graph: points, lines, links
        edges = []
        pt = [0] * nhe
        for v in range(V):
            arr = assign[v][1]
            for j, he in enumerate(topo.hes[v]):
                pt[he] = offset[v] + arr[1][j]
            for a, b, c in arr[5]:
                edges.append((offset[v] + a, offset[v] + b, c))
        for e in range(len(topo.lines)):
            edges.append((pt[2 * e], pt[2 * e + 1], R.line[colour[2 * e]]))
        for a, b, c in bilocal:
            ps = [offset[v] for v in range(V) if assign[v][0].name == a] + \
                 [offset[v] for v in range(V) if assign[v][0].name == b]
            edges.append((ps[0], ps[1], c))
        g = ID.Graph(list(zip(labels, attrs)), edges, ['sub'] if ti else [])
        enc, _ = ID.canonical(g)
        padd_into(acc.setdefault((enc, ti), {}), poly)
        stats[0] += 1

    def rec(i, used):
        if i == V:
            if used == order and all(srccount[s] == need[s] for s in need):
                leaf()
            return
        v = vorder[i]
        for t, arr, cnt in opts[i]:
            if used + t.order > order:
                continue
            if t.source:
                if srccount[t.name] >= need[t.name]:
                    continue
            ok = True
            hes = topo.hes[v]
            for j, he in enumerate(hes):
                colour[he] = arr[0][j]
            for j, he in enumerate(hes):
                m = he ^ 1
                if assign[topo.he_vertex[m]] is not None or topo.he_vertex[m] == v:
                    if colour[m] != colour[he]:
                        ok = False
                        break
            if ok:
                assign[v] = (t, arr, cnt)
                if t.source:
                    srccount[t.name] += 1
                rec(i + 1, used + t.order)
                if t.source:
                    srccount[t.name] -= 1
                assign[v] = None
            for he in hes:
                colour[he] = None

    rec(0, 0)




class Lines:
    """what the decoration takes from the theory when no index is followed: the line of every field"""

    def __init__(self, rules):
        self.line = {f: d["line"] for f, d in rules["fields"].items()}
        self.indexed = set()
        self.closed, self.same, self.different = {}, Fraction(1), Fraction(1)
        sf = rules["symmetry_factor"]
        if sf["convention"] != "labelled-sources" or not sf["sources_distinguishable"]:
            raise ValueError("forge.py: the symmetry-factor convention %r is not implemented" % sf["convention"])


def selected(topo, selection, selfloops):
    """the selection of a function on a bare topology whose vertices of valence 1 are its sources"""
    src = {v for v in range(topo.V) if topo.valence[v] == 1}
    lines = [(i, j) for i, j in topo.lines if i not in src and j not in src]
    if not selfloops and any(i == j for i, j in lines):
        return False
    if selection == "connected":
        return True
    if selection != "1PI":
        raise ValueError("forge.py: selection %r" % selection)
    inner = [v for v in range(topo.V) if v not in src]

    def connected(ls):
        if not inner:
            return False
        adj = {v: set() for v in inner}
        for i, j in ls:
            adj[i].add(j)
            adj[j].add(i)
        seen, todo = {inner[0]}, [inner[0]]
        while todo:
            for w in adj[todo.pop()]:
                if w not in seen:
                    seen.add(w)
                    todo.append(w)
        return len(seen) == len(inner)
    return connected(lines) and all(connected(lines[:k] + lines[k + 1:]) for k in range(len(lines)))


def forge(rules, function, order):
    """{identifier: weight} of a function of the theory at an order, and the numbers of topologies kept and seen"""
    fn = rules["functions"][function]
    R = Lines(rules)
    types = build_types(rules)
    made, sources = {}, []
    for sid in fn["sources"]:
        if sid not in made:
            made[sid] = source_type(sid, sid, rules["sources"][sid], None)
        sources.append((sid, made[sid]))
    by_val = {}
    for t in types + list(made.values()):
        by_val.setdefault(t.valence, []).append(t)
    acc, stats, kept, seen = {}, [0], 0, 0
    for vals in piece_valence_multisets(types, sources, order, maxpoints=24):
        for s in topologies(vals):
            topo = Topo(s)
            seen += 1
            if any(topo.valence[v] == 1 and not any(t.source for t in by_val.get(1, [])) for v in range(topo.V)):
                continue
            if not selected(topo, fn.get("selection", "connected"), fn.get("selfloops", True)):
                continue
            kept += 1
            decorate(topo, R, by_val, sources, order, [], acc, stats)
    out = {}
    for (enc, ti), p in acc.items():
        if p:
            if list(p) != [()]:
                raise ValueError("forge.py: a weight that is not a number: %r" % p)
            k = ID.to_text(enc, [])
            out[k] = out.get(k, 0) + p[()]
    return out, kept, seen


def read_list(E, L):
    """[(Nickel index, S_G or None)] of the integrator's list"""
    out = []
    with open(os.path.join(LISTS, "gamma%d_L%d.txt" % (E, L))) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3 and "|" in p[1] and not line.startswith("#"):
                has = any(x.startswith("1VR=") for x in p)
                out.append((p[1], Fraction(p[2]).limit_denominator(10 ** 6) if has else None))
    return out


def check(lmax):
    rules = RU.load(PHI4)
    ok, n = True, 0
    for name, E, lo in (("Gamma4", 4, 1), ("Gamma2", 2, 2)):
        for L in range(lo, lmax + 1):
            if not os.path.exists(os.path.join(LISTS, "gamma%d_L%d.txt" % (E, L))):
                continue
            V = L - 1 + E // 2
            got, kept, seen = forge(rules, name, V)
            lst = {ID.identifier(ID.from_nickel(nk)): S for nk, S in read_list(E, L)}
            missing, extra = sorted(set(lst) - set(got)), sorted(set(got) - set(lst))
            bad = [k for k in lst if k in got and lst[k] is not None and got[k] != (-1) ** V * lst[k]]
            fine = not missing and not extra and not bad
            ok = ok and fine
            n += len(lst)
            print("%s at %d loops (%d vertices): %d topologies of %d selected, %d graphs; the list has %d: %s" % (
                name, L, V, kept, seen, len(got), len(lst),
                "the same graphs, the same weights" if fine else "DIFFERENT (missing %s, extra %s, weights %s)" % (
                    missing[:2], extra[:2], bad[:2])))
            sys.stdout.flush()
    print("%d graphs in all: %s" % (n, "every list regenerated" if ok else "DIFFERENCES"))
    return ok


def main(argv):
    if argv and argv[0] == "check":
        return 0 if check(int(argv[1]) if len(argv) > 1 else 4) else 1
    if len(argv) != 3:
        sys.stderr.write(__doc__)
        return 2
    out, kept, seen = forge(RU.load(argv[0]), argv[1], int(argv[2]))
    for k in sorted(out):
        print("%s\t%s" % (k, out[k]))
    sys.stderr.write("%d graphs from %d topologies of %d\n" % (len(out), kept, seen))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

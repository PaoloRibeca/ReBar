#!/usr/bin/env python3
# gen.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The expansion around the O(N) instanton to relative order t^2 (three loops) by automatic Wick contraction: the
# vertices of the action, the counterterms and the Jacobian, the connected pieces of the free energy and of the one-
# to four-point functions of the sources, as lists of terms (a coefficient polynomial times an integral of propagators
# and background weights). Its helpers are those of gen3.py, which extends it to O(t^3); at O(t^2) the two agree term
# by term.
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
"""gen.py -- the expansion around the O(N) instanton to relative order t^2 (three loops), by automatic Wick
contraction, as a list of terms (graphs with background functions) for any dimension d.

Conventions (the normalisation of Malatesta, Parisi and Rizzo; t, eps, eta, xi are the Letter's s, sqrt(s), ell,
tau): S = int (1/2)(d phi)^2 + (1/2)(1 + dm2) phi.phi + (g/4)(phi.phi)^2, g = -t, t = eps^2, dm2 = c1 g + c2 g^2
+ c3 g^3; phi = (Phi/eps + eta) n + sum_a xi_a e_a,
-Lap Phi + Phi - Phi^3 = 0.  The weight is exp(-A/t + c1 I2/2) times the Gaussian measure of eta (propagator L)
and xi_a (propagator L_T delta_ab), times exp(V) with V the sum of the vertices below (all of -S_eff beyond the
quadratic part):
  action        eps Phi eta rho, (eps^2/4) rho^2,  rho = eta^2 + xi.xi
  counterterm   eps c1 Phi eta - eps^3 c2 Phi eta,  (eps^2/2) c1 rho - (eps^4/2) c2 rho,  constants -t c2 I2/2,
                +t^2 c3 I2/2
  Jacobian      ln|det J| to O(eps^4), in the functionals B_mn = -int d_m d_n Phi eta, q = int Phi eta,
                c_ma = int d_m Phi xi_a, v_a = int Phi xi_a (the last only in a Gaussian rotation gauge, where
                the Faddeev-Popov factor is kappa^(N-1) |v|^(N-2) v_N det(A/eps + B - c M c^T),
                M_ab = (v_N^2 delta_ab + v_a v_b)/(v_N |v|^2), v_N = I2/eps + q; in the delta rotation gauge
                v_a = 0 and M = 1/v_N; exact in d <= 1 for the Gaussian rotation gauge, any d for the delta one).
Any translation gauge: L = L_perp + s_t sum |chi><chi|; any rotation gauge: L_T = G_T^perp + s_r |Phi><Phi|.
Sources at zero momentum: Psi = (I1/eps + int eta) n + sum_a (int xi_a) e_a; for d/dp^2 the bilocal
int int (x-y)^2 phi(x) phi(y).  Graphs made only of translation-invariant vertices (rho^2, the rho counterterms,
the weight-1 sources) carry the subtraction of the perturbative normalisation Z_pert(h): their integrand is
prod(propagators) - prod(G0), G0 = (-Lap + 1)^-1 (flag "subG0").

Quantities (connected parts; the composition into w^(1), w^(2) is compose.py):
  X    vacuum, eps^2 X1 + eps^4 X2 (connected, with the constants; ln of the relative correction of Im ln Z/V)
  T    <int eta> = eps T1 + eps^3 T3                    S    <int x^2 eta> = eps S1 + eps^3 S3
  K00  <int eta int eta>_c = F2 + eps^2 F2_1             KTT  <int xi_1 int xi_1>_c = F2T + eps^2 F2T_1
  Q    int int (x-y)^2 <eta eta>_c = Q2 + eps^2 Q2_1     QT   the same for xi_1: Q2T + eps^2 Q2T_1
  K000 <int eta int eta int eta>_c = eps K3              K0TT <int eta int xi_1 int xi_1>_c = eps K3T
"""
import itertools
import sys
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
from poly import Poly, N, c1, c2, c3, iA, iI2  # noqa: E402

INDEXED = {"ddPhi": 2, "dPhi": 1, "xPhi": 1, "xxdPhi": 2}   # factors with spatial index slots (all symmetric)


# ------------------------------------------------------------------------------------------------------ vertices
class Vtx:
    """a vertex: name, order in eps, coefficient (Poly), points (lists of factors), legs (field, point, olab),
    ti (translation invariant), r2 (pairs of points joined by the weight (x-y)^2)"""

    def __init__(self, name, order, coeff, points, legs, ti=False, r2=()):
        self.name, self.order, self.coeff = name, order, Poly(coeff)
        self.points, self.legs, self.ti, self.r2 = points, legs, ti, tuple(r2)


def local(name, order, coeff, weight, fields, ti=False):
    """a local vertex: all legs at one point; fields: 'e' or ('x', olab)"""
    legs = []
    for f in fields:
        legs.append(("e", 0, None) if f == "e" else ("x", 0, f[1]))
    return Vtx(name, order, coeff, [list(weight)], legs, ti)


def atom(kind, *lab):
    """a Jacobian functional: (point factors, field, olab, sign)"""
    if kind == "B":
        m, n = lab
        f = ("LapPhi",) if m == n else ("ddPhi", m, n)
        return ([f], "e", None, -1)
    if kind == "q":
        return ([("Phi",)], "e", None, 1)
    if kind == "c":
        m, a = lab
        return ([("dPhi", m)], "x", a, 1)
    if kind == "v":
        (a,) = lab
        return ([("Phi",)], "x", a, 1)
    raise ValueError(kind)


def functional(name, order, coeff, atoms):
    pts, legs, sgn = [], [], 1
    for i, (fs, fld, olab, s) in enumerate(atoms):
        pts.append(list(fs))
        legs.append((fld, i, olab))
        sgn *= s
    return Vtx(name, order, Poly(coeff) * sgn, pts, legs)


def jacobian():
    """the monomials of ln|det J| (generic: the v_a terms vanish identically in the delta rotation gauge)"""
    B = lambda m, n: atom("B", m, n)                                      # noqa: E731
    q = atom("q")
    c = lambda m, a: atom("c", m, a)                                      # noqa: E731
    v = lambda a: atom("v", a)                                            # noqa: E731
    J = []
    # order 1
    J.append(("J1_trB", 1, iA, [B("m", "m")]))
    J.append(("J1_q", 1, (N - 1) * iI2, [q]))
    # order 2
    J.append(("J2_BB", 2, -Fr(1, 2) * iA ** 2, [B("m", "n"), B("n", "m")]))
    J.append(("J2_qq", 2, -Fr(1, 2) * (N - 1) * iI2 ** 2, [q, q]))
    J.append(("J2_cc", 2, -iA * iI2, [c("m", "a"), c("m", "a")]))
    J.append(("J2_vv", 2, Fr(1, 2) * (N - 2) * iI2 ** 2, [v("a"), v("a")]))
    # order 3
    J.append(("J3_BBB", 3, Fr(1, 3) * iA ** 3, [B("m", "n"), B("n", "r"), B("r", "m")]))
    J.append(("J3_Bcc", 3, iA ** 2 * iI2, [B("m", "n"), c("n", "a"), c("m", "a")]))
    J.append(("J3_qcc", 3, iA * iI2 ** 2, [q, c("m", "a"), c("m", "a")]))
    J.append(("J3_qqq", 3, Fr(1, 3) * (N - 1) * iI2 ** 3, [q, q, q]))
    J.append(("J3_qvv", 3, -(N - 2) * iI2 ** 3, [q, v("a"), v("a")]))
    # order 4
    J.append(("J4_BBBB", 4, -Fr(1, 4) * iA ** 4, [B("m", "n"), B("n", "r"), B("r", "s"), B("s", "m")]))
    J.append(("J4_BBcc", 4, -iA ** 3 * iI2, [B("m", "n"), B("n", "r"), c("r", "a"), c("m", "a")]))
    J.append(("J4_qBcc", 4, -iA ** 2 * iI2 ** 2, [q, B("m", "n"), c("n", "a"), c("m", "a")]))
    J.append(("J4_cccc", 4, -Fr(1, 2) * iA ** 2 * iI2 ** 2, [c("m", "a"), c("n", "a"), c("n", "b"), c("m", "b")]))
    J.append(("J4_qqcc", 4, -iA * iI2 ** 3, [q, q, c("m", "a"), c("m", "a")]))
    J.append(("J4_qqqq", 4, -Fr(1, 4) * (N - 1) * iI2 ** 4, [q, q, q, q]))
    J.append(("J4_qqvv", 4, Fr(3, 2) * (N - 2) * iI2 ** 4, [q, q, v("a"), v("a")]))
    J.append(("J4_vvvv", 4, -Fr(1, 4) * (N - 2) * iI2 ** 4, [v("a"), v("a"), v("b"), v("b")]))
    J.append(("J4_cvcv", 4, -iA * iI2 ** 3, [c("m", "a"), v("a"), c("m", "b"), v("b")]))
    J.append(("J4_vvcc", 4, iA * iI2 ** 3, [v("a"), v("a"), c("m", "b"), c("m", "b")]))
    return [functional(n, o, k, a) for n, o, k, a in J]


def vertices(maxorder=4):
    P = [("Phi",)]
    V = [local("V3a", 1, 1, P, "eee"),
         local("V3b", 1, 1, P, ["e", ("x", "a"), ("x", "a")]),
         local("V4a", 2, Fr(1, 4), [], "eeee", ti=True),
         local("V4b", 2, Fr(1, 2), [], ["e", "e", ("x", "a"), ("x", "a")], ti=True),
         local("V4c", 2, Fr(1, 4), [], [("x", "a"), ("x", "a"), ("x", "b"), ("x", "b")], ti=True),
         local("C1a", 2, c1 * Fr(1, 2), [], "ee", ti=True),
         local("C1b", 2, c1 * Fr(1, 2), [], [("x", "a"), ("x", "a")], ti=True),
         local("C2a", 4, -c2 * Fr(1, 2), [], "ee", ti=True),
         local("C2b", 4, -c2 * Fr(1, 2), [], [("x", "a"), ("x", "a")], ti=True),
         local("L1", 1, c1, P, "e"),
         local("L3", 3, -c2, P, "e")]
    V += jacobian()
    return [v for v in V if v.order <= maxorder]


def constants():
    """the field-independent terms of the weight beyond -A/t + c1 I2/2: {order in eps: Poly}"""
    from poly import I2
    return {2: -c2 * I2 * Fr(1, 2), 4: c3 * I2 * Fr(1, 2)}


SOURCES = {
    "Se": Vtx("Se", 0, 1, [[]], [("e", 0, None)], ti=True),
    "Sx": Vtx("Sx", 0, 1, [[]], [("x", 0, "FIX")], ti=True),
    "Sx2": Vtx("Sx2", 0, 1, [[("x2",)]], [("e", 0, None)]),
}

QUANTITIES = {                      # name: (sources, orders, pairs of sources joined by the weight (x-y)^2)
    "X": ((), (2, 4), ()),
    "T": (("Se",), (1, 3), ()),
    "S": (("Sx2",), (1, 3), ()),
    "K00": (("Se", "Se"), (0, 2), ()),
    "KTT": (("Sx", "Sx"), (0, 2), ()),
    "Q": (("Se", "Se"), (0, 2), ((0, 1),)),
    "QT": (("Sx", "Sx"), (0, 2), ((0, 1),)),
    "K000": (("Se", "Se", "Se"), (1,), ()),
    "K0TT": (("Se", "Sx", "Sx"), (1,), ()),
}


# ------------------------------------------------------------------------------------------------ canonical forms
def _chains(points):
    """the spatial-index chains of a term: list of (kind 'P'|'C', [(point, factor index), ...]); every label is
    contracted exactly twice; one-slot factors end the open chains (P), two-slot ones form their inner links or
    closed cycles (C)"""
    owner = {}
    for p, fs in enumerate(points):
        for k, f in enumerate(fs):
            if f[0] in INDEXED:
                for lab in f[1:]:
                    owner.setdefault(lab, []).append((p, k))
    for lab, o in owner.items():
        assert len(o) == 2, "index %s not contracted exactly twice" % (lab,)
    used = set()
    out = []
    occ = [(p, k) for p, fs in enumerate(points) for k, f in enumerate(fs) if f[0] in INDEXED]

    def free(pk):
        p, k = pk
        return [x for x in points[p][k][1:] if x not in used]

    def walk(start, lab, cyclic):
        seq = [start]
        cur = start
        while True:
            used.add(lab)
            a, b = owner[lab]
            nxt = b if a == cur else a
            if a == b:                                  # a two-slot factor contracted with itself
                return seq
            if cyclic and nxt == start:
                return seq
            seq.append(nxt)
            rest = free(nxt)
            if not rest:
                return seq
            cur, lab = nxt, rest[0]

    for pk in occ:
        f = points[pk[0]][pk[1]]
        if INDEXED[f[0]] == 1 and f[1] not in used:
            out.append(("P", walk(pk, f[1], False)))
    for pk in occ:
        labs = free(pk)
        if labs:
            out.append(("C", walk(pk, labs[0], True)))
    return out


def _chain_desc(kind, seq, perm, points):
    s = tuple((perm[p], points[p][k][0]) for p, k in seq)
    if kind == "P":
        return ("P", min(s, s[::-1]))
    n = len(s)
    cands = []
    for r in range(n):
        rot = s[r:] + s[:r]
        cands.append(rot)
        cands.append(rot[::-1])
    return ("C", min(cands))


def canon(points, edges, r2):
    """canonical form of a term: points (factor lists), edges [(i, j, type)], r2 [(i, j)].
    Returns (key, perm) with key hashable and label-free, perm: old point -> new point."""
    n = len(points)
    chains = _chains(points)
    desc = [tuple(sorted(f[0] for f in fs)) for fs in points]
    # invariants for the permutation search
    inv = []
    for p in range(n):
        inc = sorted((t, 1 if i == j else 0) for i, j, t in edges if p in (i, j))
        rr = sum(1 for i, j in r2 if p in (i, j))
        inv.append((desc[p], tuple(inc), rr))
    order = sorted(range(n), key=lambda p: inv[p])
    groups = []
    for p in order:
        if groups and inv[groups[-1][0]] == inv[p]:
            groups[-1].append(p)
        else:
            groups.append([p])
    best = None
    bestperm = None
    for combo in itertools.product(*[itertools.permutations(g) for g in groups]):
        seq = [p for g in combo for p in g]
        perm = [0] * n
        for newi, p in enumerate(seq):
            perm[p] = newi
        e = tuple(sorted((min(perm[i], perm[j]), max(perm[i], perm[j]), t) for i, j, t in edges))
        rr = tuple(sorted((min(perm[i], perm[j]), max(perm[i], perm[j])) for i, j in r2))
        ch = tuple(sorted(_chain_desc(k, s, perm, points) for k, s in chains))
        key = (tuple(desc[p] for p in seq), e, rr, ch)
        if best is None or key < best:
            best, bestperm = key, perm
    return best, bestperm


def components(key):
    """the connected components of a canonical term (points joined by edges, r2 or index chains)"""
    desc, edges, r2, chains = key
    n = len(desc)
    par = list(range(n))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for i, j, t in edges:
        par[f(i)] = f(j)
    for i, j in r2:
        par[f(i)] = f(j)
    comp = {}
    for p in range(n):
        comp.setdefault(f(p), []).append(p)
    roots = list(comp)
    # index chains spanning several components are kept as links between them (indices of the components)
    links = []
    for kind, s in chains:
        cs = sorted(set(roots.index(f(p)) for p, _ in s))
        if len(cs) > 1:
            links.append(cs)
    return list(comp.values()), links


# ------------------------------------------------------------------------------------------------ Wick contraction
def matchings(legs):
    """all perfect matchings of a list of leg ids"""
    if not legs:
        yield []
        return
    a = legs[0]
    for i in range(1, len(legs)):
        b = legs[i]
        rest = legs[1:i] + legs[i + 1:]
        for m in matchings(rest):
            yield [(a, b)] + m


def multisets(verts, order):
    """multisets (as tuples of vertex indices, nondecreasing) of total eps order = order"""
    out = []

    def rec(start, left, cur):
        if left == 0:
            out.append(tuple(cur))
            return
        for i in range(start, len(verts)):
            o = verts[i].order
            if 0 < o <= left:
                cur.append(i)
                rec(i, left - o, cur)
                cur.pop()
    rec(0, order, [])
    return out


class Term:
    __slots__ = ("key", "coeff", "subG0", "origin", "id")

    def __init__(self, key, coeff, subG0):
        self.key, self.coeff, self.subG0, self.origin = key, coeff, subG0, set()
        self.id = None                      # the neutral identifier, set when a list is read back (termio.py)


def generate(sources, order, verts=None, stats=None, srcr2=()):
    """{(canonical key, subG0): Term} for the connected graphs with the given sources and total order; srcr2:
    pairs of sources (one point each) joined by the weight (x-y)^2, which does not count for connectedness"""
    verts = verts if verts is not None else vertices()
    out = {}
    cache = {}
    for ms in multisets(verts, order) if order > 0 else [()]:
        insts = [SOURCES[s] for s in sources] + [verts[i] for i in ms]
        ne = sum(1 for v in insts for l in v.legs if l[0] == "e")
        nx = sum(1 for v in insts for l in v.legs if l[0] == "x")
        if ne % 2 or nx % 2:
            continue
        mult = {}
        for i in ms:
            mult[i] = mult.get(i, 0) + 1
        coef = Poly(1)
        for v in insts:
            coef = coef * v.coeff
        for m in mult.values():
            for k in range(2, m + 1):
                coef = coef * Fr(1, k)
        # global points and legs
        points, legs, r2, olab_pairs = [], [], [], []
        for vi, v in enumerate(insts):
            base = len(points)
            for fs in v.points:
                points.append([tuple([f[0]] + [(vi, x) for x in f[1:]]) for f in fs])
            for i, j in v.r2:
                r2.append((base + i, base + j))
            first = len(legs)
            for fld, p, ol in v.legs:
                legs.append((fld, base + p, vi, None if ol is None else ("FIX" if ol == "FIX" else (vi, ol))))
        for i, j in srcr2:
            r2.append((i, j))                           # the sources come first, one point each
        el = [i for i, l in enumerate(legs) if l[0] == "e"]
        xl = [i for i, l in enumerate(legs) if l[0] == "x"]
        ti = all(v.ti for v in insts)
        nv = len(insts)
        # O(N-1) partner within the vertex
        opart = {}
        byl = {}
        for i in xl:
            ol = legs[i][3]
            if ol == "FIX":
                opart[i] = "FIX"
            else:
                byl.setdefault(ol, []).append(i)
        for ol, ls in byl.items():
            assert len(ls) == 2
            opart[ls[0]], opart[ls[1]] = ls[1], ls[0]
        xms = list(matchings(xl))
        for em in matchings(el):
            for xm in xms:
                # connectivity over vertex instances
                par = list(range(nv))

                def f(x):
                    while par[x] != x:
                        par[x] = par[par[x]]
                        x = par[x]
                    return x
                for a, b in em + xm:
                    par[f(legs[a][2])] = f(legs[b][2])
                root = f(0)
                if any(f(i) != root for i in range(nv)):
                    continue
                # O(N-1) loops
                prop = {}
                for a, b in xm:
                    prop[a], prop[b] = b, a
                seen = set()
                loops = 0
                okfix = True
                for i in xl:
                    if i in seen:
                        continue
                    # walk: alternate propagator and vertex pairing
                    cur, closed = i, True
                    # find an end if any (FIX)
                    path = []
                    x = i
                    while True:
                        path.append(x)
                        seen.add(x)
                        y = prop[x]
                        path.append(y)
                        seen.add(y)
                        z = opart[y]
                        if z == "FIX":
                            closed = False
                            break
                        if z == i:
                            break
                        x = z
                    if not closed:
                        # walk the other way from i
                        z = opart[i]
                        while z != "FIX":
                            seen.add(z)
                            y = prop[z]
                            seen.add(y)
                            z = opart[y]
                    if closed:
                        loops += 1
                ofac = (N - 1) ** loops
                edges = [(legs[a][1], legs[b][1], "L") for a, b in em] + \
                        [(legs[a][1], legs[b][1], "LT") for a, b in xm]
                raw = (tuple(tuple(fs) for fs in points), tuple(sorted((min(i, j), max(i, j), t) for i, j, t in edges)),
                       tuple(r2))
                if raw in cache:
                    key = cache[raw]
                else:
                    key, _ = canon(points, edges, r2)
                    cache[raw] = key
                k = (key, ti)
                if k not in out:
                    out[k] = Term(key, Poly(0), ti)
                out[k].coeff = out[k].coeff + coef * ofac
                out[k].origin.add(tuple(insts[i].name for i in range(nv)))
                if stats is not None:
                    stats["matchings"] = stats.get("matchings", 0) + 1
    return {k: t for k, t in out.items() if not t.coeff.iszero()}


def generate_all(maxorder=4, verbose=False):
    """{quantity: {order: [Term]}}"""
    verts = vertices(maxorder)
    res = {}
    for q, (src, orders, r2) in QUANTITIES.items():
        res[q] = {}
        for o in orders:
            st = {}
            T = generate(src, o, verts, st, r2)
            res[q][o] = list(T.values())
            if verbose:
                sys.stderr.write("%s order %d: %d terms (%d matchings)\n" % (q, o, len(T), st.get("matchings", 0)))
    return res


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = generate_all(verbose=True)
    sys.stderr.write("%.1f s\n" % (time.time() - t0))

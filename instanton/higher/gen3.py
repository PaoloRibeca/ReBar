#!/usr/bin/env python3
# gen3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The expansion around the O(N) instanton to relative order t^3 (four loops): gen.py extended with the order-five and
# order-six vertices (c3, c4), the Jacobian of the collective coordinates to any order in the delta rotation gauge
# (and, in d = 0 only, the Gaussian one), the contractions of the transverse fields aggregated by edge set and index
# loops, and the canonical forms of the labelled graphs by individualisation-refinement.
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
"""gen3.py -- gen.py extended to relative order t^3 (four loops around the instanton).

Same conventions and term format as gen.py (whose helpers are imported unchanged); what is new:
  vertices     up to eps^6: L5 = +c3 eps^5 int Phi eta, C3a/C3b = +(c3/2) eps^6 rho, the constant -c4 I2/2 at t^3;
               ln|det J| generated to any order from (N-1) ln(1 + eps q/I2) + ln det(1 + M),
               M = eps B/A - (eps^2/(A I2)) cc^T/(1 + eps q/I2) (delta rotation gauge, any d), and, only with
               rotgauss=True and only valid in d = 0 (no translations), + ((N-2)/2) ln(1 + s/(1+w)^2),
               w = eps q/I2, s = eps^2 v.v/I2^2 (the Gaussian rotation gauge, |v|^(N-2) v_N);
  quantities   X to eps^6 (X3), T, S to eps^5 (T5, S5), K00, KTT, Q, QT to eps^4 (F2_2, F2T_2, Q2_2, Q2T_2),
               K000, K0TT to eps^3 (K3_1, K3T_1), the tree four-point functions K0000, K00TT, KTTTT (K4, K4T, K4TT);
  enumeration  the eta lines are generated as labelled multigraphs over the points with the Wick multiplicity
               prod k_p!/(prod m_pq! prod m_pp! 2^m_pp) instead of one perfect matching at a time (the xi lines,
               which carry the O(N-1) index loops, are still matched leg by leg);
  canon        individualisation-refinement (colour refinement of the points by their factors and neighbours,
               then a search over the remaining ties) instead of all permutations within invariant classes; the
               key is the minimum over the leaves of the search, in the same format as gen.canon.
"""
import itertools
import sys
import time
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
from gen import Vtx, local, atom, functional, _chains, _chain_desc, components, matchings, multisets, Term, \
    SOURCES, INDEXED  # noqa: E402,F401
from poly import Poly, N, c1, c2, c3, c4, iA, iI2  # noqa: E402

SOURCES = dict(SOURCES)

QUANTITIES = {                      # name: (sources, orders, pairs of sources joined by the weight (x-y)^2)
    "X": ((), (2, 4, 6), ()),
    "T": (("Se",), (1, 3, 5), ()),
    "S": (("Sx2",), (1, 3, 5), ()),
    "K00": (("Se", "Se"), (0, 2, 4), ()),
    "KTT": (("Sx", "Sx"), (0, 2, 4), ()),
    "Q": (("Se", "Se"), (0, 2, 4), ((0, 1),)),
    "QT": (("Sx", "Sx"), (0, 2, 4), ((0, 1),)),
    "K000": (("Se", "Se", "Se"), (1, 3), ()),
    "K0TT": (("Se", "Sx", "Sx"), (1, 3), ()),
    "K0000": (("Se", "Se", "Se", "Se"), (2,), ()),
    "K00TT": (("Se", "Se", "Sx", "Sx"), (2,), ()),
    "KTTTT": (("Sx", "Sx", "Sx", "Sx"), (2,), ()),
}

PIECES = {("X", 2): "X1", ("X", 4): "X2", ("X", 6): "X3", ("T", 1): "T1", ("T", 3): "T3", ("T", 5): "T5",
          ("S", 1): "S1", ("S", 3): "S3", ("S", 5): "S5", ("K00", 0): "F2", ("K00", 2): "F2_1",
          ("K00", 4): "F2_2", ("KTT", 0): "F2T", ("KTT", 2): "F2T_1", ("KTT", 4): "F2T_2", ("Q", 0): "Q2",
          ("Q", 2): "Q2_1", ("Q", 4): "Q2_2", ("QT", 0): "Q2T", ("QT", 2): "Q2T_1", ("QT", 4): "Q2T_2",
          ("K000", 1): "K3", ("K000", 3): "K3_1", ("K0TT", 1): "K3T", ("K0TT", 3): "K3T_1", ("K0000", 2): "K4",
          ("K00TT", 2): "K4T", ("KTTTT", 2): "K4TT"}


# ------------------------------------------------------------------------------------------------- the Jacobian
def _canon_word(w):
    """a trace of a word in the symmetric matrices B, C: invariant under rotations and reversal"""
    n = len(w)
    c = []
    for r in range(n):
        x = w[r:] + w[:r]
        c.append(x)
        c.append(x[::-1])
    return min(c)


def jacobian_terms(maxorder):
    """[(name, order, coeff Poly, atoms)] of ln|det J| - ln[(A/eps)^d (I2/eps)^(N-1)], delta rotation gauge"""
    # M as a list of (order, coeff, qpow, word)
    M = [(1, iA, 0, ("B",))]
    for j in range(0, maxorder):
        if 2 + j <= maxorder:
            M.append((2 + j, -iA * iI2 * iI2 ** j * (-1) ** j, j, ("C",)))
    acc = {}                                            # (order, qpow, canonical word) -> coeff
    for k in range(1, maxorder + 1):
        pref = Fr((-1) ** (k + 1), k)
        for seq in itertools.product(M, repeat=k):
            o = sum(s[0] for s in seq)
            if o > maxorder:
                continue
            coef = Poly(pref)
            for s in seq:
                coef = coef * s[1]
            qp = sum(s[2] for s in seq)
            w = _canon_word(tuple(x for s in seq for x in s[3]))
            key = (o, qp, w)
            acc[key] = acc.get(key, Poly(0)) + coef
    for k in range(1, maxorder + 1):                    # (N-1) ln(1 + eps q/I2)
        key = (k, k, ())
        acc[key] = acc.get(key, Poly(0)) + (N - 1) * Fr((-1) ** (k + 1), k) * iI2 ** k
    out = []
    for (o, qp, w), coef in sorted(acc.items()):
        if coef.iszero():
            continue
        atoms = [atom("q")] * qp
        n = len(w)
        idx = ["m%d" % i for i in range(n)]
        for j, L in enumerate(w):
            a, b = idx[j], idx[(j + 1) % n]
            if L == "B":
                atoms.append(atom("B", a, b))
            else:
                atoms.append(atom("c", a, "a%d" % j))
                atoms.append(atom("c", b, "a%d" % j))
        name = "J%d_%s%s" % (o, "".join(w), "q%d" % qp if qp else "")
        out.append((name, o, coef, atoms))
    return out


def rotgauss_terms(maxorder):
    """((N-2)/2) ln(1 + s/(1+w)^2): the v terms of the Gaussian rotation gauge, d = 0 only (no c, B)"""
    out = []
    for a in range(1, maxorder // 2 + 1):
        for b in range(0, maxorder - 2 * a + 1):
            bc = Fr(1)
            for i in range(b):
                bc = bc * (-2 * a - i) / (i + 1)
            coef = (N - 2) * Fr(1, 2) * Fr((-1) ** (a + 1), a) * bc * iI2 ** (2 * a + b)
            atoms = [atom("q")] * b
            for i in range(a):
                atoms += [atom("v", "b%d" % i), atom("v", "b%d" % i)]
            out.append(("R%d_v%dq%d" % (2 * a + b, a, b), 2 * a + b, coef, atoms))
    return out


def vertices(maxorder=6, rotgauss=False):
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
         local("C3a", 6, c3 * Fr(1, 2), [], "ee", ti=True),
         local("C3b", 6, c3 * Fr(1, 2), [], [("x", "a"), ("x", "a")], ti=True),
         local("L1", 1, c1, P, "e"),
         local("L3", 3, -c2, P, "e"),
         local("L5", 5, c3, P, "e")]
    V += [functional(n, o, k, a) for n, o, k, a in jacobian_terms(maxorder)]
    if rotgauss:
        V += [functional(n, o, k, a) for n, o, k, a in rotgauss_terms(maxorder)]
    return [v for v in V if v.order <= maxorder]


def constants():
    from poly import I2
    return {2: -c2 * I2 * Fr(1, 2), 4: c3 * I2 * Fr(1, 2), 6: -c4 * I2 * Fr(1, 2)}


# ------------------------------------------------------------------------------------------------ canonical forms
def canon(points, edges, r2):
    """canonical form (same format as gen.canon) by individualisation-refinement"""
    n = len(points)
    chains = _chains(points)
    desc = [tuple(sorted(f[0] for f in fs)) for fs in points]
    nb = [[] for _ in range(n)]
    for i, j, t in edges:
        if i == j:
            nb[i].append((t, -1))
        else:
            nb[i].append((t, j))
            nb[j].append((t, i))
    for i, j in r2:
        nb[i].append(("r2", j))
        nb[j].append(("r2", i))
    # chain neighbours (spatial index links between points)
    for kind, seq in chains:
        ps = [p for p, _ in seq]
        for a in range(len(ps)):
            b = (a + 1) % len(ps)
            if kind == "P" and b == 0:
                continue
            if ps[a] != ps[b]:
                nb[ps[a]].append(("ch", ps[b]))
                nb[ps[b]].append(("ch", ps[a]))
    init = [(desc[p], tuple(sorted(t for t, q in nb[p] if q == -1))) for p in range(n)]

    def refine(cells):
        """cells: ordered list of lists; split until equitable"""
        while True:
            col = [0] * n
            for ci, c in enumerate(cells):
                for p in c:
                    col[p] = ci
            new = []
            changed = False
            for c in cells:
                if len(c) == 1:
                    new.append(c)
                    continue
                sig = {}
                for p in c:
                    s = tuple(sorted((t, col[q]) for t, q in nb[p] if q != -1))
                    sig.setdefault(s, []).append(p)
                if len(sig) > 1:
                    changed = True
                    for s in sorted(sig):
                        new.append(sig[s])
                else:
                    new.append(c)
            cells = new
            if not changed:
                return cells

    groups = {}
    for p in range(n):
        groups.setdefault(init[p], []).append(p)
    cells = refine([groups[k] for k in sorted(groups)])
    best = [None, None]

    def leaf(cells):
        seq = [c[0] for c in cells]
        perm = [0] * n
        for newi, p in enumerate(seq):
            perm[p] = newi
        e = tuple(sorted((min(perm[i], perm[j]), max(perm[i], perm[j]), t) for i, j, t in edges))
        rr = tuple(sorted((min(perm[i], perm[j]), max(perm[i], perm[j])) for i, j in r2))
        ch = tuple(sorted(_chain_desc(k, s, perm, points) for k, s in chains))
        key = (tuple(desc[p] for p in seq), e, rr, ch)
        if best[0] is None or key < best[0]:
            best[0], best[1] = key, perm

    def search(cells):
        for ci, c in enumerate(cells):
            if len(c) > 1:
                for p in c:
                    rest = [q for q in c if q != p]
                    search(refine(cells[:ci] + [[p], rest] + cells[ci + 1:]))
                return
        leaf(cells)

    search(cells)
    return best[0], best[1]


# ------------------------------------------------------------------------------------------------ Wick contraction
def multigraphs(deg):
    """labelled multigraphs (with self-loops) on points with the given degrees: yields (edge list, Wick weight)
    with weight prod deg_p! / (prod_{p<q} m_pq! prod_p m_pp! 2^m_pp)"""
    n = len(deg)
    fact = [1]
    for i in range(1, 40):
        fact.append(fact[-1] * i)
    num = 1
    for d in deg:
        num *= fact[d]
    rem = list(deg)

    def rec(p, edges, den):
        while p < n and rem[p] == 0:
            p += 1
        if p == n:
            yield list(edges), Fr(num, den)
            return
        r = rem[p]
        for s in range(r // 2, -1, -1):              # self-loops at p
            left = r - 2 * s
            rem[p] = 0
            # distribute 'left' over later points
            for dist in _distribute(left, p + 1):
                ok = True
                for q, m in dist:
                    if rem[q] < m:
                        ok = False
                        break
                if not ok:
                    continue
                for q, m in dist:
                    rem[q] -= m
                ne = edges + [(p, p)] * s + [e for q, m in dist for e in [(p, q)] * m]
                dd = den * fact[s] * (2 ** s)
                for q, m in dist:
                    dd *= fact[m]
                for x in rec(p + 1, ne, dd):
                    yield x
                for q, m in dist:
                    rem[q] += m
            rem[p] = r

    def _distribute(k, start):
        """all ways to write k as sum of m_q over q >= start with m_q <= rem[q]"""
        qs = [q for q in range(start, n) if rem[q] > 0]
        out = []

        def r2(i, k, cur):
            if k == 0:
                out.append(list(cur))
                return
            if i == len(qs):
                return
            q = qs[i]
            for m in range(min(k, rem[q]), -1, -1):
                if m:
                    cur.append((q, m))
                r2(i + 1, k - m, cur)
                if m:
                    cur.pop()
        r2(0, k, [])
        return out

    for x in rec(0, [], 1):
        yield x


def generate(sources, order, verts, stats=None, srcr2=(), timing=None):
    """{(canonical key, subG0): Term} for the connected graphs with the given sources and total order"""
    out = {}
    for ms in multisets(verts, order) if order > 0 else [()]:
        t0 = time.time()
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
        points, legs, r2 = [], [], []
        pinst = []
        for vi, v in enumerate(insts):
            base = len(points)
            for fs in v.points:
                points.append([tuple([f[0]] + [(vi, x) for x in f[1:]]) for f in fs])
                pinst.append(vi)
            for i, j in v.r2:
                r2.append((base + i, base + j))
            for fld, p, ol in v.legs:
                legs.append((fld, base + p, vi, None if ol is None else ("FIX" if ol == "FIX" else (vi, ol))))
        for i, j in srcr2:
            r2.append((i, j))
        xl = [i for i, l in enumerate(legs) if l[0] == "x"]
        ti = all(v.ti for v in insts)
        nv = len(insts)
        # eta legs per point
        edeg = {}
        for l in legs:
            if l[0] == "e":
                edeg[l[1]] = edeg.get(l[1], 0) + 1
        epts = sorted(edeg)
        egraphs = []
        for el, w in multigraphs([edeg[p] for p in epts]):
            egraphs.append(([(epts[a], epts[b]) for a, b in el], w))
        # O(N-1) partners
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
        xagg = {}
        for xm in matchings(xl):
            prop = {}
            for a, b in xm:
                prop[a], prop[b] = b, a
            seen = set()
            loops = 0
            for i in xl:
                if i in seen:
                    continue
                closed = True
                x = i
                while True:
                    seen.add(x)
                    y = prop[x]
                    seen.add(y)
                    z = opart[y]
                    if z == "FIX":
                        closed = False
                        break
                    if z == i:
                        break
                    x = z
                if not closed:
                    z = opart[i]
                    while z != "FIX":
                        seen.add(z)
                        y = prop[z]
                        seen.add(y)
                        z = opart[y]
                if closed:
                    loops += 1
            xe = tuple(sorted((min(legs[a][1], legs[b][1]), max(legs[a][1], legs[b][1])) for a, b in xm))
            xagg[(xe, loops)] = xagg.get((xe, loops), 0) + 1
        xdata = list(xagg.items())
        cache = {}
        acc = {}
        nmatch = 0
        for ee, w in egraphs:
            for (xe, loops), xc in xdata:
                par = list(range(nv))

                def f(x):
                    while par[x] != x:
                        par[x] = par[par[x]]
                        x = par[x]
                    return x
                for a, b in ee:
                    par[f(pinst[a])] = f(pinst[b])
                for a, b in xe:
                    par[f(pinst[a])] = f(pinst[b])
                root = f(0)
                if any(f(i) != root for i in range(nv)):
                    continue
                raw = tuple(sorted([(a, b, "L") for a, b in ee] + [(a, b, "LT") for a, b in xe]))
                if raw in cache:
                    key = cache[raw]
                else:
                    key, _ = canon(points, list(raw), r2)
                    cache[raw] = key
                kk = (key, loops)
                acc[kk] = acc.get(kk, 0) + w * xc
                nmatch += 1
        name = tuple(insts[i].name for i in range(nv))
        for (key, loops), wsum in acc.items():
            if wsum == 0:
                continue
            k = (key, ti)
            if k not in out:
                out[k] = Term(key, Poly(0), ti)
            out[k].coeff = out[k].coeff + coef * Fr(wsum) * (N - 1) ** loops
            out[k].origin.add(name)
        if stats is not None:
            stats["combos"] = stats.get("combos", 0) + nmatch
            stats["multisets"] = stats.get("multisets", 0) + 1
            stats["canon"] = stats.get("canon", 0) + len(cache)
        if timing is not None:
            dt = time.time() - t0
            nm = tuple(insts[i].name for i in range(len(sources), nv))
            timing.append((dt, nm, len(egraphs), len(xdata)))
    return {k: t for k, t in out.items() if not t.coeff.iszero()}


def generate_all(maxorder=6, verbose=False, quantities=None, rotgauss=False, orders=None, timing=None):
    """{quantity: {order: [Term]}}"""
    verts = vertices(maxorder, rotgauss)
    res = {}
    for q, (src, ords, r2) in QUANTITIES.items():
        if quantities is not None and q not in quantities:
            continue
        res[q] = {}
        for o in ords:
            if o > maxorder or (orders is not None and o not in orders.get(q, ords)):
                continue
            st = {}
            t0 = time.time()
            T = generate(src, o, verts, st, r2, timing)
            res[q][o] = list(T.values())
            if verbose:
                sys.stderr.write("%s order %d: %d terms (%d multisets, %d contractions, %d labelled graphs) %.1f s\n" % (
                    q, o, len(T), st.get("multisets", 0), st.get("combos", 0), st.get("canon", 0),
                    time.time() - t0))
                sys.stderr.flush()
    return res


if __name__ == "__main__":
    t0 = time.time()
    mo = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    r = generate_all(mo, verbose=True)
    sys.stderr.write("%.1f s\n" % (time.time() - t0))

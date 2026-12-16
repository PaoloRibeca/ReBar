#!/usr/bin/env python3
# regroup3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The renormalised regrouping of the reduced term lists to O(t^3): the coincident propagators, sunsets and melons
# written through their finite remainders (H = L - G0, Y, R, W) and the formal constants G0(0), K(0), whose
# coefficients must cancel exactly against the mass counterterms; the one-point tensors in an isotropic normal form.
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
"""regroup3.py -- the d = 3 renormalisation of the pieces to O(t^3), as an exact algebraic regrouping of the reduced
term list (terms3-red.json) into manifestly finite terms.

Rewrites, applied term by term (any d, any gauge):
  1. coincident propagators: L(x,x) = H(x,x) + g0, L_T(x,x) = H_T(x,x) + g0 (g0 = G0(0)); in a subG0 term
     prod_S L(x,x) prod_E K - g0^|S| prod_E G0 = sum_{A subset S, A != {}} g0^(|S|-|A|) prod_A H prod_E K
                                                 + g0^|S| [prod_E K - prod_E G0]     (subG0 again);
  2. counterterms: c1 = -(N+2) g0 + cb1, c2 = 2(N+2) k0 + cb2, c3 = cb3, c4 = cb4 (k0 = K(0) = int G0^3);
  3. sunsets (three propagators K_a K_b K_c between the same two points):
       K_a K_b K_c = Y_abc + R + k0 delta(x-y),  Y_abc = K_a K_b K_c - G0^3,  R = G0^3 - k0 delta  (distribution);
     in a subG0 term, prod K - prod G0 = Y prod_rest K + (R + k0 delta) [prod_rest K - prod_rest G0];
  4. melons (four propagators, subG0, the only case): prod K - G0^4 = W + sum_a R H_a + k0 delta sum_a H_a,
       W = prod K - G0^4 - G0^3 sum_a H_a,  H_a = K_a - G0;
then the leaf reductions (reduce.py) and canonical merging.  The coefficients of every monomial containing g0
or k0 must then vanish identically: the remaining terms (edge types L, LT, H, HT self-loops or not, G0, Y:.., W:..,
R) are finite in d = 3.  With --save the result is written as a regrouped list of termio.py.

usage: regroup3.py TERMS3-RED.json [PIECE,...] [--save REGROUPED.json]
The exit status is 1 when a divergent part is left ("SOME DIVERGENT PARTS DO NOT CANCEL"; the regrouped list is still
saved), 0 otherwise.
"""
import itertools
import json
import os
import sys
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = HERE
sys.path.insert(0, TDIR)
import gen3 as G  # noqa: E402
import reduce as RD  # noqa: E402
from poly import Poly  # noqa: E402

g0 = Poly.sym("g0")
k0 = Poly.sym("k0")
NN = Poly.sym("N")
PROP = ("L", "LT")
HOF = {"L": "H", "LT": "HT"}


def cterm_subs(coeff):
    """c1 = -(N+2) g0 + cb1, c2 = 2(N+2) k0 + cb2, c3 = cb3"""
    return coeff.subs({"c1": -(NN + 2) * g0 + Poly.sym("cb1"), "c2": 2 * (NN + 2) * k0 + Poly.sym("cb2"),
                       "c3": Poly.sym("cb3"), "c4": Poly.sym("cb4"), "d": Fr(DIM[0]), "sr": Fr(0)})


# ----------------------------------------------------------------------------------------------- the rewrites
def split_selfloops(pts, edges, r2, coeff, sub):
    """rewrite 1: list of (pts, edges, r2, coeff, sub)"""
    S = [e for e in edges if e[0] == e[1] and e[2] in PROP]
    E = [e for e in edges if not (e[0] == e[1] and e[2] in PROP)]
    if not S:
        return [(pts, edges, r2, coeff, sub)]
    out = []
    n = len(S)
    for mask in itertools.product((0, 1), repeat=n):
        A = [S[k] for k in range(n) if mask[k]]
        ng = n - len(A)
        es = E + [(i, j, HOF[t]) for i, j, t in A]
        c = coeff * (g0 ** ng)
        if not sub:
            out.append((pts, es, r2, c, False))
        elif A:
            out.append((pts, es, r2, c, False))
        else:
            # g0^n [prod_E K - prod_E G0]; zero if E is empty
            if E:
                out.append((pts, es, r2, c, True))
    return out


def merge_points(pts, edges, r2, i, j):
    """delta(x_i - x_j): point j merged into i"""
    assert i != j
    keep = [p for p in range(len(pts)) if p != j]
    ren = {p: k for k, p in enumerate(keep)}
    ren[j] = ren[i]
    npts = [list(pts[p]) for p in keep]
    npts[ren[i]] = npts[ren[i]] + list(pts[j])
    ne = [(ren[a], ren[b], t) for a, b, t in edges]
    nr = [(ren[a], ren[b]) for a, b in r2]
    return npts, ne, nr


def split_sunsets(pts, edges, r2, coeff, sub):
    """rewrites 3 and 4 (first pair found; the caller iterates)"""
    cnt = {}
    for k, (i, j, t) in enumerate(edges):
        if i != j and t in PROP:
            cnt.setdefault((min(i, j), max(i, j)), []).append(k)
    for (i, j), ks in sorted(cnt.items()):
        if len(ks) < 3:
            continue
        types = sorted(edges[k][2] for k in ks)
        rest = [e for k, e in enumerate(edges) if k not in ks]
        if len(ks) == 3 and sub:
            # prod K - prod G0 = Y prod_rest K + (R + k0 delta) [prod_rest K - prod_rest G0]
            out = [(pts, rest + [(i, j, "Y:" + ".".join(types))], r2, coeff, False)]
            if any(t in PROP for _, _, t in rest):
                out.append((pts, rest + [(i, j, "R")], r2, coeff, True))
                mp, me, mr = merge_points(pts, rest, r2, i, j)
                out.append((mp, me, mr, coeff * k0, True))
            return out
        if len(ks) == 3:
            out = [(pts, rest + [(i, j, "Y:" + ".".join(types))], r2, coeff, False),
                   (pts, rest + [(i, j, "R")], r2, coeff, False)]
            mp, me, mr = merge_points(pts, rest, r2, i, j)
            out.append((mp, me, mr, coeff * k0, False))
            return out
        if len(ks) == 4:
            assert sub and not rest and len(pts) == 2 and not r2, "an unexpected melon"
            out = [(pts, [(i, j, "W:" + ".".join(types))], r2, coeff, False)]
            for t in types:
                out.append((pts, [(i, j, "R"), (i, j, HOF[t])], r2, coeff, False))
                mp, me, mr = merge_points(pts, [(i, j, HOF[t])], r2, i, j)
                out.append((mp, me, mr, coeff * k0, False))
            return out
        raise AssertionError("%d lines between two points" % len(ks))
    return None


# ------------------------------------------------------------------------------------- one-point normal form
# One-point components (a point with no propagator to another point and no (x-y)^2 weight; self-loops H, HT
# allowed) are written as Omega_d int r^(d-1) dr Phi^a r^b Phi'^c [H(x,x) ...], factor "M:a:b:c", after the
# isotropic reduction of their index slots (d_i Phi = Phi' xh_i, x_i Phi = r Phi xh_i, x_i d_j Phi = r Phi' xh_i
# xh_j, d_i d_j Phi = (Phi'/r) delta_ij + (Phi'' - Phi'/r) xh_i xh_j, Phi'' = Phi - Phi^3 - (d-1) Phi'/r) and the
# angular average <xh_i1 .. xh_i2m> = sum_pairings delta / (d (d+2) .. (d+2m-2)), contracted across components.
# Pure background ones are reduced by parts to the basis M(a, b, 0) (I_a, J1, H3, symbols M_a_b_0) and
# M(a, -c, c) (symbols): (a+1) M(a,b,c) = -[b - (c-2)(d-1)] M(a+1,b-1,c-1) - (c-1)[M(a+2,b,c-2) - M(a+4,b,c-2)],
# used when c >= 1 and b + c >= 2 (boundary terms vanish for d >= 1).
DIM = [3]
UNNORM = [0]


def _mono(a=0, b=0, c=0):
    return (a, b, c)


def _scalar_factor(f):
    """[(Fraction, (a,b,c))] for a non-indexed factor"""
    n = f[0]
    if n == "Phi":
        return [(Fr(1), (1, 0, 0))]
    if n.startswith("Phi") and n[3:].isdigit():
        return [(Fr(1), (int(n[3:]), 0, 0))]
    if n == "x2":
        return [(Fr(1), (0, 2, 0))]
    if n == "xdPhi":
        return [(Fr(1), (0, 1, 1))]
    if n == "gradPhi2":
        return [(Fr(1), (0, 0, 2))]
    if n == "LapPhi":
        return [(Fr(1), (1, 0, 0)), (Fr(-1), (3, 0, 0))]
    if n.startswith("M:"):
        a, b, c = (int(x) for x in n[2:].split(":"))
        return [(Fr(1), (a, b, c))]
    raise KeyError(n)


def _indexed_factor(f):
    """[(Fraction, (a,b,c), deltas [(l1,l2)], xh [l])]"""
    n, labs = f[0], f[1:]
    d = DIM[0]
    if n == "dPhi":
        return [(Fr(1), (0, 0, 1), [], [labs[0]])]
    if n == "xPhi":
        return [(Fr(1), (1, 1, 0), [], [labs[0]])]
    if n == "xxdPhi":
        return [(Fr(1), (0, 1, 1), [], [labs[0], labs[1]])]
    if n == "ddPhi":
        i, j = labs
        return [(Fr(1), (0, -1, 1), [(i, j)], []), (Fr(1), (1, 0, 0), [], [i, j]), (Fr(-1), (3, 0, 0), [], [i, j]),
                (Fr(-d), (0, -1, 1), [], [i, j])]
    raise KeyError(n)


def _contract(deltas, xh, free):
    """contract the internal labels: returns (factor, deltas among free labels, xh on free labels) or None if 0"""
    d = DIM[0]
    # ends: ('d', k, 0|1) delta ends, ('x', k) xh ends; label -> list of ends
    occ = {}
    for k, (a, b) in enumerate(deltas):
        occ.setdefault(a, []).append(("d", k, 0))
        occ.setdefault(b, []).append(("d", k, 1))
    for k, a in enumerate(xh):
        occ.setdefault(a, []).append(("x", k))
    used = set()
    fac = Fr(1)
    nd, nx = [], []

    def lab_of(e):
        if e[0] == "x":
            return xh[e[1]]
        return deltas[e[1]][e[2]]

    def walk(e):
        # from end e (already the start), follow through labels and deltas; returns the terminal: ('x', k) or
        # ('f', label)
        while True:
            lab = lab_of(e)
            if lab in free:
                return ("f", lab)
            o = [x for x in occ[lab] if x != e]
            assert len(o) == 1
            e2 = o[0]
            if e2[0] == "x":
                used.add(e2)
                return ("x", e2[1])
            used.add(("d", e2[1]))
            e = ("d", e2[1], 1 - e2[2])
    starts = [("x", k) for k in range(len(xh))] + [("f", l) for l in sorted(free)]
    seen_free = set()
    for s in starts:
        if s[0] == "x":
            if s in used:
                continue
            used.add(s)
            t = walk(s)
            if t[0] == "x":
                pass                                            # xh . xh = 1
            else:
                nx.append(t[1])
                seen_free.add(t[1])
        else:
            l = s[1]
            if l in seen_free:
                continue
            seen_free.add(l)
            o = occ[l]
            assert len(o) == 1
            e = o[0]
            if e[0] == "x":
                used.add(e)
                nx.append(l)
                continue
            used.add(("d", e[1]))
            t = walk(("d", e[1], 1 - e[2]))
            if t[0] == "x":
                nx.append(l)
            else:
                nd.append((l, t[1]))
                seen_free.add(t[1])
    # remaining deltas: closed cycles
    for k in range(len(deltas)):
        if ("d", k) in used:
            continue
        used.add(("d", k))
        e = ("d", k, 1)
        while True:
            lab = lab_of(e)
            o = [x for x in occ[lab] if x != e]
            e2 = o[0]
            if e2[1] == k and e2[0] == "d":
                break
            used.add(("d", e2[1]))
            e = ("d", e2[1], 1 - e2[2])
        fac *= d
    return fac, nd, nx


def _pairings(ls):
    if not ls:
        yield []
        return
    a = ls[0]
    for k in range(1, len(ls)):
        for rest in _pairings(ls[1:k] + ls[k + 1:]):
            yield [(a, ls[k])] + rest


def _angular(nd, nx):
    """[(factor, deltas)] of the angular average of prod xh(nx)"""
    d = DIM[0]
    m = len(nx)
    if m % 2:
        return []
    den = Fr(1)
    for k in range(m // 2):
        den *= d + 2 * k
    return [(Fr(1) / den, nd + p) for p in _pairings(list(nx))]


def point_tensor(fs, free):
    """expansion of the factors of a one-point component: [(Fraction, (a,b,c), deltas among free labels)]"""
    terms = [(Fr(1), (0, 0, 0), [], [])]
    for f in fs:
        if f[0] in G.INDEXED:
            ex = _indexed_factor(f)
        else:
            ex = [(c, m, [], []) for c, m in _scalar_factor(f)]
        new = []
        for c0, m0, d0, x0 in terms:
            for c1_, m1, d1, x1 in ex:
                new.append((c0 * c1_, tuple(u + v for u, v in zip(m0, m1)), d0 + d1, x0 + x1))
        terms = new
    out = {}
    for c, m, ds, xs in terms:
        r = _contract(ds, xs, free)
        fac, nd, nx = r
        for f2, dl in _angular(nd, nx):
            key = (m, tuple(sorted(tuple(sorted(p)) for p in dl)))
            out[key] = out.get(key, Fr(0)) + c * fac * f2
    return [(c, m, list(dl)) for (m, dl), c in out.items() if c != 0]


_MEMO = {}


def close_M(a, b, c):
    """int d^dx Phi^a r^b Phi'^c as a Poly in the basis"""
    key = (a, b, c, DIM[0])
    if key in _MEMO:
        return _MEMO[key]
    d = DIM[0]
    if c >= 1 and b + c >= 2:
        k = b - (c - 2) * (d - 1)
        r = Poly()
        if k != 0:
            r = r + close_M(a + 1, b - 1, c - 1) * Fr(-k)
        if c >= 2:
            r = r - (close_M(a + 2, b, c - 2) - close_M(a + 4, b, c - 2)) * (c - 1)
        r = r * Fr(1, a + 1)
    elif c == 0 and b == 0:
        r = Poly.sym("I%d" % a)
    elif (a, b, c) == (1, 2, 0):
        r = Poly.sym("J1")
    elif (a, b, c) == (3, 2, 0):
        r = Poly.sym("H3")
    else:
        r = Poly.sym("M_%d_%d_%d" % (a, b, c))
    _MEMO[key] = r
    return r


def onept_normal(pts, edges, r2, coeff):
    """the one-point components of a term in normal form: list of (pts, edges, r2, coeff)"""
    n = len(pts)
    multi = set()
    for i, j, t in edges:
        if i != j:
            multi.update((i, j))
    for i, j in r2:
        multi.update((i, j))
    one = [p for p in range(n) if p not in multi]
    if not one:
        return [(pts, edges, r2, coeff)]
    owner = {}
    for p in range(n):
        for f in pts[p]:
            if f[0] in G.INDEXED:
                for l in f[1:]:
                    owner.setdefault(l, []).append(p)
    exp = {}
    for p in one:
        free = set(l for f in pts[p] if f[0] in G.INDEXED for l in f[1:] if any(q != p for q in owner[l]))
        exp[p] = point_tensor(pts[p], free)
    external = set(l for l, o in owner.items() if any(q in multi for q in o) and any(q in one for q in o))
    d = DIM[0]
    results = []
    for combo in itertools.product(*[exp[p] for p in one]):
        c = Fr(1)
        dl = []
        for x in combo:
            c *= x[0]
            dl += x[2]
        if c == 0:
            continue
        # contract the deltas across components: cycles of the 2-regular label graph
        adj = {}
        for a_, b_ in dl:
            adj.setdefault(a_, []).append(b_)
            adj.setdefault(b_, []).append(a_)
        seen = set()
        ren_l = {}
        for l in adj:
            if l in seen:
                continue
            comp = []
            stack = [l]
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x)
                comp.append(x)
                stack.extend(adj[x])
            ext = sorted(x for x in comp if x in external)
            if not ext:
                c *= d
            else:
                assert len(ext) == 2, "a delta chain with %d external ends" % len(ext)
                ren_l[ext[1]] = ext[0]                  # delta_ab between two multi-point factors
        results.append((c, [x[1] for x in combo], ren_l))
    out = []
    keep = [p for p in range(n) if p in multi]
    for c, monos, ren_l in results:
        cc = coeff * c
        npts = [[tuple([f[0]] + [ren_l.get(x, x) for x in f[1:]]) for f in pts[p]] for p in keep]
        if ren_l:
            npts = [RD.normalize_point(fs)[0][1] for fs in npts]
        ren = {p: k for k, p in enumerate(keep)}
        nedges = [(ren[i], ren[j], t) for i, j, t in edges if i in multi]
        for p, m in zip(one, monos):
            loops = [t for i, j, t in edges if i == p]
            if not loops:
                cc = cc * close_M(*m)
            else:
                k = len(npts)
                npts.append([("M:%d:%d:%d" % m,)])
                nedges += [(k, k, t) for t in loops]
        nr = [(ren[i], ren[j]) for i, j in r2]
        out.append((npts, nedges, nr, cc))
    return out


# ------------------------------------------------------------------------------------------------- collecting
def canon_key(pts, edges, r2):
    if not pts:
        return ((), (), (), ())
    key, _ = G.canon(pts, edges, r2)
    return key


def add_reduced(acc, pts, edges, r2, coeff, sub):
    if sub:
        # subG0 terms are not reduced (their points have weight 1), only normalised
        lst = [([RD.normalize_point(fs)[0][1] for fs in pts], edges, r2, coeff)]
    else:
        lst = RD.reduce_term(pts, edges, r2, coeff)
    for p2, e2, r22, c in lst:
        c = c.subs({"d": Fr(DIM[0]), "sr": Fr(0)})
        try:
            lst3 = onept_normal(p2, e2, r22, c)
        except AssertionError:
            UNNORM[0] += 1                      # an index chain across components: left unnormalised
            lst3 = [(p2, e2, r22, c)]
        for p3, e3, r23, c3 in lst3:
            k = (canon_key(p3, e3, r23), sub)
            acc[k] = acc.get(k, Poly()) + c3


def background_identities(c):
    """the exact identities of the instanton: I4 = 4A, I2 = (4-d) A, I3 = I1, H3 = J1 - 2 d I1"""
    d = DIM[0]
    A = Poly.sym("A")
    return c.subs({"I4": 4 * A, "I2": (4 - d) * A, "I3": Poly.sym("I1"), "H3": Poly.sym("J1") - 2 * d * Poly.sym("I1")})


def divergent_part(c):
    """the monomials of c containing g0 or k0 (after the background identities)"""
    c = background_identities(c)
    return Poly({m: v for m, v in c.t.items() if any(s in ("g0", "k0") for s, _ in m)})


def key_str(key, sub):
    desc, edges, r2, chains = key
    if not desc:
        return "1"
    pts = RD.expand(key)[0]
    ps = " ".join("x%d[%s]" % (p, "*".join("_".join(f) for f in fs) if fs else "1") for p, fs in enumerate(pts))
    es = " ".join("%s(%d,%d)" % (t, i, j) for i, j, t in edges)
    rs = " ".join("(x%d-x%d)^2" % r for r in r2)
    return "%s | %s %s%s" % (ps, es, rs, "  [-G0]" if sub else "")


def main(argv):
    import time
    from termio import load_terms, dump_regrouped
    DIM[0] = 3
    t00 = time.time()
    data = load_terms(argv[0])["terms"]
    only = argv[1].split(",") if len(argv) > 1 and not argv[1].startswith("--") else None
    ok = True
    summary = []
    saved = {}
    for q, byo in data.items():
        for o, ts in byo.items():
            pc = G.PIECES[(q, o)]
            if only and pc not in only:
                continue
            t0 = time.time()
            acc = {}
            cst = G.constants().get(o, Poly()) if q == "X" else Poly()
            cst = cterm_subs(cst)
            if not cst.iszero():
                acc[(((), (), (), ()), False)] = cst
            for t in ts:
                if t.key[0]:
                    pts, edges, r2 = RD.expand(t.key)
                else:
                    pts, edges, r2 = [], [], []
                coeff = cterm_subs(t.coeff)
                if not pts:
                    k = (((), (), (), ()), False)
                    acc[k] = acc.get(k, Poly()) + coeff
                    continue
                for x in split_selfloops([list(f) for f in pts], edges, r2, coeff, t.subG0):
                    add_reduced(acc, *x)
            for _ in range(6):
                new = {}
                changed = False
                for (key, sub), c in acc.items():
                    if c.iszero():
                        continue
                    pts, edges, r2 = RD.expand(key) if key[0] else ([], [], [])
                    res = split_sunsets(pts, edges, r2, c, sub) if pts else None
                    if res is None:
                        new[(key, sub)] = new.get((key, sub), Poly()) + c
                    else:
                        changed = True
                        for x in res:
                            add_reduced(new, *x)
                acc = new
                if not changed:
                    break
            acc = {k: v for k, v in acc.items() if not v.iszero()}
            div_left = []
            nfin = 0
            bad = set()
            for k, c in acc.items():
                dv = divergent_part(c)
                if not dv.iszero():
                    div_left.append((k, dv))
                f = Poly({m: v for m, v in c.t.items() if not any(s in ("g0", "k0") for s, _ in m)})
                if not f.iszero():
                    nfin += 1
                    key = k[0]
                    if key[0]:
                        if any(i == j and tt in PROP for i, j, tt in key[1]):
                            bad.add("selfloop")
                        cnt = {}
                        for i, j, tt in key[1]:
                            if i != j and tt in PROP + ("G0",):
                                cnt[(i, j)] = cnt.get((i, j), 0) + 1
                        if any(v >= 3 for v in cnt.values()):
                            bad.add("sunset")
            saved[pc] = {k: Poly({m: v for m, v in c.t.items() if not any(s_ in ("g0", "k0") for s_, _ in m)})
                         for k, c in acc.items()}
            status = "finite" if not div_left else "DIVERGENT LEFT: %d" % len(div_left)
            if div_left:
                ok = False
                for k, dv in div_left[:10]:
                    print("   %s   <<  %s" % (dv, key_str(*k)))
            line = "%-6s reduced %4d -> regrouped %4d terms  %s%s  (%.1f s; %d left unnormalised so far)" % (
                pc, len(ts), nfin, status, ("  (bad structures: %s)" % sorted(bad)) if bad else "", time.time() - t0,
                UNNORM[0])
            print(line)
            sys.stdout.flush()
            summary.append(line)
    print("all divergent parts cancel" if ok else "SOME DIVERGENT PARTS DO NOT CANCEL", "%.1f s" % (time.time() - t00))
    if "--save" in argv:
        dump_regrouped(argv[argv.index("--save") + 1], saved)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

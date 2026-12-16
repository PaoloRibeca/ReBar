#!/usr/bin/env python3
# reduce.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The reduced form of a term list: every leaf (a point with one propagator and nothing else) integrated out by the
# identities of the propagators, L Phi, L Phi^3, L Delta Phi and L_T Phi (a library).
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
"""reduce.py -- the reduced form of the term list: every leaf (a point with one propagator and nothing else) whose
weight is one of those of the exact identities is integrated out, any d, any gauge:
  L Phi = -(Phi + x.grad Phi)/2,  L Phi^3 = -Phi/2,  L Lap Phi = -x.grad Phi/2,  L d_i d_j Phi = -x_i d_j Phi/2,
  L_T d_i Phi = -x_i Phi/2,  L_T Phi = s_r I2 Phi  (0 in the delta rotation gauge)
(the sources are even, the zero modes chi_i odd, so the identities hold for L = L_perp + s_t |chi><chi|).  Points
then carry products of background functions; products within one point are normalised (Phi^k, x_i x_i = x^2,
x_i d_i Phi = x.grad Phi, ...), and the integrals of a single point without propagators are evaluated where an
integration by parts gives them in closed form (int Phi^k = I_k, int Phi^k x.grad Phi = -d I_(k+1)/(k+1),
int x^2 Phi = J1, int x^2 Phi^3 = H3, int x^2 x.grad Phi = -(d+2) J1, int Phi^k (grad Phi)^2, int d_i d_j Phi x_i d_j
Phi = -(d/2)(I4 - I2), Lap Phi = Phi - Phi^3); the others are left as one-point integrals.
"""
import sys
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
import gen3 as G  # noqa: E402
from poly import Poly  # noqa: E402


def expand(key):
    """canonical key -> (points with index labels, edges, r2)"""
    desc, edges, r2, chains = key
    pts = [[] for _ in desc]
    pool = []
    for p, d in enumerate(desc):
        for f in d:
            if f in G.INDEXED:
                pool.append([p, f, []])
            else:
                pts[p].append((f,))
    lab = [0]

    def new():
        lab[0] += 1
        return "i%d" % lab[0]

    def take(p, f):
        for x in pool:
            if x[0] == p and x[1] == f and not x[2]:
                x[2] = ["?"]                           # reserved
                return x
        raise KeyError((p, f))
    for kind, seq in chains:
        occ = [take(p, f) for p, f in seq]
        labs = [new() for _ in range(len(seq) - 1 + (1 if kind == "C" else 0))]
        for k, x in enumerate(occ):
            ls = []
            if kind == "C":
                ls = [labs[k - 1], labs[k]] if len(seq) > 1 else [labs[0], labs[0]]
            else:
                if k > 0:
                    ls.append(labs[k - 1])
                if k < len(seq) - 1:
                    ls.append(labs[k])
            x[2] = ls
    for p, f, ls in pool:
        assert ls and ls != ["?"], "unassigned index factor"
        pts[p].append(tuple([f] + ls))
    return pts, list(edges), list(r2)


def _phi_power(f):
    if f == "Phi":
        return 1
    if f.startswith("Phi") and f[3:].isdigit():
        return int(f[3:])
    return 0


def normalize_point(fs):
    """merge powers of Phi and contract index pairs within the point; returns a list of (coefficient, factors)"""
    fs = list(fs)
    changed = True
    while changed:
        changed = False
        # self-contracted two-slot factors
        for k, f in enumerate(fs):
            if f[0] in ("ddPhi", "xxdPhi") and f[1] == f[2]:
                fs[k] = ("LapPhi",) if f[0] == "ddPhi" else ("xdPhi",)
                changed = True
        # one-slot pairs within the point
        one = [(k, f) for k, f in enumerate(fs) if f[0] in ("dPhi", "xPhi")]
        for a in range(len(one)):
            for b in range(a + 1, len(one)):
                (ka, fa), (kb, fb) = one[a], one[b]
                if fa[1] == fb[1]:
                    t = tuple(sorted((fa[0], fb[0])))
                    rep = {("xPhi", "xPhi"): [("x2",), ("Phi",), ("Phi",)], ("dPhi", "xPhi"): [("Phi",), ("xdPhi",)],
                           ("dPhi", "dPhi"): [("gradPhi2",)]}[t]
                    fs = [f for k, f in enumerate(fs) if k not in (ka, kb)] + rep
                    changed = True
                    break
            if changed:
                break
        if changed:
            continue
        # a one-slot factor contracted with a two-slot one at the same point: leave (rare)
    k = sum(_phi_power(f[0]) for f in fs)
    rest = [f for f in fs if _phi_power(f[0]) == 0]
    if k:
        rest.append(("Phi",) if k == 1 else ("Phi%d" % k,))
    return [(Fr(1), sorted(rest))]


RULES_L = {"Phi": [(Fr(-1, 2), [("Phi",)]), (Fr(-1, 2), [("xdPhi",)])],
           "Phi3": [(Fr(-1, 2), [("Phi",)])],
           "LapPhi": [(Fr(-1, 2), [("xdPhi",)])]}


def leaf_rule(fs, et):
    """the replacement of a leaf with factors fs on an edge of type et: list of (coefficient Poly, factors) or None"""
    if len(fs) != 1:
        return None
    f = fs[0]
    if et == "L":
        if f[0] in RULES_L:
            return [(Poly(c), r) for c, r in RULES_L[f[0]]]
        if f[0] == "ddPhi":
            return [(Poly(Fr(-1, 2)), [("xxdPhi", f[1], f[2])])]
    if et == "LT":
        if f[0] == "dPhi":
            return [(Poly(Fr(-1, 2)), [("xPhi", f[1])])]
        if f[0] == "Phi":
            return [(Poly.sym("sr") * Poly.sym("I2"), [("Phi",)])]
    return None


def one_point_value(fs):
    """the closed form of int d^dx prod(fs) for a point without propagators, as a Poly, or None"""
    fs = [f for f in fs]
    if any(f[0] in G.INDEXED for f in fs):
        # int d_i d_j Phi x_i d_j Phi = int x_i d_i (grad Phi)^2/2 = -(d/2) int (grad Phi)^2 = -(d/2)(I4 - I2)
        if sorted(f[0] for f in fs) == ["ddPhi", "xxdPhi"] and set(fs[0][1:]) == set(fs[1][1:]) and \
                fs[0][1] != fs[0][2]:
            return (Poly.sym("I4") - Poly.sym("I2")) * Poly.sym("d") * Fr(-1, 2)
        return None
    if any(f[0] == "LapPhi" for f in fs):                 # Lap Phi = Phi - Phi^3
        k = [i for i, f in enumerate(fs) if f[0] == "LapPhi"][0]
        rest = fs[:k] + fs[k + 1:]
        a = one_point_value(normalize_point(rest + [("Phi",)])[0][1])
        b = one_point_value(normalize_point(rest + [("Phi3",)])[0][1])
        if a is None or b is None:
            return None
        return a - b
    k = sum(_phi_power(f[0]) for f in fs)
    rest = sorted(f[0] for f in fs if _phi_power(f[0]) == 0)
    if k == 0:
        if rest == ["x2", "xdPhi"]:                    # int x^2 x.grad Phi = -(d+2) J1
            return Poly.sym("d") * Poly.sym("J1") * (-1) - Poly.sym("J1") * 2
        if rest == ["xdPhi"]:
            return Poly.sym("d") * Poly.sym("I1") * (-1)
        if rest == ["gradPhi2"]:                       # int (grad Phi)^2 = I4 - I2 = d A
            return Poly.sym("I4") - Poly.sym("I2")
        return None
    if rest == ["gradPhi2"]:                           # int Phi^k (grad Phi)^2 = -(I_(k+2) - I_(k+4))/(k+1)
        return (Poly.sym("I%d" % (k + 2)) - Poly.sym("I%d" % (k + 4))) * Fr(-1, k + 1)
    if rest == []:
        return Poly.sym("I%d" % k)
    if rest == ["xdPhi"]:
        return Poly.sym("d") * Poly.sym("I%d" % (k + 1)) * Fr(-1, k + 1)
    if rest == ["x2"] and k in (1, 3):
        return Poly.sym("J1") if k == 1 else Poly.sym("H3")
    return None


def reduce_term(pts, edges, r2, coeff):
    """fully reduce one term: list of (points, edges, r2, coefficient)"""
    work = [(pts, edges, r2, coeff)]
    done = []
    while work:
        pts, edges, r2, coeff = work.pop()
        pts = [normalize_point(fs)[0][1] for fs in pts]
        # one-point components without propagators: evaluate if possible
        n = len(pts)
        deg = [0] * n
        for i, j, t in edges:
            deg[i] += 1
            deg[j] += 1
        inr2 = set(x for e in r2 for x in e)
        lone = [p for p in range(n) if deg[p] == 0 and p not in inr2]
        hit = None
        for p in lone:
            v = one_point_value(pts[p])
            if v is not None:
                hit = (p, v)
                break
        if hit is not None:
            p, v = hit
            keep = [q for q in range(n) if q != p]
            ren = {q: i for i, q in enumerate(keep)}
            work.append(([pts[q] for q in keep], [(ren[i], ren[j], t) for i, j, t in edges],
                         [(ren[i], ren[j]) for i, j in r2], coeff * v))
            continue
        # a reducible leaf
        red = None
        for p in range(n):
            inc = [(i, j, t) for i, j, t in edges if p in (i, j)]
            if len(inc) != 1 or p in inr2:
                continue
            i, j, t = inc[0]
            if i == j:
                continue
            rule = leaf_rule(pts[p], t)
            if rule is None:
                continue
            red = (p, i if j == p else j, inc[0], rule)
            break
        if red is None:
            done.append((pts, edges, r2, coeff))
            continue
        p, q, e, rule = red
        keep = [x for x in range(n) if x != p]
        ren = {x: k for k, x in enumerate(keep)}
        ne = list(edges)
        ne.remove(e)
        ne = [(ren[i], ren[j], t) for i, j, t in ne]
        nr = [(ren[i], ren[j]) for i, j in r2]
        for c, fs in rule:
            np_ = [list(pts[x]) for x in keep]
            np_[ren[q]] = np_[ren[q]] + list(fs)
            work.append((np_, ne, nr, coeff * c))
    return done


def reduce_all(terms):
    """{q: {o: [Term]}} -> the same, reduced and merged"""
    out = {}
    for q, byo in terms.items():
        out[q] = {}
        for o, ts in byo.items():
            acc = {}
            for t in ts:
                pts, edges, r2 = expand(t.key)
                for p2, e2, r22, c in reduce_term(pts, edges, r2, t.coeff):
                    if not p2:
                        key = ((), (), (), ())
                    else:
                        key, _ = G.canon(p2, e2, r22)
                    k = (key, t.subG0)
                    if k not in acc:
                        acc[k] = G.Term(key, Poly(0), t.subG0)
                    acc[k].coeff = acc[k].coeff + c
                    acc[k].origin |= t.origin
            out[q][o] = [x for x in acc.values() if not x.coeff.iszero()]
    return out

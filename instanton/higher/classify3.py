#!/usr/bin/env python3
# classify3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The distinct d = 3 integrals of the O(t^2) and O(t^3) pieces (reduced form, delta rotation gauge), classified by the
# skeleton that remains under the reduction rules V, M and G (a library and a report).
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
"""classify3.py -- the distinct d = 3 integrals of the O(t^2) and O(t^3) pieces (reduced form, delta rotation
gauge), classified by the skeleton left after
  rule V  (that of the quadrature of eval_d3.cpp): remove leaves (a point with one single line: L w is a radial
          function by one ODE per partial wave) and contract two-valent points with two single lines to distinct
          neighbours into composite kernels L w L (one radial double integral per l);
  rule G  (generalised): also remove points attached to one neighbour by m >= 2 lines (radial function
          int w(y) L(x,y)^m: needs the partial waves of L^m) and contract points with exactly two distinct
          neighbours whatever the multiplicities (composite kernels of products: partial waves of L^m);
  rule M  (mixed, the rule of the manifests of d3): remove points attached to one neighbour by any number of lines,
          as rule G, but contract only two-valent points with two single lines, as rule V.
(x-y)^2 weights are separable (point weights) and do not join points.  Also flagged: coincident lines L(x,x)
(tadpoles; regrouped as H = L - G0 + G0(0) against c1), triple lines between a pair (sunsets: G0^3 log
subdivergence against c2), quadruple lines (melons), subG0 (prod - prod G0, vacuum subtraction).
usage: classify3.py terms3-red.json [OUT.txt]"""
import collections
import sys
sys.dont_write_bytecode = True
import gen3 as G3
from termio import load_terms

NEW = {"X3", "T5", "S5", "F2_2", "F2T_2", "Q2_2", "Q2T_2", "K3_1", "K3T_1", "K4", "K4T", "K4TT"}
OLD = {"X2", "T3", "S3", "F2_1", "F2T_1", "Q2_1", "Q2T_1", "K3", "K3T"}
ETA_ONLY = {"S3", "Q2_1", "Q2T_1", "S5", "Q2_2", "Q2T_2"}


def comps(n, edges):
    par = list(range(n))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b in edges:
        par[f(a)] = f(b)
    c = collections.defaultdict(list)
    for p in range(n):
        c[f(p)].append(p)
    return list(c.values())


def reduce_skel(pts, E, general):
    """pts: set of points, E: Counter {(a, b): multiplicity} (a < b, no loops); returns the core (pts, E)"""
    pts = set(pts)
    E = collections.Counter(E)
    changed = True
    while changed and len(pts) > 2:
        changed = False
        for v in sorted(pts):
            inc = [(e, m) for e, m in E.items() if v in e]
            nbrs = set(a if b == v else b for (a, b), m in inc)
            tot = sum(m for e, m in inc)
            if len(nbrs) == 1 and (general or tot == 1 or general is None):
                for e, m in inc:
                    del E[e]
                pts.discard(v)
                changed = True
                break
            if len(nbrs) == 2 and (general or tot == 2):
                u1, u2 = sorted(nbrs)
                for e, m in inc:
                    del E[e]
                E[(u1, u2)] += 1               # a composite kernel (counted as one more line on the pair)
                pts.discard(v)
                changed = True
                break
            if len(nbrs) == 0:
                pts.discard(v)
                changed = True
                break
    return pts, E


def canon_core(pts, E):
    """a label-free description of a core: (k, sorted multiplicities, degree sequence)"""
    deg = collections.Counter()
    for (a, b), m in E.items():
        deg[a] += 1
        deg[b] += 1
    return (len(pts), tuple(sorted(E.values())), tuple(sorted(deg[p] for p in pts)))


def analyse(key):
    desc, edges, r2, chains = key
    n = len(desc)
    loops = sum(1 for i, j, t in edges if i == j)
    E = collections.Counter((min(i, j), max(i, j)) for i, j, t in edges if i != j)
    maxm = max(E.values()) if E else 0
    cs = comps(n, list(E))
    best = {}
    for general in (False, True, None):
        cores = []
        for c in cs:
            Ec = collections.Counter({e: m for e, m in E.items() if e[0] in c})
            p, e = reduce_skel(c, Ec, general)
            cores.append(canon_core(p, e))
        cores.sort(key=lambda x: (-x[0], x))
        best[general] = cores[0] if cores else (1, (), ())
    x2 = any(f in ("x2", "xdPhi", "xPhi", "xxdPhi") for d in desc for f in d)
    return dict(n=n, loops=loops, maxm=maxm, ncomp=len(cs), coreV=best[False], coreG=best[True], coreM=best[None],
                r2=bool(r2), x2=x2)


def dim(core):
    k, mult, _ = core
    if k <= 1:
        return 1
    if k == 2:
        return 3 if mult != (1,) else 2
    return 3 * k - 3


def main(argv):
    red = load_terms(argv[0])["terms"]
    use = collections.defaultdict(set)
    for q, byo in red.items():
        for o, ts in byo.items():
            pc = G3.PIECES[(q, o)]
            for t in ts:
                if not t.key[0]:
                    continue
                use[(t.key, t.subG0)].add(pc)
    L = []
    for label, sel in (("O(t^2)", OLD), ("O(t^3)", NEW)):
        ints = {k: v & sel for k, v in use.items() if v & sel}
        L.append("== %s pieces: %d distinct integrals (reduced, delta rotation gauge; constants excluded)" % (
            label, len(ints)))
        for rule in ("coreV", "coreG"):
            byd = collections.Counter()
            byk = collections.Counter()
            cls = collections.defaultdict(list)
            for k, pcs in ints.items():
                a = analyse(k[0])
                c = a[rule]
                byd[dim(c)] += 1
                byk[c[0]] += 1
                cls[c].append((k, pcs, a))
            L.append("  rule %s: by skeleton points %s; by dimension %s" % (
                rule[-1], dict(sorted(byk.items())), dict(sorted(byd.items()))))
            if rule == "coreG" or True:
                L.append("    %-4s %-28s %-22s %5s %5s %5s %5s %5s  %s" % (
                    "k", "lines (core multiplicities)", "degrees", "count", "L(xx)", "trip", "quad", "subG0",
                    "pieces"))
                for c in sorted(cls, key=lambda c: (c[0], c[1], c[2])):
                    if c[0] < 2:
                        continue
                    lst = cls[c]
                    pcs = set().union(*[x[1] for x in lst])
                    L.append("    %-4d %-28s %-22s %5d %5d %5d %5d %5d  %s" % (
                        c[0], str(list(c[1])), str(list(c[2])), len(lst), sum(1 for x in lst if x[2]["loops"]),
                        sum(1 for x in lst if x[2]["maxm"] == 3), sum(1 for x in lst if x[2]["maxm"] >= 4),
                        sum(1 for x in lst if x[0][1]), ",".join(sorted(pcs))))
        # overall features
        feats = collections.Counter()
        for k, pcs in ints.items():
            a = analyse(k[0])
            feats["with L(x,x)"] += a["loops"] > 0
            feats["with a triple line"] += a["maxm"] == 3
            feats["with a quadruple line"] += a["maxm"] >= 4
            feats["subG0"] += bool(k[1])
            feats["(x-y)^2"] += a["r2"]
            feats["max points %d" % a["n"]] += 1
        L.append("  features: " + ", ".join("%s %d" % kv for kv in sorted(feats.items())))
    text = "\n".join(L) + "\n"
    sys.stdout.write(text)
    if len(argv) > 1:
        open(argv[1], "w").write(text)


if __name__ == "__main__":
    main(sys.argv[1:])

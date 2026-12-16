#!/usr/bin/env python3
# export3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The O(t^3) term lists split into their point-connected components and canonicalised with the d = 1 identifications:
# the distinct d = 1 integrals (specs.txt, for eval2_d1) and the pieces as linear combinations of them (pieces3.json),
# for the d = 1 check.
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
"""export3.py -- the O(t^3) term lists -> the distinct d = 1 integrals (specs, in
eval2_d1's format) and the bookkeeping of the pieces; also the cost model of eval2_d1 per spec.

Term sets:  delta = terms3{,-red}.json (topogen.py's list, equal to gen3.py's; delta rotation gauge: gauges 0, 1);
            rg    = terms3rg{,-red}.json (gen3rg, Gaussian rotation gauge with translations: gauges 2, 3).
Every term is split into its point-connected components (d = 1: index links are trivial), each
component is put in canonical form (gen3.canon, with the d = 1 identifications ddPhi = LapPhi = Phi'', xxdPhi = xdPhi
= x Phi') and deduplicated; subG0 terms have one component.
Check: rg minus its v-terms (a point Phi with one L_T line; reduced: also the sr-terms) = delta, term by term.
Cost model: leaves stripped as eval2_d1 does, then per ordering (reflection
halved) and step M (dimOld + n dimNew) units; memory ~ 16 M (dimOld + 2 dimNew) bytes at the largest step.

Outputs: specs.txt (id n w_0..w_n-1 ne (i j T)^ne nr (i j)^nr sub), specs-info.tsv, pieces3.json
usage: export3.py [DIR]     (DIR default: generated/higher)
"""
import collections
import itertools
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DIR = os.path.join(os.path.dirname(HERE), "generated", "higher")     # the term lists in, specs.txt and pieces3.json out
import gen3 as G3  # noqa: E402
import reduce as R  # noqa: E402
from poly import Poly  # noqa: E402
from termio import load_terms  # noqa: E402

SETS = {"delta": ("terms3.json", "terms3-red.json"), "rg": ("terms3rg.json", "terms3rg-red.json")}
D1NAME = {"LapPhi": "ddPhi1", "ddPhi": "ddPhi1", "xxdPhi": "xdPhi", "dPhi": "dPhi1", "xPhi": "xPhi1"}
CNAME = {"ddPhi1": "ddPhi", "dPhi1": "dPhi", "xPhi1": "xPhi"}
MNODES, NGL = 3840, 16


class _T0:
    coeff = Poly(0)


Term0 = _T0()


def is_v_term(t, pts, edges):
    deg = [0] * len(pts)
    for i, j, ty in edges:
        deg[i] += 1
        deg[j] += 1
    for p, fs in enumerate(pts):
        if [f[0] for f in fs] == ["Phi"] and deg[p] == 1 and any(ty == "LT" and p in (i, j) for i, j, ty in edges):
            return True
    return any(s == "sr" for m in t.coeff.t for s, e in m)


def comp_key(pts, edges, r2, comp, sub):
    ren = {p: k for k, p in enumerate(comp)}
    sp = [[(D1NAME.get(f[0], f[0]),) for f in pts[p]] for p in comp]
    se = [(ren[i], ren[j], ty) for i, j, ty in edges if i in ren]
    sr = [(ren[i], ren[j]) for i, j in r2 if i in ren]
    key, _ = G3.canon(sp, se, sr)
    return (key[0], key[1], key[2], bool(sub))


def spec_line(i, key):
    desc, edges, r2, sub = key
    ws = ["*".join(CNAME.get(f, f) for f in d) if d else "1" for d in desc]
    parts = [str(i), str(len(desc))] + ws + [str(len(edges))]
    for a, b, ty in edges:
        parts += [str(a), str(b), ty]
    parts.append(str(len(r2)))
    for a, b in r2:
        parts += [str(a), str(b)]
    parts.append("1" if sub else "0")
    return " ".join(parts)


def core(key):
    """eval2_d1's leaf stripping: (n, [(a, b, type)]) of the ordered part"""
    desc, edges, r2, sub = key
    n = len(desc)
    es = [(a, b, t) for a, b, t in edges if a != b] + [(a, b, "R2") for a, b in r2]
    alive = set(range(n))
    while len(alive) > 1:
        leaf = None
        for v in sorted(alive):
            inc = [k for k, e in enumerate(es) if v in (e[0], e[1])]
            if len(inc) == 1 and es[inc[0]][2] != "R2":
                leaf = (v, inc[0])
                break
        if leaf is None:
            break
        alive.discard(leaf[0])
        del es[leaf[1]]
    lab = {v: k for k, v in enumerate(sorted(alive))}
    return len(alive), tuple(sorted((lab[a], lab[b], t) for a, b, t in es))


def cost(n, es, rL):
    rank = {"L": rL, "LT": 2, "R2": 3, "G0": 1}
    tot, mem = 0, 1
    for perm in itertools.permutations(range(n)):
        if n >= 2 and perm[0] > perm[-1]:
            continue
        pos = {v: m for m, v in enumerate(perm)}
        dimOld = 1
        for m in range(n):
            dimNew = 1
            for a, b, t in es:
                if min(pos[a], pos[b]) <= m < max(pos[a], pos[b]):
                    dimNew *= rank[t]
            tot += MNODES * (dimOld + NGL * dimNew)
            mem = max(mem, dimOld + 2 * dimNew)
            dimOld = dimNew
    return tot, mem * MNODES * 16


def main():
    global DIR
    DIR = sys.argv[1] if len(sys.argv) > 1 else DIR
    specs = {}
    uses = collections.defaultdict(set)
    out = {}
    loaded = {}
    polys = {}
    for sname, files in SETS.items():
        out[sname] = {}
        for form, fn in zip(("unreduced", "reduced"), files):
            d = load_terms(os.path.join(DIR, fn))["terms"]
            loaded[(sname, form)] = d
            pcs = {}
            for q, byo in d.items():
                for o, ts in byo.items():
                    pc = G3.PIECES[(q, o)]
                    cst = G3.constants().get(o, Poly(0)) if q == "X" else Poly(0)
                    lst = []
                    for t in ts:
                        pts, edges, r2 = R.expand(t.key)
                        comps, links = G3.components(t.key)
                        if t.subG0:
                            assert len(comps) == 1
                        ids = []
                        for c in comps:
                            k = comp_key(pts, edges, r2, sorted(c), t.subG0)
                            if k not in specs:
                                specs[k] = len(specs)
                            ids.append(specs[k])
                            uses[specs[k]].add((sname, form, pc))
                        lst.append([t.coeff.to_json(), ids, is_v_term(t, pts, edges)])
                        polys.setdefault((sname, form, pc), []).append(
                            (t.coeff, tuple(sorted(ids)), is_v_term(Term0, pts, edges)))
                    pcs[pc] = {"constant": cst.to_json(), "terms": lst}
            out[sname][form] = pcs
    # rg minus v-terms = delta: aggregated by (sorted spec ids), rg with sr = 0 and without v-points
    for form in ("unreduced", "reduced"):
        ok = True
        for pc in out["delta"][form]:
            A, B = {}, {}
            for p, ids, vp in polys[("delta", form, pc)]:
                assert not vp
                A[ids] = A.get(ids, Poly(0)) + p
            for p, ids, vp in polys[("rg", form, pc)]:
                if not vp:
                    B[ids] = B.get(ids, Poly(0)) + p.subs({"sr": 0})
            A = {k: v for k, v in A.items() if not v.iszero()}
            B = {k: v for k, v in B.items() if not v.iszero()}
            if set(A) != set(B) or any(A[k] != B[k] for k in A):
                ok = False
                print("rg - v != delta: %s %s (%d vs %d)" % (form, pc, len(A), len(B)))
        print("check rg minus v-terms == delta (%s): %s" % (form, "OK" if ok else "FAILED"))
    with open(os.path.join(DIR, "specs.txt"), "w") as fh:
        for k, i in sorted(specs.items(), key=lambda kv: kv[1]):
            fh.write(spec_line(i, k) + "\n")
    cores = {}
    with open(os.path.join(DIR, "specs-info.tsv"), "w") as fh:
        fh.write("id\tnpts\tncore\tsub\tunits_r2\tunits_r3\tmem_r2\tmem_r3\tcore\tuses\n")
        for k, i in sorted(specs.items(), key=lambda kv: kv[1]):
            ck = core(k)
            if ck not in cores:
                cores[ck] = (cost(ck[0], ck[1], 2), cost(ck[0], ck[1], 3))
            (u2, m2), (u3, m3) = cores[ck]
            us = ",".join(sorted("%s:%s:%s" % u for u in uses[i]))
            fh.write("%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%s\n" % (
                i, len(k[0]), ck[0], 1 if k[3] else 0, u2, u3, m2, m3,
                ";".join("%d-%d%s" % e for e in ck[1]), us))
    with open(os.path.join(DIR, "pieces3.json"), "w") as fh:
        json.dump(out, fh)
    print("%d distinct integrals, %d distinct cores" % (len(specs), len(cores)))


if __name__ == "__main__":
    main()

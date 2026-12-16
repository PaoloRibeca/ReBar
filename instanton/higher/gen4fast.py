#!/usr/bin/env python3
# gen4fast.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The pieces of the expansion around the O(N) instanton to relative order t^4 (five loops), with the Wick
# contractions and the canonical forms of gen3.generate moved to C++ (wick4.cpp): same vertices (gen4.py), same
# multisets, same terms and keys (gen3.canon, called once per class of isomorphic labelled graphs), streamed per
# multiset with no per-multiset cache of labelled graphs.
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
"""gen4fast.py -- gen3.generate through wick4 (C++), for the pieces of the O(t^4) expansion.

usage: gen4fast.py OUT.json [Q:O ...] [--rotgauss] [--maxorder M] [--sample S]
  writes OUT.json, a term list in the format of termio.py ({piece: {order: [term]}}, the pieces in the names of
  gen4.QUANTITIES, every term named by its neutral identifier) with the pieces and orders asked; default: the
  twelve of relative O(t^4) (X:8, T:7, S:7, K00:6, KTT:6, Q:6, QT:6, K000:5, K0TT:5, K0000:4, K00TT:4, KTTTT:4),
  about 250 MB (generate.py gives the time).  The C++ helper is build/wick4, compiled from wick4.cpp when it is missing or older
  ($REBAR_WICK4: another binary; $CXX: the compiler).

Per multiset (gen.multisets of gen4.vertices, in order): the driver writes the points (coloured by their factors),
the vertex instance of each point, the eta legs, the xi legs with their O(N-1) partners, the r2 pairs and the
index-chain links (as gen3.canon builds them); wick4 returns the classes of connected labelled graphs with their
Wick weights by number of closed index loops; the driver maps each new class to gen3.canon's key on one
representative, checks one labelled graph in every S against gen3.canon, and accumulates the terms exactly as
gen3.generate does: coeff += coef(multiset) * weight * (N-1)^loops.
"""
import os
import resource
import subprocess
import sys
import time
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
sys.setrecursionlimit(10000)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen3 as G3  # noqa: E402
import gen4 as G4  # noqa: E402
from gen import SOURCES, INDEXED, _chains, multisets, Term  # noqa: E402
from poly import Poly, N  # noqa: E402

WICK = os.environ.get("REBAR_WICK4") or os.path.join(HERE, "build", "wick4")
T4 = ("X:8", "T:7", "S:7", "K00:6", "KTT:6", "Q:6", "QT:6", "K000:5", "K0TT:5", "K0000:4", "K00TT:4", "KTTTT:4")


def build_wick():
    """build/wick4 from wick4.cpp, unless it is there and newer (or $REBAR_WICK4 names another binary)"""
    src = os.path.join(HERE, "wick4.cpp")
    if os.environ.get("REBAR_WICK4") or (os.access(WICK, os.X_OK) and os.path.getmtime(WICK) >= os.path.getmtime(src)):
        return
    os.makedirs(os.path.dirname(WICK), exist_ok=True)
    cmd = [os.environ.get("CXX", "g++"), "-O2", "-std=c++17", "-o", WICK, src]
    r = subprocess.run(cmd, stderr=subprocess.PIPE, universal_newlines=True)
    if r.returncode:
        raise SystemExit("gen4fast.py: cannot build wick4: %s\n%s" % (" ".join(cmd), r.stderr[-2000:]))


def log(s):
    sys.stderr.write(s + "\n")
    sys.stderr.flush()


def rss_self():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def colour_table(verts):
    descs = set()
    for v in list(verts) + list(SOURCES.values()):
        for fs in v.points:
            descs.add(tuple(sorted(f[0] for f in fs)))
    return {d: i for i, d in enumerate(sorted(descs))}


class Built:
    """one multiset as gen3.generate sets it up"""
    __slots__ = ("coef", "ti", "name", "points", "r2", "pinst", "legs", "xl", "opart", "nv")


def build(sources, ms, verts, srcr2):
    insts = [SOURCES[s] for s in sources] + [verts[i] for i in ms]
    b = Built()
    mult = {}
    for i in ms:
        mult[i] = mult.get(i, 0) + 1
    coef = Poly(1)
    for v in insts:
        coef = coef * v.coeff
    for m in mult.values():
        for k in range(2, m + 1):
            coef = coef * Fr(1, k)
    points, legs, r2, pinst = [], [], [], []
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
    b.coef, b.ti, b.name = coef, all(v.ti for v in insts), tuple(v.name for v in insts)
    b.points, b.r2, b.pinst, b.legs, b.xl, b.opart, b.nv = points, r2, pinst, legs, xl, opart, len(insts)
    return b


def chain_links(points):
    """the index-chain neighbours of gen3.canon (each point has at most one indexed factor)"""
    for fs in points:
        assert sum(1 for f in fs if f[0] in INDEXED) <= 1, "more than one indexed factor at a point"
    out = []
    for kind, seq in _chains(points):
        ps = [p for p, _ in seq]
        for a in range(len(ps)):
            c = (a + 1) % len(ps)
            if kind == "P" and c == 0:
                continue
            if ps[a] != ps[c]:
                out.append((ps[a], ps[c]))
    return out


def problem_text(idx, b, col):
    n = len(b.points)
    out = ["M %d %d %d" % (idx, n, b.nv)]
    out.append(" ".join(str(col[tuple(sorted(f[0] for f in fs))]) for fs in b.points))
    out.append(" ".join(str(p) for p in b.pinst))
    ep = [l[1] for l in b.legs if l[0] == "e"]
    out.append(" ".join([str(len(ep))] + [str(p) for p in ep]))
    pos = {li: k for k, li in enumerate(b.xl)}
    xs = [str(len(b.xl))]
    for li in b.xl:
        o = b.opart[li]
        xs.append("%d %d" % (b.legs[li][1], -1 if o == "FIX" else pos[o]))
    out.append(" ".join(xs))
    for prs in (b.r2, chain_links(b.points)):
        out.append(" ".join([str(len(prs))] + ["%d %d" % pr for pr in prs]))
    return "\n".join(out) + "\n"


def parse_edges(f):
    k = int(f[2])
    return [(int(f[3 + 3 * i]), int(f[4 + 3 * i]), "LT" if f[5 + 3 * i] == "1" else "L") for i in range(k)]


def generate(sources, order, verts, srcr2=(), workdir=".", tag="piece", sample=0, keep_raw=False):
    """{(gen3 key, subG0): Term} as gen3.generate, and the statistics"""
    t0 = time.time()
    msl = multisets(verts, order) if order > 0 else [()]
    col = colour_table(verts)
    fin = os.path.join(workdir, "wick-%s.in" % tag)
    fout = os.path.join(workdir, "wick-%s.out" % tag)
    with open(fin, "w") as fh:
        fh.write("W4 %d\n" % len(msl))
        for idx, ms in enumerate(msl):
            fh.write(problem_text(idx, build(sources, ms, verts, srcr2), col))
    t1 = time.time()
    r = subprocess.run([WICK, fin, fout, str(sample)], stderr=subprocess.PIPE, universal_newlines=True)
    wlog = r.stderr.strip().splitlines()
    if r.returncode != 0:
        raise RuntimeError("wick4 failed: %s" % "\n".join(wlog[-5:]))
    t2 = time.time()
    keys = []
    out = {}
    st = {"multisets": 0, "combos": 0, "canon": 0, "classes": 0, "samples": 0, "pycanon_s": 0.0}
    heavy = []
    defs, samples = [], []
    with open(fout) as fh:
        line = fh.readline()
        while line:
            f = line.split()
            if f[0] == "C":
                defs.append((int(f[1]), parse_edges(f)))
            elif f[0] == "S":
                samples.append((int(f[1]), parse_edges(f)))
            elif f[0] == "M":
                idx, nent, ncomb, nlab, ms_ms = int(f[1]), int(f[2]), int(f[3]), int(f[4]), float(f[5])
                b = build(sources, msl[idx], verts, srcr2)
                tc = time.time()
                for cid, raw in defs:
                    assert cid == len(keys), "class ids out of order"
                    keys.append(G3.canon(b.points, sorted(raw), b.r2)[0])
                for cid, raw in samples:
                    assert G3.canon(b.points, sorted(raw), b.r2)[0] == keys[cid], \
                        "sampled labelled graph of multiset %d: wick4 class %d is not gen3.canon's key" % (idx, cid)
                st["pycanon_s"] += time.time() - tc
                st["classes"] += len(defs)
                st["samples"] += len(samples)
                defs, samples = [], []
                acc = {}
                for _ in range(nent):
                    g = fh.readline().split()
                    kk = (keys[int(g[0])], int(g[1]))
                    acc[kk] = acc.get(kk, 0) + int(g[2])
                for (key, loops), wsum in acc.items():
                    if wsum == 0:
                        continue
                    k = (key, b.ti)
                    if k not in out:
                        out[k] = Term(key, Poly(0), b.ti)
                    out[k].coeff = out[k].coeff + b.coef * Fr(wsum) * (N - 1) ** loops
                    out[k].origin.add(b.name)
                st["multisets"] += 1
                st["combos"] += ncomb
                st["canon"] += nlab
                heavy.append((ms_ms, nlab, b.name[len(sources):]))
            elif f[0] == "E":
                assert int(f[1]) == len(msl), "wick4 stopped early"
            line = fh.readline()
    assert st["multisets"] == len(msl)
    if not keep_raw:
        os.remove(fin)
        os.remove(fout)
    t3 = time.time()
    res = {k: t for k, t in out.items() if not t.coeff.iszero()}
    heavy.sort(reverse=True)
    wrss = int(wlog[-1].split("maxrss ")[1].split()[0]) if wlog else 0
    st.update({"prep_s": t1 - t0, "wick_s": t2 - t1, "assemble_s": t3 - t2, "time_s": t3 - t0,
               "rss_py_mb": rss_self(), "rss_wick_mb": wrss, "wick_log": wlog[-1] if wlog else "",
               "heaviest": [(round(a / 1e3, 3), n, list(nm)) for a, n, nm in heavy[:10]],
               "distinct_keys": len(set(keys)), "terms_unreduced": len(res)})
    return res, st


def sorted_terms(res):
    return [res[k] for k in sorted(res, key=lambda k: (k[0], k[1]))]


def main(argv):
    from termio import dump_terms
    if not argv or argv[0].startswith("-"):
        sys.exit(__doc__)
    out = argv[0]
    rotgauss = "--rotgauss" in argv
    maxorder = int(argv[argv.index("--maxorder") + 1]) if "--maxorder" in argv else 8
    sample = int(argv[argv.index("--sample") + 1]) if "--sample" in argv else 0
    opts = [i for i, a in enumerate(argv) if a in ("--maxorder", "--sample")]
    spec = [a for i, a in enumerate(argv[1:], 1) if not a.startswith("--") and i - 1 not in opts] or list(T4)
    build_wick()
    work = os.path.dirname(os.path.abspath(out))
    os.makedirs(work, exist_ok=True)
    verts = G4.vertices(maxorder, rotgauss)
    gauge = "rotgauss" if rotgauss else "delta"
    terms = {}
    for item in spec:
        q, o = item.split(":")
        o = int(o)
        src, ords, r2 = G4.QUANTITIES[q]
        res, st = generate(src, o, verts, r2, work, "%s-%s-%d" % (gauge, q, o), sample)
        log("%-6s eps^%d %s: %7d terms  %6d multisets  %9d contractions  %9d labelled graphs  %7d classes  "
            "%5d samples  prep %.1f s  wick %.1f s  assemble %.1f s (canon %.1f s)  total %.1f s  "
            "maxrss py %d MB wick %d MB" % (
                q, o, gauge, len(res), st["multisets"], st["combos"], st["canon"], st["classes"],
                st["samples"], st["prep_s"], st["wick_s"], st["assemble_s"], st["pycanon_s"], st["time_s"],
                st["rss_py_mb"], st["rss_wick_mb"]))
        terms.setdefault(q, {})[o] = sorted_terms(res)
        del res
    dump_terms(out, terms, rotgauss, "instanton/higher/gen4fast.py")
    log("written %s" % out)


if __name__ == "__main__":
    main(sys.argv[1:])

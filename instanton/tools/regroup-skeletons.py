#!/usr/bin/env python3
# regroup-skeletons.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The one-point patterns that the d = 3 regrouping (instanton/higher/regroup3.py) meets on a reduced term list,
# recorded by replaying its rewrites term by term: the inputs of check L35, which tests the regrouping's angular normal
# form and its integration by parts on known answers.  Standard library only.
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
"""regroup-skeletons.py -- the skeletons of the one-point components that regroup3 meets on a reduced term list.

For every reduced term: its self-loop variants (regroup3.split_selfloops), each passed through reduce_term again
(normalize_point for the subG0 terms) as regroup3.add_reduced does; then, until no sunset is left, onept_normal and
split_sunsets, each result reduced again.  Coefficients are set to 1 (the patterns do not depend on them) and nothing
is merged canonically: the patterns met are those of production plus those that production's merging cancels (up to
the order in which several sunsets of one term are split).  On the production list of orders t to t^3
(generate.py delta: terms3-red.json) this finds the 790 skeletons that regroup3.main itself meets, no more and no less
(2026-11-23).
A skeleton is what a test of onept_normal needs of a term that has a one-point component (a point with no line to
another point and no (x - y)^2 weight; self-loops allowed): the one-point components whole, with their self-loops,
and the multi-point points reduced to their indexed factors, kept multi-point by a chain of L lines (a point without
factors added when only one is left).  onept_normal copies the multi-point points' other factors, lines and weights
unchanged (it only renames their index labels), so they cannot change its result.  Skeletons are deduplicated by
regroup3.canon_key.
Inputs: reduced lists in termio's format (generate.py delta: terms3-red.json), unreduced ones with --reduce
(generate.py wick4: terms4-wick.json; reduce.reduce_all first), or the reduced lists of relative order t^4 in text form
(terms4-red-PIECE.txt.xz: one term per line, subG0, coefficient JSON, key repr).
Output (OUT; xz-compressed if it ends in .xz): JSON {"format": "rebar-regroup-skeletons 1", "generator", "inputs"
(name, SHA-256, terms), "terms", "variants", "skeletons": [{"key", "pts", "edges", "n_one", "count", "first"}] sorted
by key, "one_point_value": the factor lists for which reduce.one_point_value gave a closed form}.

usage: regroup-skeletons.py [--reduce] OUT INPUT ...
The stored census of relative order t^4, data/regroup-skeletons-t4.json.xz (9695 skeletons from 142778 terms), was
made from the twelve reduced lists terms4-red-PIECE.txt.xz of relative order t^4 (the inputs of the regrouping of
d4, not in the repository; their SHA-256 in the census), in
about 20 minutes on one core, below 100 MB.  From the repository: generate.py wick4 DIR (the Wick generator, about
five minutes and 250 MB), then regroup-skeletons.py --reduce OUT DIR/terms4-wick.json.
"""
import ast
import hashlib
import json
import lzma
import os
import sys
import time

sys.dont_write_bytecode = True
HIGHER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "higher")
FORMAT = "rebar-regroup-skeletons 1"


def modules():
    """gen3, reduce, regroup3 and Poly of instanton/higher (the modules already loaded, if any)"""
    if HIGHER not in sys.path:
        sys.path.insert(0, HIGHER)
    import gen3
    import reduce
    import regroup3
    from poly import Poly
    return gen3, reduce, regroup3, Poly


def skeleton(G, pts, edges, r2):
    """(points with relabelled index labels, lines, number of one-point components) or None"""
    n = len(pts)
    multi = set()
    for i, j, t in edges:
        if i != j:
            multi.update((i, j))
    for i, j in r2:
        multi.update((i, j))
    one = [p for p in range(n) if p not in multi]
    if not one:
        return None
    keepm = [p for p in sorted(multi) if any(f[0] in G.INDEXED for f in pts[p])]
    npts, idx = [], {}
    for p in one:
        idx[p] = len(npts)
        npts.append(sorted(tuple(f) for f in pts[p]))
    for p in keepm:
        idx[p] = len(npts)
        npts.append(sorted(tuple(f) for f in pts[p] if f[0] in G.INDEXED))
    ned = sorted((idx[i], idx[i], t) for i, j, t in edges if i == j and i in one)
    mk = [idx[p] for p in keepm]
    if len(mk) == 1:
        npts.append([])
        mk.append(len(npts) - 1)
    for a, b in zip(mk, mk[1:]):
        ned.append((a, b, "L"))
    labs = {}
    rp = [[tuple([f[0]] + [labs.setdefault(l, "i%d" % len(labs)) for l in f[1:]]) for f in fs] for fs in npts]
    return rp, ned, len(one)


class Census:
    def __init__(self):
        self.G, self.RD, self.RG, self.Poly = modules()
        self.one = self.Poly(1)
        self.skel, self.cheap, self.opv = {}, {}, {}
        self.terms = self.variants = 0

    def record(self, pts, edges, r2, where):
        s = skeleton(self.G, pts, edges, r2)
        if s is None:
            return
        rp, ned, none = s
        cs = repr((rp, ned))
        k = self.cheap.get(cs)
        if k is None:
            k = repr(self.RG.canon_key(rp, ned, []))
            self.cheap[cs] = k
        e = self.skel.get(k)
        if e is None:
            self.skel[k] = {"pts": rp, "edges": ned, "n_one": none, "count": 1, "first": where}
        else:
            e["count"] += 1

    def _reduce(self, pts, edges, r2, sub):
        if sub:
            return [([self.RD.normalize_point(fs)[0][1] for fs in pts], edges, r2, sub)]
        return [(p, e, r, sub) for p, e, r, c in self.RD.reduce_term(pts, edges, r2, self.one) if p]

    def term(self, key, sub, where):
        """replay regroup3's rewrites on one reduced term (its canonical key), recording the skeletons met"""
        G, RD, RG = self.G, self.RD, self.RG
        self.terms += 1
        if not key[0]:
            return
        pts, edges, r2 = RD.expand(key)
        cur = []
        for p, e, r, c, s in RG.split_selfloops([list(f) for f in pts], edges, r2, self.one, sub):
            cur += self._reduce(p, e, r, s)
        for _ in range(50):
            new, seen = [], set()
            for pts, edges, r2, s in cur:
                self.variants += 1
                self.record(pts, edges, r2, where)
                try:
                    outs = RG.onept_normal([list(f) for f in pts], list(edges), list(r2), self.one)
                except AssertionError:
                    outs = [(pts, edges, r2, self.one)]
                for p1, e1, r1, c1 in outs:
                    k1 = repr((p1, sorted(e1), sorted(r1), s))
                    if k1 in seen or not p1:
                        continue
                    seen.add(k1)
                    res = RG.split_sunsets([list(f) for f in p1], list(e1), list(r1), self.one, s)
                    if res is not None:
                        for p2, e2, r22, c, s2 in res:
                            new += self._reduce(p2, e2, r22, s2)
            cur = new
            if not cur:
                return
        raise RuntimeError("the sunset rewrites do not terminate")

    def run(self, path, reduce_first=False, log=None):
        """all the terms of one input file; returns its number of terms"""
        RD, RG = self.RD, self.RG
        RG.DIM[0] = 3
        _opv = RD.one_point_value

        def rec_opv(fs):
            v = _opv(fs)
            if v is not None:
                labs = {}
                sig = repr([tuple([f[0]] + [labs.setdefault(l, "l%d" % len(labs)) for l in f[1:]])
                            for f in sorted(fs, key=lambda x: x[0])])
                self.opv.setdefault(sig, [list(f) for f in fs])
            return v
        RD.one_point_value = rec_opv
        n0 = self.terms
        try:
            if path.endswith(".txt.xz"):
                piece = os.path.basename(path)[len("terms4-red-"):-len(".txt.xz")]
                with lzma.open(path, "rt") as fh:
                    for line in fh:
                        if line.startswith("#"):
                            continue
                        sub, cj, kr = line.rstrip("\n").split("\t")
                        self.term(ast.literal_eval(kr), sub == "1", piece)
            else:
                if HIGHER not in sys.path:
                    sys.path.insert(0, HIGHER)
                from termio import load_terms
                data = load_terms(path)["terms"]
                if reduce_first:
                    data = RD.reduce_all(data)
                names = self.piece_names()
                for q, byo in data.items():
                    for o, ts in byo.items():
                        where = names.get((q, o), "%s:%s" % (q, o))
                        for t in ts:
                            self.term(t.key, t.subG0, where)
        finally:
            RD.one_point_value = _opv
        if log:
            log("%s: %d terms, %d skeletons so far" % (os.path.basename(path), self.terms - n0, len(self.skel)))
        return self.terms - n0

    def piece_names(self):
        names = dict(self.G.PIECES)
        try:
            import gen4
            names.update(getattr(gen4, "PIECES", {}))
        except ImportError:
            pass
        return names

    def result(self, inputs):
        sk = [dict(key=k, **self.skel[k]) for k in sorted(self.skel)]
        return {"format": FORMAT, "generator": "instanton/tools/regroup-skeletons.py", "inputs": inputs,
                "terms": self.terms, "variants": self.variants, "skeletons": sk,
                "one_point_value": [self.opv[k] for k in sorted(self.opv)]}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(obj, path):
    text = json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n"
    tmp = path + ".tmp"
    if path.endswith(".xz"):
        with lzma.open(tmp, "wt", preset=9) as fh:
            fh.write(text)
    else:
        with open(tmp, "w") as fh:
            fh.write(text)
    os.replace(tmp, path)


def load(path):
    if path.endswith(".xz"):
        with lzma.open(path, "rt") as fh:
            d = json.load(fh)
    else:
        with open(path) as fh:
            d = json.load(fh)
    if d.get("format") != FORMAT:
        raise ValueError("%s is not a %s file" % (path, FORMAT))
    return d


def main(argv):
    red = "--reduce" in argv
    argv = [a for a in argv if a != "--reduce"]
    if len(argv) < 2:
        sys.exit("usage: regroup-skeletons.py [--reduce] OUT INPUT ...")
    out, files = argv[0], argv[1:]
    t0 = time.time()
    C = Census()
    inputs = []
    for f in files:
        n = C.run(f, red, log=lambda s: (print(s), sys.stdout.flush()))
        inputs.append({"name": os.path.basename(f), "sha256": sha256(f), "terms": n})
    dump(C.result(inputs), out)
    print("%s: %d skeletons from %d terms (%d variants), %d closed forms of one_point_value; %.0f s" % (
        out, len(C.skel), C.terms, C.variants, len(C.opv), time.time() - t0))


if __name__ == "__main__":
    main(sys.argv[1:])

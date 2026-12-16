#!/usr/bin/env python3
# L36_lowerpieces.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L36: the 16 pieces of relative orders t and t^2 that enter d3 and d4 one by one (the products of lower-order
# pieces), and the split of the twelve third-order pieces, rebuilt from the term lists of the repository and compared
# with the stored decomposition, recipes, values and per-piece files.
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
"""L36 -- the lower pieces of d3 and d4 and the split of the third-order pieces, rebuilt from the term lists.

Claim (the corrections d3 and d4, the composition): d3 and d4 take the pieces of relative orders t
and t^2 (X1, T1, S1, F2, F2T, Q2, Q2T; X2, T3, S3, F2_1, F2T_1, Q2_1, Q2T_1, K3, K3T) one by one, through the products
of lower-order pieces, so each must be right by itself, not only their combinations w^(1), w^(2) that d2 tests; and
the third-order pieces likewise (instanton/data/d3-pieces3.json, the manifests).  The stored decomposition of the
lower pieces (instanton/data/d2-terms-d3.json.xz, a stored input) and its recipes
(data/d2-jobs-d3.txt.xz) are those that the repository's generators, regrouping and the rules of
instanton/tools/recipes_d3.py give.

Inputs: instanton/higher (generate.py and the generators, gen3.py, reduce.py, regroup3.py, termio.py, d2.py, d3.py,
compose3.py, eval_d3.cpp), instanton/topological/topogen.py with graphs/bin/topologies (built as L14 builds it),
instanton/tools (recipes_d3.py, lowdet_pieces3.py), instanton/tropical/tools (manifest.py, lowlist.py, lowdet.py);
instanton/data/d2-terms-d3.json.xz, d2-jobs-d3.txt.xz, d2-integrals-d3.txt.xz, integrals-d3.json, d3-pieces3.json,
d3-manifest-low.json.xz, d3-manifest-multipoint.json.xz, d3-leaf-d3.json, d3-det.json, d3-x3.json;
instanton/generated/d2-d3.json.  The regrouped list is generate.py regroup's, cached in checks/build/cache as for L16
(about 5 minutes on one core the first time).
What runs:
  (a) the decomposition, exact: the regrouped list of generate.py regroup (the cache of L16) and a second one from the
      Wick generator (gen3.generate for the 16 pieces and orders, reduce.py, regroup3.py at DIM = 3); every term split
      into connected components (recipes_d3.split), each looked up among the stored components (whose keys, in the
      earlier labelling of gen3.canon, are put in its present one first), the coefficient polynomials compared exactly per
      piece and (product of components, subG0); two alterations of the stored decomposition (S3's coefficient of
      component 47 x 1.002; the term of component 91 moved from T3 to T1) must be flagged where they are made;
  (b) the recipes: every quadrature component's recipe written from its graph (recipes_d3.recipe) against the stored
      one after the normal form; every one with a two-point term must be the stored text; the others may differ only
      in the point integrated last;
  (c) the values (eval_d3, -1: the one-point terms; the central setting of the stored run d3R-g0-q12-c160): every
      one-point component from today's recipe, and the radial moments of the stored extra job, against the stored runs;
  (d) the pieces: higher/d2.py's pieces() on the stored decomposition (proven equal to today's in (a)) with today's
      values of (c) and the stored values of the others, at N = 0..4 in both translation gauges, against
      generated/d2-d3.json; and a mis-split of the second-order pieces that keeps w^(2), hence d2, sized
      to move d3(eta, N = 4, dd) by one sigma (higher/compose3.py, d3.py's engine): d2 unchanged, d3
      moved by one sigma, and every piece it touches flagged by the comparison of (d);
  (e) the third order: L16's sequence into a temporary directory (manifest.py, lowlist.py, eval_d3 on the one-point
      factors and moments on three grids, lowdet.py), then tools/lowdet_pieces3.py on it, against data/d3-pieces3.json
      in the gauges dd and gd (the columns lambda = 1/4, 1/2 need eval_d3 -lam, which the repository has not: they are
      neither rebuilt nor compared; the script is given the dd runs in their place); and the split checked by this
      script's own code: every term of the twelve third-order pieces of the regrouped list split into components, its
      one-point factors recognised (recipes_d3.weight), and its per-piece coefficients evaluated here, against the uses
      of data/d3-manifest-low.json.xz, the integrals of d3-manifest-multipoint.json.xz and the deterministic and
      line-free uses of the rebuilt low-raw.json; the ten recipes of the one-point factors against recipes_d3's.
REBAR_L36_FULL=1: (c) also on the 143 components with a two-point term (one eval_d3 run of the whole job: 45 to 65
minutes on one thread, 350 MB), and (d) with every value recomputed; the 38 components whose coefficients all vanish
at cb1 = cb2 = cb3 = 0 (they enter no piece in MPR's scheme; four of them, 269, 272, 275, 277, reproduce the stored
run only to about 1e-8) are reported, not asserted.
PASS: (a) both lists: every coefficient identical, every stored component used, none new; both alterations flagged
where made and nowhere else; (b) every component compiled, every recipe with a two-point term the stored text; (c)
every recomputed component within 1e-10 relative of the stored run, the moments within 1e-12; (d) every piece within
1e-9 max(1, |value|) of generated/d2-d3.json, its coefficients of the multi-point integrals within 1e-12; the
mis-split: d2 within 1e-9, d3 moved by 1 sigma within 1%, every touched piece out of the tolerance by more than ten
times; (e) the O_k, the constants and the deterministic part of every piece in dd and gd within 1e-12 max(1, |value|)
(their errors, spreads of three radial grids in which the last bits of the grids' values are amplified, within
1e-3 of themselves + 1e-12 max(1, |value|): glibc 2.43 moved them by up to 2.3e-5 of themselves), lowdet_pieces3's
proof within its own bounds (1e-9); every third-order term found,
with its one-point factors, and its per-piece coefficients within 1e-12 of its largest.  Without g++: if eval_d3
cannot be built, (c), (e) and today's values in (d) do not run; if graphs/bin/topologies cannot be built, (a) has the
Wick list alone and (e) does not run; SKIP if the rest passes.  The tolerances are stated, not derived from the stored
errors: those of the one-point integrals (the spread of three variant runs) are smaller than the difference between two
equivalent recipes, up to 41 times at 1e-13 to 3e-12 relative.
"""
import io
import json
import lzma
import os
import shutil
import sys
import tempfile
import time
from contextlib import redirect_stdout
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
sys.setrecursionlimit(10000)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the 16 lower pieces of d3 and d4 and the split of the third-order pieces rebuilt from the term lists: the "
         "decomposition exactly, the recipes, the values, the pieces; a d2-preserving mis-split flagged")
QUICK = False
INST = os.path.join(C.ROOT, "instanton")
DATA = os.path.join(INST, "data")
sys.path.insert(0, C.HIGHER)
LOWER = ("X1", "T1", "S1", "F2", "F2T", "Q2", "Q2T", "X2", "T3", "S3", "F2_1", "F2T_1", "Q2_1", "Q2T_1", "K3", "K3T")
SECOND = ("X2", "T3", "S3", "F2_1", "F2T_1", "Q2_1", "Q2T_1", "K3", "K3T")
THIRD = ("X3", "T5", "S5", "F2_2", "F2T_2", "Q2_2", "Q2T_2", "K3_1", "K3T_1", "K4", "K4T", "K4TT")
OFFSET = 100000
EVAL = ["-g", "0", "-L", "320", "-q", "12", "12", "10", "-c", "40,80,160"]
WS = ("w2", "w4", "w2p")


def read_eval(path, nl=3):
    out = {}
    for line in open(path):
        if line.strip() and not line.startswith("#"):
            p = line.split()
            out[int(p[0])] = [(float(p[1]), float(p[2])), (float(p[3 + nl]), float(p[4 + nl]))]
    return out


def poly_json(Poly, cj):
    p = Poly()
    for c, mono in cj:
        p = p + Poly({tuple(sorted(mono.items())): Fr(c)})
    return p


def decompose(R, RC, bykey, EMPTY):
    """{piece: {(component ids, subG0): Poly}} of a regrouped list, and the keys of the components it uses"""
    out, used, new = {}, {}, 0
    for pc in LOWER:
        acc = out[pc] = {}
        for (key, sub), c in R[pc].items():
            ids = ()
            if key != EMPTY:
                ids = []
                for ck in RC.split(key):
                    i = bykey.get(repr(ck))
                    if i is None:
                        new += 1
                        i = -new                        # a component that the stored list does not have
                    else:
                        used[i] = (ck, bool(sub))
                    ids.append(i)
                ids = tuple(sorted(ids))
            k = (ids, bool(sub))
            acc[k] = acc[k] + c if k in acc else c
    return out, used, new


def compare(a, b, Poly):
    """{piece: [keys whose polynomials differ]} of two decompositions"""
    out = {}
    for pc in LOWER:
        bad = [k for k in set(a[pc]) | set(b[pc]) if a[pc].get(k, Poly()) != b[pc].get(k, Poly())]
        if bad:
            out[pc] = bad
    return out


def wick_list(tmp):
    """the 16 lower pieces from the Wick generator, reduced and regrouped in d = 3 (DIM = 3): the regrouped list"""
    import gen3 as G3
    import reduce as RD
    import regroup3 as RG3
    from termio import dump_terms
    want = {k: v for k, v in G3.PIECES.items() if v in LOWER}
    verts = G3.vertices(6, False)
    res = {}
    for q, (src, ords, r2) in G3.QUANTITIES.items():
        for o in ords:
            if (q, o) in want:
                res.setdefault(q, {})[o] = list(G3.generate(src, o, verts, {}, r2).values())
    red = os.path.join(tmp, "wick-red.json")
    dump_terms(red, RD.reduce_all(res), False, "checks/L36_lowerpieces.py")
    out = os.path.join(tmp, "wick-regrouped.json")
    with redirect_stdout(io.StringIO()):
        st = RG3.main([red, ",".join(LOWER), "--save", out])
    return out, st


def main():
    t0 = time.time()
    full = os.environ.get("REBAR_L36_FULL") == "1"
    from poly import Poly
    from termio import load_regrouped, EMPTY_KEY
    RC = C.load("recipes_d3", os.path.join(INST, "tools", "recipes_d3.py"))
    D2 = C.load("d2", os.path.join(C.HIGHER, "d2.py"))
    D3 = C.load("d3", os.path.join(C.HIGHER, "d3.py"))
    C3 = sys.modules["compose3"]
    checks, skip = {}, []
    # ------------------------------------------------------------------------------------- (a) the decomposition
    T, keyof = RC.load_decomposition(os.path.join(DATA, "d2-terms-d3.json.xz"))
    bykey = {repr(k): i for i, k in keyof.items()}
    black = set(T["black_boxes"])
    stored = {pc: {} for pc in LOWER}
    for pc in LOWER:
        for coeff, ids, sub in T["pieces"][pc]:
            k = (tuple(sorted(ids)), bool(sub))
            stored[pc][k] = stored[pc].get(k, Poly()) + poly_json(Poly, coeff)
    # the production list (generate.py delta: topogen.py on graphs/bin/topologies, as L14 builds it) and its
    # regrouping, cached as for L16; without the binary, the Wick list alone, and no third order
    t1 = time.time()
    st, so, se = C.run(["make", "-s", "-C", os.path.join(C.ROOT, "graphs"), "bin/topologies"])
    terms, R = None, None
    if st:
        skip.append("g++ (graphs/bin/topologies)")
        print("(a) graphs/bin/topologies cannot be built: the Wick list alone, no third order")
    else:
        terms = C.higher_terms("regroup")
        R = load_regrouped(os.path.join(terms, "regrouped3-d3.json"))
    with tempfile.TemporaryDirectory() as tmp:
        wpath, wst = wick_list(tmp)
        RW = load_regrouped(wpath)
    routes = {"topological (generate.py regroup)": R, "Wick (gen3, reduce, regroup3)": RW}
    routes = {k: v for k, v in routes.items() if v is not None}
    used = None
    ok_a = len(bykey) == len(keyof) and wst == 0
    for name, L in routes.items():
        dec, u, new = decompose(L, RC, bykey, EMPTY_KEY)
        diff = compare(dec, stored, Poly)
        nent = sum(len(v) for v in dec.values())
        print("(a) %s: %d entries in the 16 pieces, %s; stored components used %d of %d, new %d" % (
            name, nent, "all identical to the stored polynomials" if not diff else "DIFFERENT in %s" % sorted(diff),
            len(u), len(keyof), new))
        ok_a = ok_a and not diff and len(u) == len(keyof) and not new
        if used is None:
            used, decomp = u, dec
    # the alterations
    mut = {pc: dict(v) for pc, v in stored.items()}
    k47, k91 = ((47,), False), ((91,), False)
    mut["S3"][k47] = mut["S3"][k47] * Fr(1002, 1000)
    mut["T1"][k91] = mut["T1"].get(k91, Poly()) + mut["T3"].pop(k91)
    flagged = compare(decomp, mut, Poly)
    ok_m = sorted(flagged) == ["S3", "T1", "T3"] and all(len(v) == 1 for v in flagged.values())
    print("(a) alterations (S3's coefficient of component 47 x 1.002; component 91 moved from T3 to T1): flagged in %s"
          % ", ".join("%s (%d)" % (p, len(v)) for p, v in sorted(flagged.items())))
    print("    %.0f s" % (time.time() - t1))
    checks["decomposition"] = ok_a
    checks["alterations flagged"] = ok_m
    # ------------------------------------------------------------------------------------------- (b) the recipes
    jobs = RC.read_jobs(os.path.join(DATA, "d2-jobs-d3.txt.xz"))
    mine, refused, same, onept = {}, [], 0, set()
    for i, (ck, sub) in sorted(used.items()):
        if i in black:
            continue
        try:
            mine[i] = RC.recipe(ck, sub)
        except RC.Refused as ex:
            refused.append((i, str(ex)))
            continue
        st = jobs["job-d3"].get(i)
        s = st is not None and RC.normal(mine[i]) == RC.normal(st)
        same += s
        two = any(l.startswith("T2 ") for l in mine[i])
        if not two:
            onept.add(i)
        if not s and two:
            refused.append((i, "a two-point recipe different from the stored one"))
    print("(b) recipes written from the graphs: %d of %d quadrature components; the stored text (normal form): %d; "
          "different: %d, all one-point (the point integrated last); refused or different with a two-point term: %d%s"
          % (len(mine), len(used) - len(black & set(used)), same, len(mine) - same, len(refused),
             "" if not refused else " %s" % refused[:3]))
    checks["recipes"] = not refused and len(mine) == len(used) - len(black & set(used)) == len(jobs["job-d3"])
    # ---------------------------------------------------------------------------------------------- (c) the values
    runs = D2.read_integrals()
    central = runs["d3R-g0-q12-c160"]
    vals = {i: list(v) for i, v in central.items()}
    extra = runs["d3-extra-g0"]
    exe = C.eval_d3()
    today = None
    if not exe:
        skip.append("g++ (eval_d3)")
        print("(c) eval_d3 cannot be built: the values, today's pieces and the third order do not run")
    else:
        t1 = time.time()
        comps = sorted(mine) if full else sorted(onept)
        job = {OFFSET + i: mine[i] for i in comps}
        job.update(jobs["job-d3-extra"])
        with tempfile.TemporaryDirectory() as tmp:
            RC.write_job(os.path.join(tmp, "job.txt"), job)
            st, so, se = C.run([exe, os.path.join(tmp, "job.txt"), os.path.join(tmp, "out.txt")] + EVAL
                               + ["-t", C.THREADS] + ([] if full else ["-1"]))
            if st:
                C.verdict("L36", False, "eval_d3 failed: %s" % se[-500:])
            today = read_eval(os.path.join(tmp, "out.txt"))
        cbonly = set()
        if full:
            for pc in LOWER:
                for (ids, sub), c in stored[pc].items():
                    for i in ids:
                        cbonly.add(i)
            for pc in LOWER:
                for (ids, sub), c in stored[pc].items():
                    if not c.subs({"cb1": 0, "cb2": 0, "cb3": 0}).iszero():
                        cbonly.difference_update(ids)
        worst = {"same": 0.0, "rewritten": 0.0, "cb1": 0.0}
        for i in comps:
            kind = "cb1" if i in cbonly else \
                "same" if RC.normal(mine[i]) == RC.normal(jobs["job-d3"][i]) else "rewritten"
            for g in (0, 1):
                x, y = today[OFFSET + i][g][0], central[i][g][0]
                worst[kind] = max(worst[kind], abs(x - y) / max(abs(y), 1e-12))
                vals[i][g] = today[OFFSET + i][g]
        # the extra job: radial moments and identities whose value is 0 to 1e-14 (relative to max(1, |value|))
        wm = max(abs(today[i][0][0] - extra[i][0][0]) / max(1.0, abs(extra[i][0][0])) for i in jobs["job-d3-extra"])
        print("(c) eval_d3%s on %d components (%s): largest relative difference from the stored run %.1e (recipe the "
              "stored text), %.1e (rewritten)%s; the %d radial moments and checks of the extra job %.1e; %.0f s" % (
                  "" if full else " -1", len(comps), "all" if full else "one-point", worst["same"], worst["rewritten"],
                  "; the %d with coefficients that vanish with cb1 %.1e (reported)" % (len(cbonly), worst["cb1"])
                  if full else "", len(jobs["job-d3-extra"]), wm, time.time() - t1))
        checks["values"] = max(worst["same"], worst["rewritten"]) <= 1e-10 and wm <= 1e-12
        extra = {i: today[i] for i in jobs["job-d3-extra"]}
    # ---------------------------------------------------------------------------------------------- (d) the pieces
    t1 = time.time()
    d2j = json.load(open(os.path.join(INST, "generated", "d2-d3.json")))
    sym, _ = D2.constants(extra)
    worst_p, worst_c, rebuilt = 0.0, 0.0, {}
    for N in range(5):
        for g, gn in enumerate(D2.GAUGES):
            P = D2.pieces(N, g, vals, T, black, sym)
            for pc in LOWER:
                v, e, cb = d2j["N"][str(N)][gn]["pieces"][pc]
                x = P[pc][0]
                rebuilt[pc, N, gn] = x.v
                worst_p = max(worst_p, abs(x.v - v) / max(1.0, abs(v)))
                worst_c = max([worst_c] + [abs(x.c.get(int(k), 0.0) - c) for k, c in cb.items()]
                              + [abs(c) for k, c in x.c.items() if str(k) not in cb])
    print("(d) the 16 pieces x 5 N x 2 gauges (%s values) against generated/d2-d3.json: largest |difference| / "
          "max(1, |value|) %.1e; the coefficients of the multi-point integrals %.1e" % (
              "the stored" if today is None else "all today's" if full else "today's one-point and the stored",
              worst_p, worst_c))
    checks["pieces"] = worst_p <= 1e-9 and worst_c <= 1e-12
    # the mis-split that keeps d2
    d3l = json.load(open(os.path.join(DATA, "d3-leaf-d3.json")))
    N, g, f = 4, "dd", "eta"
    sy = d2j["constants"]
    I1, J1 = sy["I1"], sy["J1"]
    low, _ = D3.lower_pieces(d2j, N, g)

    def d123(lo):
        q = dict(lo)
        q.update({p: d3l["N"][str(N)][g]["pieces3"][p][0] for p in C3.THIRD})
        w = C3.compose(N, q, I1, J1)
        return D3.engine(N, {x: list(w[x]) for x in WS}, sy)[f + "_paper"]
    w0 = C3.compose(N, dict(low, **{p: 0.0 for p in C3.THIRD}), I1, J1)
    A = []
    for p in SECOND:
        q1 = dict(low, **{x: 0.0 for x in C3.THIRD})
        q1[p] += 1.0
        w1 = C3.compose(N, q1, I1, J1)
        A.append([w1[x][2] - w0[x][2] for x in WS])
    A = [[A[k][r] for k in range(len(SECOND))] for r in range(3)]             # 3 x 9
    grad = []
    for p in SECOND:
        h = 1e-6 * max(1.0, abs(low[p]))
        grad.append((d123(dict(low, **{p: low[p] + h}))[2] - d123(dict(low, **{p: low[p] - h}))[2]) / (2 * h))
    pr = project_null(A, grad)
    s3 = d3l["N"][str(N)][g]["d3"][f]["error"]
    eps = s3 / sum(abs(x) * abs(low[p]) for x, p in zip(pr, SECOND))
    delta = project_null(A, [eps * abs(low[p]) * (1 if x > 0 else -1 if x < 0 else 0) for x, p in zip(pr, SECOND)])
    e0 = d123(low)
    e1 = d123(dict(low, **{p: low[p] + dlt for p, dlt in zip(SECOND, delta)}))
    shift = (e1[2] - e0[2]) / s3
    mp = d2j["multipoint"]
    nflag = 0
    for p, dlt in zip(SECOND, delta):
        h = "gd" if p == "X2" else g
        v, e, cb = d2j["N"][str(N)][h]["pieces"][p]
        x = rebuilt[p, N, h] + sum(c * mp[i]["continuum"][h][0] for i, c in cb.items())
        nflag += abs(x - (low[p] + dlt)) > 10 * 1e-9 * max(1.0, abs(low[p]))
    print("(d) a mis-split of the second-order pieces keeping w^(2) (d2 moves %.1e), %.2f%% of their content: d3(eta, "
          "N = 4, dd) moves by %.4f sigma; flagged in %d of the %d pieces it touches; %.0f s" % (
              e1[1] - e0[1], 100 * eps, shift, nflag, len(SECOND), time.time() - t1))
    checks["mis-split flagged"] = abs(e1[1] - e0[1]) <= 1e-9 and abs(shift - 1) <= 0.01 and nflag == len(SECOND)
    # ------------------------------------------------------------------------------------------ (e) the third order
    if exe and R is not None:
        t1 = time.time()
        checks.update(third(RC, exe, terms, R, Poly))
        print("(e) %.0f s" % (time.time() - t1))
    failed = [k for k, v in checks.items() if not v]
    C.verdict("L36", not failed, "decomposition of the 16 pieces exact in %d lists (%d components), alterations "
              "flagged; %d recipes, %d the stored text; values %s; pieces to %.0e; mis-split of %.2f%% flagged in "
              "%d/%d; %s; %.0f s%s" % (len(routes), len(keyof), len(mine), same, "not recomputed" if today is None else
                                "to 1e-10" + (" (all)" if full else " (one-point)"), worst_p, 100 * eps, nflag,
                                len(SECOND), "third order checked" if exe and R is not None else
                                "third order not run", time.time() - t0, ("; failed: " + ", ".join(failed))
                                if failed else ""), skip=", ".join(skip) if skip else None)


def project_null(A, v):
    """the projection of v on the null space of the rows of A (Gram-Schmidt on the rows; standard library)"""
    basis = []
    for row in A:
        r = list(row)
        for b in basis:
            c = sum(x * y for x, y in zip(r, b))
            r = [x - c * y for x, y in zip(r, b)]
        n = sum(x * x for x in r) ** 0.5
        if n > 1e-12 * max(1.0, sum(x * x for x in row) ** 0.5):
            basis.append([x / n for x in r])
    out = list(v)
    for b in basis:
        c = sum(x * y for x, y in zip(out, b))
        out = [x - c * y for x, y in zip(out, b)]
    return out


def third(RC, exe, terms, R, Poly):
    """(e): L16's sequence, lowdet_pieces3.py in dd and gd, and the split of the third-order pieces"""
    out = {}
    tools = os.path.join(C.TROPICAL, "tools")
    with tempfile.TemporaryDirectory() as P:
        env = dict(C.ENV, REBAR_TERMS=terms, REBAR_TROPICAL_OUT=P)

        def tool(path, *args):
            st, so, se = C.run([sys.executable, "-B", path] + list(args), env=env)
            if st:
                C.verdict("L36", False, "%s failed: %s" % (os.path.basename(path), se[-1000:]))
            return so

        def ev(job, res, grid):
            st, so, se = C.run([exe, os.path.join(P, "cpu", job), os.path.join(P, "cpu", res), "-g", str(grid), "-t",
                                C.THREADS])
            if st:
                C.verdict("L36", False, "eval_d3 %s failed: %s" % (job, se[-500:]))
        tool(os.path.join(tools, "manifest.py"), "2")
        tool(os.path.join(tools, "lowlist.py"), "job")
        ev("msym-job.txt", "msym-g0.txt", 0)
        tool(os.path.join(tools, "lowlist.py"))
        for g in range(3):
            ev("onept-job.txt", "onept-grid%d.txt" % g, g)
        tool(os.path.join(tools, "lowdet.py"), "job")
        for g in range(3):
            ev("moments-job.txt", "moments-grid%d.txt" % g, g)
        tool(os.path.join(tools, "lowdet.py"))
        # lowdet_pieces3.py needs the lambda = 1/4, 1/2 runs (eval_d3 -lam, not in the repository): the dd runs stand in
        # for them, and those columns are not compared
        lam = os.path.join(P, "lam")
        os.makedirs(lam)
        for g in range(3):
            for l in ("0.25", "0.5"):
                shutil.copy(os.path.join(P, "cpu", "onept-grid%d.txt" % g),
                            os.path.join(lam, "onept-g%d-lam%s.txt" % (g, l)))
        os.makedirs(os.path.join(P, "tools"))
        shutil.copy(os.path.join(tools, "lowdet.py"), os.path.join(P, "tools", "lowdet.py"))
        so = tool(os.path.join(INST, "tools", "lowdet_pieces3.py"), P, lam, INST, os.path.join(P, "pieces3.json"))
        A = json.load(open(os.path.join(P, "pieces3.json")))
        raw = json.load(open(os.path.join(P, "manifest", "low-raw.json")))
        omap = json.load(open(os.path.join(P, "cpu", "onept-map.json")))
    B = json.load(open(os.path.join(DATA, "d3-pieces3.json")))
    wo = max(abs(A["onept"][g][k] - B["onept"][g][k]) / max(1.0, abs(B["onept"][g][k])) for g in ("dd", "gd")
             for k in B["onept"][g])
    woe = max(abs(A["onept_error"][g][k] - B["onept_error"][g][k]) / max(1e-300, abs(B["onept_error"][g][k]))
              for g in ("dd", "gd") for k in B["onept"][g])
    toe = max(abs(A["onept_error"][g][k] - B["onept_error"][g][k]) /
              (1e-3 * abs(B["onept_error"][g][k]) + 1e-12 * max(1.0, abs(B["onept"][g][k])))
              for g in ("dd", "gd") for k in B["onept"][g])
    wc = max(abs(A["pieces_constants"][p][N] - B["pieces_constants"][p][N]) / max(1.0, abs(B["pieces_constants"][p][N]))
             for p in B["pieces_constants"] for N in range(5))
    wd = max(abs(A["det"][g][p]["value"][N] - B["det"][g][p]["value"][N]) / max(1.0, abs(B["det"][g][p]["value"][N]))
             for g in ("dd", "gd") for p in B["det"][g] for N in range(5))
    wde = max(abs(A["det"][g][p]["error"][N] - B["det"][g][p]["error"][N]) / abs(B["det"][g][p]["error"][N])
              for g in ("dd", "gd") for p in B["det"][g] for N in range(5) if B["det"][g][p]["error"][N])
    tde = max(abs(A["det"][g][p]["error"][N] - B["det"][g][p]["error"][N]) /
              (1e-3 * abs(B["det"][g][p]["error"][N]) + 1e-12 * max(1.0, abs(B["det"][g][p]["value"][N])))
              for g in ("dd", "gd") for p in B["det"][g] for N in range(5))
    pf = A["proof"]
    okproof = max(pf["det_functions_max_abs_dev"], pf["constants_max_abs_dev"], pf["low_coef_max_rel_dev"],
                  pf["x3_low_max_rel_dev"], pf["x3_det_max_abs_dev"]) <= 1e-9
    print("(e) tools/lowdet_pieces3.py on L16's sequence, against data/d3-pieces3.json (dd, gd; lambda = 1/4, 1/2 not "
          "compared): O_k %.1e (errors %.1e of themselves, %.2g of their tolerance), constants %.1e, deterministic "
          "part %.1e (errors %.1e, %.2g of their tolerance); its proof: det.json %.1e, low coefficients %.1e, X3 %.1e "
          "%.1e" % (wo, woe, toe, wc, wd, wde, tde, pf["det_functions_max_abs_dev"], pf["low_coef_max_rel_dev"],
              pf["x3_low_max_rel_dev"], pf["x3_det_max_abs_dev"]))
    out["pieces3 (dd, gd)"] = max(wo, wc, wd) <= 1e-12 and toe <= 1 and tde <= 1 and okproof
    # the split, by this script's own code
    js = json.load(open(os.path.join(DATA, "integrals-d3.json")))["constants"]
    K = {k: float(js[k]) for k in ("A", "I1", "I2", "I4", "J1", "H3")}
    K.update({k: float(v) for k, v in raw["msym"].items()})
    odef = {(tuple(v["M"]), v["nH"], v["nHT"]): k for k, v in omap.items()}
    nok = sum(RC.normal(RC.recipe(RC.recanon([[["M:%d:%d:%d" % tuple(v["M"])]], [[0, 0, "H"]] * v["nH"]
                                               + [[0, 0, "HT"]] * v["nHT"], [], []]), False))
              == RC.normal(["T1 1 " + v["expr"]]) for v in omap.values())
    mine = {}
    from termio import EMPTY_KEY
    for pc in THIRD:
        for (key, sub), c in R[pc].items():
            if key == EMPTY_KEY:
                continue
            vals = []
            for N in range(5):
                x = dict(K, N=float(N), cb1=0.0, cb2=0.0, cb3=0.0, cb4=0.0)
                vals.append(float(c.value(x)))
            ones = []
            for ck in RC.split(key):
                pts, e, r2 = RD_expand(ck)
                if len(pts) == 1 and all(i == j for i, j, t in e) and not r2:
                    m, labs = RC.weight(pts[0])
                    ones.append(odef.get((m, sum(t == "H" for _, _, t in e), sum(t == "HT" for _, _, t in e)), "new"))
            ent = mine.setdefault((repr(key), bool(sub)), {"ones": sorted(ones), "pieces": {}})
            ent["pieces"][pc] = vals
    stored = []
    with lzma.open(os.path.join(DATA, "d3-manifest-low.json.xz"), "rt") as fh:
        man = json.load(fh)["specs"]
    ids = set(s["id"] for s in man)
    stored += [(u["key_gen3"], u["sub"], u["onept"], u["pieces"]) for s in man for u in s["uses"]]
    stored += [(u["key_gen3"], u["sub"], u["onept"], u["pieces"]) for s in raw["specs"] if s["id"] not in ids
               for u in s["uses"]]
    stored += [(d["key_gen3"], d["sub"], d["onept"], d["pieces"]) for d in raw["det_integrals"]]
    with lzma.open(os.path.join(DATA, "d3-manifest-multipoint.json.xz"), "rt") as fh:
        stored += [(x["key_gen3"], x["sub"], None, x["pieces"]) for x in json.load(fh)["integrals"]]
    missing = wrong1 = 0
    worst, seen = 0.0, set()
    for kg, sub, ones, pcs in stored:
        m = mine.get((kg, bool(sub)))
        if m is None:
            missing += 1
            continue
        seen.add((kg, bool(sub)))
        if ones is not None and sorted(map(str, ones)) != m["ones"]:
            wrong1 += 1
        scale = max([abs(y) for v in list(m["pieces"].values()) + list(pcs.values()) for y in v] + [1e-300])
        for p in set(pcs) | set(m["pieces"]):
            worst = max([worst] + [abs(x - y) / scale for x, y in zip(m["pieces"].get(p, [0.0] * 5),
                                                                       pcs.get(p, [0.0] * 5))])
    left = len(set(mine) - seen)
    print("(e) the split of the third-order pieces (own code): %d terms of the list, %d stored uses and integrals; not "
          "found %d, left over %d, one-point factors different %d; per-piece coefficients to %.1e of the term's "
          "largest; the %d recipes of the one-point factors: %d as recipes_d3 writes them" % (
              len(mine), len(stored), missing, left, wrong1, worst, len(omap), nok))
    out["third-order split"] = not missing and not left and not wrong1 and worst <= 1e-12 and nok == len(omap)
    return out


def RD_expand(key):
    import reduce as RD
    return RD.expand(key)


if __name__ == "__main__":
    main()

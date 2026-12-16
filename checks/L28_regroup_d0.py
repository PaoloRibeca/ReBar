#!/usr/bin/env python3
# L28_regroup_d0.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L28: the renormalised regrouping of the term list of d3 (instanton/higher/regroup3.py), run by its own
# functions in d = 0, gives the exact pieces and the exact w's of the zero-dimensional model; and regroup3.py exits
# with status 1 when a divergent part is left.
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
"""L28 -- the regrouping of the term list of d3 in d = 0, and the exit status of regroup3.py.

Claim (the independent evaluations): the regrouping of the O(t^1..t^3) term
list, from which the manifests of d3 follow (check L16), is exact where the answer is known: run with DIM = 0 by its
own functions on the reduced list, it gives each of the 28 pieces of orders 1 to 3 in exact rationals,
N = 1..6, with the MPR counterterm, equal to the same reduced list evaluated by the rules of check L9 (which L9 proves
equal to the direct Laplace expansion), both with the g0, k0 monomials and with the finite parts alone, as the
regrouped list stores them; and the w's composed from them (compose3.py) equal d0direct3.direct exactly.  regroup3.py, which
prints "SOME DIVERGENT PARTS DO NOT CANCEL" when a divergent part is left, then exits with status 1 (0 when they
cancel).
Inputs: instanton/higher (generate.py delta: terms3-red.json, cached in checks/build/cache/higher-*; regroup3.py,
reduce.py, gen3.py, compose3.py, d0direct3.py, poly.py, termio.py).
What runs:
  (a) per piece of the reduced list: the terms that can be nonzero in d = 0 (no indexed factor, no (x - y)^2, no
      x-dependent weight: their regrouped image vanishes in d = 0 too, and regroup3's angular averages divide by d)
      regrouped as regroup3.main regroups them (the constants of X, the counterterm substitution, the self-loops,
      the sunsets and melons), with DIM = 0; the regrouped keys valued in d = 0 (Phi = 1, L = -1/2, L_T = 0, G0 =
      1, H = -3/2, H_T = -1, Y = prod K - 1, R = 0, W = prod K - 1 - sum H, M:a:b:c = [b = c = 0]) with g0 = k0 = 1,
      A = 1/4, I_k = 1, J1 = H3 = 0, c1 = -(N + 2), c2 = 2 (N + 2), c3 = c4 = 0; against L9's value of the reduced
      terms, for N = 1..6; then compose3 against d0direct3.direct (orders 1..3 of f, w2, w4);
  (b) regroup3.py (a subprocess) on two lists written by termio.py: the piece X1 of the reduced list, whose
      divergent parts cancel (exit 0), and the same without one term whose counterterm substitution has a divergent
      part (exit 1, with the message).
PASS: (a) every piece and N exact, with and without the g0, k0 monomials, and the composed w's exact; (b) the two exit
statuses and messages.  About 80 s (the term lists, if not cached, 1 minute more).
"""
import os
import subprocess
import sys
import tempfile
import time
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
sys.setrecursionlimit(10000)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the regrouping of the term list of d3 (regroup3.py) run in d = 0 gives the 28 exact pieces and "
         "the exact w's; regroup3.py exits 1 when a divergent part is left")
QUICK = False
sys.path.insert(0, C.HIGHER)
ZERO = {"LapPhi", "x2", "xdPhi", "ddPhi", "dPhi", "xPhi", "xxdPhi", "gradPhi2"}
INDEXED = ("dPhi", "ddPhi", "xPhi", "xxdPhi")
K = {"L": Fr(-1, 2), "LT": Fr(0), "G0": Fr(1)}
HV = {"L": Fr(-3, 2), "LT": Fr(-1)}
NS = range(1, 7)


def factor_val(f):
    n = f[0]
    if n in ZERO or n in INDEXED:
        return Fr(0)
    if n == "Phi" or (n.startswith("Phi") and n[3:].isdigit()):
        return Fr(1)
    if n.startswith("M:"):
        a, b, c = (int(x) for x in n[2:].split(":"))
        return Fr(1) if b == 0 and c == 0 else Fr(0)
    raise KeyError(n)


def val_regrouped(RD, key, sub):
    """the d = 0 value of a regrouped key"""
    desc, edges, r2, chains = key
    if not desc:
        return Fr(1)
    if r2 or chains:
        return Fr(0)
    pts, edges, r2 = RD.expand(key)
    v = Fr(1)
    for fs in pts:
        for f in fs:
            v *= factor_val(f)
            if v == 0:
                return v
    plain = Fr(1)
    for i, j, t in edges:
        if t in K and not (i == j):
            plain *= K[t]
        elif t == "H":
            v *= HV["L"]
        elif t == "HT":
            v *= HV["LT"]
        elif t == "R":
            v *= 0
        elif t.startswith("Y:"):
            p = Fr(1)
            for c in t[2:].split("."):
                p *= K[c]
            v *= p - 1
        elif t.startswith("W:"):
            p, hs = Fr(1), Fr(0)
            for c in t[2:].split("."):
                p *= K[c]
                hs += HV[c]
            v *= p - 1 - hs
        else:
            raise KeyError(t)
    return v * (plain - (1 if sub else 0))


def coef_d0(c, N):
    """a coefficient of the regrouping in d = 0 (MPR counterterm, g0 = k0 = 1)"""
    vals = {"N": Fr(N), "g0": Fr(1), "k0": Fr(1), "A": Fr(1, 4), "J1": Fr(0), "H3": Fr(0), "d": Fr(0), "sr": Fr(0),
            "cb1": Fr(0), "cb2": Fr(0), "cb3": Fr(0), "cb4": Fr(0), "cb5": Fr(0), "c5": Fr(0), "gam": Fr(1),
            "c1": Fr(-(N + 2)), "c2": Fr(2 * (N + 2)), "c3": Fr(0), "c4": Fr(0)}
    tot = Fr(0)
    for m, x in c.t.items():
        y = Fr(x)
        for s, e in m:
            if s in vals:
                y *= vals[s] ** e
            elif s.startswith("I") and s[1:].isdigit():
                pass
            elif s.startswith("M_"):
                a, b, cc = (int(z) for z in s[2:].split("_"))
                y *= Fr(1) if b == 0 and cc == 0 else Fr(0)
            else:
                raise KeyError(s)
        tot += y
    return tot


def regroup_piece(G3, RG, RD, Poly, ts, q, o):
    """regroup3.main's loop for one piece, with DIM = 0, the g0, k0 monomials kept"""
    acc = {}
    cst = G3.constants().get(o, Poly()) if q == "X" else Poly()
    cst = RG.cterm_subs(cst)
    if not cst.iszero():
        acc[(((), (), (), ()), False)] = cst
    for t in ts:
        pts, edges, r2 = RD.expand(t.key) if t.key[0] else ([], [], [])
        coeff = RG.cterm_subs(t.coeff)
        if not pts:
            k = (((), (), (), ()), False)
            acc[k] = acc.get(k, Poly()) + coeff
            continue
        for x in RG.split_selfloops([list(f) for f in pts], edges, r2, coeff, t.subG0):
            RG.add_reduced(acc, *x)
    for _ in range(6):
        new, changed = {}, False
        for (key, sub), c in acc.items():
            if c.iszero():
                continue
            pts, edges, r2 = RD.expand(key) if key[0] else ([], [], [])
            res = RG.split_sunsets(pts, edges, r2, c, sub) if pts else None
            if res is None:
                new[(key, sub)] = new.get((key, sub), Poly()) + c
            else:
                changed = True
                for x in res:
                    RG.add_reduced(new, *x)
        acc = new
        if not changed:
            break
    return {k: v for k, v in acc.items() if not v.iszero()}


def part_a(terms):
    G3 = C.load("gen3", os.path.join(C.HIGHER, "gen3.py"))
    RG = C.load("regroup3", os.path.join(C.HIGHER, "regroup3.py"))
    RD = C.load("reduce", os.path.join(C.HIGHER, "reduce.py"))
    C3 = C.load("compose3", os.path.join(C.HIGHER, "compose3.py"))
    DD = C.load("d0direct3", os.path.join(C.HIGHER, "d0direct3.py"))
    L9 = C.load("L9_d0third", os.path.join(os.path.dirname(os.path.abspath(__file__)), "L9_d0third.py"))
    Poly = sys.modules["poly"].Poly
    RG.DIM[0] = 0
    ok = True
    regr, fin = {}, {}
    print("(a) the regrouping (regroup3's functions, DIM = 0) against L9's d = 0 values, N = 1..6:")
    for q, byo in terms.items():
        for o, ts in byo.items():
            pc = G3.PIECES[(q, o)]
            ex = {N: sum((coef_d0(RG.cterm_subs(t.coeff), N) * L9.value_d0(t.key, t.subG0, Fr(0)) for t in ts), Fr(0))
                  + (coef_d0(RG.cterm_subs(G3.constants().get(o, Poly())), N) if q == "X" else Fr(0)) for N in NS}
            keep = [t for t in ts if not (t.key[3] or t.key[2] or any(f in ZERO for d in t.key[0] for f in d))]
            acc = regroup_piece(G3, RG, RD, Poly, keep, q, o)
            rv = {N: sum((coef_d0(c, N) * val_regrouped(RD, k[0], k[1]) for k, c in acc.items()), Fr(0)) for N in NS}
            fv = {}
            for N in NS:
                s = Fr(0)
                for k, c in acc.items():
                    f = Poly({m: v for m, v in c.t.items() if not any(sy in ("g0", "k0") for sy, _ in m)})
                    s += coef_d0(f, N) * val_regrouped(RD, k[0], k[1])
                fv[N] = s
            regr[pc], fin[pc] = rv, fv
            good = all(rv[N] == ex[N] and fv[N] == ex[N] for N in NS)
            ok = ok and good
            print("  %-6s %4d reduced terms (%4d nonzero in d = 0 possible) -> %4d regrouped: %s; N = 1: %s" % (
                pc, len(ts), len(keep), len(acc), "exact" if good else "MISMATCH", ex[1]))
    RG.DIM[0] = 3
    for N in NS:
        for name, P in (("regrouped", regr), ("finite parts", fin)):
            w = C3.compose(N, {pc: P[pc][N] for pc in P}, Fr(1), Fr(1))
            ref = DD.direct(N, -(N + 2), 2 * (N + 2), 0, 0)
            good = all(w[f][1:4] == ref[g][1:4] for f, g in (("f", "F"), ("w2", "w2"), ("w4", "w4")))
            ok = ok and good
            if not good or N in (1, 6):
                print("  N=%d %-13s the composed f, w2, w4 (orders 1..3) against d0direct3.direct (MPR): %s" % (
                    N, name, "exact" if good else "MISMATCH"))
    return ok, len(regr)


def part_b(terms, tmp):
    """regroup3.py on X1 whole and on X1 less one term with a divergent part: its exit statuses"""
    RG = C.load("regroup3", os.path.join(C.HIGHER, "regroup3.py"))
    TIO = C.load("termio", os.path.join(C.HIGHER, "termio.py"))
    G3 = C.load("gen3", os.path.join(C.HIGHER, "gen3.py"))
    RG.DIM[0] = 3
    q, o = next(k for k, v in G3.PIECES.items() if v == "X1")
    x1 = terms[q][o]
    drop = next(i for i, t in enumerate(x1) if not RG.divergent_part(RG.cterm_subs(t.coeff)).iszero())
    out = {}
    for name, ts in (("whole", x1), ("less one", x1[:drop] + x1[drop + 1:])):
        path = os.path.join(tmp, "x1-%s.json" % name.replace(" ", "-"))
        TIO.dump_terms(path, {q: {o: ts}}, False, "checks/L28 (the piece X1 of the reduced list)")
        r = subprocess.run([sys.executable, "-I", "-B", os.path.join(C.HIGHER, "regroup3.py"), path],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, env=C.ENV)
        last = (r.stdout.strip().splitlines() or [""])[-1]
        out[name] = (r.returncode, last)
        print("(b) regroup3.py on X1, %-8s (%2d terms): exit %d, '%s'" % (name, len(ts), r.returncode, last))
    ok = (out["whole"][0] == 0 and out["whole"][1].startswith("all divergent parts cancel") and
          out["less one"][0] == 1 and out["less one"][1].startswith("SOME DIVERGENT PARTS DO NOT CANCEL"))
    return ok, out


def main():
    t0 = time.time()
    TIO = C.load("termio", os.path.join(C.HIGHER, "termio.py"))
    d = C.higher_terms("delta")
    terms = TIO.load_terms(os.path.join(d, "terms3-red.json"))["terms"]
    oka, npieces = part_a(terms)
    with tempfile.TemporaryDirectory(prefix="L28-") as tmp:
        okb, st = part_b(terms, tmp)
    C.verdict("L28", oka and okb and npieces == 28,
              "the regrouping in d = 0: %d pieces, N = 1..6, %s against L9's values, the composed w's %s "
              "d0direct3; regroup3.py exits %d when the divergent parts cancel and %d when one is left; %.0f s" % (
                  npieces, "exact" if oka else "NOT exact", "equal to" if oka else "not equal to", st["whole"][0],
                  st["less one"][0], time.time() - t0))


if __name__ == "__main__":
    main()

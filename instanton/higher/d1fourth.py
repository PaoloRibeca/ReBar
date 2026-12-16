#!/usr/bin/env python3
# d1fourth.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The end-to-end check of the O(t^4) expansion in d = 1: the pieces of the term lists at relative order t^4
# (data/d4-pieces-d1/; the delta rotation gauge list in the gauges delta-delta and gaussian-delta, the Gaussian
# rotation gauge list in delta-gaussian1 and gaussian2-gaussian2; unreduced and reduced forms) from the stored d = 1
# integrals (data/d4-integrals-d1.txt.xz, computed by evalsub_d1), with the pieces of orders t^1 to t^3 of d1.py,
# composed into w^(1) to w^(4) of the free energy, W2, W4 and dW2/dp^2 and compared with those of the exact series
# (data/d3-targets-d1.json, data/d4-targets-d1.json); d1 to d4 of the five functions through the engine against
# data/exact-d1.json.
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
"""d1fourth.py -- the exact d = 1 end-to-end check of d4: the d = 1 pieces of the O(t^4) term lists from the
evalsub_d1 values (data/d4-integrals-d1.txt.xz), with the O(t^1..t^3) pieces of the d3 data (data/d3-pieces-d1.json.xz,
data/d3-integrals-d1.txt.xz, as d1.py reads them), composed (compose4.py) into the relative
corrections f, w2, w4, w2p to O(t^4), against the targets of the exact series (orders 1..3: data/d3-targets-d1.json;
order 4: data/d4-targets-d1.json), and d1..d4 of the five RG functions through engine.dn_all(nmax = 4) against
data/exact-d1.json.  Bare (c1..c5 = 0), t = -g, A = 4/3; set delta (gen4fast) in gauges 0, 1, set rg (the Gaussian
rotation gauge list for d <= 1, stored in data/d4-pieces-d1/) in gauges 2, 3; both forms; N = 1..4.

Localisation: for each quantity the part of w^(4) linear in the new pieces other than X4,
  c_f = w^(4) - w^(4)[new pieces = 0] - X4,
against the same combination of the targets, with X4 from the target of f^(4); X4 against its target; and
c_w4 - 2 c_w2 = 4 F2_3/I1^2 + 4 K3_2/I1^3 + K4_1/I1^4 + 2(N-1)(K4T_1/I1^4 + 2 K3T_2/I1^3) + (N^2-1) K4TT_1/(3 I1^4),
free of T7 and F2T_3: a check of six of the nine small pieces that does not involve T7 and S7.

usage: python3 -B d1fourth.py [--json OUT] [--gauges 0123] [--forms unreduced,reduced] [--vals GLOB]
                               [--P 14] [--N 1234] [--drop r2,x2,xd]
  A piece is 'missing' in a gauge when one of its integrals has no value there.
  --drop KINDS: negative control, the O(t^4) terms with an integral of these kinds left out (r2: an (x-y)^2 weight,
  x2: an x^2 weight, xd: an x Phi' weight; the translation sector of the Jacobian and of the gauge-fixing).
"""
import glob
import json
import lzma
import os
import sys
from decimal import Decimal as D, getcontext
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import compose4 as C4  # noqa: E402
import d1 as D1  # noqa: E402
import engine as E  # noqa: E402
import inputs as IN  # noqa: E402
import oscillator as OS  # noqa: E402

getcontext().prec = 50
GAUGES = D1.GAUGES
SET_OF = D1.SET_OF
SR = D1.SR
KEYS = D1.KEYS
NEW = ("X4", "T7", "S7", "F2_3", "F2T_3", "Q2_3", "Q2T_3", "K3_2", "K3T_2", "K4_1", "K4T_1", "K4TT_1")
CONST = dict(D1.CONST, c5=D(0))
I1, J1 = D1.I1, D1.J1
W4M2W2 = ("F2_3", "K3_2", "K3T_2", "K4_1", "K4T_1", "K4TT_1")
FNAMES = {"f": "E0", "w2": "chi", "w4": "W4", "w2p": "W2p"}
NEED = {"f": ("X4",), "w2": ("X4", "T7", "F2_3", "F2T_3"),
        "w4": ("X4", "T7", "F2_3", "F2T_3", "K3_2", "K3T_2", "K4_1", "K4T_1", "K4TT_1"),
        "w2p": ("X4", "T7", "S7", "Q2_3", "Q2T_3")}


def engine4(N, w, P=14, nmax=4):
    """{key: [d1..d_nmax]} from w = {"w2": [1, w1..w4], "w4": [...], "w2p": [...]} (Fractions)"""
    E.set_P(P)
    s = OS.series(N, P - 1)
    g2, g4, g2p = E.ps(s["g2"]), E.ps(s["g4"]), E.ps(s["g2p"])
    b0 = Fr(N + 2, 2)
    pi2 = Fr(IN.PI * IN.PI)
    r42, rp = 6 * pi2 / (N + 2), -pi2 / 4
    dW2 = E.Tr(Fr(4, 3), b0, {j: w["w2"][j] for j in range(nmax + 1)}, nmax)
    dW4 = E.Tr(Fr(4, 3), b0, {j - 1: r42 * w["w4"][j] for j in range(nmax + 1)}, nmax - 1)
    dW2p = E.Tr(Fr(4, 3), b0, {j: rp * w["w2p"][j] for j in range(nmax + 1)}, nmax)
    res = E.dn_all(1, Fr(N + 8, 24), g2, g4, [1], dW2, dW4, g2p, dW2p, nmax=nmax)
    return {k[1] + "_" + k[0]: v[0] for k, v in res.items()}


def spec_kinds():
    """{id: set of kinds} of data/d4-specs-d1.txt.xz: 'r2' ((x-y)^2 weights), 'x2' (x^2 weights), 'xd' (x Phi' weights)"""
    out = {}
    for line in lzma.open(IN.data_path("d4-specs-d1.txt.xz"), "rt"):
        p = line.split()
        n = int(p[1])
        ne = int(p[2 + n])
        k = set()
        if int(p[3 + n + 3 * ne]) > 0:
            k.add("r2")
        for w in p[2:2 + n]:
            if "x2" in w.split("*"):
                k.add("x2")
            if "xdPhi" in w.split("*"):
                k.add("xd")
        out[int(p[0])] = k
    return out


DROP = set()            # negative controls: drop the O(t^4) terms with an integral of these kinds
KINDS = {}


def load_new(sname, form):
    """{piece: (constant json, [(coeff by (N power, sr power) -> Decimal, ids)])}"""
    out = {}
    sym = dict(CONST)
    for pc in NEW:
        fn = os.path.join(IN.data_path("d4-pieces-d1"), "%s-%s-%s.jsonl.xz" % (sname, form, pc))
        if not os.path.exists(fn):
            out[pc] = None
            continue
        with lzma.open(fn, "rt") as fh:
            head = json.loads(fh.readline())
            terms = []
            for line in fh:
                cj, ids, v = json.loads(line)
                if DROP and any(KINDS[i] & DROP for i in ids):
                    continue
                cf = {}
                for c, mono in cj:
                    f = Fr(c)
                    x = D(f.numerator) / D(f.denominator)
                    pn = ps = 0
                    for s, e in mono.items():
                        if s == "N":
                            pn = e
                        elif s == "sr":
                            ps = e
                        else:
                            x *= sym[s] ** e
                    cf[(pn, ps)] = cf.get((pn, ps), D(0)) + x
                terms.append((cf, ids))
            assert DROP or len(terms) == head["terms"]
        out[pc] = (head["constant"], terms)
    return out


def read_values(pattern):
    out = {}
    for fn in sorted(glob.glob(pattern)):
        for line in (lzma.open(fn, "rt") if fn.endswith(".xz") else open(fn)):
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            i = int(p[0])
            v = out.setdefault(i, [None] * 4)
            for g in range(4):
                if p[1 + g] != "nan" and v[g] is None:
                    v[g] = D(p[1 + g])
    return out


def new_pieces(NP, vals, g, N):
    sym = dict(CONST)
    sym["N"] = D(N)
    srv = D(SR[g].numerator) / D(SR[g].denominator)
    q = {}
    for pc, ct in NP.items():
        if ct is None:
            q[pc] = None
            continue
        cst, terms = ct
        tot = D1.poly(cst, sym)
        for cf, ids in terms:
            v = sum(x * (D(N) ** a if a else D(1)) * (srv ** b if b else D(1)) for (a, b), x in cf.items())
            for i in ids:
                x = vals.get(i, [None] * 4)[g]
                if x is None:
                    v = None
                    break
                v *= x
            if v is None:
                tot = None
                break
            tot += v
        q[pc] = tot
    return q


def dec(x):
    return D(x.numerator) / D(x.denominator)


def compose(q, N):
    """{f: [Decimal or None] * 5}, order 4 None when a needed piece is missing"""
    qf = {k: (Fr(v) if v is not None else Fr(0)) for k, v in q.items()}
    w = C4.compose(N, qf, Fr(I1), Fr(J1))
    out = {}
    for f, v in w.items():
        ok = all(q.get(k) is not None for k in NEED[f])
        out[f] = [dec(x) if (i < 4 or ok) else None for i, x in enumerate(v)]
    return out


def zero_new(q):
    z = dict(q)
    for k in NEW:
        z[k] = D(0)
    return z


def load_targets():
    t3 = IN.load_json(IN.data_path("d3-targets-d1.json"))
    t4 = IN.load_json(IN.data_path("d4-targets-d1.json"))["N"]
    out = {}
    for N in (1, 2, 3, 4):
        out[N] = {}
        for f, b in FNAMES.items():
            out[N][f] = ([D(x) for x in t3["third"][str(N)]["w"][b]] + [D(t4[str(N)]["w"][b][3])],
                         [D(x) for x in t3["third"][str(N)]["unc"][b]] + [D(t4[str(N)]["unc"][b][3])])
    return out


def fmt(x):
    return "     n/a " if x is None else "%+.2e" % float(x)


def main(argv):
    opt = lambda name, default=None: argv[argv.index(name) + 1] if name in argv else default
    gauges = opt("--gauges", "0123")
    forms = tuple(opt("--forms", "unreduced,reduced").split(","))
    pattern = opt("--vals", IN.data_path("d4-integrals-d1.txt.xz"))
    jout = opt("--json")
    P = int(opt("--P", "14"))
    Ns = [int(c) for c in opt("--N", "1234")]
    if "--drop" in argv:
        DROP.update(opt("--drop").split(","))
        KINDS.update(spec_kinds())
    P3 = D1.read_pieces()
    vals3 = D1.read_values()
    vals = read_values(pattern)
    T = load_targets()
    ex = IN.load_json(IN.data_path("exact-d1.json"))["N"]
    res = {}
    L = ["d = 1, bare: composed w^(k) minus the exact targets, k = 1..4 (n/a: integrals missing)"]
    order = [(form, g) for form in forms for sname in ("delta", "rg") for g in (int(c) for c in gauges)
             if SET_OF[g] == sname]
    NP, loaded = None, None
    for form, g in order:
            sname = SET_OF[g]
            if loaded != (sname, form):
                NP = None
                NP, loaded = load_new(sname, form), (sname, form)
            for N in Ns:
                q = D1.pieces(P3, vals3, g, N, form)
                q.update(new_pieces(NP, vals, g, N))
                wz = compose(zero_new(q), N)
                x4tg = T[N]["f"][0][3] - wz["f"][4]
                x4from = "diagrams"
                w = compose(q, N)
                dw = {f: [None if w[f][k + 1] is None else w[f][k + 1] - T[N][f][0][k] for k in range(4)] for f in w}
                qz = {k: (D(0) if (k in NEW and (v is None or k == "X4")) else v) for k, v in q.items()}
                wl = compose(qz, N)
                lin = {f: wl[f][4] - wz[f][4] for f in wl}
                tgt = {f: T[N][f][0][3] - wz[f][4] - x4tg for f in wl}
                loc = {"X4": None if q["X4"] is None or x4from != "diagrams" else q["X4"] - x4tg}
                for f in ("w2", "w4", "w2p"):
                    loc[f] = lin[f] - tgt[f] if all(q.get(k) is not None for k in NEED[f][1:]) else None
                loc["w4-2w2"] = (lin["w4"] - 2 * lin["w2"]) - (tgt["w4"] - 2 * tgt["w2"]) if all(
                    q.get(k) is not None for k in W4M2W2) else None
                r = {"pieces": q, "w": w, "dw": dw, "loc": loc, "x4from": x4from}
                if not any(w[f][k] is None for f in ("w2", "w4", "w2p") for k in range(5)):
                    wf = {f: [Fr(1)] + [Fr(x) for x in w[f][1:]] for f in ("w2", "w4", "w2p")}
                    e = engine4(N, wf, P)
                    r["engine"] = {k: [dec(x) for x in v] for k, v in e.items()}
                    r["dd"] = {k: [r["engine"][k][j] - D(ex[str(N)][k]["d%d" % (j + 1)]["value"]) for j in range(4)]
                               for k in KEYS}
                    r["rel4"] = {k: r["dd"][k][3] / D(ex[str(N)][k]["d4"]["value"]) for k in KEYS}
                res[(form, g, N)] = r
                L.append("%-9s %-19s N=%d  %s  loc %s  (X4 from %s)" % (
                    form, GAUGES[g], N, "  ".join("%s %s" % (f, " ".join(fmt(x) for x in dw[f]))
                                                  for f in ("f", "w2", "w4", "w2p")),
                    " ".join("%s %s" % (k, fmt(v)) for k, v in loc.items()), x4from))
                sys.stdout.flush()
    L.append("")
    L.append("d4 through the engine (P = %d) minus exact-d1.json: absolute and relative, per gauge (worst over N and "
             "forms)" % P)
    summ = {}
    for k in KEYS:
        line = "  %-15s" % k
        for g in (int(c) for c in gauges):
            ab = [abs(r["dd"][k][3]) for (form, gg, N), r in res.items() if gg == g and "dd" in r]
            rl = [abs(r["rel4"][k]) for (form, gg, N), r in res.items() if gg == g and "dd" in r]
            low = [max(abs(x) for x in r["dd"][k][:3]) for (form, gg, N), r in res.items() if gg == g and "dd" in r]
            line += "  g%d abs %s rel %s (d1..d3 %s)" % (g, fmt(max(ab) if ab else None), fmt(max(rl) if rl else None),
                                                        fmt(max(low) if low else None))
            summ[(k, g)] = (max(ab) if ab else None, max(rl) if rl else None)
        L.append(line)
    L.append("")
    L.append("d4 per function and N (gauge 0, unreduced) and the spread over the gauge/form pairs:")
    for N in Ns:
        for k in KEYS:
            have = [r["engine"][k][3] for (form, g, n), r in res.items() if n == N and "engine" in r]
            r0 = res.get(("unreduced", 0, N), {})
            if not have:
                continue
            L.append("  N=%d %-15s d4 %s  exact %s +/- %s  spread %s  (%d pairs)" % (
                N, k, ("%+.18f" % r0["engine"][k][3]) if "engine" in r0 else "n/a",
                ex[str(N)][k]["d4"]["value"][:22], ex[str(N)][k]["d4"]["unc"], fmt(max(have) - min(have)), len(have)))
    print("\n".join(L))
    if jout:
        js = {}
        for (form, g, N), r in res.items():
            js.setdefault(form, {}).setdefault(GAUGES[g], {})[str(N)] = {
                "pieces": {k: (str(v) if v is not None else None) for k, v in r["pieces"].items()},
                "w": {k: [str(x) if x is not None else None for x in v] for k, v in r["w"].items()},
                "w_minus_target": {k: [float(x) if x is not None else None for x in v] for k, v in r["dw"].items()},
                "localisation": {k: (float(v) if v is not None else None) for k, v in r["loc"].items()},
                "x4_from": r["x4from"],
                "engine": {k: [str(x) for x in v] for k, v in r.get("engine", {}).items()},
                "d_minus_exact": {k: [float(x) for x in v] for k, v in r.get("dd", {}).items()},
                "d4_relative": {k: float(v) for k, v in r.get("rel4", {}).items()}}
        with open(jout, "w") as fh:
            json.dump(js, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])

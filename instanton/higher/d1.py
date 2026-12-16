#!/usr/bin/env python3
# d1.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The end-to-end check of the O(t^3) expansion in d = 1: the pieces of the term lists (data/d3-pieces-d1.json.xz; the
# delta rotation gauge list of gen3.py in the gauges delta-delta and gaussian-delta, the Gaussian rotation gauge list
# of gen3rg.py in delta-gaussian1 and gaussian2-gaussian2; unreduced and reduced forms) from the stored d = 1
# integrals (data/d3-integrals-d1.txt.xz), composed into w^(1), w^(2), w^(3) of the free energy, W2, W4 and dW2/dp^2
# and compared with those of the exact series (data/d3-targets-d1.json); d1, d2, d3 of the five functions through the
# engine against data/exact-d1.json.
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
"""d1.py -- the O(t^3) expansion in d = 1 against the exact series, from the stored d = 1 integrals.

usage: d1.py [--json OUT] [--values FILE] [--pieces FILE] [--set NAME] [--gauges 0123] [--forms unreduced,reduced]
             [--quiet]
Bare theory (c1 .. c4 = 0), t = -g, A = 4/3, N = 1..4.  --values: other values of the integrals (the same format;
those it holds replace the stored ones); --pieces, --set: other term lists, for every gauge (negative controls).
A piece is 'missing' in a gauge when one of its integrals has not been computed there.
"""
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
import compose3 as C3  # noqa: E402
import engine as E  # noqa: E402
import inputs as IN  # noqa: E402
import oscillator as OS  # noqa: E402

getcontext().prec = 50
GAUGES = ("delta-delta", "gaussian-delta", "delta-gaussian1", "gaussian2-gaussian2")
SET_OF = {0: "delta", 1: "delta", 2: "rg", 3: "rg"}
SR = (Fr(0), Fr(0), Fr(1, 16), Fr(1, 64))
KEYS = ("beta_paper", "eta_phi2_paper", "eta_paper", "beta_test", "eta_phi2_test")
NEW = ("X3", "T5", "S5", "F2_2", "F2T_2", "Q2_2", "Q2T_2", "K3_1", "K3T_1", "K4", "K4T", "K4TT")
PI = IN.PI
S2 = D(2).sqrt()
I1 = S2 * PI
J1 = S2 * PI ** 3 / 4
CONST = {"A": D(4) / 3, "I1": I1, "I2": D(4), "I3": S2 * PI, "I4": D(16) / 3, "I5": 3 * S2 * PI / 2,
         "I6": D(128) / 15, "J1": J1, "H3": J1 - 2 * I1, "d": D(1), "c1": D(0), "c2": D(0), "c3": D(0), "c4": D(0)}


def poly(cj, vals):
    tot = D(0)
    for c, mono in cj:
        f = Fr(c)
        x = D(f.numerator) / D(f.denominator)
        for s, e in mono.items():
            x *= vals[s] ** e
        tot += x
    return tot


def read_values(path=None):
    """{id: [Decimal or None] * 4}"""
    out = {}
    op = lzma.open if (path or ".xz").endswith(".xz") else open
    with op(path or IN.data_path("d3-integrals-d1.txt.xz"), "rt") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            out[int(p[0])] = [None if x == "nan" else D(x) for x in p[1:5]]
    return out


def read_pieces(path=None):
    op = lzma.open if (path or ".xz").endswith(".xz") else open
    with op(path or IN.data_path("d3-pieces-d1.json.xz"), "rt") as fh:
        return json.load(fh)


def pieces(P, vals, g, N, form, set_of=SET_OF):
    """{piece: Decimal or None}"""
    sym = dict(CONST)
    sym["N"] = D(N)
    sym["sr"] = D(SR[g].numerator) / D(SR[g].denominator)
    q = {}
    for pc, Pp in P[set_of[g]][form].items():
        tot = poly(Pp["constant"], sym)
        for cj, ids, vflag in Pp["terms"]:
            v = poly(cj, sym)
            for i in ids:
                x = vals.get(i, [None] * 4)[g] if i >= 0 else None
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


def ws(q, N):
    """compose3 with exact Fractions of the Decimal pieces; None where a piece is missing"""
    qf = {k: (Fr(v) if v is not None else None) for k, v in q.items()}
    out = {}
    low = {k: (v if v is not None else Fr(0)) for k, v in qf.items()}
    w = C3.compose(N, low, Fr(I1), Fr(J1))
    need = {"f": ("X3",), "w2": ("X3", "T5", "F2_2", "F2T_2"),
            "w4": ("X3", "T5", "F2_2", "F2T_2", "K3_1", "K3T_1", "K4", "K4T", "K4TT"),
            "w2p": ("X3", "T5", "S5", "Q2_2", "Q2T_2")}
    lowp = [k for k in qf if k not in NEW]
    lowok = all(qf[k] is not None for k in lowp)
    for f, v in w.items():
        ok3 = lowok and all(qf[k] is not None for k in need[f])
        out[f] = [D(x.numerator) / D(x.denominator) if (i < 3 and lowok) or (i == 3 and ok3) else None
                  for i, x in enumerate(v)]
    return out


def targets():
    """{N: {f: ([w1, w2, w3], [unc1, unc2, unc3])}} of the exact series"""
    js = IN.load_json(IN.data_path("d3-targets-d1.json"))
    out = {}
    names = {"f": ("X", "E0"), "w2": ("w2", "chi"), "w4": ("w4", "W4"), "w2p": ("w2p", "W2p")}
    for N in (1, 2, 3, 4):
        t, t3 = js["second"][str(N)], js["third"][str(N)]
        out[N] = {f: ([D(t[a]["order1"]), D(t[a]["order2"]), D(t3["w"][b][2])],
                      [D(t[a]["unc1"]), D(t[a]["unc2"]), D(t3["unc"][b][2])]) for f, (a, b) in names.items()}
    return out


def engine(N, w, P=12):
    """{key: [d1, d2, d3]} (Decimal) through the engine from the w's (bare d = 1 theory, exact perturbative input)"""
    E.set_P(P)
    s = OS.series(N, P - 1)
    g2, g4, g2p = E.ps(s["g2"]), E.ps(s["g4"]), E.ps(s["g2p"])
    A, b0 = Fr(4, 3), Fr(N + 2, 2)
    pi2 = Fr(PI * PI)
    r42, rp = 6 * pi2 / (N + 2), -pi2 / 4
    wf = {f: [Fr(1)] + [Fr(x) for x in w[f][1:]] for f in ("w2", "w4", "w2p")}
    dW2 = E.Tr(A, b0, {j: wf["w2"][j] for j in range(4)}, 3)
    dW4 = E.Tr(A, b0, {j - 1: r42 * wf["w4"][j] for j in range(4)}, 2)
    dW2p = E.Tr(A, b0, {j: rp * wf["w2p"][j] for j in range(4)}, 3)
    res = E.dn_all(1, Fr(N + 8, 24), g2, g4, [1], dW2, dW4, g2p, dW2p, nmax=3)
    return {k[1] + "_" + k[0]: [D(x.numerator) / D(x.denominator) for x in v[0]] for k, v in res.items()}


def compute(values=None, pieces_file=None, set_name=None, gauges="0123", forms=("unreduced", "reduced"), eng=True):
    P = read_pieces(pieces_file)
    vals = read_values()
    if values:
        vals.update(read_values(values))
    set_of = {g: set_name for g in range(4)} if set_name else SET_OF
    T = targets()
    ex = IN.exact_d1()["N"]
    res = {}
    for form in forms:
        for g in (int(c) for c in gauges):
            for N in (1, 2, 3, 4):
                q = pieces(P, vals, g, N, form, set_of)
                w = ws(q, N)
                r = {"pieces": q, "w": w, "dw": {f: [None if w[f][k + 1] is None else w[f][k + 1] - T[N][f][0][k]
                                                     for k in range(3)] for f in w}}
                if eng and not any(w[f][k] is None for f in ("w2", "w4", "w2p") for k in (1, 2, 3)):
                    e = engine(N, w)
                    r["engine"] = e
                    r["dd"] = {k: [e[k][j] - D(ex[str(N)][k]["d%d" % (j + 1)]["value"]) for j in range(3)] for k in KEYS}
                res[(form, g, N)] = r
    return res, T


def worst(res, what, order=None, keys=None):
    """the largest |deviation| over the results ('dw': of the w's, at order 1..3; 'dd': of the d's, likewise)"""
    m = D(0)
    for r in res.values():
        for k, v in r.get(what, {}).items():
            if keys and k not in keys:
                continue
            for j, x in enumerate(v):
                if x is not None and (order is None or j + 1 == order):
                    m = max(m, abs(x))
    return m


def summary(res, T):
    L = ["d = 1, bare: the composed w^(k) minus the exact targets, k = 1, 2, 3 (n/a: integrals missing)"]
    fmt = lambda x: "     n/a " if x is None else "%+.2e" % float(x)
    for (form, g, N), r in sorted(res.items(), key=lambda kv: (kv[0][0] != "unreduced", kv[0][1], kv[0][2])):
        L.append("%-9s %-19s N=%d  %s" % (form, GAUGES[g], N, "  ".join("%s %s" % (f, " ".join(fmt(x) for x in r["dw"][f]))
                                                                      for f in ("f", "w2", "w4", "w2p"))))
    L.append("")
    L.append("w^(3): the exact target, the spread of the diagrams over gauges and forms, the largest |diagrams - target|")
    for N in (1, 2, 3, 4):
        for f in ("f", "w2", "w4", "w2p"):
            have = [r["w"][f][3] for (form, g, n), r in res.items() if n == N and r["w"][f][3] is not None]
            L.append("  N=%d %-3s %+.20f  spread %s  worst %s  (%d gauge/form pairs)" % (
                N, f, T[N][f][0][2], fmt(max(have) - min(have)) if have else "n/a",
                fmt(max(abs(x - T[N][f][0][2]) for x in have)) if have else "n/a", len(have)))
    L.append("")
    L.append("d1, d2, d3 through the engine minus data/exact-d1.json (largest over gauges, forms and N):")
    for k in KEYS:
        L.append("  %-15s d1 %s  d2 %s  d3 %s" % (k, fmt(worst(res, "dd", 1, [k])), fmt(worst(res, "dd", 2, [k])),
                                                  fmt(worst(res, "dd", 3, [k]))))
    e = res.get(("unreduced", 0, 1), {}).get("engine")
    if e:
        L.append("d3(eta), delta-delta, unreduced: %s" % "  ".join(
            "N=%d %+.16f" % (N, res[("unreduced", 0, N)]["engine"]["eta_paper"][2]) for N in (1, 2, 3, 4)))
    return "\n".join(L) + "\n"


def to_json(res):
    js = {}
    for (form, g, N), r in res.items():
        js.setdefault(form, {}).setdefault(GAUGES[g], {})[str(N)] = {
            "pieces": {k: (str(v) if v is not None else None) for k, v in r["pieces"].items()},
            "w": {k: [str(x) if x is not None else None for x in v] for k, v in r["w"].items()},
            "w_minus_target": {k: [float(x) if x is not None else None for x in v] for k, v in r["dw"].items()},
            "engine": {k: [str(x) for x in v] for k, v in r.get("engine", {}).items()},
            "d_minus_exact": {k: [float(x) for x in v] for k, v in r.get("dd", {}).items()}}
    return js


def main(argv):
    opt = lambda name, default=None: argv[argv.index(name) + 1] if name in argv else default
    res, T = compute(opt("--values"), opt("--pieces"), opt("--set"), opt("--gauges", "0123"),
                     tuple(opt("--forms", "unreduced,reduced").split(",")))
    if "--quiet" not in argv:
        sys.stdout.write(summary(res, T))
    out = opt("--json")
    if out:
        IN.write_json(out, to_json(res))
    return res


if __name__ == "__main__":
    main(sys.argv[1:])

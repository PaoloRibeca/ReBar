#!/usr/bin/env python3
# d3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The third correction d3 in d = 3 (the four-loop expansion around the instanton): the totals of
# the stored Monte Carlo runs of the tropical sampler on the GPUs (data/d3-gpu-*.txt.xz, 404 multi-point and 3888 low-
# point integrals, 32 replicas each) with the coefficients of their manifests (data/d3-manifest-*.json.xz) and the
# correction of every integral from the h = 0.025 table of the propagators to the continuum (data/d3-gpu-table.txt.xz),
# the deterministic part (data/d3-det.json) and the part of d3 at the third-order pieces = 0 from the engine with the
# w^(1), w^(2) and the products of lower-order pieces of the w^(3) (compose3.py) of the pieces of d2.py; the
# third-order pieces one by one with their covariance (data/d3-pieces3.json), the third-order relative corrections
# w2^(3), w4^(3), w2p^(3), d3 of beta, eta_phi2 and eta (paper scheme) for N = 0..4 in two translation gauges, the gauge
# check dd - gd with the replica errors of the differences, and the comparison with the stored reference
# (data/d3-d3-reference.json).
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
"""d3.py -- d3 in d = 3, N = 0..4, two translation gauges, from the stored GPU runs.

usage: d3.py [--json OUT] [--d2 D2JSON] [--no-products]   (defaults: generated/d3-d3.json, generated/d2-d3.json)

The runs: every line of a run's state is one finished class (integral, replica, mixture component) with its
accumulators; a class seen twice is counted once (the first run listed); a replica counts only when all the components
of its integral are there.  Per integral: replica means m_r (the mean of the components), the estimate I = sum_r N_r m_r
/ N and its error from the scatter of the replicas; the same for the gauge difference dd - gd of each integral, whose
two values come from the same samples (its error is much smaller than the two combined).  The runs took the propagators
from the table of step h = 0.025; to each integral, in each gauge, the correction C to the continuum measured with the
same samples on finer tables is added (tablecorr.py, for an error a h + b h^4; its replica error in quadrature, and
for the gauge difference the variance of the difference of the two corrections), so that d3 refers to the exact
propagators; the sums without it (on the h = 0.025 table, as in the stored reference), the change of d3 (that of the
sums and that of the offset, whose w^(2) also change with the correction of d2) and the change that Richardson at
order 4 would make are kept.  The manifests give, per integral, its coefficient in d3 of each function (the low-point ones per gauge, their
one-point factors H(x,x) being gauge dependent): the derivatives of d3 with respect to the twelve pieces of relative
order t^3 (X3 .. K4TT, compose3.THIRD), d3 = offset + det + sum_i c_i I_i, the coefficients built with the rounded sensitivities A^3 =
6748.32 (beta: A^3 w4^(3); eta_phi2: A^3 w2^(3)) and 101355.6 w2p^(3) - 94607.28 w2^(3) (eta).  From the three sums
this program recovers the parts of w4^(3), w2^(3), w2p^(3) linear in those pieces and recomputes d3 with the exact
sensitivities of the engine (the difference is below 1e-2).  The w^(3) are not linear in the pieces: they also hold
products of pieces of lower order (X1 X2, T1 T3, S1 Q2, ...; compose3.py, the composition that d = 1 validates),
which no integral carries.  The offset is therefore d3 at the third-order pieces = 0, computed by the engine (P = 10;
beta to ubar^5, eta and eta_phi2 to ubar^4; two more orders change it by < 1e-9) at the w^(1), w^(2) and the products
of the w^(3) that compose3.products gives from the pieces of d2.py, gauge by gauge, with the vacuum X2 of the
Gaussian translation gauge in both (the multi-point integrals of d2 from the tropical sampler, with the correction of
the table; X2 is gauge independent as a total); its error from that of the multi-point part of X2, through the
w^(2) and the products together, and from the quadrature of the pieces of d2.  d3 is affine in the third-order
pieces, so that this offset plus the sums is d3 at the full w^(3) (the w3 of the output: sums plus products).  The
pieces themselves are summed one by one as well (the coefficients of the multi-point integrals from their manifest,
those of the low specs from their uses and the one-point factors of data/d3-pieces3.json, the deterministic part
from the same file), with their covariance in the two gauges, per N: the input of the composition of d4.  The
stored reference, compared with this, had the offset at w^(3) = 0 and the lattice values of the multi-point
integrals of d2: the comparison is with the same quantities here (the offset at w^(3) = 0 is kept as offset_w3_0).
--no-products: the offset at w^(3) = 0, as the stored reference computed d3 (a control).  The test scheme (beta and eta_phi2; Z = 1 in the definition of the coupling)
differs only in the offset: d3_test = offset_test + the same sums with the engine's sensitivities in that scheme.
"""
import collections
import json
import lzma
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import compose3 as C3  # noqa: E402
import engine as E  # noqa: E402
import inputs as IN  # noqa: E402
import pert as PT  # noqa: E402
import tablecorr as TC  # noqa: E402

E.use_float_pow()
FUNCS = ("beta", "eta_phi2", "eta")
TESTS = ("beta", "eta_phi2")                # the functions with a test scheme
A3R, GPR = 6748.32, 101355.6               # the rounded sensitivities of the manifests' coefficients
G2R = A3R - GPR
DERIVED = ("w4", "w2", "w2p")              # the w^(3), from the coefficients of the three functions
GAUGES = ("dd", "gd")
WS = ("w2", "w4", "w2p")
ORDERS = {"beta": 5, "eta": 4, "eta_phi2": 4}
PIECES3 = C3.THIRD                         # the pieces of relative order t^3, summed one by one
NP3 = len(PIECES3)


def ncomp(spec):
    """the number of mixture components of an integral (several for the subG0 terms: one per pair of points)"""
    f = spec.split("|")
    if f[4] != "1":
        return 1
    pairs = set()
    for e in (f[2].split(",") if f[2] else []):
        i, j = (int(x) for x in e.rstrip("LTHR").split("-")[:2])
        if i != j:
            pairs.add((min(i, j), max(i, j)))
    return len(pairs)


def load_runs(name):
    """{(id, replica, component): record} of data/d3-gpu-<name>.txt.xz (runs in their order; duplicates dropped),
    and the list of runs"""
    cls, runs, dup = {}, [], 0
    with lzma.open(IN.data_path("d3-gpu-%s.txt.xz" % name), "rt") as fh:
        for line in fh:
            if line.startswith("## "):
                runs.append(line.split()[1])
                continue
            p = line.split()
            if not p or p[0].startswith("#") or len(p) != 21:
                continue
            k = (int(p[0]), int(p[1]), int(p[2]))
            if k in cls:
                dup += 1
                continue
            cls[k] = dict(N=int(p[4]), n=float(p[5]), s0=float(p[7]) + float(p[8]), s1=float(p[11]) + float(p[12]),
                          dev=float(p[19]))
    return cls, runs, dup


def combine(cls, specs):
    """{id: {'R', 'N', 'dd': (I, err), 'gd': (I, err), 'diff': (I, err)}}"""
    byid = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (i, r, c), v in cls.items():
        byid[i][r][c] = v
    res = {}
    for i, spec in specs.items():
        if i not in byid:
            continue
        C = ncomp(spec)
        reps = []
        for r, comps in byid[i].items():
            if len(comps) != C:
                continue
            m, N = [0.0, 0.0], 0.0
            for v in comps.values():
                N += v["N"]
                if v["n"] > 0:
                    m[0] += v["s0"] / v["n"] / C
                    m[1] += v["s1"] / v["n"] / C
            reps.append((N, m[0], m[1], m[0] - m[1]))
        if not reps:
            continue
        R, Nt = len(reps), sum(x[0] for x in reps)
        out = dict(R=R, N=Nt)
        for k, name in ((1, "dd"), (2, "gd"), (3, "diff")):
            I = sum(x[0] * x[k] for x in reps) / Nt
            err = math.sqrt(sum(x[0] * (x[k] - I) ** 2 for x in reps) / (R - 1) / Nt) if R > 1 else float("nan")
            out[name] = (I, err)
        res[i] = out
    return res


def manifest(name):
    with lzma.open(IN.data_path("d3-manifest-%s.json.xz" % name), "rt") as fh:
        return json.load(fh)


def _derive_one(w, c, err=False):
    """the coefficient of a w^(3) from those {beta, eta_phi2, eta} of one integral (or an upper bound of its error)"""
    if w == "w4":
        return c["beta"] / A3R
    if w == "w2":
        return c["eta_phi2"] / A3R
    if err:
        return (abs(c["eta"]) + abs(G2R / A3R * c["eta_phi2"])) / GPR
    return (c["eta"] - G2R / A3R * c["eta_phi2"]) / GPR


def derive(coef, gcoef):
    """the coefficients of an integral with those of the w^(3) added (per gauge for the low-point integrals)"""
    out = {g: dict(coef[g]) for g in GAUGES} if gcoef else dict(coef)
    for w in DERIVED:
        if gcoef:
            for g in GAUGES:
                out[g][w] = [_derive_one(w, {f: coef[g][f][N] for f in FUNCS}) for N in range(5)]
        else:
            out[w] = [_derive_one(w, {f: coef[f][N] for f in FUNCS}) for N in range(5)]
    return out


def pieces3():
    """data/d3-pieces3.json: the one-point factors O_k and the deterministic part of d3 per third-order piece, in the
    translation gauges dd, gd and the Gaussian ones of lambda = 1/4, 1/2 (tools/lowdet_pieces3.py)"""
    return IN.load_json(IN.data_path("d3-pieces3.json"))


def piece_coefficients(x, gcoef, onept):
    """the coefficients of an integral of the manifests in the twelve third-order pieces, {g: {piece: [N = 0..4]}}
    for the gauges of onept ({g: {k: O_k}}): those of a multi-point integral are its pieces (the same in every
    gauge), those of a low spec the sum over its uses of the use's pieces times the product of its one-point factors"""
    if not gcoef:
        cp = {p: list(x["pieces"].get(p, [0.0] * 5)) for p in PIECES3}
        return {g: cp for g in onept}
    out = {}
    for g in onept:
        cp = {p: [0.0] * 5 for p in PIECES3}
        for u in x["uses"]:
            v = 1.0
            for k in u["onept"]:
                v *= onept[g][str(k)]
            for p, arr in u["pieces"].items():
                for N in range(5):
                    cp[p][N] += arr[N] * v
        out[g] = cp
    return out


def sums(source=None, table=None, tab_override=None):
    """the parts of d3 other than the offset, per function, gauge and N: {'det', 'multipoint', 'low'} -> [value,
    err^2] (the integrals with the correction of the table), and the same for the gauge difference; {'multipoint',
    'low'} -> the same for the corrections alone, and the change that Richardson at order 4 would make ('order4',
    values); the run statistics; the twelve third-order pieces: {'value': {g: {piece: [N = 0..4]}}, 'cov': [per N the 24 x 24 covariance of the
    pieces of the two gauges, index 12 g + piece, g = 0 dd, 1 gd]}, the integrals with the correction of the table.
    source: None, the stored GPU runs (data/d3-gpu-*.txt.xz); or a function (list name, {id: spec}) -> ({id: a
    record of combine()}, the statistics of the list): the values of another computation of the same integrals (the
    instanton ledger: tools/ledger-assemble.py).  table: the file of the correction of the table (default:
    data/d3-gpu-table.txt.xz); tab_override: {integral id: record of tablecorr.read()} replacing those of table (the
    reduced integrals on the extended table: tablecorr.interior)."""
    det = IN.load_json(IN.data_path("d3-det.json"))
    X3 = IN.load_json(IN.data_path("d3-x3.json"))
    O = {g: pieces3()["onept"][g] for g in GAUGES}
    TAB = TC.read(table)["integrals"]
    if tab_override:
        TAB.update(tab_override)
    parts, tparts, stats = {}, {}, {}
    PV = {g: {p: [0.0] * 5 for p in PIECES3} for g in GAUGES}
    PC = [[[0.0] * (2 * NP3) for _ in range(2 * NP3)] for _ in range(5)]
    for name, key, gcoef in (("multipoint", "integrals", False), ("low", "specs", True)):
        M = manifest(name)[key]
        specs = {x["id"]: x["spec"] for x in M}
        if source is None:
            cls, runs, dup = load_runs(name)
            res = combine(cls, specs)
            stats[name] = dict(integrals=len(specs), with_data=len(res), runs=runs, duplicates=dup,
                               missing=[i for i in specs if i not in res],
                               fewer_than_2_replicas=sum(1 for r in res.values() if r["R"] < 2),
                               replicas=sorted(collections.Counter(r["R"] for r in res.values()).items()),
                               samples=sum(r["N"] for r in res.values()))
        else:
            res, stats[name] = source(name, specs)
        S = {f: {g: [[0.0, 0.0] for _ in range(5)] for g in GAUGES + ("diff",)} for f in FUNCS + DERIVED + ("X3",)}
        T = {f: {g: [[0.0, 0.0] for _ in range(5)] for g in GAUGES + ("diff",)} for f in FUNCS + DERIVED + ("X3",)}
        T2 = {f: {g: [0.0] * 5 for g in GAUGES} for f in FUNCS + DERIVED + ("X3",)}
        top = {f: collections.Counter() for f in FUNCS + DERIVED + ("X3",)}
        pulls = []
        for x in M:
            i = x["id"]
            if i not in res:
                continue
            t = TAB[i]
            assert t["list"] == name
            for g in GAUGES:
                # the table run's estimate on the h = 0.025 table (other samples) against the runs'
                pulls.append((t[g]["I"][0] - res[i][g][0]) / math.hypot(t[g]["I"][1], res[i][g][1]))
            x["coef"] = derive(x["coef"], gcoef)
            # the vacuum piece X3 apart (the free energy): the multi-point integrals carry its coefficient in their
            # pieces, the low specs per gauge in data/d3-x3.json (their one-point factors included)
            if gcoef:
                for g in GAUGES:
                    x["coef"][g]["X3"] = X3["low"][str(i)][g]
            else:
                x["coef"]["X3"] = x["pieces"].get("X3", [0.0] * 5)
            for f in FUNCS + DERIVED + ("X3",):
                for N in range(5):
                    for g in GAUGES:
                        c = x["coef"][g][f][N] if gcoef else x["coef"][f][N]
                        I, e = res[i][g]
                        C, eC = t[g]["C"]
                        S[f][g][N][0] += c * (I + C)
                        S[f][g][N][1] += ((c * e) ** 2 if e == e else 0.0) + (c * eC) ** 2
                        T[f][g][N][0] += c * C
                        T[f][g][N][1] += (c * eC) ** 2
                        T2[f][g][N] += c * (TC.c4(t, g) - C)
                        if N == 4 and g == "dd" and e == e:
                            top[f][x.get("kappa_class", x.get("cls"))] += (c * e) ** 2
                    if gcoef:
                        # cd Id - cg Ig = cg (Id - Ig) + (cd - cg) Id
                        cd, cg = x["coef"]["dd"][f][N], x["coef"]["gd"][f][N]
                        Id, ed = res[i]["dd"]
                        Ig, _ = res[i]["gd"]
                        _, eD = res[i]["diff"]
                        v = cd * Id - cg * Ig
                        e2 = (cg * eD) ** 2 + ((cd - cg) * ed) ** 2 if eD == eD else 0.0
                    else:
                        cd = cg = x["coef"][f][N]
                        D, eD = res[i]["diff"]
                        v, e2 = cd * D, (cd * eD) ** 2 if eD == eD else 0.0
                    # the corrections: cd Cd - cg Cg, its variance from the replicas of the two and of the difference
                    tv, te2 = cd * t["dd"]["C"][0] - cg * t["gd"]["C"][0], TC.var(t, cd, -cg)
                    S[f]["diff"][N][0] += v + tv
                    S[f]["diff"][N][1] += e2 + te2
                    T[f]["diff"][N][0] += tv
                    T[f]["diff"][N][1] += te2
            # the twelve pieces: the integral with its correction in the two gauges, and their 2 x 2 covariance
            # (the replicas of the two gauges share their samples, as do those of the correction of the table)
            cp = piece_coefficients(x, gcoef, O)
            sq = lambda e: e * e if e == e else 0.0
            (_, ed), (_, eg), (_, ex) = res[i]["dd"], res[i]["gd"], res[i]["diff"]
            cov = (sq(ed) + sq(eg) - sq(ex)) / 2 if ed == ed and eg == eg and ex == ex else 0.0
            vd, vg = TC.var(t, 1.0, 0.0), TC.var(t, 0.0, 1.0)
            # (the errors of the correction are rounded in its file: their covariance is held within |rho| <= 1)
            vdg = max(-math.sqrt(vd * vg), min(math.sqrt(vd * vg), (TC.var(t, 1.0, 1.0) - vd - vg) / 2))
            V = ((sq(ed) + vd, cov + vdg), (cov + vdg, sq(eg) + vg))
            for gi, g in enumerate(GAUGES):
                y = res[i][g][0] + t[g]["C"][0]
                for p in PIECES3:
                    for N in range(5):
                        PV[g][p][N] += cp[g][p][N] * y
            for N in range(5):
                nz = [(NP3 * gi + pi, cp[g][p][N], gi) for gi, g in enumerate(GAUGES) for pi, p in enumerate(PIECES3)
                      if cp[g][p][N]]
                for a, ca, ga in nz:
                    row = PC[N][a]
                    for b, cb, gb in nz:
                        row[b] += ca * cb * V[ga][gb]
        parts[name] = S
        tparts[name] = T
        tparts[name]["order4"] = T2
        stats[name]["table_run_chi2"] = [sum(z * z for z in pulls), len(pulls)]
        stats[name]["table_run_max_pull"] = max(abs(z) for z in pulls)
        stats[name]["largest_errors_N4_dd"] = {f: [[c, math.sqrt(v)] for c, v in top[f].most_common(4)]
                                               for f in FUNCS}
    det = dict(det, X3={g: X3["det"][g] for g in GAUGES})
    det = {f: det[f] if f in FUNCS + ("X3",) else {g: {"value": [_derive_one(f, {h: det[h][g]["value"][N] for h in FUNCS})
                                                        for N in range(5)],
                                              "error": [_derive_one(f, {h: det[h][g]["error"][N] for h in FUNCS}, True)
                                                        for N in range(5)]} for g in GAUGES}
           for f in FUNCS + DERIVED + ("X3",)}
    parts["det"] = {f: {g: [[det[f][g]["value"][N], det[f][g]["error"][N] ** 2] for N in range(5)] for g in GAUGES}
                    for f in FUNCS + DERIVED + ("X3",)}
    for f in FUNCS + DERIVED + ("X3",):
        parts["det"][f]["diff"] = [[det[f]["dd"]["value"][N] - det[f]["gd"]["value"][N],
                                    det[f]["dd"]["error"][N] ** 2 + det[f]["gd"]["error"][N] ** 2] for N in range(5)]
    # the deterministic part of the pieces (its errors independent)
    PD = pieces3()["det"]
    for gi, g in enumerate(GAUGES):
        for pi, p in enumerate(PIECES3):
            for N in range(5):
                PV[g][p][N] += PD[g][p]["value"][N]
                PC[N][NP3 * gi + pi][NP3 * gi + pi] += PD[g][p]["error"][N] ** 2
    return parts, tparts, stats, {"value": PV, "cov": PC}


def engine(N, ws, sym, P=10, orders=None):
    """{key: [d1, d2, d3]} of the engine from the w's {'w2': [1, w1, w2, w3], ...} (floats) in d = 3"""
    G, G4, G2p, C, nk, rg = PT.d3_input(N, P, orders or ORDERS)
    E.set_P(P)
    A, I1, J1 = sym["A"], sym["I1"], sym["J1"]
    b0 = (N + 4) / 2.0
    r42 = 3 * I1 ** 2 / (N + 2)
    rp = -J1 / (3 * I1)
    dW2 = E.Tr(A, b0, {j: ws["w2"][j] for j in range(4)}, 3)
    dW4 = E.Tr(A, b0, {j - 1: r42 * ws["w4"][j] for j in range(4)}, 2)
    dW2p = E.Tr(A, b0, {j: rp * ws["w2p"][j] for j in range(4)}, 3)
    res = E.dn_all(3, nk, G, G4, C, dW2, dW4, G2p, dW2p, nmax=3)
    return {k[1] + "_" + k[0]: list(v[0]) for k, v in res.items()}


def lower_pieces(d2, N, g, variant="gpu"):
    """the pieces of relative orders t, t^2 at N in gauge g (generated/d2-d3.json: each its value with the multi-point
    integrals B_i of d2 at zero plus its coefficients of the B_i, which only X2 has), the vacuum X2 that of the
    Gaussian gauge gd in every gauge (gauge independent as a total; the w^(1), w^(2) of the offset are those of gd);
    variant: the B_i in the continuum ('gpu', with the correction of the table), on the h = 0.025 table ('gpu_h025')
    or by the lattice Monte Carlo ('qmc'); -> ({piece: value}, {piece: its quadrature error})"""
    mp = d2["multipoint"]
    pick = {"gpu": lambda x, h: x["continuum"][h][0], "gpu_h025": lambda x, h: x[h][0],
            "qmc": lambda x, h: x["qmc"][h][0]}[variant]
    q, err = {}, {}
    for p in C3.LOWER:
        h = "gd" if p == "X2" else g
        v, e, cb = d2["N"][str(N)][h]["pieces"][p]
        q[p] = v + sum(c * pick(mp[i], h) for i, c in cb.items())
        err[p] = e
    return q, err


def expansion_point(N, q, I1, J1):
    """the w's at the third-order pieces = 0 from the pieces of lower order q: {w2, w4, w2p: [1, w^(1), w^(2), the
    products of lower-order pieces of the w^(3)]} (compose3.products), the point about which d3 is affine in the
    third-order pieces"""
    w = C3.products(N, q, I1, J1)
    return {f: list(w[f]) for f in WS}


def offsets(d2):
    """per N and gauge: d3 at the third-order pieces = 0, the engine at the expansion point of that gauge's lower-order
    pieces; for gd also with the B_i of d2 on the h = 0.025 table and of the lattice, with two more orders, the
    gradient in the w^(3) (d3 is affine in them), and the error from the multi-point part of X2 (through the w^(2) and
    the products together); per gauge the error from the quadrature of the lower-order pieces (each moved by its error,
    linearly through the gradients of the engine in the w^(1), w^(2), w^(3)), and the largest difference of the
    w^(1), w^(2) from those of d2 (gd)"""
    sym = d2["constants"]
    I1, J1 = sym["I1"], sym["J1"]
    out = {}
    for N in range(5):
        r = {"point": {}, "err_quad": {}, "w12_dev": {}}
        for g in ("gd", "dd"):
            q, qerr = lower_pieces(d2, N, g)
            w = expansion_point(N, q, I1, J1)
            r["point"][g] = w
            if g == "gd":
                # the engine at the expansion point and its gradient in the w^(3) (engine.affine, as check L26 runs
                # it with the engine of d = 1)
                r[g], gr3 = E.affine(lambda x, N=N: engine(N, x, sym), w, 3)
            else:
                r[g] = engine(N, w, sym)
            r["w12_dev"][g] = max(abs(w[f][k] - d2["N"][str(N)]["gd"]["w"][f][k]) for f in WS for k in (1, 2))
            if g == "gd":
                # with the multi-point integrals of d2 on the h = 0.025 table, and with their lattice values
                for key, v in (("gd_h025", "gpu_h025"), ("gd_qmc", "qmc")):
                    r[key] = engine(N, expansion_point(N, lower_pieces(d2, N, g, v)[0], I1, J1), sym)
                r["gd_more_orders"] = engine(N, w, sym, 12, {k: v + 2 for k, v in ORDERS.items()})
                r["grad"] = {f: {k: v[2] for k, v in gr3[f].items()} for f in WS}
                # the multi-point part of X2: its Monte Carlo error, through the w^(2) and the products at once
                cw = d2["N"][str(N)]["gd"]["pieces"]["X2"][2]
                ex2 = math.sqrt(sum((c * d2["multipoint"][i]["continuum"]["gd"][1]) ** 2 for i, c in cw.items()))
                q1 = dict(q)
                q1["X2"] += ex2
                e1 = engine(N, expansion_point(N, q1, I1, J1), sym)
                r["x2_err"] = ex2
                r["err"] = {k: abs(e1[k][2] - r["gd"][k][2]) for k in e1}
            # the quadrature errors of the lower-order pieces: the gradients of d3 in the w^(1), w^(2) (steps of
            # 1e-6; d3 is a polynomial of low degree in them) and in the w^(3)
            gr = {}
            for f in WS:
                for k, h in ((1, 1e-6), (2, 1e-6)):
                    w1 = {x: list(v) for x, v in w.items()}
                    w1[f][k] += h
                    e1 = engine(N, w1, sym)
                    gr[(f, k)] = {x: (e1[x][2] - r[g][x][2]) / h for x in e1}
                gr[(f, 3)] = r["grad"][f]
            # summed linearly over the pieces (as d2.py), X2 apart: its error is common to the two gauges
            eq, ex = {x: 0.0 for x in r[g]}, {x: 0.0 for x in r[g]}
            for p, e in qerr.items():
                if e == 0:
                    continue
                q1 = dict(q)
                q1[p] += e
                w1 = expansion_point(N, q1, I1, J1)
                for x in eq:
                    d = abs(sum(gr[(f, k)][x] * (w1[f][k] - w[f][k]) for f in WS for k in (1, 2, 3)))
                    eq[x] += d
                    if p != "X2":
                        ex[x] += d
            r["err_quad"][g] = eq
            r.setdefault("err_quad_gauge", {})[g] = ex
        out[N] = r
    return out


def offsets_w3_0(d2):
    """per N: the engine at w^(3) = 0 (gd and dd w's), its gradient in the w^(3), its truncation check and its
    error from the multi-point part of X2 (which enters every w^(2) with coefficient 1): the offset of the stored
    reference, without the products of lower-order pieces (the control)"""
    sym = d2["constants"]
    out = {}
    for N in range(5):
        r = {}
        for g in ("gd", "dd"):
            w = {f: list(d2["N"][str(N)][g]["w"][f][:3]) + [0.0] for f in WS}
            r[g] = engine(N, w, sym)
            if g == "gd":
                # with the multi-point integrals of d2 on the h = 0.025 table (without the correction of the table)
                r["gd_h025"] = engine(N, {f: list(d2["N"][str(N)][g]["w_h025"][f][:3]) + [0.0] for f in WS}, sym)
                # with the lattice values of the multi-point integrals of d2, as in the stored reference
                r["gd_qmc"] = engine(N, {f: list(d2["N"][str(N)][g]["w_qmc"][f][:3]) + [0.0] for f in WS}, sym)
                r["gd_more_orders"] = engine(N, w, sym, 12, {k: v + 2 for k, v in ORDERS.items()})
                r["grad"] = {}
                for f in WS:
                    w1 = {k: list(v) for k, v in w.items()}
                    w1[f][3] += 1.0
                    e1 = engine(N, w1, sym)
                    r["grad"][f] = {k: e1[k][2] - r["gd"][k][2] for k in e1}
                # the multi-point part of X2: its Monte Carlo error, in every w^(2) at once
                mp = d2["multipoint"]
                c = {"185": 81, "186": 18 * (N - 1), "187": 4 * (N - 1), "188": 54, "189": 8 * (N - 1),
                     "190": (N - 1) ** 2, "191": 2 * (N - 1), "243": 27, "244": 6 * (N - 1), "245": 4 * (N - 1),
                     "257": N * N - 1}
                ex2 = math.sqrt(sum((c[i] * mp[i]["continuum"]["gd"][1]) ** 2 for i in c))
                w1 = {k: list(v) for k, v in w.items()}
                for f in WS:
                    w1[f][2] += ex2
                e1 = engine(N, w1, sym)
                r["x2_err"] = ex2
                r["err"] = {k: abs(e1[k][2] - r["gd"][k][2]) for k in e1}
        out[N] = r
    return out


def compute(d2path=None, source=None, table=None, products=True, tab_override=None):
    """d3 and its parts per N and gauge (see the docstring of this file); source, table, tab_override: those of
    sums(); products: False for the offset at w^(3) = 0 of the stored reference (the control)"""
    d2 = IN.load_json(d2path or IN.generated_path("d2-d3.json"))
    parts, tparts, stats, pcs = sums(source, table, tab_override)
    o0 = offsets_w3_0(d2)
    off = offsets(d2) if products else o0
    # a gate: the d1, d2 of the engine at the expansion point are d2.py's (gd), to round-off
    for N in range(5):
        for f in FUNCS:
            e, x = off[N]["gd"][f + "_paper"], d2["d2"][str(N)][f + "_paper"]
            if (abs(e[0] - x["d1"]) > 1e-10 * max(1.0, abs(x["d1"])) or
                    abs(e[1] - x["gd"][0]) > 1e-9 * max(1.0, abs(x["gd"][0]))):
                raise SystemExit("d3.py: N = %d, %s: the engine's d1, d2 %r differ from d2.py's %r, %r"
                                 % (N, f, e[:2], x["d1"], x["gd"][0]))
    cm = manifest("multipoint")["constants"]
    roff = manifest("low")["offset_w3_0"]
    det = IN.load_json(IN.data_path("d3-det.json"))
    res = {"stats": stats, "N": {}, "constants": cm, "rounded_sensitivities": {"A3": A3R, "GP": GPR, "G2": G2R},
           "products": products}
    ref = IN.load_json(IN.data_path("d3-d3-reference.json"))
    worst = {"total": 0.0, "sums": 0.0, "offset": 0.0}
    for N in range(5):
        a = off[N]
        # the offset of each gauge: with the products, the engine at that gauge's expansion point; without them, the
        # engine at w^(3) = 0 with the w's of gd for both
        og = {g: a[g] if products else a["gd"] for g in GAUGES}
        # its error: X2's multi-point integrals (the same in both gauges) and the quadrature of the lower orders
        oe = {g: {k: math.hypot(a["err"][k], a["err_quad"][g][k]) if products else a["err"][k] for k in a["err"]}
              for g in GAUGES}
        rn = res["N"][str(N)] = {"offset": {f: a["gd"][f + "_paper"][2] for f in FUNCS},
                                 "offset_dd_minus_gd": {f: a["dd"][f + "_paper"][2] - a["gd"][f + "_paper"][2]
                                                        for f in FUNCS},
                                 "offset_more_orders": {f: a["gd_more_orders"][f + "_paper"][2] -
                                                        a["gd"][f + "_paper"][2] for f in FUNCS},
                                 "offset_minus_qmc": {f: a["gd"][f + "_paper"][2] - a["gd_qmc"][f + "_paper"][2]
                                                      for f in FUNCS},
                                 "offset_table": {f: a["gd"][f + "_paper"][2] - a["gd_h025"][f + "_paper"][2]
                                                  for f in FUNCS},
                                 "offset_err": {f: oe["gd"][f + "_paper"] for f in FUNCS},
                                 "d1": {f: a["gd"][f + "_paper"][0] for f in FUNCS},
                                 "d2": {f: a["gd"][f + "_paper"][1] for f in FUNCS},
                                 "sensitivity": {f: {w: a["grad"][w][f + "_paper"] for w in WS} for f in FUNCS},
                                 "x2_multipoint_err": a["x2_err"],
                                 "test": {f: {"offset": a["gd"][f + "_test"][2],
                                             "offset_err": oe["gd"][f + "_test"],
                                             "d1": a["gd"][f + "_test"][0], "d2": a["gd"][f + "_test"][1],
                                             "sensitivity": {w: a["grad"][w][f + "_test"] for w in WS}}
                                          for f in TESTS},
                                 # the engine at w^(3) = 0 (gd): the offset of the stored reference
                                 "offset_w3_0": {f: o0[N]["gd"][f + "_paper"][2] for f in FUNCS},
                                 "offset_w3_0_minus_qmc": {f: o0[N]["gd"][f + "_paper"][2] - o0[N]["gd_qmc"][f + "_paper"][2]
                                                           for f in FUNCS}}
        if products:
            rn["offset_err_parts"] = {g: {f: {"x2": a["err"][f + "_paper"], "quad": a["err_quad"][g][f + "_paper"]}
                                          for f in FUNCS} for g in GAUGES}
            rn["w12_minus_d2"] = a["w12_dev"]
        for g in GAUGES:
            S, E2, P = {}, {}, {}
            for f in FUNCS:
                S[f] = sum(parts[p][f][g][N][0] for p in ("det", "multipoint", "low"))
                E2[f] = sum(parts[p][f][g][N][1] for p in ("det", "multipoint", "low"))
                P[f] = {p: [parts[p][f][g][N][0], math.sqrt(parts[p][f][g][N][1])] for p in ("det", "multipoint", "low")}
            W = {w: sum(parts[p][w][g][N][0] for p in ("det", "multipoint", "low")) for w in DERIVED}
            We = {w: math.sqrt(sum(parts[p][w][g][N][1] for p in ("det", "multipoint", "low"))) for w in DERIVED}
            # the corrections of the table alone: in the sums (rounded sensitivities, as the manifests) and in the w^(3)
            TS = {f: [sum(tparts[p][f][g][N][0] for p in ("multipoint", "low")),
                      math.sqrt(sum(tparts[p][f][g][N][1] for p in ("multipoint", "low")))] for f in FUNCS + DERIVED}
            T2 = {f: sum(tparts[p]["order4"][f][g][N] for p in ("multipoint", "low")) for f in FUNCS + DERIVED}
            offg = {f: og[g][f + "_paper"][2] for f in FUNCS}
            d3 = {}
            for f in FUNCS:
                v = E.assemble(offg[f], {w: rn["sensitivity"][f][w] for w in WS}, W)
                tw = sum(rn["sensitivity"][f][w] * TS[w][0] for w in WS)
                t2 = sum(rn["sensitivity"][f][w] * T2[w] for w in WS)
                # the errors: those of the sums, rescaled by the exact over the rounded sensitivities
                scale = abs(sum(rn["sensitivity"][f][w] * W[w] for w in WS)) / abs(S[f]) if S[f] else 1.0
                e = math.sqrt(E2[f]) * scale
                rv, re_ = ref["d3_total"][f][g]["value"][N], ref["d3_total"][f][g]["error"][N]
                same = offg[f] + S[f]
                # the stored reference had the offset at w^(3) = 0 of the lattice values of d2's multi-point integrals
                # and the integrals on the h = 0.025 table
                vr = rn["offset_w3_0"][f] + sum(rn["sensitivity"][f][w] * W[w] for w in WS)
                worst["total"] = max(worst["total"], abs(vr - tw - rn["offset_w3_0_minus_qmc"][f] - rv))
                rs = det[f][g]["value"][N] + sum(ref["parts"][p][f][g][N][0] for p in ("multipoint", "low"))
                worst["sums"] = max(worst["sums"], abs(S[f] - TS[f][0] - rs))
                worst["offset"] = max(worst["offset"], abs(rn["offset_w3_0"][f] - rn["offset_w3_0_minus_qmc"][f] -
                                                           roff["value"][f][N]))
                d3[f] = {"value": v, "error": e, "with_rounded_sensitivities": same, "research": [rv, re_],
                         "parts": P[f], "error_total": math.sqrt(e ** 2 + oe[g][f + "_paper"] ** 2),
                         "table": {"sums": [tw, TS[f][1] * abs(tw / TS[f][0]) if TS[f][0] else 0.0],
                                   "sums_rounded": TS[f], "offset": rn["offset_table"][f],
                                   "total": tw + rn["offset_table"][f], "order4": t2,
                                   "parts": {p: [tparts[p][f][g][N][0], math.sqrt(tparts[p][f][g][N][1])]
                                             for p in ("multipoint", "low")}},
                         "h025": v - tw - rn["offset_table"][f]}
            d3t = {}
            for f in TESTS:
                t = rn["test"][f]
                v = og[g][f + "_test"][2] + sum(t["sensitivity"][w] * W[w] for w in WS)
                scale = abs(sum(t["sensitivity"][w] * W[w] for w in WS)) / abs(S[f]) if S[f] else 1.0
                e = math.sqrt(E2[f]) * scale
                d3t[f] = {"value": v, "error": e, "error_total": math.sqrt(e ** 2 + oe[g][f + "_test"] ** 2)}
            # the w^(3): the sums (their part linear in the third-order pieces) plus the products of lower-order
            # pieces (zero without them), with the error of the sums
            prod = {w: a["point"][g][w][3] if products else 0.0 for w in WS}
            rn[g] = {"d3": d3, "d3_test": d3t, "w3": {w: [W[w] + prod[w], We[w]] for w in WS},
                     "w3_sums": {w: [W[w], We[w]] for w in WS}, "w3_products": prod,
                     "offset": offg, "offset_test": {f: og[g][f + "_test"][2] for f in TESTS},
                     # the third-order pieces, with the correction of the table (errors: the diagonal of pieces3_cov)
                     "pieces3": {p: [pcs["value"][g][p][N], math.sqrt(pcs["cov"][N][NP3 * GAUGES.index(g) + k]
                                                                       [NP3 * GAUGES.index(g) + k])]
                                 for k, p in enumerate(PIECES3)},
                     # the vacuum piece X3 (the free energy at four loops), with the correction of the table
                     "x3": [sum(parts[p]["X3"][g][N][0] for p in ("det", "multipoint", "low")),
                            math.sqrt(sum(parts[p]["X3"][g][N][1] for p in ("det", "multipoint", "low")))]}
        rn["pieces3_cov"] = pcs["cov"][N]
        rn["x3_diff"] = [sum(parts[p]["X3"]["diff"][N][0] for p in ("det", "multipoint", "low")),
                         math.sqrt(sum(parts[p]["X3"]["diff"][N][1] for p in ("det", "multipoint", "low")))]
        rn["gauge_check"] = {}
        for f in FUNCS:
            v = sum(parts[p][f]["diff"][N][0] for p in ("det", "multipoint", "low"))
            e = math.sqrt(sum(parts[p][f]["diff"][N][1] for p in ("det", "multipoint", "low")))
            tv = sum(tparts[p][f]["diff"][N][0] for p in ("multipoint", "low"))
            te = math.sqrt(sum(tparts[p][f]["diff"][N][1] for p in ("multipoint", "low")))
            rv = ref["gauge_check"][f]["value"][N]
            # with the products the two offsets differ (their errors: the quadrature of the lower-order pieces other
            # than X2, which is the same in both)
            od = rn["dd"]["offset"][f] - rn["gd"]["offset"][f]
            oq = math.hypot(a["err_quad_gauge"]["dd"][f + "_paper"], a["err_quad_gauge"]["gd"][f + "_paper"]) \
                if products else 0.0
            rn["gauge_check"][f] = {"value": v + od, "error": math.hypot(e, oq),
                                    "research": [rv, ref["gauge_check"][f]["error"][N]],
                                    "exact_minus_rounded_d3": rn["dd"]["d3"][f]["value"] - rn["gd"]["d3"][f]["value"]
                                    - v - od, "sums": [v, e], "offsets": od,
                                    "table": [tv, te], "h025": v + od - tv}
            worst["sums"] = max(worst["sums"], abs(v - tv - rv))
    res["research_max_dev"] = worst
    return res


def summary(res):
    prod = res.get("products", True)
    L = ["d3 in d = 3 (paper scheme, MPR counterterm, delta rotation gauge): offset + det + multipoint + low; the offset "
         + ("at the third-order pieces = 0 (the engine at the products of lower-order pieces of the w^(3))" if prod else
            "at w^(3) = 0 (the products of lower-order pieces of the w^(3) left out: the control)"), ""]
    for name, s in sorted(res["stats"].items()):
        L.append("%-10s %4d of %4d integrals with data (runs %s; %d duplicate classes dropped); missing %d; replicas "
                 "per integral %s; %.3e samples" % (name, s["with_data"], s["integrals"], " ".join(s["runs"]),
                                                    s["duplicates"], len(s["missing"]),
                                                    " ".join("%d:%d" % rc for rc in s["replicas"]), s["samples"]))
    L.append("the table run's integrals on the h = 0.025 table (other samples) - the runs': %s" % "; ".join(
        "%s chi^2 %.1f for %d, largest |pull| %.2f" % (name, s["table_run_chi2"][0], s["table_run_chi2"][1],
                                                       s["table_run_max_pull"]) for name, s in sorted(res["stats"].items())))
    L.append("")
    L.append("%-9s %s %-3s %11s %21s %21s %21s %22s %10s" % ("function", "N", "g", "offset", "det", "multipoint", "low",
                                                              "d3", "reference"))
    for f in FUNCS:
        for g in GAUGES:
            for N in range(5):
                rn = res["N"][str(N)]
                d = rn[g]["d3"][f]
                L.append("%-9s %d %-3s %+11.4f %s %+11.4f +- %7.4f %+10.4f" % (
                    f, N, g, rn[g]["offset"][f], " ".join("%+11.4f +- %7.4f" % tuple(d["parts"][p])
                                                          for p in ("det", "multipoint", "low")),
                    d["value"], d["error"], d["research"][0]))
    L.append("")
    L.append("the correction of the table to the continuum (included above): the change of d3 through the sums of the "
             "integrals and through the offset, the total, and the change that Richardson at order 4 would make (dd | gd)")
    for f in FUNCS:
        for N in range(5):
            rn = res["N"][str(N)]
            L.append("  %-9s N=%d  %s" % (f, N, "  |  ".join("sums %+.4f +- %.4f offset %+.4f total %+.4f order 4 %+.1e" % (
                rn[g]["d3"][f]["table"]["sums"][0], rn[g]["d3"][f]["table"]["sums"][1], rn[g]["d3"][f]["table"]["offset"],
                rn[g]["d3"][f]["table"]["total"], rn[g]["d3"][f]["table"]["order4"]) for g in GAUGES)))
    L.append("")
    L.append("offset (gd): error from the multi-point part of X2%s, dd - gd, two more perturbative orders, minus that "
             "with the lattice values of the multi-point integrals of d2; at w^(3) = 0" % (
                 " and from the quadrature of the lower orders" if prod else ""))
    for N in range(5):
        rn = res["N"][str(N)]
        L.append("  N=%d  %s" % (N, "  ".join("%s %+.4f +- %.4f (dd - gd %+.4f, +2 orders %+.1e, - lattice %+.4f; "
                                               "w3 = 0: %+.4f)" % (
            f, rn["offset"][f], rn["offset_err"][f], rn["offset_dd_minus_gd"][f], rn["offset_more_orders"][f],
            rn["offset_minus_qmc"][f], rn["offset_w3_0"][f]) for f in FUNCS)))
    if prod:
        L.append("their w^(1), w^(2) (compose3 of the lower-order pieces) - those of d2 (gd), largest: %s" % "  ".join(
            "N=%d dd %.1e gd %.1e" % (N, res["N"][str(N)]["w12_minus_d2"]["dd"], res["N"][str(N)]["w12_minus_d2"]["gd"])
            for N in range(5)))
        L.append("errors of the offset, X2 | quadrature of the lower orders (dd; gd):")
        for N in range(5):
            ep = res["N"][str(N)]["offset_err_parts"]
            L.append("  N=%d  %s" % (N, "  ".join("%s %.1e | %.1e; %.1e" % (f, ep["dd"][f]["x2"], ep["dd"][f]["quad"],
                                                                            ep["gd"][f]["quad"]) for f in FUNCS)))
    L.append("sensitivities dd3/dw^(3) (exact; the manifests use A^3 = 6748.32 and 101355.6, -94607.28):")
    for N in range(5):
        s = res["N"][str(N)]["sensitivity"]
        L.append("  N=%d  %s" % (N, "  ".join("%s: %s" % (f, " ".join("%s %+.4f" % (w, s[f][w]) for w in WS))
                                               for f in FUNCS)))
    L.append("")
    L.append("third-order relative corrections w^(3) (dd | gd) = the sums (linear in the third-order pieces) + the "
             "products of lower-order pieces:")
    for N in range(5):
        rn = res["N"][str(N)]
        L.append("  N=%d  %s" % (N, "  ".join("%s %+.5f(%.5f) = %+.5f %+.5f | %+.5f(%.5f) = %+.5f %+.5f" % (
            w, rn["dd"]["w3"][w][0], rn["dd"]["w3"][w][1], rn["dd"]["w3_sums"][w][0], rn["dd"]["w3_products"][w],
            rn["gd"]["w3"][w][0], rn["gd"]["w3"][w][1], rn["gd"]["w3_sums"][w][0], rn["gd"]["w3_products"][w])
            for w in WS)))
    L.append("the third-order pieces, delta-delta gauge, N = 0..4 (value +- error):")
    for p in PIECES3:
        L.append("  %-6s %s" % (p, "  ".join("%+.6e +- %.1e" % tuple(res["N"][str(N)]["dd"]["pieces3"][p])
                                             for N in range(5))))
    L.append("")
    L.append("d3, delta-delta gauge (error: Monte Carlo and quadrature | with the offset's)")
    for N in range(5):
        rn = res["N"][str(N)]
        L.append("  N=%d  %s" % (N, "  ".join("%s %+9.2f(%.2f|%.2f)" % (f, rn["dd"]["d3"][f]["value"],
                                                                         rn["dd"]["d3"][f]["error"],
                                                                         rn["dd"]["d3"][f]["error_total"])
                                               for f in FUNCS)))
    L.append("test scheme (beta, eta_phi2), delta-delta gauge: offset_test, d3_test (error | with the offset's)")
    for N in range(5):
        rn = res["N"][str(N)]
        L.append("  N=%d  %s" % (N, "  ".join("%s %+.4f +- %.4f  %+9.2f(%.2f|%.2f)" % (
            f, rn["dd"]["offset_test"][f], rn["test"][f]["offset_err"], rn["dd"]["d3_test"][f]["value"],
            rn["dd"]["d3_test"][f]["error"], rn["dd"]["d3_test"][f]["error_total"]) for f in TESTS)))
    L.append("")
    L.append("gauge check d3(dd) - d3(gd) (errors from the replica scatter of the differences; in brackets the change "
             "from the correction of the table)")
    for f in FUNCS:
        L.append("  %-9s %s" % (f, "  ".join("N=%d %+.3f +- %.3f (%+.1f sigma; %+.3f)" % (
            N, gc["value"], gc["error"], gc["value"] / gc["error"], gc["table"][0]) for N, gc in
            ((N, res["N"][str(N)]["gauge_check"][f]) for N in range(5)))))
    L.append("")
    w = res["research_max_dev"]
    L.append("stored reference (data/d3-d3-reference.json) - this, both at w^(3) = 0 with the lattice values of the "
             "multi-point integrals of d2 and the integrals on the h = 0.025 table: the sums and gauge differences %.1e; "
             "the offsets (printed there to 1e-3) %.1e; the totals %.1e" % (w["sums"], w["offset"], w["total"]))
    return "\n".join(L) + "\n"


def main(argv):
    out = argv[argv.index("--json") + 1] if "--json" in argv else IN.generated_path("d3-d3.json")
    d2 = argv[argv.index("--d2") + 1] if "--d2" in argv else None
    res = compute(d2, products="--no-products" not in argv)
    sys.stdout.write(summary(res))
    IN.write_json(out, res)


if __name__ == "__main__":
    main(sys.argv[1:])

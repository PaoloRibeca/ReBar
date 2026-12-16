#!/usr/bin/env python3
# d2.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The second correction d2 in d = 3 (the three-loop expansion around the instanton): the O(t^2)
# pieces from the regrouped term lists and the stored integrals (data/d2-terms-d3.json.xz, d2-integrals-d3.txt.xz:
# quadrature, three variants whose spread is added to the errors; d2-multipoint-gpu-d3.txt.xz: the 11 multi-point
# integrals by the tropical sampler on a GPU, 32 replicas, both gauges from the same samples; d3-gpu-table.txt.xz: their
# correction from the h = 0.025 table of the propagators to the continuum), in two translation gauges, the relative
# corrections w^(1), w^(2) of the free energy, W2, W4 and dW2/dp^2, and d1, d2 of beta, eta_phi2 (paper and test
# schemes) and eta (paper scheme) for N = 0..4 through the engine, with the perturbative input of pert.py; the gauge
# difference with the replica errors of the differences; the double check of the multi-point integrals by lattice Monte
# Carlo (d2-multipoint-d3.txt, d2-multipoint-runs-d3.txt) on the same table, with its own change of the table, and the
# comparison with the stored reference, which used the latter (data/d2-d3-reference.json).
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
"""d2.py -- d2 in d = 3, N = 0..4, two translation gauges, from the stored integrals.

usage: d2.py [--json OUT]        (default OUT: generated/d2-d3.json; the text goes to stdout)

Gauges: 'gd' (gaussian-delta: translations in the Gaussian gauge of MPR, L = (M + sum |chi><chi|)^-1) and 'dd'
(delta-delta: translations in the delta gauge); rotations in the delta gauge in both; MPR's counterterm (cb1 = cb2
= cb3 = 0).  Every piece is v + sum_i c_i(N) B_i, B_i the 11 multi-point integrals (Lin): d2 is computed at B = 0
with its exact (affine) gradient in the w^(2), then the B_i are inserted; the w's are also given with the B_i
inserted (the input of d3.py).  The B_i are those of the tropical sampler (one run on one GPU, data/d2-multipoint-gpu-d3.txt.xz), on the h = 0.025
table of the propagators, as for d3: per integral the mean of its 32 replicas, weighted by their samples, and the
error from their scatter; the same for the gauge difference gd - dd of each integral, whose two values come from the
same samples.  To each B_i, in each gauge, the correction C_i of the table to the continuum is added (tablecorr.py, for
an error a h + b h^4; its replica error in quadrature), so that d2 refers to the exact propagators; d2 on the h = 0.025
table and the change are kept.  Errors: the quadrature errors of the integrals (with the spread of the variants)
propagated linearly through the pieces and the gradient, and the Monte Carlo errors of the B_i and C_i, in
quadrature; for gd - dd the
replica errors of the differences and the quadrature errors of the two gauges.  The double check, like with like: the
lattice Monte Carlo of the same integrals on the same table (the passes of data/d2-multipoint-runs-d3.txt) against
the sampler, per
integral and gauge and in d2 (the same correction C added to both, the comparison is that on the h = 0.025 table);
the change of d2 that the lattice's own change to the h = 0.0125 table gives, against the sampler's D1 between the
same tables; d2 with the stored lattice values (h = 0.0125), as in the stored reference.  Also the table run's own
estimates of the B_i on the h = 0.025 table, from other samples, against those of that run.
"""
import collections
import json
import lzma
import math
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import compose as CP  # noqa: E402
import engine as E  # noqa: E402
import inputs as IN  # noqa: E402
import multipoint_d2 as MPD  # noqa: E402
import pert as PT  # noqa: E402
import tablecorr as TC  # noqa: E402

E.use_float_pow()
PIECES = ("X1", "T1", "S1", "F2", "F2T", "Q2", "Q2T", "X2", "T3", "S3", "F2_1", "F2T_1", "Q2_1", "Q2T_1", "K3", "K3T")
GAUGES = ("gd", "dd")                     # columns 0 and 1 of eval_d3's output
KEYS = ("beta_paper", "eta_phi2_paper", "eta_paper", "beta_test", "eta_phi2_test")
# the ids of the 11 multi-point integrals in the term lists -> their ids in d2-multipoint-d3.txt
BLACK = {185: 227, 186: 242, 187: 318, 188: 228, 189: 270, 190: 319, 191: 320, 243: 251, 244: 284, 245: 332,
         257: 335}


class Lin:
    """v + sum_i c_i B_i (B_i: the multi-point integrals); products only with a constant factor"""
    __slots__ = ("v", "c")

    def __init__(self, v=0.0, c=None):
        self.v = float(v)
        self.c = dict(c or {})

    @staticmethod
    def of(x):
        return x if isinstance(x, Lin) else Lin(x)

    def const(self):
        return not any(abs(x) > 0 for x in self.c.values())

    def __add__(self, o):
        o = Lin.of(o)
        c = dict(self.c)
        for k, x in o.c.items():
            c[k] = c.get(k, 0.0) + x
        return Lin(self.v + o.v, c)

    __radd__ = __add__

    def __neg__(self):
        return Lin(-self.v, {k: -x for k, x in self.c.items()})

    def __sub__(self, o):
        return self + (-Lin.of(o))

    def __rsub__(self, o):
        return Lin.of(o) - self

    def __mul__(self, o):
        o = Lin.of(o)
        if o.const():
            return Lin(self.v * o.v, {k: x * o.v for k, x in self.c.items()})
        assert self.const(), "a product of two quantities that depend on the multi-point integrals"
        return o * self

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = Lin.of(o)
        assert o.const()
        return self * (1.0 / o.v)

    def __pow__(self, n):
        assert self.const()
        return Lin(self.v ** n)

    def at(self, B):
        return self.v + sum(x * B[k] for k, x in self.c.items())


def read_integrals():
    """{name: {id: [(value, err) gd, (value, err) dd]}} of the eval_d3 outputs stored in d2-integrals-d3.txt.xz"""
    out, cur, nl = {}, None, None
    with lzma.open(IN.data_path("d2-integrals-d3.txt.xz"), "rt") as fh:
        for line in fh:
            if line.startswith("## "):
                cur = out.setdefault(line.split()[1], {})
                continue
            if line.startswith("# eval_d3"):
                nl = len(line.split("cutoffs")[1].split())
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            out_ = cur
            out_[int(p[0])] = [(float(p[1]), float(p[2])), (float(p[3 + nl]), float(p[4 + nl]))]
    return out


def read_multipoint():
    """{id: {'dd': (value, err), 'gd': (value, err)}} of the 11 multi-point integrals (d2-multipoint-d3.txt)"""
    B = {}
    with open(IN.data_path("d2-multipoint-d3.txt")) as fh:
        for line in fh:
            m = re.match(r"^(\d+) .*?\s([-+]?\d\.\d+e[-+]\d+) \+- ([\d.e+-]+) \([^)]*\)\s+([-+]?\d\.\d+e[-+]\d+) \+- "
                         r"([\d.e+-]+)", line)
            if m:
                B[int(m.group(1))] = {"dd": (float(m.group(2)), float(m.group(3))),
                                      "gd": (float(m.group(4)), float(m.group(5)))}
    assert len(B) == 11, sorted(B)
    return B


def read_gpu():
    """{id: {'dd', 'gd': (value, err), 'diff': (gd - dd, err), 'R', 'samples', 'nbad', 'device_s', 'key', 'printed'}}
    of the 11 multi-point integrals from the replicas of the stored GPU run (d2-multipoint-gpu-d3.txt.xz); 'printed':
    the values and replica errors of the run's own summary, as printed there"""
    sec, cur = {}, None
    with lzma.open(IN.data_path("d2-multipoint-gpu-d3.txt.xz"), "rt") as fh:
        for line in fh:
            if line.startswith("## "):
                cur = sec.setdefault(line.split()[1], [])
            elif cur is not None and line.strip() and not line.startswith("#"):
                cur.append(line.split())
    reps = collections.defaultdict(list)
    for p in sec["replicas"]:
        reps[int(p[0])].append((float(p[3]), float(p[6]), float(p[8]), int(p[5]), float(p[14])))
    out = {}
    for i, rs in reps.items():
        R, Nt = len(rs), sum(r[0] for r in rs)
        o = out[i] = {"R": R, "samples": Nt, "nbad": sum(r[3] for r in rs), "device_s": sum(r[4] for r in rs)}
        for name, f in (("dd", lambda r: r[1]), ("gd", lambda r: r[2]), ("diff", lambda r: r[2] - r[1])):
            m = sum(r[0] * f(r) for r in rs) / Nt
            o[name] = (m, math.sqrt(sum(r[0] * (f(r) - m) ** 2 for r in rs) / (R - 1) / Nt))
    for p in sec["list"]:
        out[int(p[0])]["key"] = p[3]
    for p in sec["results"]:
        out[int(p[0])]["printed"] = {"dd": " ".join(p[5:7]), "gd": " ".join(p[8:10])}
    assert sorted(out) == sorted(BLACK.values()), sorted(out)
    return out


def spec(key):
    """the key of a component of the term list -> that of the sampler (n|weights|lines|r2|sub)"""
    w, lines, _, _ = json.loads(key)
    assert all(len(x) <= 1 for x in w)
    return "%d|%s|%s||0" % (len(w), ";".join(x[0] if x else "1" for x in w),
                            ",".join("%d-%d%s" % tuple(e) for e in lines))


def poly_value(cj, sym):
    tot = 0.0
    for c, mono in cj:
        num, _, den = c.partition("/")
        x = float(num) / (float(den) if den else 1.0)
        for s, e in mono.items():
            x *= sym[s] ** e
        tot += x
    return tot


def constants(extra):
    """the constants of the instanton (A, I1, I2, I4, J1, H3 from data/integrals-d3.json; the radial moments from
    the background run of eval_d3), and the differences of the latter's own A .. H3 from the stored ones"""
    js = IN.integrals_d3()["constants"]
    c = {k: float(js[k]) for k in ("A", "I1", "I2", "I4", "J1", "H3")}
    c["M_2_2_0"], c["M_4_2_0"], c["M_6_2_0"] = (extra[i][0][0] for i in (90220, 90420, 90620))
    check = {k: extra[i][0][0] - c[k] for k, i in (("I1", 90001), ("I2", 90002), ("I4", 90004), ("J1", 90005),
                                                   ("H3", 90006))}
    return c, check


def pieces(N, g, vals, comp, black, sym):
    """{piece: (Lin value, error)} at N in gauge column g"""
    s = dict(sym)
    s.update({"N": float(N), "cb1": 0.0, "cb2": 0.0, "cb3": 0.0})
    out = {}
    for pc in PIECES:
        tot = Lin(0.0)
        err = 0.0
        for coeff, ids, sub in comp["pieces"][pc]:
            cv = poly_value(coeff, s)
            if cv == 0:
                continue
            if any(i in black for i in ids):
                assert len(ids) == 1, "a multi-point integral times another integral"
                tot = tot + Lin(0.0, {ids[0]: cv})
                continue
            v, e = cv, 0.0
            for i in ids:
                x, ex = vals[i][g]
                e = abs(v) * ex + abs(x) * e
                v *= x
            tot = tot + v
            err += e
        out[pc] = (tot, err)
    return out


def engine(N, ws, sym, P=8):
    """{key: [d1, d2]} of the engine from the w's {'w2': [1, w1, w2], ...} (floats) in d = 3"""
    G, G4, G2p, C, nk, rg = PT.d3_input(N, P)
    E.set_P(P)
    A, I1, J1 = sym["A"], sym["I1"], sym["J1"]
    b0 = (N + 4) / 2.0
    r42 = 3 * I1 ** 2 / (N + 2)
    rp = -J1 / (3 * I1)
    dW2 = E.Tr(A, b0, {0: 1.0, 1: ws["w2"][1], 2: ws["w2"][2]}, 2)
    dW4 = E.Tr(A, b0, {-1: r42, 0: r42 * ws["w4"][1], 1: r42 * ws["w4"][2]}, 1)
    dW2p = E.Tr(A, b0, {0: rp, 1: rp * ws["w2p"][1], 2: rp * ws["w2p"][2]}, 2)
    res = E.dn_all(3, nk, G, G4, C, dW2, dW4, G2p, dW2p, nmax=2)
    return {k[1] + "_" + k[0]: list(v[0]) for k, v in res.items()}


def compute():
    raw = read_integrals()
    vals = raw["d3R-g0-q12-c160"]
    # the spread of the variants (quadrature, cutoffs, radial grid) is added to each integral's error
    for var in ("d3R-g0-q16-c160", "d3R-g0-q12-c320", "d3R-g1-q12-c160"):
        for cid, vv in vals.items():
            if cid in raw[var]:
                for g in (0, 1):
                    v, e = vv[g]
                    vv[g] = (v, e + abs(raw[var][cid][g][0] - v))
    with lzma.open(IN.data_path("d2-terms-d3.json.xz"), "rt") as fh:
        comp = json.load(fh)
    black = set(comp["black_boxes"])
    assert black == set(BLACK)
    sym, check = constants(raw["d3-extra-g0"])
    # the multi-point integrals: the sampler (the values), the lattice Monte Carlo (stored: h = 0.0125; its passes on
    # the h = 0.025 table, and the change of the table)
    GPU = read_gpu()
    QMC = read_multipoint()
    Q25, QSH = MPD.table_h025()
    TAB = TC.read()["integrals"]
    assert all(TAB[q]["list"] == "d2" for q in BLACK.values())
    # the sampler's values with the correction of the table (the continuum), and on the h = 0.025 table
    src = {"gpu": {g: {i: (GPU[BLACK[i]][g][0] + TAB[BLACK[i]][g]["C"][0],
                           math.hypot(GPU[BLACK[i]][g][1], TAB[BLACK[i]][g]["C"][1])) for i in BLACK} for g in GAUGES},
           "gpu_h025": {g: {i: GPU[BLACK[i]][g] for i in BLACK} for g in GAUGES},
           "qmc": {g: {i: QMC[BLACK[i]][g] for i in BLACK} for g in GAUGES},
           "qmc_h025": {g: {i: Q25[BLACK[i]][2 * k:2 * k + 2] for i in BLACK} for k, g in ((0, "dd"), (1, "gd"))}}
    shift = {g: {i: QSH[BLACK[i]][2 * k] for i in BLACK} for k, g in ((0, "dd"), (1, "gd"))}
    d1gpu = {g: {i: TAB[BLACK[i]][g]["D1"][0] for i in BLACK} for g in GAUGES}
    corr4 = {g: {i: TC.c4(TAB[BLACK[i]], g) - TAB[BLACK[i]][g]["C"][0] for i in BLACK} for g in GAUGES}
    res = {"constants": dict(sym), "moments_check": check, "multipoint": {}, "N": {}}
    keys_ok = True
    for c in comp["components"]:
        if c["id"] in black:
            q = BLACK[c["id"]]
            pull = {g: (GPU[q][g][0] - Q25[q][2 * k]) / math.hypot(GPU[q][g][1], Q25[q][2 * k + 1])
                    for k, g in ((0, "dd"), (1, "gd"))}
            t = TAB[q]
            # the lattice's change to the h = 0.0125 table against the sampler's D1; the table run's estimate on the
            # h = 0.025 table (other samples) against the sampler run's
            pd1 = {g: (t[g]["D1"][0] - QSH[q][2 * k]) / math.hypot(t[g]["D1"][1], QSH[q][2 * k + 1])
                   for k, g in ((0, "dd"), (1, "gd"))}
            pi0 = {g: (t[g]["I"][0] - GPU[q][g][0]) / math.hypot(t[g]["I"][1], GPU[q][g][1]) for g in GAUGES}
            keys_ok = keys_ok and spec(c["key"]) == GPU[q]["key"] == MPD.KEYS[q]
            res["multipoint"][str(c["id"])] = {
                "text": c["text"], "id_qmc": q, "key": GPU[q]["key"], "dd": GPU[q]["dd"], "gd": GPU[q]["gd"],
                "gd_minus_dd": GPU[q]["diff"], "replicas": GPU[q]["R"], "samples": GPU[q]["samples"],
                "nbad": GPU[q]["nbad"], "device_s": GPU[q]["device_s"], "printed": GPU[q]["printed"], "qmc": QMC[q], "qmc_h025": {
                    "dd": Q25[q][0:2], "gd": Q25[q][2:4]}, "qmc_table_shift": {"dd": QSH[q][0], "gd": QSH[q][2]},
                "pull_qmc_h025": pull, "table": {
                    g: {"C": t[g]["C"], "C_order4": TC.c4(t, g), "D1": t[g]["D1"], "D2": t[g]["D2"], "Da": t[g]["Da"],
                        "order": t[g]["p"], "I_h025": t[g]["I"]} for g in GAUGES},
                "table_dd_minus_gd": t["diff"],
                "continuum": {g: list(src["gpu"][g][c["id"]]) for g in GAUGES},
                "pull_table_d1_qmc": pd1, "pull_table_run": pi0}
    mp = [res["multipoint"][i] for i in sorted(res["multipoint"])]
    pulls = {g: [b["pull_qmc_h025"][g] for b in mp] for g in GAUGES}
    res["multipoint_check"] = {"keys": keys_ok, "chi2": {g: sum(x * x for x in pulls[g]) for g in GAUGES},
                               "dof": len(BLACK), "max_pull": max(abs(x) for v in pulls.values() for x in v),
                               "table_d1_chi2": {g: sum(b["pull_table_d1_qmc"][g] ** 2 for b in mp) for g in GAUGES},
                               "table_run_chi2": {g: sum(b["pull_table_run"][g] ** 2 for b in mp) for g in GAUGES},
                               "table_run_max_pull": max(abs(b["pull_table_run"][g]) for b in mp for g in GAUGES),
                               "orders": [min(b["table"][g]["order"] for b in mp for g in GAUGES),
                                          max(b["table"][g]["order"] for b in mp for g in GAUGES)]}
    cbs = {}
    for N in range(5):
        rn = res["N"][str(N)] = {}
        for g, gn in enumerate(GAUGES):
            Bv = {s: {i: b[0] for i, b in S[gn].items()} for s, S in src.items()}
            P = pieces(N, g, vals, comp, black, sym)
            q = {k: v[0] for k, v in P.items()}
            w = CP.compose(N, q, Lin(sym["I1"]), Lin(sym["J1"]))
            base = {k: [x.v for x in v] for k, v in w.items()}
            e0 = engine(N, base, sym)
            grads = {}
            for f in ("w2", "w4", "w2p"):
                b2 = {k: list(v) for k, v in base.items()}
                b2[f][2] += 1.0
                e1 = engine(N, b2, sym)
                grads[f] = {k: e1[k][1] - e0[k][1] for k in e0}
            # the quadrature errors: each piece moved by its error, the w^(2) recomposed, through the gradient
            perr = {k: 0.0 for k in e0}
            for pc, (_, err) in P.items():
                if err == 0:
                    continue
                q1 = dict(q)
                q1[pc] = q[pc] + err
                w1 = CP.compose(N, q1, Lin(sym["I1"]), Lin(sym["J1"]))
                for k in e0:
                    perr[k] += abs(sum(grads[f][k] * (w1[f][2].v - w[f][2].v) for f in ("w2", "w4", "w2p")))
            d = {}
            for k in e0:
                cb = {}
                for f in ("w2", "w4", "w2p"):
                    for i, x in w[f][2].c.items():
                        cb[i] = cb.get(i, 0.0) + grads[f][k] * x
                cbs[N, gn, k] = cb
                by = {}
                for s, S in src.items():
                    v = e0[k][1] + sum(cb[i] * S[gn][i][0] for i in cb)
                    emc = math.sqrt(sum((cb[i] * S[gn][i][1]) ** 2 for i in cb))
                    by[s] = (v, emc)
                v, emc = by["gpu"]
                v25, emc25 = by["gpu_h025"]
                q25 = by["qmc_h025"]
                tc = math.sqrt(sum((cb[i] * TAB[BLACK[i]][gn]["C"][1]) ** 2 for i in cb))
                d[k] = {"d1": e0[k][0], "d2": v, "d2_err": math.sqrt(emc ** 2 + perr[k] ** 2), "d2_err_mc": emc,
                        "d2_err_quad": perr[k], "d2_at_B0": e0[k][1], "d2_B": {str(i): x for i, x in cb.items()},
                        "dd2_dw2": grads["w2"][k], "dd2_dw4": grads["w4"][k], "dd2_dw2p": grads["w2p"][k],
                        "d2_h025": [v25, math.sqrt(emc25 ** 2 + perr[k] ** 2)], "table": [v - v25, tc],
                        "table_order4": sum(cb[i] * corr4[gn][i] for i in cb),
                        "qmc": [by["qmc"][0], math.sqrt(by["qmc"][1] ** 2 + perr[k] ** 2)],
                        "qmc_h025": [q25[0], math.sqrt(q25[1] ** 2 + perr[k] ** 2)],
                        "pull_qmc_h025": (v25 - q25[0]) / math.hypot(emc25, q25[1]),
                        "qmc_table_shift": sum(cb[i] * shift[gn][i] for i in cb),
                        "gpu_table_d1": sum(cb[i] * d1gpu[gn][i] for i in cb)}
            rn[gn] = {"pieces": {k: [v[0].v, v[1], {str(i): x for i, x in v[0].c.items()}] for k, v in P.items()},
                      "w": {k: [x.at(Bv["gpu"]) for x in v] for k, v in w.items()},
                      "w_h025": {k: [x.at(Bv["gpu_h025"]) for x in v] for k, v in w.items()},
                      "w_qmc": {k: [x.at(Bv["qmc"]) for x in v] for k, v in w.items()},
                      "w_at_B0": {k: [x.v for x in v] for k, v in w.items()}, "d": d}
    # the two gauges (gd - dd: the replica errors of the differences of the same samples, and the quadrature errors
    # of the two gauges), the lattice Monte Carlo, and the stored reference
    ref = IN.load_json(IN.data_path("d2-d3-reference.json"))
    worst = 0.0
    res["d2"] = {}
    for N in range(5):
        res["d2"][str(N)] = {}
        for k in KEYS:
            a, b = res["N"][str(N)]["gd"]["d"][k], res["N"][str(N)]["dd"]["d"][k]
            r = ref[str(N)][k]
            dev = max(abs(a["qmc"][0] - r["d2_gd"][0]), abs(b["qmc"][0] - r["d2_dd"][0]), abs(a["d1"] - r["d1"]))
            worst = max(worst, dev)
            cg, cd = cbs[N, "gd", k], cbs[N, "dd", k]
            # cg Bg - cd Bd = cg (Bg - Bd) + (cg - cd) Bd; the corrections of the table: the variance of cg Cg - cd Cd
            emc = math.sqrt(sum((cg[i] * GPU[BLACK[i]]["diff"][1]) ** 2 + ((cg[i] - cd[i]) * GPU[BLACK[i]]["dd"][1]) ** 2
                                + TC.var(TAB[BLACK[i]], -cd[i], cg[i]) for i in cg))
            diff, ediff = a["d2"] - b["d2"], math.sqrt(emc ** 2 + a["d2_err_quad"] ** 2 + b["d2_err_quad"] ** 2)
            res["d2"][str(N)][k] = {"d1": a["d1"], "gd": [a["d2"], a["d2_err"]], "dd": [b["d2"], b["d2_err"]],
                                    "mean": (a["d2"] + b["d2"]) / 2, "gauge_diff": [diff, ediff],
                                    "gauge_diff_err_mc": emc,
                                    "h025": {"gd": a["d2_h025"], "dd": b["d2_h025"],
                                             "mean": (a["d2_h025"][0] + b["d2_h025"][0]) / 2,
                                             "gauge_diff": a["d2_h025"][0] - b["d2_h025"][0]},
                                    "table": {"gd": a["table"], "dd": b["table"],
                                              "order4": {"gd": a["table_order4"], "dd": b["table_order4"]}},
                                    "gpu_table_d1": {"gd": a["gpu_table_d1"], "dd": b["gpu_table_d1"]},
                                    "qmc": {"gd": a["qmc"], "dd": b["qmc"], "mean": (a["qmc"][0] + b["qmc"][0]) / 2},
                                    "pull_qmc_h025": {"gd": a["pull_qmc_h025"], "dd": b["pull_qmc_h025"]},
                                    "qmc_table_shift": {"gd": a["qmc_table_shift"], "dd": b["qmc_table_shift"]},
                                    "reference_minus_qmc": dev}
    res["reference_max_dev"] = worst
    return res


def summary(res):
    L = ["d2 in d = 3 (MPR counterterm, delta rotation gauge; gd = gaussian-delta, dd = delta-delta)",
         "constants: A %.12f I1 %.12f J1 %.12f; radial moments of eval_d3 - stored constants: %s" % (
             res["constants"]["A"], res["constants"]["I1"], res["constants"]["J1"],
             " ".join("%s %.1e" % kv for kv in sorted(res["moments_check"].items()))), ""]
    L.append("the 11 multi-point integrals: the tropical sampler on a GPU (32 replicas; h = 0.025 table), dd, gd and gd - dd "
             "with the replica errors; the lattice Monte Carlo on the same table and the pulls (sampler - lattice)/error; "
             "the lattice's change to the h = 0.0125 table, relative")
    for i, b in sorted(res["multipoint"].items(), key=lambda kv: int(kv[0])):
        L.append("  B%s (%d)  %+.8e +- %.1e  %+.8e +- %.1e  %+.6e +- %.1e  lattice %+.8e %+.8e  pulls %+.2f %+.2f  "
                 "table %+.1e %+.1e  %s" % (
                     i, b["id_qmc"], b["dd"][0], b["dd"][1], b["gd"][0], b["gd"][1], b["gd_minus_dd"][0],
                     b["gd_minus_dd"][1], b["qmc_h025"]["dd"][0], b["qmc_h025"]["gd"][0], b["pull_qmc_h025"]["dd"],
                     b["pull_qmc_h025"]["gd"], b["qmc_table_shift"]["dd"] / b["dd"][0],
                     b["qmc_table_shift"]["gd"] / b["gd"][0], b["text"]))
    mc = res["multipoint_check"]
    L.append("  sampler - lattice: chi^2 %.2f (dd), %.2f (gd) for %d integrals; largest |pull| %.2f; keys of the GPU run = "
             "the term list's: %s" % (mc["chi2"]["dd"], mc["chi2"]["gd"], mc["dof"], mc["max_pull"],
                                      "yes" if mc["keys"] else "NO"))
    L.append("")
    L.append("the correction of the table to the continuum (data/d3-gpu-table.txt.xz), relative to the integral, dd and gd; "
             "the measured order; the sampler's D1 (h -> h/2) and the lattice's change between the same tables, relative")
    for i, b in sorted(res["multipoint"].items(), key=lambda kv: int(kv[0])):
        t = b["table"]
        L.append("  B%s (%d)  C %+.3e %+.3e  order %.2f %.2f  D1 %+.3e %+.3e  lattice %+.3e %+.3e" % (
            i, b["id_qmc"], t["dd"]["C"][0] / b["dd"][0], t["gd"]["C"][0] / b["gd"][0], t["dd"]["order"],
            t["gd"]["order"], t["dd"]["D1"][0] / b["dd"][0], t["gd"]["D1"][0] / b["gd"][0],
            b["qmc_table_shift"]["dd"] / b["dd"][0], b["qmc_table_shift"]["gd"] / b["gd"][0]))
    L.append("  orders %.2f .. %.2f; the table run's integrals on the h = 0.025 table (other samples) - the sampler run's: chi^2 "
             "%.2f (dd), %.2f (gd) for %d, largest |pull| %.2f; sampler's D1 - lattice's change: chi^2 %.2f (dd), %.2f (gd)"
             % (mc["orders"][0], mc["orders"][1], mc["table_run_chi2"]["dd"], mc["table_run_chi2"]["gd"], mc["dof"],
                mc["table_run_max_pull"], mc["table_d1_chi2"]["dd"], mc["table_d1_chi2"]["gd"]))
    L.append("")
    L.append("relative corrections (gd, multi-point integrals included): f, w2, w4, w2p at orders 1, 2")
    for N in range(5):
        w = res["N"][str(N)]["gd"]["w"]
        L.append("  N=%d  %s" % (N, "  ".join("%s %+.10f %+.10f" % (f, w[f][1], w[f][2]) for f in ("f", "w2", "w4",
                                                                                                   "w2p"))))
    L.append("")
    L.append("%-15s %s" % ("d2", "".join("     N=%d gd | dd (gd - dd)                " % N for N in range(5))))
    for k in KEYS:
        L.append("%-15s %s" % (k, "  ".join("%+9.4f(%.0e) | %+9.4f (%+.4f +- %.4f)" % (
            r["gd"][0], r["gd"][1], r["dd"][0], r["gauge_diff"][0], r["gauge_diff"][1])
            for r in (res["d2"][str(N)][k] for N in range(5)))))
    L.append("")
    L.append("d1 (the same in both gauges): %s" % "  ".join("N=%d %.9f" % (N, res["d2"][str(N)]["beta_paper"]["d1"])
                                                             for N in range(5)))
    rows = [r for x in res["d2"].values() for r in x.values()]
    tab = {g: [r["table"][g][0] for r in rows] for g in GAUGES}
    L.append("the correction of the table in d2 (included above): dd %+.5f .. %+.5f, gd %+.5f .. %+.5f (replica error up "
             "to %.0e), up to %.2f of the error of d2; Richardson at order 4 would change it by up to %.0e" % (
                 min(tab["dd"]), max(tab["dd"]), min(tab["gd"]), max(tab["gd"]),
                 max(r["table"][g][1] for r in rows for g in GAUGES),
                 max(abs(r["table"][g][0]) / r[g][1] for r in rows for g in GAUGES),
                 max(abs(r["table"]["order4"][g]) for r in rows for g in GAUGES)))
    L.append("d2 on the h = 0.025 table, gd - dd there: %+.4f .. %+.4f" % (
        min(r["h025"]["gauge_diff"] for r in rows), max(r["h025"]["gauge_diff"] for r in rows)))
    gmax = max(abs(r["gauge_diff"][0]) / r["gauge_diff"][1] for r in rows)
    L.append("gauge check gd - dd (replica errors of the differences): largest |difference|/error %.2f" % gmax)
    pq = [r["pull_qmc_h025"][g] for r in rows for g in GAUGES]
    L.append("d2 with the lattice Monte Carlo - d2, both on the h = 0.025 table (the same correction of the table added to "
             "both): pulls %+.2f .. %+.2f" % (min(pq), max(pq)))
    tv = [r["qmc_table_shift"][g] for r in rows for g in GAUGES]
    td = [r["gpu_table_d1"][g] - r["qmc_table_shift"][g] for r in rows for g in GAUGES]
    tf = max(abs(r["gpu_table_d1"][g] - r["qmc_table_shift"][g]) / r[g][1] for r in rows for g in GAUGES)
    L.append("the change of d2 from the h = 0.025 to the h = 0.0125 table: %+.4f .. %+.4f with the lattice's change at the "
             "same points; the sampler's D1 - that: %+.1e .. %+.1e, up to %.3f of the error of d2" % (
                 min(tv), max(tv), min(td), max(td), tf))
    L.append("d2 with the stored lattice values (h = 0.0125), paper scheme, N = 0..4, mean of the gauges:")
    for k in KEYS[:3]:
        L.append("  %-15s %s" % (k, "  ".join("%+9.4f(%.0e)" % (r["qmc"]["mean"], max(r["qmc"]["gd"][1], r["qmc"]["dd"][1]))
                                               for r in (res["d2"][str(N)][k] for N in range(5)))))
    L.append("stored reference (data/d2-d3-reference.json) - d2 with the stored lattice values: %.1e"
             % res["reference_max_dev"])
    return "\n".join(L) + "\n"


def main(argv):
    out = argv[argv.index("--json") + 1] if "--json" in argv else IN.generated_path("d2-d3.json")
    res = compute()
    sys.stdout.write(summary(res))
    IN.write_json(out, res)


if __name__ == "__main__":
    main(sys.argv[1:])

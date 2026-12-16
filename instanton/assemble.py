#!/usr/bin/env python3
# assemble.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The d = 3 assembly of d1: d1(beta), d1(eta_phi2) and d1(eta) in the paper
# scheme (and the test scheme for the first two), the free energy A X, X, T1, S1 and the w's, for N = 0..4, from the
# 21 integrals of data/integrals-d3.json in four gauges, with the exact linear propagation of their errors, the
# contribution of every integral, the shift with the independently recomputed integrals and the comparison with the
# reference assembly (data/d1-d3-reference.json).  The perturbative two-loop input is checked against the ten-loop
# coefficients (series/generated/coefficients.json).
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
"""assemble.py -- d1 in d = 3, N = 0..4, from the stored integrals of the instanton.

usage: assemble.py [--json OUT] [--quiet]        (default OUT: generated/d1-d3.json; the text goes to stdout)

Gauges ('<translations>-<rotations>' of data/integrals-d3.json): the reference is 'default' (gaussian-delta: MPR's
L = (M + sum |chi><chi|)^-1, the delta gauge of the rotations); a Gaussian rotation gauge adds the coset term with
s_r = 1/I2^2.  The d1 are affine in the 21 integrals, so the propagation of their errors is exact: err_lin =
sum_i |c_i| e_i, err_rss in quadrature; J1 and H3 carry the residual of their identity H3 = J1 - 2 d I1 as error.
Perturbative input (paper scheme, Nickel's ubar): beta3 = -4(190+41N)/(27(N+8)^2), eta2 = 8(N+2)/(27(N+8)^2),
eps1 = -(N+2)/(N+8); test scheme beta3 - 2 eta2, eta2 = 0.
"""
import math
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import formula as F  # noqa: E402
import inputs as IN  # noqa: E402

D = 3
NS = (0, 1, 2, 3, 4)
LONG = ("DH", "PH", "KP", "SL", "R", "H2", "uPH", "F2", "sH", "Q2")
TRANS = ("DHT", "DTT", "PT", "KT", "ST", "HHT", "HT2", "uPHT", "F2T", "sT", "Q2T")
NAMES = LONG + TRANS
OUTS = F.FUNCS + ("AX",)
PARTS = ("X", "T1", "S1", "w2", "w4", "w2p", "wp")


def constants(raw):
    c = {k: float(v) for k, v in raw["constants"].items()}
    c["J1_err"] = c["H3_err"] = abs(c["J1"] - c["H3"] - 2 * D * c["I1"])
    return c


def gauge_set(raw, gauge):
    """(P, E, s_r) of one gauge: the integrals with the constants, their errors, the rotation-gauge parameter"""
    c = constants(raw)
    P = {k: c[k] for k in ("A", "I1", "I2", "J1", "H3")}
    E = {"J1": c["J1_err"], "H3": c["H3_err"]}
    for k, (v, e) in raw["gauges"][gauge].items():
        P[k], E[k] = v, e
    return P, E, (raw["s_r"] if gauge.endswith("-gaussian") else 0.0)


def evaluate(N, P, s_r):
    b3, e2, _ = F.pert_d3(N)
    return F.d1s(N, D, P, float(b3), float(e2), s_r=s_r)


def gradient(N, P, s_r):
    """{output: {input: coefficient}}: exact for the integrals (unit steps of an affine map), central differences
    for J1 and H3"""
    base = evaluate(N, P, s_r)
    g = {k: {} for k in OUTS + PARTS}
    for n in NAMES + ("J1", "H3"):
        h = 1.0 if n in NAMES else 1e-4 * abs(P[n])
        up = evaluate(N, dict(P, **{n: P[n] + h}), s_r)
        dn = evaluate(N, dict(P, **{n: P[n] - h}), s_r) if n not in NAMES else base
        for k in g:
            g[k][n] = (up[k] - dn[k]) / (h if n in NAMES else 2 * h)
    return base, g


def pieces(N, P, r):
    """d1 split into A X, the one-point term (T1), the Gaussian two-point terms (F2; S1, Q2 for eta), the two-loop
    relation between the couplings (pert) and the rest (b, At and the explicit d-dependent constants)"""
    A, I1, J1, H3 = P["A"], P["I1"], P["J1"], P["H3"]
    n1 = N - 1
    out = {"beta": dict(AX=A * r["X"], T1=4 * A * r["T1"] / I1, F2=A * (6 * P["F2"] + 2 * n1 * P["F2T"]) / I1 ** 2),
           "eta_phi2": dict(AX=A * r["X"], T1=2 * A * r["T1"] / I1, F2=A * (P["F2"] + n1 * P["F2T"]) / I1 ** 2),
           "eta": dict(AX=A * r["X"], T1=A * (J1 / I1 - 4 * D * I1 / I1) / H3 * r["T1"],
                       F2=-2 * D * A * (P["F2"] + n1 * P["F2T"]) / (I1 * H3), S1=A * r["S1"] / H3,
                       Q2=A * (P["Q2"] + n1 * P["Q2T"]) / (2 * I1 * H3))}
    for k in out:
        out[k]["pert"] = r["pert"]
        out[k]["const"] = r[k] - sum(out[k].values())
    return out


def coefficients_check():
    """max |coefficients.json - closed form| for beta1, beta2, beta3, eta2, eps1 at N = 0..4"""
    c = IN.coefficients()["coefficients"]
    dev = 0.0
    for N in NS:
        b3, e2, e1 = F.pert_d3(N)
        at = lambda f, k: c[f][str(k)]["N"][str(N)][0]
        dev = max(dev, abs(at("beta", 1) + 1), abs(at("beta", 2) - 1), abs(at("beta", 3) - float(b3)),
                  abs(at("eta", 2) - float(e2)), abs(at("eta_phi2", 1) - float(e1)))
    return dev


def compute():
    raw = IN.integrals_d3()
    ref = IN.reference_d3()
    default = raw["default"]
    sets = {g: gauge_set(raw, g) for g in raw["gauges"]}
    P0, E0, s0 = sets[default]
    res = {"constants": raw["constants"], "default": default, "gauges": list(raw["gauges"]),
           "perturbative_vs_coefficients": coefficients_check(), "integrals": {}, "N": {}}
    indep = raw.get("independent", {})
    for n in NAMES:
        v, e = P0[n], E0[n]
        res["integrals"][n] = {"value": v, "error": e, "independent": indep.get(n),
                               "uncertainty": max(e, abs(indep[n] - v)) if n in indep else e,
                               "gauges": {g: list(raw["gauges"][g][n]) for g in raw["gauges"]}}
    for N in NS:
        base, g = gradient(N, P0, s0)
        el = {k: sum(abs(g[k][n]) * E0[n] for n in g[k]) for k in OUTS + PARTS}
        er = {k: math.sqrt(sum((g[k][n] * E0[n]) ** 2 for n in g[k])) for k in OUTS + PARTS}
        spread = {k: max(abs(evaluate(N, *sets[gg][::2])[k] - base[k]) for gg in sets if gg != default)
                  for k in OUTS + PARTS}
        budget = {k: sorted(((abs(g[k][n]) * E0[n], n) for n in g[k]), reverse=True)[:3] for k in OUTS}
        shift = {}
        if indep:
            alt = evaluate(N, dict(P0, **{n: v for n, v in indep.items() if n in NAMES}), s0)
            shift = {k: alt[k] - base[k] for k in OUTS}
        rN = ref["N"].get(str(N), {})
        b = (N + 3 + D) / 2
        contrib = {k: {n: g[k][n] * P0[n] for n in NAMES} for k in OUTS}
        res["N"][str(N)] = {
            "b": b, "b_eta": b - 1, "At": P0["A"] * (N + 8) * F.bd(D), "a": 1 / (P0["A"] * (N + 8) * F.bd(D)),
            "d1": {k: base[k] for k in F.FUNCS}, "AX": base["AX"], "pert": base["pert"],
            "parts": {k: base[k] for k in PARTS}, "err_lin": el, "err_rss": er, "gauge_spread": spread,
            "budget": {k: [[n, v] for v, n in budget[k]] for k in OUTS},
            "coef": {k: g[k] for k in OUTS + PARTS}, "contributions": contrib,
            "sums": {k: {"longitudinal": sum(contrib[k][n] for n in LONG),
                         "transverse": sum(contrib[k][n] for n in TRANS),
                         "constant": base[k] - sum(contrib[k].values())} for k in OUTS},
            "pieces": pieces(N, P0, base), "independent_shift": shift,
            "reference": {k: rN["d1"][k] for k in F.FUNCS} if rN else {},
            "reference_minus_this": {k: rN["d1"][k] - base[k] for k in F.FUNCS} if rN else {}}
    return res


def report(res):
    L = []
    c = res["constants"]
    L.append("d = 3, O(N), MPR's counterterm; integrals of data/integrals-d3.json, reference gauge %s" % res["default"])
    L.append("constants: " + ", ".join("%s = %s" % kv for kv in c.items()))
    L.append("perturbative input (beta1, beta2, beta3, eta2, eps1) vs series/generated/coefficients.json, N = 0..4: "
             "max deviation %.1e" % res["perturbative_vs_coefficients"])
    L.append("\nintegrals (reference gauge): value, error, independent recomputation (difference)")
    for n, r in res["integrals"].items():
        L.append("   %-5s %+.15f +- %.1e   %s" % (n, r["value"], r["error"], "" if r["independent"] is None else
                                                  "independent %+.1e" % (r["independent"] - r["value"])))
    L.append("\n  N  " + "  ".join("%-24s" % k for k in F.FUNCS) + "  A X")
    for N, r in res["N"].items():
        L.append("  %s  %s  %+.10f +-%.0e" % (N, "  ".join("%+.10f +-%.0e" % (r["d1"][k], r["err_lin"][k]) for k in F.FUNCS),
                                              r["AX"], r["err_lin"]["AX"]))
    for N, r in res["N"].items():
        L.append("\nN = %s: b = %g, b_eta = %g, 1/a = At = %.9f, pert = At^2 [beta3/2 - eta2/4] = %.6f" % (
            N, r["b"], r["b_eta"], r["At"], r["pert"]))
        L.append("   X %+.12f  T1 %+.12f  S1 %+.12f  w2 %+.12f  w4 %+.12f  w2p %+.12f  wp %+.12f" % tuple(
            r["parts"][k] for k in PARTS))
        L.append("   gauge spread (3 other gauges): " + ", ".join("%s %.1e" % (k, r["gauge_spread"][k]) for k in OUTS + PARTS))
        L.append("   errors (linear | quadrature): " + ", ".join("%s %.1e | %.1e" % (k, r["err_lin"][k], r["err_rss"][k])
                                                                 for k in OUTS))
        L.append("   largest error terms: " + ";  ".join("%s: %s" % (k, ", ".join("%s %.1e" % tuple(x) for x in r["budget"][k]))
                                                         for k in ("beta", "eta_phi2", "eta", "AX")))
        if r["independent_shift"]:
            L.append("   with the independent integrals: " + ", ".join("%s %+.1e" % (k, r["independent_shift"][k]) for k in OUTS))
        if r["reference_minus_this"]:
            L.append("   reference (d1-d3-reference.json) - this: " + ", ".join(
                "%s %+.1e" % (k, r["reference_minus_this"][k]) for k in F.FUNCS))
        for k in ("beta", "eta_phi2", "eta"):
            L.append("   d1(%s) = %s" % (k, " ".join("%s %+.6f" % kv for kv in r["pieces"][k].items())))
    L.append("\nCONTRIBUTIONS c_i I_i of every integral (reference gauge), their sums and the constant part")
    for k in ("beta", "eta_phi2", "eta", "AX"):
        L.append("  %s:" % k)
        L.append("     %-12s" % "" + "".join("%12s" % ("N=%s" % N) for N in res["N"]))
        for n in NAMES:
            vals = [r["contributions"][k][n] for r in res["N"].values()]
            if max(abs(v) for v in vals) > 1e-12:
                L.append("     %-12s" % n + "".join("%+12.5f" % v for v in vals))
        for s in ("longitudinal", "transverse", "constant"):
            L.append("     %-12s" % s + "".join("%+12.5f" % r["sums"][k][s] for r in res["N"].values()))
    return "\n".join(L) + "\n"


def main(argv):
    out, quiet = IN.generated_path("d1-d3.json"), False
    it = iter(argv)
    for x in it:
        if x == "--json":
            out = next(it)
        elif x == "--quiet":
            quiet = True
        else:
            raise SystemExit(__doc__)
    res = compute()
    res["_comment"] = ("d = 3 assembly of d1 (the expansion around the instanton to two loops), N = 0..4, MPR's counterterm, paper scheme "
                       "unless '_test'; r_k = 1 + d1/k + ..., b = (N+6)/2 (beta, eta_phi2), b_eta = (N+4)/2 (eta); "
                       "errors numerical only; written by instanton/assemble.py from data/integrals-d3.json")
    IN.write_json(out, res)
    if not quiet:
        sys.stdout.write(report(res))


if __name__ == "__main__":
    main(sys.argv[1:])

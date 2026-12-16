#!/usr/bin/env python3
# onedim.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The formulas of the expansion to two loops evaluated in one dimension, the O(N) anharmonic oscillator (the exact checks): from
# the instanton integrals of data/integrals-d1.json in four gauges, by the closed forms (R1)-(R3) and by the
# transseries route with the exact low orders of oscillator.py; the closed forms in 50-digit decimals; the bare
# corrections against those of Giorgini et al. (2020); the free energy with the full Faddeev-Popov determinant and with
# the product of its diagonal elements; and the comparison with the exact 250-order series (data/exact-d1.json).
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
"""onedim.py -- d = 1: the formulas against the exact series of the O(N) oscillator.

usage: onedim.py [--N 1,2,3,4] [--json OUT] [--quiet]

The integrals (data/integrals-d1.json, Phi = sqrt2 sech t, closed-form Poeschl-Teller Green functions) are those of
formula.unreduced, in the gauges '<translations>-<rotations>': delta-delta, gaussian-delta (MPR's s_t = 1/A^2 =
9/16), delta-gaussian1 (rotations kappa = 1, s_r = 1/16) and gaussian2-gaussian2 (kappa = 2 for both).  The reduced
integrals of formula.reduced follow from them (H = Ld - 1/2, H_T = LTd - 1/2, G0(0) = 1/2, K(0) = 1/12).
For each N: X, w2, w4, w2p, wp with MPR's counterterm (c1 = -(N+2)/2, c2 = (N+2)/6) and without (the bare
corrections, which Giorgini et al., PRD 101, 125001 (2020), Eqs. (4.2), (4.6), (4.8), (4.12) give as 1 + g {...}
with g = -t); the d1 of the paper by the closed forms and by the engine (no counterterm and MPR's) in every gauge;
the closed forms of the exact checks in 50 digits; the exact d1 extracted from 250 orders (data/exact-d1.json).
"""
import math
import os
import sys
from decimal import Decimal as D
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import formula as F  # noqa: E402
import inputs as IN  # noqa: E402
import oscillator as OS  # noqa: E402
import transseries as TS  # noqa: E402

NS = (1, 2, 3, 4)
GAUGES = ("delta-delta", "gaussian-delta", "delta-gaussian1", "gaussian2-gaussian2")
KEYS = ("beta_paper", "eta_phi2_paper", "eta_paper", "beta_test", "eta_phi2_test")
NAMES = {"beta": "beta_paper", "eta_phi2": "eta_phi2_paper", "eta": "eta_paper", "beta_test": "beta_test",
         "eta_phi2_test": "eta_phi2_test"}
MPR_DIAGRAMS = (("g_aa", Fr(13, 168)), ("SunL", Fr(-71, 2016)), ("VLL", Fr(-319, 420)), ("g_aD", Fr(53, 180)))


def integrals(gauge, raw=None):
    """the integrals of one gauge (floats), with the reduced ones and the gauge parameters s_t, s_r"""
    raw = raw or IN.integrals_d1()
    P = {k: float(v) for k, v in raw["gauges"][gauge]["values"].items()}
    P["trB2"] = P["g_DD"]                          # d = 1: tr B^2 = (int Phi'' eta)^2
    P["DH"] = P["g_aa"] - P["g_aP"] + P["g_PP"] / 4
    P["DHT"] = P["g_ab"] - P["g_aP"] / 2 - P["g_bP"] / 2 + P["g_PP"] / 4
    P["DTT"] = P["g_bb"] - P["g_bP"] + P["g_PP"] / 4
    P["SL"] = P["SunL"] - P["Sun0"]
    P["ST"] = P["SunT"] - P["Sun0"]
    P["R"] = P["Sun0"] - P["I2"] / 12               # K(0) = 1/12
    P["EH"], P["EHT"] = P["EL"], P["ET"]
    P["uPH"] = P["uA"] - P["uP"] / 2
    P["uPHT"] = P["uB"] - P["uP"] / 2
    P["sH"] = P["x2A"] - P["x2P"] / 2
    P["sT"] = P["x2B"] - P["x2P"] / 2
    return P


_PERT = {}


def perturbative(N, ct):
    """Gamma2, Gamma4, dGamma^(2)/dp^2 (exact, through x^(P-1)) and dM^2/dmu^2, bare or with MPR's counterterm"""
    if (N, ct) in _PERT:
        return _PERT[(N, ct)]
    s = OS.series(N, TS.P - 1)
    g2, g4, g2p = TS.ps(s["g2"]), TS.ps(s["g4"]), TS.ps(s["g2p"])
    if not ct:
        out = g2, g4, g2p, [1]
    else:
        M2 = TS.ps([1, Fr(-(N + 2), 2), Fr(N + 2, 6)])
        M3 = TS.ps_pow(M2, Fr(3, 2))
        y = TS.ps_mul(TS.ps([0, 1]), TS.ps_inv(M3))
        G2 = TS.ps_mul(M2, TS.ps_compose(g2, y))
        assert G2[1] == 0 and G2[2] == 0, "MPR's counterterm must give Gamma2 = 1 + O(x^3)"
        out = G2, TS.ps_mul(M3, TS.ps_compose(g4, y)), TS.ps_compose(g2p, y), [1, Fr(N + 2, 4), -Fr(N + 2, 3)]
    _PERT[(N, ct)] = out
    return out


def pert_exact(N):
    """the exact two-loop coefficients of the RG functions in ubar from the engine's perturbative series (they do not
    depend on the discontinuities, here rational placeholders): beta3 (test, paper), eta2, eps1"""
    G2, G4, G2p, C = perturbative(N, True)
    one = lambda j0: TS.Tr(Fr(4, 3), Fr(N + 2, 2), {j0: Fr(1), j0 + 1: Fr(1)}, j0 + 1)
    res = TS.d1_all(1, Fr(N + 8, 24), G2, G4, C, one(0), one(-1), G2p, one(0))
    return dict(beta3_test=res[("test", "beta")][2][3], beta3_paper=res[("paper", "beta")][2][3],
                eta2=res[("paper", "eta")][2][2], eps1=res[("paper", "eta_phi2")][2][1])


def engine(N, P, w, ct):
    """{key: d1} and {key: b'} by the transseries route (in floating point)"""
    d, A, I1, J1 = 1, P["A"], P["I1"], P["J1"]
    b0 = (N + 1 + d) / 2
    G2, G4, G2p, C = ([float(x) for x in s] for s in perturbative(N, ct))
    r42 = 3 * I1 ** 2 / (N + 2)
    rp = -J1 / (d * I1)
    res = TS.d1_all(d, (N + 8) / 24, G2, G4, C, TS.Tr(A, b0, {0: 1.0, 1: w["w2"]}, 1),
                    TS.Tr(A, b0, {-1: r42, 0: r42 * w["w4"]}, 0), G2p, TS.Tr(A, b0, {0: rp, 1: rp * w["w2p"]}, 1))
    return {k[1] + "_" + k[0]: v[0] for k, v in res.items()}, {k[1] + "_" + k[0]: v[1] for k, v in res.items()}


def evaluate(N, P, ct, mixed=True):
    """X, the w's and the d1 (engine; with MPR's counterterm also the closed forms on the reduced form)"""
    c1, c2 = (-(N + 2) / 2, (N + 2) / 6) if ct else (0.0, 0.0)
    R = F.unreduced(N, 1, P, c1, c2, mixed=mixed)
    w = F.ws(N, 1, P, R)
    out = {"X": R["X"], "AX": P["A"] * R["X"], "w": w}
    if not mixed:
        return out
    out["engine"], out["exponents"] = engine(N, P, w, ct)
    if ct:
        Rr = F.reduced(N, 1, P, 0, 0, s_r=P["s_r"])
        out["reduced_minus_unreduced"] = max(abs(Rr[k] - R[k]) for k in ("X", "T1", "S1"))
        b3, e2, _ = F.pert_d1(N)
        r = F.d1s(N, 1, P, float(b3), float(e2), s_r=P["s_r"])
        out["closed"] = {NAMES[k]: r[k] for k in NAMES}
    return out


# --------------------------------------------------------------------------------------------- closed forms
def closed_forms(N):
    """the d = 1 closed forms of the exact checks (50 digits): the five d1, and X, w2, w2p with MPR's counterterm"""
    P2, P4, Z3, Z5 = IN.PI ** 2, IN.PI ** 4, IN.ZETA3, IN.ZETA5
    q = lambda f: D(f.numerator) / D(f.denominator)
    b = q(Fr(405 * N * N + 890 * N + 124, 1944)) - (48 + 2 * (N - 1) * (7 * Z3 - 2)) / (3 * P2)
    e = q(Fr(405 * N * N - 82 * N - 1172, 1944)) - (8 + (N - 1) * (7 * Z3 - 2)) / (3 * P2) - P2 / 8
    shift = q(Fr(4 * (N + 2), 243))
    X = q(Fr(3 * N * N - 38 * N - 84, 96))
    w2 = X - 2 / P2 + (N - 1) * (2 - 7 * Z3) / (4 * P2)
    w2p = X - D(3) / 4 + (2 + 21 * Z3) / P4 + (N - 1) * (D(1) / 4 + (12 - 93 * Z5) / (2 * P4))
    wp = (P2 * w2p - 8 * w2) / (P2 - 8)
    eta = (D(4) / 3 * wp + q(Fr((N + 4) * (N + 8), 6)) - q(Fr(N + 2, 2)) - 8 * P2 / (27 * (P2 - 8))
           - q(Fr(916 + 206 * N, 243)))
    return {"beta_paper": b, "eta_phi2_paper": e, "eta_paper": eta, "beta_test": b - shift,
            "eta_phi2_test": e - shift, "X": X, "w2": w2, "w2p": w2p}


def giorgini(N):
    """the bare corrections of Giorgini et al. (2020), {...} of 1 + g {...}: two-point (4.2), four-point (4.6),
    derivative of the two-point function (4.8), ground-state energy (4.12); ours are w = -{...} (g = -t)"""
    P2, P4, Z3, Z5 = IN.PI ** 2, IN.PI ** 4, IN.ZETA3, IN.ZETA5
    c, n2 = D(5) / 24, D(7) * N * N / 32
    return {"w2": c + 5 / (2 * P2) - 7 * Z3 / (4 * P2) + (D(9) / 16 - 1 / (2 * P2) + 7 * Z3 / (4 * P2)) * N + n2,
            "w4": c + 13 / P2 - 7 * Z3 / (2 * P2) + (D(9) / 16 - 1 / P2 + 7 * Z3 / (2 * P2)) * N + n2,
            "w2p": c + 4 / P4 - 21 * Z3 / P4 - 93 * Z5 / (2 * P4) + (D(-3) / 16 - 6 / P4 + 93 * Z5 / (2 * P4)) * N + n2,
            "X": n2 + D(9) * N / 16 + c}


def free_energy(N):
    """the exact 1/k coefficient of the ground-state energy of the O(N) oscillator, -(21N^2+54N+20)/72"""
    return Fr(-(21 * N * N + 54 * N + 20), 72)


def amplitude_bracket(s):
    """'[-3.2494e-32 +/- 4.99e-37]' -> |value| + radius"""
    v, r = s.strip("[]").split("+/-")
    return abs(float(v)) + float(r)


# ------------------------------------------------------------------------------------------------------- the run
def compute(ns=NS):
    raw = IN.integrals_d1()
    Ps = {g: integrals(g, raw) for g in GAUGES}
    ex = IN.exact_d1()
    out = {"gauges": {}, "N": {}}
    for g in GAUGES:
        P = Ps[g]
        out["gauges"][g] = {"s_t": P["s_t"], "s_r": P["s_r"],
                            "reductions": {"Q2": P["Q2"] - (2 * P["X2u"] - 6 * (P["ZLf"] - P["s_t"] * P["I1"] ** 2 / 3)
                                                            - 2 * P["s_t"] * P["I1"] ** 2 + 2 * P["I1"] ** 2 / P["A"]),
                                           "Q2T": P["Q2T"] - (2 * P["X2uT"] - 2 * P["ZT"]),
                                           "F2T": P["F2T"] - (P["P2uT"] - P["I1"] ** 2 / P["I2"]),
                                           "PuT": P["PuT"] - P["s_r"] * P["I2"] * P["I1"],
                                           "cTc": P["cTc"] - P["I2"] / 4}}
    dP = Ps["delta-delta"]
    out["mpr_diagrams"] = {k: [dP[k], str(v)] for k, v in MPR_DIAGRAMS}
    pi2 = math.pi ** 2
    out["F2T_closed"] = [dP["F2T"], 1 - pi2 / 4 - 7 * float(IN.ZETA3) / 2]
    for N in ns:
        rN = {"gauges": {}}
        for g in GAUGES:
            if N == 1 and Ps[g]["s_r"] != 0:
                continue
            rN["gauges"][g] = {"ct": evaluate(N, Ps[g], True), "bare": evaluate(N, Ps[g], False),
                               "bare_diag": evaluate(N, Ps[g], False, mixed=False)}
        rN["closed_forms"] = {k: str(v) for k, v in closed_forms(N).items()}
        rN["giorgini"] = {k: str(v) for k, v in giorgini(N).items()}
        rN["free_energy"] = str(free_energy(N))
        b3, e2, e1 = F.pert_d1(N)
        rN["pert_closed"] = {"beta3_paper": str(b3), "beta3_test": str(b3 - 2 * e2), "eta2": str(e2), "eps1": str(e1)}
        rN["pert_engine"] = {k: str(v) for k, v in pert_exact(N).items()}
        if str(N) in ex["N"]:
            rN["exact"] = {k: ex["N"][str(N)][k]["d1"] for k in KEYS}
            rN["amplitudes"] = ex.get("amplitude_ratio_minus_1", {}).get(str(N), {})
        out["N"][str(N)] = rN
    return out


def summary(res):
    """(text, checks {name: (value, tolerance)}, JSON-able dict)"""
    L, chk, js = [], {}, {"gauges": {}, "N": {}}
    L.append("d = 1 instanton integrals (data/integrals-d1.json); reductions of formula.reduced, per gauge:")
    for g, r in res["gauges"].items():
        L.append("   %-20s s_t %.6f s_r %.6f   %s" % (g, r["s_t"], r["s_r"], "  ".join("%s %.1e" % kv for kv in r["reductions"].items())))
        chk["reductions " + g] = (max(abs(v) for v in r["reductions"].values()), 1e-14)
        js["gauges"][g] = r
    L.append("diagrams of Malatesta, Parisi and Rizzo in d = 1 (delta translation gauge, their Eq. 70):")
    for k, (v, s) in res["mpr_diagrams"].items():
        L.append("   %-5s %+.17f   %s = %+.17f   diff %.1e" % (k, v, s, float(Fr(s)), v - float(Fr(s))))
        chk["MPR diagram " + k] = (abs(v - float(Fr(s))), 1e-15)
    v, c = res["F2T_closed"]
    L.append("F2T = %.17f, 1 - pi^2/4 - 7 zeta(3)/2 = %.17f, diff %.1e" % (v, c, v - c))
    chk["F2T closed form"] = (abs(v - c), 1e-14)
    js["mpr_diagrams"], js["F2T_closed"] = res["mpr_diagrams"], res["F2T_closed"]
    for N, rN in res["N"].items():
        n = int(N)
        cf = {k: D(v) for k, v in rN["closed_forms"].items()}
        gi = {k: D(v) for k, v in rN["giorgini"].items()}
        fe = Fr(rN["free_energy"])
        L.append("\nN = %s" % N)
        jN = {"closed_forms": rN["closed_forms"], "giorgini": rN["giorgini"], "free_energy": rN["free_energy"],
              "gauges": {}}
        dev = {k: 0.0 for k in ("X ct", "w2 bare", "w4 bare", "w2p bare", "X bare", "AX bare", "AX diag", "pert",
                                "reduced", "spread", "exact", "closed numeric", "exponents")}
        allv = {k: [] for k in KEYS}
        dev["pert"] = max(abs(Fr(rN["pert_engine"][k]) - Fr(rN["pert_closed"][k])) for k in rN["pert_closed"])
        for g, r in rN["gauges"].items():
            ct, bare, diag = r["ct"], r["bare"], r["bare_diag"]
            dev["X ct"] = max(dev["X ct"], abs(ct["X"] - float(cf["X"])))
            for k in ("w2", "w4", "w2p"):
                dev[k + " bare"] = max(dev[k + " bare"], abs(bare["w"][k] + float(gi[k])))
            dev["X bare"] = max(dev["X bare"], abs(bare["X"] + float(gi["X"])))
            dev["AX bare"] = max(dev["AX bare"], abs(bare["AX"] - float(fe)))
            dev["AX diag"] = max(dev["AX diag"], abs(diag["AX"] - float(fe) - (n - 1) / 4))
            dev["reduced"] = max(dev["reduced"], ct["reduced_minus_unreduced"])
            for e in (ct, bare):
                for k in KEYS:
                    allv[k].append(e["engine"][k])
                dev["exponents"] = max(dev["exponents"], abs(e["exponents"]["beta_paper"] - Fr(n + 6, 2)),
                                       abs(e["exponents"]["eta_paper"] - Fr(n + 4, 2)))
            for k in KEYS:
                allv[k].append(ct["closed"][k])
                dev["closed numeric"] = max(dev["closed numeric"], abs(ct["closed"][k] - float(cf[k])))
            L.append("   %-20s MPR c.t.: X %+.15f w2 %+.15f w4 %+.15f w2p %+.15f wp %+.15f" % (
                g, ct["X"], ct["w"]["w2"], ct["w"]["w4"], ct["w"]["w2p"], ct["w"]["wp"]))
            L.append("   %-20s bare:     X %+.15f w2 %+.15f w4 %+.15f w2p %+.15f;  A X %+.15f, diagonal FP %+.15f" % (
                "", bare["X"], bare["w"]["w2"], bare["w"]["w4"], bare["w"]["w2p"], bare["AX"], diag["AX"]))
            L.append("   %-20s d1 closed (R1)-(R3): %s" % ("", "  ".join("%+.15f" % ct["closed"][k] for k in KEYS)))
            L.append("   %-20s d1 engine, MPR c.t.: %s" % ("", "  ".join("%+.15f" % ct["engine"][k] for k in KEYS)))
            L.append("   %-20s d1 engine, bare:     %s" % ("", "  ".join("%+.15f" % bare["engine"][k] for k in KEYS)))
            jN["gauges"][g] = {"X": ct["X"], "w": ct["w"], "d1_closed": ct["closed"], "d1_engine_ct": ct["engine"],
                               "d1_engine_bare": bare["engine"], "bare_w": bare["w"], "bare_AX": bare["AX"],
                               "diag_AX": diag["AX"]}
        dev["spread"] = max(max(v) - min(v) for v in allv.values())
        L.append("   closed forms: %s" % "  ".join("%s %s" % (k, str(+cf[k])[:20]) for k in KEYS))
        L.append("   Giorgini et al., 1 + g {...}: two-point %s, four-point %s, derivative %s, ground state %s" % tuple(
            str(+gi[k])[:18] for k in ("w2", "w4", "w2p", "X")))
        L.append("   exact free energy -(21N^2+54N+20)/72 = %s; with the product of the diagonal elements + (N-1)/4 = %s"
                 % (fe, fe + Fr(n - 1, 4)))
        if "exact" in rN:
            ce = {k: D(rN["exact"][k]["value"]) for k in KEYS}
            un = {k: D(rN["exact"][k]["unc"]) for k in KEYS}
            dev["exact"] = max(abs(v - float(ce[k])) for k in KEYS for v in allv[k])
            dcl = {k: abs(cf[k] - ce[k]) for k in KEYS}
            L.append("   exact (250 orders):     %s" % "  ".join("%s %s(%s)" % (k, str(ce[k])[:20], rN["exact"][k]["unc"])
                                                                  for k in KEYS))
            L.append("   closed - exact:         %s" % "  ".join("%s %.1e" % (k, dcl[k]) for k in KEYS))
            jN["closed_minus_exact"] = {k: float(dcl[k]) for k in KEYS}
            jN["exact_unc"] = {k: float(un[k]) for k in KEYS}
            for k in KEYS:
                chk["N = %s closed form - exact, %s" % (N, k)] = (float(dcl[k]), max(float(un[k]), 1e-30))
            amp = {k: amplitude_bracket(v) for k, v in rN["amplitudes"].items() if k != "E0"}
            if amp:
                jN["amplitude_ratio_minus_1_max"] = max(amp.values())
                L.append("   leading amplitudes / formula - 1: max %.1e" % max(amp.values()))
        L.append("   max deviations: %s" % ", ".join("%s %.1e" % (k, float(v)) for k, v in dev.items()))
        tol = {"X ct": 1e-14, "w2 bare": 1e-14, "w4 bare": 1e-14, "w2p bare": 1e-14, "X bare": 1e-14, "AX bare": 1e-14,
               "AX diag": 1e-14, "pert": 0, "reduced": 1e-13, "spread": 1e-12, "exact": 1e-13, "closed numeric": 1e-13,
               "exponents": 0}
        for k, v in dev.items():
            chk["N = %s %s" % (N, k)] = (float(v), tol[k])
        jN["deviations"] = {k: float(v) for k, v in dev.items()}
        js["N"][N] = jN
    return "\n".join(L) + "\n", chk, js


def main(argv):
    ns, out, quiet = NS, None, False
    it = iter(argv)
    for x in it:
        if x == "--N":
            ns = tuple(int(t) for t in next(it).split(","))
        elif x == "--json":
            out = next(it)
        elif x == "--quiet":
            quiet = True
        else:
            raise SystemExit(__doc__)
    text, chk, js = summary(compute(ns))
    bad = [k for k, (v, t) in chk.items() if not v <= t]
    text += "\n%d comparisons, %d outside their tolerance%s\n" % (len(chk), len(bad), (": " + "; ".join(bad)) if bad else "")
    if out:
        js["_comment"] = ("d = 1 evaluation of the formulas of the expansion to two loops: per gauge and N, X, the w's "
                          "and the d1 by the closed forms and the engine; the closed forms (50 digits); the bare "
                          "corrections of Giorgini et al.; deviations; written by instanton/onedim.py")
        js["checks"] = {k: list(v) for k, v in chk.items()}
        IN.write_json(out, js)
    if not quiet:
        sys.stdout.write(text)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

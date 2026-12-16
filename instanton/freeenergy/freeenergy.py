#!/usr/bin/env python3
# freeenergy.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The two-loop free energy of the one-component theory (N = 1) in d = 1, 2 or 3 dimensions from the programs of
# this directory: runs diag1, sdiag and rterm (d = 3) or rterm2 (d = 2), or reads their outputs, extrapolates the
# two-point diagram S in the cutoff of the partial waves, and assembles in the two gauges L_perp and L_G the
# two-loop coefficient xi_ren = xi - (3/4) V G0(0)^2 of Malatesta, Parisi and Rizzo, Nucl. Phys. B 922 (2017) 293
# (MPR), with the Faddeev-Popov determinant of the translations, and the 1/k coefficient of the free energy, A X =
# -A xi_ren.  In d = 1 it assembles instead the diagrams of MPR's Eq. (72), whose combination xi + 3V/16 is 95/96
# (and A X = -95/72, the Bender-Wu coefficient).  For d = 2 its JSON is ../data/free-energy-d2.json, from which
# ../paper.py takes the d = 2 numbers.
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
"""usage: freeenergy.py D [--bin DIR] [--work DIR] [--from-json FILE] [--json FILE] [--compare FILE]

Runs the programs of DIR (default bin/ beside this script) for the dimension D (1, 2 or 3) with the settings of
RUNS (about 15 seconds in d = 1, 2.5 minutes in d = 2, one minute in d = 3), in the directory WORK (default a
temporary one, removed after; diag1 writes Hr_dD.dat there), or with --from-json FILE takes their outputs from
the 'runs' of a file written by this script; then prints the inputs, the extrapolation of S and the totals (for
d = 2 and 3 also the table of the other treatments of the Jacobian, with MPR's own numbers), writes them to FILE with --json, and with --compare FILE compares them with a stored file: the runs
byte for byte (informational), every diagram to 1e-9 and A X to 1e-8 (exit status 1 if not).

The assembly (MPR's normalization and mass counterterm, dm^2 = -3 g G0(0) + 6 g^2 K(0), with K(0) in any d):
    xi_ren = -(9/2) (107a) - 3 (S + R) - (3/4) (104) + (3/A) (107b) + J2,    J2 = d (d - 1)/(4 A),
the last the two-loop term of the determinant of the Faddeev-Popov matrix of the translations; A X = -A xi_ren.
In d = 1: xi + 3V/16 = -(9/2) Da - 3 Db - (3/4) (Dc - V/4) + (3/A) Dg.  S(L), the partial sums over the partial
waves l <= L, is extrapolated as S(L) = S + a L^-p: p is measured on the three largest cutoffs and rounded to an
integer (4 in d = 2, 2 in d = 3), S is the Richardson extrapolation with that p from the two largest, and its
error the largest difference from the three-point fits (p free) on the last two triples of cutoffs, plus
QUADRATURE, the change of S with the quadrature measured in d = 3 (sdiag_q, 14 points and panels of 0.35, at
L = 60: 8.3e-8 and 1.07e-7 in the two gauges), not measured in d = 2.  The error of xi_ren is 3 times that of
S plus the difference of the two gauges, those of the other diagrams (about 1e-10) being negligible; the value
reported is that of L_G, the Gaussian gauge of the translations, as in the paper.  Python >= 3.6, standard
library only."""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
# the runs behind ../data/free-energy-d2.json and the validations in d = 1 and 3: (program, arguments)
RUNS = {1: (("diag1", "1 1 0.002"), ("sdiag", "1 1 0.004")),
        2: (("diag1", "2 100 0.002"), ("sdiag", "2 100 0.004"), ("rterm2", "")),
        3: (("diag1", "3 100 0.002"), ("sdiag", "3 200 0.004"), ("rterm", "0.002"))}
QUADRATURE = 1.1e-7
GAUGES = (("perp", "L_perp (delta gauge)"), ("G", "L_G=(M+P)^-1 (Gaussian gauge)"))
# MPR's Tables III and IV (the values of that work, typed): the diagrams and the totals they quote
MPR = {2: dict(D104=0.0555027, a=-0.11569, b=-0.20829, S=-0.0875141, R=-7.19815e-3, c=-0.0130032),
       3: dict(D104=0.058015, a=0.38075, b=10.0620, S=-1.1295, R=-5.45801e-3, c=-14.170027)}


def number(pattern, text, cast=float):
    m = re.search(pattern, text)
    if not m:
        raise ValueError("not found in the output: %s" % pattern)
    return cast(m.group(1))


F = r"([-+]?[0-9.]+(?:e[-+]?[0-9]+)?)"


def parse_diag(text):
    """the output of diag1: constants, identities and, per gauge, the diagrams"""
    out = {"Phi0": number(r"Phi\(0\)=" + F, text), "I2": number(r"I2=" + F, text), "I4": number(r"I4=" + F, text),
           "I6": number(r"I6=" + F, text), "A": number(r"A=I4/4=" + F, text),
           "grad2": number(r"\(1/d\)int\(grad Phi\)\^2=" + F, text),
           "virial": number(r"virial \(I4-I2\)/d=" + F, text), "I2_4d": number(r"I2/\(4-d\)=" + F, text),
           "c107": number(r"<DPhi\|L\|DPhi> = " + F, text), "LDPhi": number(r"on grid = " + F, text),
           "eps0": number(r"eps0 = " + F, text)}
    if "l=2:" in text:
        out["l2"] = number(r"<S_mn\|L\|S_mn> = " + F, text)
        out["trE2"] = number(r"<tr E\^2> = " + F, text)
        out["tensor"] = [number(r"tensor coefficients: a=" + F, text), number(r"  b=" + F, text)]
    sections = text.split("---- gauge: ")[1:]
    if len(sections) != 2:
        raise ValueError("diag1: two gauges expected, %d found" % len(sections))
    for (g, _), s in zip(GAUGES, sections):
        v = {"D104": number(r"\(104\)=int H\^2 = " + F, s), "a": number(r"\(107a\) = " + F, s),
             "b": number(r"\(107b\) = " + F, s), "b_identity": number(r"via identity " + F, s),
             "intH": number(r"int H = " + F, s)}
        if "d=1:" in s:
            v.update({"Da": number(r"Da=" + F, s), "Dg": number(r"Dg=" + F, s), "Dc": number(r"Dc-V/4=" + F, s)})
        out[g] = v
    return out


def parse_sdiag(d, text):
    """the output of sdiag: d = 1, S and Db per gauge; d = 2, 3, {L: [S_perp, S_G]}"""
    if d == 1:
        return {"perp": {"S": number(r"S_perp=" + F, text), "Db": number(r"Db_perp=" + F, text)},
                "G": {"S": number(r"S_G=" + F, text), "Db": number(r"Db_G=" + F, text)},
                "G0cube": number(r"G0\^3 part=" + F, text)}
    rows = re.findall(r"^L=\s*(\d+)\s+S_perp=" + F + r"\s+S_G=" + F, text, re.M)
    if len(rows) < 3:
        raise ValueError("sdiag: at least three cutoffs are needed, %d found" % len(rows))
    return {int(L): [float(a), float(b)] for L, a, b in rows}


def parse_rterm(text):
    return {"I2": number(r"I2=" + F, text), "R": number(r"R=" + F, text)}


def three_point(L, S):
    """S(L) = S_inf + a L^-p through three points: (p, S_inf), p by bisection"""
    (L1, L2, L3), (S1, S2, S3) = L, S
    r = (S2 - S1) / (S3 - S2)
    f = lambda p: (L1 ** -p - L2 ** -p) / (L2 ** -p - L3 ** -p) - r
    lo, hi = 0.1, 12.0
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if f(lo) * f(m) <= 0:
            hi = m
        else:
            lo = m
    p = 0.5 * (lo + hi)
    return p, S3 - (S3 - S2) / (L3 ** -p - L2 ** -p) * L3 ** -p


def extrapolate(partial, k):
    """the extrapolation of the column k (0: L_perp, 1: L_G) of the partial sums {L: [S_perp, S_G]}"""
    Ls = sorted(partial)
    S = [partial[L][k] for L in Ls]
    fits = [three_point(Ls[i:i + 3], S[i:i + 3]) for i in range(max(0, len(Ls) - 4), len(Ls) - 2)]
    p = int(round(fits[-1][0]))
    value = S[-1] + (S[-1] - S[-2]) / ((Ls[-1] / Ls[-2]) ** p - 1)
    cutoff = max(abs(value - s) for _, s in fits)
    return {"value": value, "error": cutoff + QUADRATURE, "error_cutoff": cutoff, "p": p,
            "p_measured": fits[-1][0], "three_point": [s for _, s in fits], "cutoffs": Ls}


def assemble(d, outputs):
    """{gauge: {...}, 'AX': [value, error], ...} from the texts of the outputs {program: stdout}"""
    diag = parse_diag(outputs["diag1"])
    A = diag["A"]
    res = {"d": d, "constants": {k: diag[k] for k in ("Phi0", "I2", "I4", "I6", "A")}, "identities": {}}
    idn = res["identities"]
    idn["(107c)"] = [diag["c107"], -d * (d - 2) * A / 4]
    idn["L Delta Phi + x.grad Phi/2, largest"] = diag["LDPhi"]
    idn["A, (1/d) int (grad Phi)^2, (I4 - I2)/d, I2/(4 - d)"] = [A, diag["grad2"], diag["virial"], diag["I2_4d"]]
    idn["l = 1 zero eigenvalue"] = diag["eps0"]
    if "l2" in diag:
        idn["l = 2 part"] = [diag["l2"], A * (d - 1) * (d + 2) / 4]
        idn["<tr E^2>"] = [diag["trE2"], d * d * A / 4]
        idn["tensor a, b"] = [diag["tensor"], [-A / 4, A / 4]]
    if d == 1:
        sd = parse_sdiag(1, outputs["sdiag"])
        for g, _ in GAUGES:
            v = dict(diag[g])
            v["Db"] = sd[g]["Db"]
            v["S"] = sd[g]["S"]
            v["xi"] = -4.5 * v["Da"] - 3 * v["Db"] - 0.75 * v["Dc"] + 3 / A * v["Dg"]
            v["AX"] = -A * v["xi"]
            res[g] = v
        res["exact"] = {"xi + 3V/16": 95 / 96, "AX": -95 / 72, "Da": 13 / 168, "Db": -71 / 2016, "Dc - V/4": -319 / 420,
                        "Dg": 53 / 180, "A": 4 / 3, "I2": 4.0, "I4": 16 / 3, "I6": 128 / 15, "Phi0": math.sqrt(2)}
        res["AX"] = [res["G"]["AX"], abs(res["G"]["AX"] - res["perp"]["AX"])]
        return res
    partial = parse_sdiag(d, outputs["sdiag"])
    rt = parse_rterm(outputs["rterm2" if d == 2 else "rterm"])
    R = rt["R"]
    res["S_partial"] = {str(L): v for L, v in sorted(partial.items())}
    res["R"] = R
    J2 = d * (d - 1) / (4 * A)
    for k, (g, _) in enumerate(GAUGES):
        v = dict(diag[g])
        v["S"] = extrapolate(partial, k)
        v["base"] = -4.5 * v["a"] - 3 * (v["S"]["value"] + R) - 0.75 * v["D104"] + 3 / A * v["b"]
        v["J2"] = J2
        v["xi_ren"] = v["base"] + J2
        v["AX"] = -A * v["xi_ren"]
        res[g] = v
    diff = abs(res["G"]["base"] - res["perp"]["base"])
    err = 3 * res["G"]["S"]["error"] + diff
    res["gauge_difference"] = diff
    res["xi_ren"] = [res["G"]["xi_ren"], err]
    res["AX"] = [res["G"]["AX"], A * err]
    return res


def totals_lines(d, A, R, vals):
    """the table of the other treatments of the Jacobian and of MPR's numbers, from A, R and per gauge D104, a, b, S"""
    out = []
    if d == 2:
        for g, v in vals.items():
            base = -4.5 * v['a'] - 3 * (v['S'] + R) - 0.75 * v['D104'] + 3 / A * v['b']
            out.append("gauge %-5s base=%.8f  +det J d(d-1)/(4A)=%.8f -> xi_ren=%.7f  F 1/k coeff=%.5f ; MPR-J (=0 at "
                       "d=2) -> xi_ren=%.7f F=%.5f" % (g, base, d * (d - 1) / (4 * A), base + d * (d - 1) / (4 * A),
                                                        -A * (base + d * (d - 1) / (4 * A)), base, -A * base))
        m = MPR[2]
        base = -4.5 * m['a'] - 3 * (m['S'] + m['R']) - 0.75 * m['D104'] + 3 / A * m['b']
        out.append("MPR Table III d=2: base=%.5f ; +(69 printed)-> %.5f ; +(68i)-> %.5f ; Table IV 0.6553(2) ; "
                   "F(MPR)=%.4f" % (base, base - (d - 1) / (2 * A * d) * m['c'],
                                    base - (d - 1) / (2 * A * A * d) * m['c'], -A * 0.6553))
        return out
    c107 = -d * (d - 2) * A / 4
    J = {'det (correct)': d * (d - 1) / (4 * A),
         'MPR (68i) mult. -(d-1)/(2A^2 d)*(107c)': -(d - 1) / (2 * A * A * d) * c107,
         'MPR (69) as printed -(d-1)/(2Ad)*(107c)': -(d - 1) / (2 * A * d) * c107,
         'literal diag product, no Delta/d replacement': d * (d - 1) / (8 * A)}
    for g, v in vals.items():
        base = -4.5 * v['a'] - 3 * (v['S'] + R) - 0.75 * v['D104'] + 3 / A * v['b']
        out.append("gauge %-5s  non-Jacobian-2leg part = %.9f" % (g, base))
        for k, j in J.items():
            out.append("   J=%-48s %.9f  xi_ren=%.7f  F 1/k coeff=%.5f" % (k, j, base + j, -A * (base + j)))
    m = MPR[3]
    base = -4.5 * m['a'] - 3 * (m['S'] + m['R']) - 0.75 * m['D104'] + 3 / A * m['b']
    out.append("MPR Table III: base=%.5f ; +(69 printed) -> %.5f ; +(68i) -> %.5f ; Table IV says 3.4988(9)"
               % (base, base - (d - 1) / (2 * A * d) * m['c'], base - (d - 1) / (2 * A * A * d) * m['c']))
    return out


def report(res):
    """the readable summary of an assembly"""
    d, A = res["d"], res["constants"]["A"]
    c = res["constants"]
    out = ["d = %d: Phi(0) = %.15f, A = %.12f, I2 = %.12f, I6 = %.12f" % (d, c["Phi0"], A, c["I2"], c["I6"])]
    for k, v in res["identities"].items():
        out.append("  identity %s: %s" % (k, v))
    if d == 1:
        for g, name in GAUGES:
            v = res[g]
            out.append("  %s: Da = %.12f, Db = %.12f, Dc - V/4 = %.12f, Dg = %.12f; xi + 3V/16 = %.12f "
                       "(95/96 = %.12f), A X = %.12f" % (name, v["Da"], v["Db"], v["Dc"], v["Dg"], v["xi"], 95 / 96,
                                                         v["AX"]))
        return out
    out.append("  R = %.10e" % res["R"])
    for k, (g, name) in enumerate(GAUGES):
        v = res[g]
        s = v["S"]
        out.append("  %s: (104) = %.12f, (107a) = %.12f, (107b) = %.12f, S(L = %d) = %.12f" % (
            name, v["D104"], v["a"], v["b"], s["cutoffs"][-1], res["S_partial"][str(s["cutoffs"][-1])][k]))
        out.append("    S extrapolated with p = %d (measured %.3f): %.10f +- %.1e (cutoff %.1e, quadrature %.1e); "
                   "three-point fits %s" % (s["p"], s["p_measured"], s["value"], s["error"], s["error_cutoff"],
                                            QUADRATURE, ", ".join("%.10f" % x for x in s["three_point"])))
        out.append("    non-Jacobian part %.9f + J2 %.9f = xi_ren %.9f, A X = %.7f" % (v["base"], v["J2"], v["xi_ren"],
                                                                                    v["AX"]))
    out.append("  gauge difference of xi_ren %.1e; xi_ren = %.8f +- %.1e, A X = %.6f +- %.1e (gauge L_G)" % (
        res["gauge_difference"], res["xi_ren"][0], res["xi_ren"][1], res["AX"][0], res["AX"][1]))
    out.append("  the other treatments of the Jacobian and MPR's numbers, with these inputs:")
    vals = {g: {"D104": res[g]["D104"], "a": res[g]["a"], "b": res[g]["b"], "S": res[g]["S"]["value"]}
            for g, _ in GAUGES}
    out += ["    " + x for x in totals_lines(d, A, res["R"], vals)]
    return out


def run_programs(d, bindir, work, settings):
    """{program: stdout}, running each program of settings in work (stderr discarded)"""
    out = {}
    for prog, args in settings:
        cmd = [os.path.join(bindir, prog)] + args.split()
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, cwd=work)
        if p.returncode:
            raise RuntimeError("%s: exit status %d\n%s" % (" ".join(cmd), p.returncode, p.stderr[-2000:]))
        out[prog] = p.stdout
    return out


def document(d, res, outputs, settings):
    """the JSON written by --json: the assembly, the settings and the runs"""
    doc = {"about": ("The two-loop free energy of the one-component theory (N = 1) in d = %d, in the notation of "
                     "Malatesta, Parisi and Rizzo, Nucl. Phys. B 922 (2017) 293 (MPR): their normalization and mass "
                     "counterterm, dm^2 = -3 g G0(0) + 6 g^2 K(0) (with K(0) in every dimension, as there), and the "
                     "determinant of the Faddeev-Popov matrix of the translations. 'result': the constants and the "
                     "identities of the instanton, the partial sums of S, R, and per gauge ('perp': L_perp, the "
                     "delta gauge of the translations; 'G': L_G, the Gaussian gauge) the diagrams, S extrapolated "
                     "with its error, xi_ren and A X; 'AX', the 1/k coefficient of the free energy, -A xi_ren, in "
                     "the gauge G, with its error; 'runs': the outputs of the programs, line by line. Written by "
                     "instanton/freeenergy/freeenergy.py; its docstring gives the assembly and the errors." % d),
           "provenance": ("The programs of instanton/freeenergy (radial Green functions in partial waves, the "
                          "instanton in long double), written from MPR's paper and first principles only, "
                          "independently of instanton/numerics."),
           "settings": {"runs": [" ".join(x for x in (p, a) if x) for p, a in settings],
                        "grid": "s = log(1e-10) .. 30, r = log(1 + e^s); the step is the last argument of diag1 "
                                "and sdiag", "quadrature_allowance": QUADRATURE},
           "result": res, "runs": {p: outputs[p].splitlines() for p, _ in settings}}
    return doc


def compare(new, old):
    """lines and verdict: the runs (informational), every diagram to 1e-9, A X to 1e-8"""
    lines, ok = [], True
    for p in old["runs"]:
        same = new["runs"].get(p) == old["runs"][p]
        lines.append("  run %-7s %s" % (p, "byte-identical" if same else "different"))
    a, b = new["result"], old["result"]
    worst = 0.0
    for g, _ in GAUGES:
        for k in ("D104", "a", "b"):
            worst = max(worst, abs(a[g][k] - b[g][k]))
        if "S" in a[g] and isinstance(a[g]["S"], dict):
            worst = max(worst, abs(a[g]["S"]["value"] - b[g]["S"]["value"]))
    dax = abs(a["AX"][0] - b["AX"][0])
    ok = worst <= 1e-9 and dax <= 1e-8
    lines.append("  largest difference of a diagram %.1e (<= 1e-9), of A X %.1e (<= 1e-8): %s" % (
        worst, dax, "agree" if ok else "DIFFER"))
    return lines, ok


def main(argv):
    if not argv or argv[0] not in ("1", "2", "3"):
        sys.exit(__doc__)
    d = int(argv[0])
    bindir, work, src, out, cmp = os.path.join(HERE, "bin"), None, None, None, None
    it = iter(argv[1:])
    for x in it:
        if x == "--bin":
            bindir = next(it)
        elif x == "--work":
            work = next(it)
        elif x == "--from-json":
            src = next(it)
        elif x == "--json":
            out = next(it)
        elif x == "--compare":
            cmp = next(it)
        else:
            sys.exit(__doc__)
    if src:
        with open(src) as fh:
            stored = json.load(fh)
        settings = [tuple((s.split(" ", 1) + [""])[:2]) for s in stored["settings"]["runs"]]
        outputs = {p: "".join(line + "\n" for line in stored["runs"][p]) for p, _ in settings}
    else:
        settings = RUNS[d]
        tmp = None
        if work is None:
            tmp = work = tempfile.mkdtemp(prefix="freeenergy-")
        try:
            outputs = run_programs(d, bindir, work, settings)
        finally:
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)
    res = assemble(d, outputs)
    print("\n".join(report(res)))
    doc = document(d, res, outputs, settings)
    if out:
        with open(out, "w") as fh:
            json.dump(doc, fh, indent=1)
            fh.write("\n")
    if cmp:
        with open(cmp) as fh:
            lines, ok = compare(doc, json.load(fh))
        print("comparison with %s:" % cmp)
        print("\n".join(lines))
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1:])

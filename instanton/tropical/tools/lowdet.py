#!/usr/bin/env python3
# lowdet.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The GPU runs of the tropical sampler: the deterministic (CPU) part of the d3 rest and the GPU manifest of the low
# part (workstation).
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
"""lowdet.py -- the deterministic (CPU) part of the d3 rest and the GPU manifest of the low part (workstation).

Input: manifest/low-raw.json (tools/lowlist.py); eval_d3's outputs in cpu/: onept-grid{0,1,2}.txt (the
one-point factors int d^3x M(r) prod H(x,x) on three radial grids; columns gauge0 = gaussian-delta (gd, L_orth),
gauge1 = delta-delta (dd, L_perp)) and moments-grid{0,1,2}.txt (the radial moments M(a,b,c) = int d^3x Phi^a r^b
Phi'^c of the line-free two-point factors, written as cpu/moments-job.txt by 'lowdet.py job').

The deterministic part, per function, N and gauge (det.json, the --det slot of the merges):
  const(f, N)            the integral-free part of every piece (lowlist: 'constant_d3'), the same in both gauges;
  sum_i coef_i prod_k O_k  the integrals made of one-point factors only;
  the line-free two-point specs (points joined only by (x_i - x_j)^2 and x_hat_i . x_hat_j): products of radial
                         moments and angular averages <z^m> = 1/(m+1) (m even), 0 (m odd);
errors: the spread of the three radial grids (eval_d3 -g 0, 1, 2), added linearly with 1e-10 relative.
The GPU part: every other spec, coefficient per gauge coef_g[f][N] = sum over its integrals coef * prod O_k(g).
The d3(w3 = 0) part (priors/sens3-d3.txt, gaussian-delta; gauge independent; the error
of X2 moves it by ~0.12) is kept apart ('offset').  It leaves out the products of lower-order pieces that w^(3) contains: the
assembly (higher/d3.py) takes instead d3 at the third-order pieces = 0, products included (higher/compose3.py).

Outputs: det.json, manifest/low.json (the GPU specs; samples filled by tools/lowplan.py), lists/low.txt
usage: python3 -B tools/lowdet.py job   (writes cpu/moments-job.txt)
       python3 -B tools/lowdet.py       (after the eval_d3 runs)
"""
import json
import math
import os
import re
import sys

HERE = os.environ.get("REBAR_TROPICAL_OUT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUNCS = ("beta", "eta_phi2", "eta")
GAUGES = ("dd", "gd")
# d3 at w3 = 0 and its sensitivities to the third-order pieces (gaussian-delta), stored in priors/sens3-d3.txt: its d3(w3 = 0)
SENS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "priors", "sens3-d3.txt")
REPS = 32


def noline(spec):
    n, ws, es, r2, sub, dots = spec.split("|")
    return not es


def mono(w):
    a = b = c = 0
    for x in w.split("*"):
        if x == "1":
            continue
        if x == "Phi":
            a += 1
        elif x.startswith("Phi") and x[3:].isdigit():
            a += int(x[3:])
        elif x == "xdPhi":
            b, c = b + 1, c + 1
        elif x == "rPhi":
            a, b = a + 1, b + 1
        elif x == "x2":
            b += 2
        else:
            raise ValueError(x)
    return (a, b, c)


def noline_terms(spec):
    """-> [(coef, mono0, mono1, m)]: integral = sum coef M(mono0) M(mono1) <z^m>"""
    n, ws, es, r2, sub, dots = spec.split("|")
    assert n == "2" and sub == "0"
    w = ws.split(";")
    m0, m1 = mono(w[0]), mono(w[1])
    k = len(dots.split(",")) if dots else 0
    nr = len(r2.split(",")) if r2 else 0
    assert nr <= 1
    if nr == 0:
        return [(1.0, m0, m1, k)]
    add = lambda m, db: (m[0], m[1] + db, m[2])
    return [(1.0, add(m0, 2), m1, k), (1.0, m0, add(m1, 2), k), (-2.0, add(m0, 1), add(m1, 1), k + 1)]


def zavg(m):
    return 0.0 if m % 2 else 1.0 / (m + 1)


def read_eval(fn):
    """eval_d3 output -> {id: (gauge0 = gd, gauge1 = dd)}"""
    out = {}
    for line in open(fn):
        p = line.split()
        if not p or p[0].startswith("#"):
            continue
        nl = (len(p) - 1) // 2 - 2
        out[int(p[0])] = {"gd": float(p[1]), "dd": float(p[1 + 2 + nl])}
    return out


def offsets():
    off = {}
    N = None
    for line in open(SENS):
        m = re.match(r"N = (\d)", line)
        if m:
            N = int(m.group(1))
            continue
        p = line.split()
        if len(p) > 7 and p[0] in ("beta_paper", "eta_phi2_paper", "eta_paper"):
            f = p[0][:-6]
            off.setdefault(f, [0.0] * 5)[N] = float(p[6])
    return off


def main(argv):
    raw = json.load(open(os.path.join(HERE, "manifest", "low-raw.json")))
    specs = raw["specs"]
    mons = sorted(set(m for r in specs if noline(r["spec"]) for t in noline_terms(r["spec"]) for m in t[1:3]))
    if argv and argv[0] == "job":
        with open(os.path.join(HERE, "cpu", "moments-job.txt"), "w") as f:
            for k, m in enumerate(mons):
                f.write("C %d\nT1 1 (mono %d %d %d)\nE\n" % (k, m[0], m[1], m[2]))
        json.dump([list(m) for m in mons], open(os.path.join(HERE, "cpu", "moments-map.json"), "w"))
        print("cpu/moments-job.txt: %d moments" % len(mons))
        return
    O = [read_eval(os.path.join(HERE, "cpu", "onept-grid%d.txt" % g)) for g in range(3)]
    Mm = [read_eval(os.path.join(HERE, "cpu", "moments-grid%d.txt" % g)) for g in range(3)]
    mid = {tuple(m): k for k, m in enumerate(json.load(open(os.path.join(HERE, "cpu", "moments-map.json"))))}

    def oval(k, g, grid=0):
        return O[grid][k][g]

    def oerr(k, g):
        v = [O[q][k][g] for q in range(3)]
        return max(v) - min(v) + 1e-10 * abs(v[0])

    def mval(m, grid=0):
        return Mm[grid][mid[m]]["gd"]          # radial moments: gauge independent

    def prod_err(ks, g):
        v = 1.0
        for k in ks:
            v *= oval(k, g)
        e = sum(abs(v / oval(k, g)) * oerr(k, g) for k in ks) if ks else 0.0
        return v, e
    det = {f: {g: {"value": list(raw["constant_d3"][f]), "error": [0.0] * 5} for g in GAUGES} for f in FUNCS}
    parts = {f: {g: {"const": list(raw["constant_d3"][f]), "onept": [0.0] * 5, "noline": [0.0] * 5}
                 for g in GAUGES} for f in FUNCS}
    for ent in raw["det_integrals"]:
        for g in GAUGES:
            v, e = prod_err(ent["onept"], g)
            for f in FUNCS:
                for N in range(5):
                    c = ent["coef"][f][N]
                    det[f][g]["value"][N] += c * v
                    det[f][g]["error"][N] += abs(c) * e
                    parts[f][g]["onept"][N] += c * v
    gpu = []
    for r in specs:
        if noline(r["spec"]):
            ts = noline_terms(r["spec"])
            vals = [sum(c * mval(a, q) * mval(b, q) * zavg(m) for c, a, b, m in ts) for q in range(3)]
            I, eI = vals[0], max(vals) - min(vals) + 1e-10 * abs(vals[0])
            r["det_value"] = I
            for u in r["uses"]:
                for g in GAUGES:
                    v, e = prod_err(u["onept"], g)
                    for f in FUNCS:
                        for N in range(5):
                            c = u["coef"][f][N]
                            det[f][g]["value"][N] += c * v * I
                            det[f][g]["error"][N] += abs(c) * (abs(v) * eI + e * abs(I))
                            parts[f][g]["noline"][N] += c * v * I
            continue
        cg = {g: {f: [0.0] * 5 for f in FUNCS} for g in GAUGES}
        ce = {g: {f: [0.0] * 5 for f in FUNCS} for g in GAUGES}
        for u in r["uses"]:
            for g in GAUGES:
                v, e = prod_err(u["onept"], g)
                for f in FUNCS:
                    for N in range(5):
                        cg[g][f][N] += u["coef"][f][N] * v
                        ce[g][f][N] += abs(u["coef"][f][N]) * e
        gpu.append(dict(id=r["id"], spec=r["spec"], cls=r["cls"], points=r["points"], sampled_dim=3 * (r["points"] - 1),
                        nH=r["nH"], lines=r["lines"], rates=r["rates"], coef=cg, coef_err=ce,
                        cmax_N4=max(abs(cg[g][f][4]) for g in GAUGES for f in FUNCS),
                        uses=[dict(key_gen3=u["key_gen3"], sub=u["sub"], onept=u["onept"], pieces=u["pieces"],
                                   coef=u["coef"]) for u in r["uses"]]))
    off = offsets()
    json.dump(det, open(os.path.join(HERE, "det.json"), "w"), indent=1)
    doc = {
        "about": "d3 low part (GPU): the multi-point factors of the regrouped d = 3 integrals with a rule-M skeleton "
                 "of 1 or 2 points (tools/lowlist.py, tools/lowdet.py).  d3(f, N, g) = offset(f, N) + det(f, N, g) "
                 "+ sum_prod coef I(g) + sum_low coef[g][f][N] I(g); det = det.json (CPU: constants, one-point "
                 "products, line-free two-point specs), prod = the production manifest.",
        "spec_format": "trop3p low key 'n|w_0;..|edges|r2|sub|dots': w = 1 or factors joined by '*' (Phi, PhiK, "
                       "xdPhi = r Phi', x2 = r^2, rPhi = r Phi); edges 'i-jT', T = L, LT, H, HT (i = j), Y<abc> "
                       "(a, b, c in L, T: K_a K_b K_c - G0^3), R (G0^3 - k0 delta); r2 'i-j'; dots 'i.j' "
                       "(x_hat_i . x_hat_j)",
        "offset_w3_0": {"value": off, "error": 0.12,
                        "source": "tools/priors/sens3-d3.txt d3(w3=0) (gaussian-delta; printed to 1e-3; the "
                                  "error of X2 moves it by ~0.12)"},
        "det_parts": parts,
        "replicas": REPS,
        "specs": gpu,
    }
    json.dump(doc, open(os.path.join(HERE, "manifest", "low.json"), "w"), indent=1)
    os.makedirs(os.path.join(HERE, "lists"), exist_ok=True)
    with open(os.path.join(HERE, "lists", "low.txt"), "w") as f:
        f.write("# low.txt -- the d3 low part (manifest/low.json): id class samples(all %d replicas; floor until "
                "tools/lowplan.py) cmax(max |coef| over beta, eta_phi2, eta and gauges at N = 4) key\n" % REPS)
        for r in gpu:
            f.write("%d %s %.6g %.6g %s\n" % (r["id"], r["cls"], r.get("samples", REPS * 1e6), r["cmax_N4"],
                                              r["spec"]))
    print("det.json (constants + %d one-point integrals + %d line-free two-point specs); GPU specs %d" % (
        len(raw["det_integrals"]), sum(1 for r in specs if noline(r["spec"])), len(gpu)))
    for f in FUNCS:
        for g in GAUGES:
            print("  det %-9s %s: %s  (err %s)" % (f, g, " ".join("%+.6f" % x for x in det[f][g]["value"]),
                                                  " ".join("%.1e" % x for x in det[f][g]["error"])))
    print("  offset d3(w3=0): " + "; ".join("%s %s" % (f, " ".join("%+.3f" % x for x in off[f])) for f in FUNCS))


if __name__ == "__main__":
    main(sys.argv[1:])

#!/usr/bin/env python3
# lowdet_pieces3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The deterministic part of d3 and the one-point factors of its low specs piece by piece (data/d3-pieces3.json), from
# the low package of the GPU runs of d3 by its own computation (the package's tools/lowdet.py, whose helpers are
# imported; in the repository, ../tropical/tools/lowdet.py), in the
# Gaussian translation gauges lambda = 0 (dd), 1/4, 1/2 and 1 (gd): what higher/d3.py needs to give the twelve pieces
# of relative order t^3 one by one, which the composition of d4 takes (the products of compose4.py).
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
"""lowdet_pieces3.py -- the pieces of d3 one by one: the deterministic part per piece and the one-point factors.

usage: lowdet_pieces3.py LOW_PACKAGE_DIR LAMBDA_ONEPT_DIR REBAR_INSTANTON_DIR OUT.json

LOW_PACKAGE_DIR: the low package of the GPU runs of d3 (rbar-d3trop-gpu-low-2026-11-02: manifest/low-raw.json, its
eval_d3 outputs cpu/onept-grid{0,1,2}.txt, whose gauge 0 is gd and gauge 1 dd, and cpu/moments-grid{0,1,2}.txt with
cpu/moments-map.json).  LAMBDA_ONEPT_DIR: eval_d3 on the same grids with its gauge 1 the Gaussian translation gauge of
width kappa, lambda = 1/kappa^2 = 1/4 and 1/2 (eval_d3 -lam: onept-g{0,1,2}-lam{0.25,0.5}.txt; their gauge 0, gd,
must be the low package's).  The computation is lowdet.py's, with every coefficient taken from the uses' pieces
(X3 .. Q2T_2) instead of the three functions: per gauge and piece the deterministic part (the constants of the
pieces, the integrals made of one-point factors only, the line-free two-point specs) with lowdet.py's error (the
spread of the three grids), and the one-point factors O_k themselves, from which the coefficient of every low spec in
a piece follows (sum over its uses of the use's piece times the product of its O_k).  The proof that this is
lowdet.py's computation: the three functions rebuilt from the pieces with the weights of the manifests (cost3.py)
reproduce data/d3-det.json and the coefficients of every spec of data/d3-manifest-low.json in dd and gd, and the
piece X3 reproduces data/d3-x3.json.
"""
import hashlib
import importlib.util
import json
import lzma
import os
import sys

sys.dont_write_bytecode = True
P, LAMDIR, INST, OUT = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("lowdet", os.path.join(P, "tools", "lowdet.py"))
LD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LD)
sys.path.insert(0, os.path.join(INST, "higher"))
import compose3 as C3  # noqa: E402
import cost3  # noqa: E402

PIECES = C3.THIRD
GAUGES = ("dd", "gd", "lam0.25", "lam0.5")
FUNCS = ("beta", "eta_phi2", "eta")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


inputs = {}
raw_path = os.path.join(P, "manifest", "low-raw.json")
raw = json.load(open(raw_path))
inputs["low-raw.json"] = sha(raw_path)
O = [{} for _ in range(3)]
for q in range(3):
    fn = os.path.join(P, "cpu", "onept-grid%d.txt" % q)
    inputs["onept-grid%d.txt" % q] = sha(fn)
    e = LD.read_eval(fn)
    for k, v in e.items():
        O[q][k] = {"gd": v["gd"], "dd": v["dd"]}
    for lam in ("0.25", "0.5"):
        fn = os.path.join(LAMDIR, "onept-g%d-lam%s.txt" % (q, lam))
        inputs["onept-g%d-lam%s.txt" % (q, lam)] = sha(fn)
        e = LD.read_eval(fn)
        for k, v in e.items():
            if v["gd"] != O[q][k]["gd"]:
                raise SystemExit("lowdet_pieces3: %s: its gauge 0 is not the low package's gd (O_%d)" % (fn, k))
            O[q][k]["lam" + lam] = v["dd"]
Mm = [LD.read_eval(os.path.join(P, "cpu", "moments-grid%d.txt" % q)) for q in range(3)]
for q in range(3):
    inputs["moments-grid%d.txt" % q] = sha(os.path.join(P, "cpu", "moments-grid%d.txt" % q))
mid = {tuple(m): k for k, m in enumerate(json.load(open(os.path.join(P, "cpu", "moments-map.json"))))}


def oval(k, g, grid=0):
    return O[grid][k][g]


def oerr(k, g):
    v = [O[q][k][g] for q in range(3)]
    return max(v) - min(v) + 1e-10 * abs(v[0])


def mval(m, grid=0):
    return Mm[grid][mid[m]]["gd"]


def prod_err(ks, g):
    v = 1.0
    for k in ks:
        v *= oval(k, g)
    e = sum(abs(v / oval(k, g)) * oerr(k, g) for k in ks) if ks else 0.0
    return v, e


const = {p: list(raw["pieces_constants"].get(p, [0.0] * 5)) for p in PIECES}
det = {g: {p: {"value": list(const[p]), "error": [0.0] * 5} for p in PIECES} for g in GAUGES}
for ent in raw["det_integrals"]:
    for g in GAUGES:
        v, e = prod_err(ent["onept"], g)
        for p, arr in ent["pieces"].items():
            for N in range(5):
                det[g][p]["value"][N] += arr[N] * v
                det[g][p]["error"][N] += abs(arr[N]) * e
low = {}
for r in raw["specs"]:
    if LD.noline(r["spec"]):
        ts = LD.noline_terms(r["spec"])
        vals = [sum(c * mval(a, qq) * mval(b, qq) * LD.zavg(m) for c, a, b, m in ts) for qq in range(3)]
        Iv, eI = vals[0], max(vals) - min(vals) + 1e-10 * abs(vals[0])
        for u in r["uses"]:
            for g in GAUGES:
                v, e = prod_err(u["onept"], g)
                for p, arr in u["pieces"].items():
                    for N in range(5):
                        det[g][p]["value"][N] += arr[N] * v * Iv
                        det[g][p]["error"][N] += abs(arr[N]) * (abs(v) * eI + e * abs(Iv))
        continue
    low[r["id"]] = r
# the proof: the functions as lowdet.py computes them, from the pieces with the weights of the manifests
W = {N: cost3.weights(N) for N in range(5)}
pdet = json.load(open(os.path.join(INST, "data", "d3-det.json")))
inputs["d3-det.json"] = sha(os.path.join(INST, "data", "d3-det.json"))
cst = {f: [0.0] * 5 for f in FUNCS}
ddet = 0.0
for f in FUNCS:
    for g in ("dd", "gd"):
        for N in range(5):
            v = sum(W[N][f].get(p, 0.0) * det[g][p]["value"][N] for p in PIECES)
            ddet = max(ddet, abs(v - pdet[f][g]["value"][N]))
dconst = max(abs(sum(W[N][f].get(p, 0.0) * const[p][N] for p in PIECES) - raw["constant_d3"][f][N])
             for f in FUNCS for N in range(5))
man_path = os.path.join(INST, "data", "d3-manifest-low.json.xz")
inputs["d3-manifest-low.json.xz"] = sha(man_path)
with lzma.open(man_path, "rt") as fh:
    man = {x["id"]: x for x in json.load(fh)["specs"]}
x3_path = os.path.join(INST, "data", "d3-x3.json")
inputs["d3-x3.json"] = sha(x3_path)
X3 = json.load(open(x3_path))
dcoef, dx3, duses, nspec = 0.0, 0.0, 0, 0
for i, x in man.items():
    r = low[i]
    if [u["onept"] for u in r["uses"]] != [u["onept"] for u in x["uses"]] or \
            [u["pieces"] for u in r["uses"]] != [u["pieces"] for u in x["uses"]]:
        duses += 1
    nspec += 1
    for g in ("dd", "gd"):
        cp = {p: [0.0] * 5 for p in PIECES}
        for u in x["uses"]:
            v = 1.0
            for k in u["onept"]:
                v *= O[0][k][g]
            for p, arr in u["pieces"].items():
                for N in range(5):
                    cp[p][N] += arr[N] * v
        for f in FUNCS:
            for N in range(5):
                c = sum(W[N][f].get(p, 0.0) * cp[p][N] for p in PIECES)
                ref = x["coef"][g][f][N]
                dcoef = max(dcoef, abs(c - ref) / max(1.0, abs(ref)))
        for N in range(5):
            ref = X3["low"][str(i)][g][N]
            dx3 = max(dx3, abs(cp["X3"][N] - ref) / max(1.0, abs(ref)))
dx3det = max(abs(det[g]["X3"]["value"][N] - X3["det"][g]["value"][N]) for g in ("dd", "gd") for N in range(5))
out = {
    "about": "the deterministic part of d3 per piece of relative order t^3 (X3 .. Q2T_2) and the one-point factors of "
             "its low specs, in the Gaussian translation gauges lambda = 1/kappa^2 = 0 (dd), 1/4, 1/2, 1 (gd), "
             "by tools/lowdet_pieces3.py from the low package of the GPU runs of d3 (rbar-d3trop-gpu-low-2026-11-02: "
             "manifest/low-raw.json and the eval_d3 outputs of its cpu/, gauge 0 = gd, gauge 1 = dd) and from eval_d3 "
             "with its gauge 1 the Gaussian translation gauge of lambda = 1/4 and 1/2 (eval_d3 -lam, its gauge 0 "
             "identical to the low package's): det = per gauge and piece the "
             "constants of the pieces, the integrals made of one-point factors only and the line-free two-point specs "
             "(value, error from the spread of the three radial grids, as lowdet.py); onept = the factors O_k on grid "
             "0 (the coefficient of a low spec of data/d3-manifest-low.json.xz in a piece is the sum over its uses of "
             "the use's piece times the product of the O_k of its 'onept' keys); proof = the functions rebuilt from "
             "the pieces with the weights of the manifests (higher/cost3.py) against data/d3-det.json and the "
             "coefficients of data/d3-manifest-low.json.xz, and X3 against data/d3-x3.json",
    "pieces": list(PIECES),
    "gauges": {"dd": 0.0, "lam0.25": 0.25, "lam0.5": 0.5, "gd": 1.0},
    "inputs_sha256": inputs,
    "onept": {g: {str(k): O[0][k][g] for k in sorted(O[0])} for g in GAUGES},
    "onept_error": {g: {str(k): oerr(k, g) for k in sorted(O[0])} for g in GAUGES},
    "pieces_constants": const,
    "det": det,
    "proof": {"det_functions_max_abs_dev": ddet, "constants_max_abs_dev": dconst,
              "low_coef_max_rel_dev": dcoef, "low_specs": nspec, "low_specs_uses_differ": duses,
              "x3_low_max_rel_dev": dx3, "x3_det_max_abs_dev": dx3det},
}
with open(OUT, "w") as fh:
    json.dump(out, fh, indent=1)
    fh.write("\n")
print("lowdet_pieces3: %d det integrals, %d line-free specs, %d low specs; the functions from the pieces: det.json to "
      "%.1e (constants %.1e), the low coefficients to %.1e (uses differing from the manifest's: %d); X3: low %.1e, "
      "det %.1e" % (len(raw["det_integrals"]), sum(1 for r in raw["specs"] if LD.noline(r["spec"])), nspec, ddet,
                    dconst, dcoef, duses, dx3, dx3det))
for g in GAUGES:
    print("  O_k %-7s %s" % (g, " ".join("%.12f" % O[0][k][g] for k in sorted(O[0]))))

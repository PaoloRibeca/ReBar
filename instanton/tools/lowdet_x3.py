#!/usr/bin/env python3
# lowdet_x3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The vacuum piece X3 of d3 apart (data/d3-x3.json): its deterministic part per gauge and N and its coefficient in
# every low-point integral, by the computation of the low package of the GPU runs of d3, whose tools/lowdet.py it
# imports, with the three functions recomputed as the proof that it is that computation.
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
"""lowdet_x3.py -- the deterministic part and the per-gauge coefficients of the low specs of d3 for the vacuum piece
X3 alone, by the computation of the low package's tools/lowdet.py (its helpers imported), with every coefficient
taken from the uses' pieces instead of the three functions.  The three functions are computed alongside, the same
way, and must reproduce the package's det.json and the coefficients of ReBar's data/d3-manifest-low.json: the proof
that the reimplementation is lowdet.py's.
usage: lowdet_x3.py LOW_PACKAGE_DIR REBAR_INSTANTON_DIR OUT.json"""
import importlib.util, json, lzma, os, sys
P, I, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("lowdet", os.path.join(P, "tools", "lowdet.py"))
LD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(LD)
GAUGES = LD.GAUGES
FUNCS = LD.FUNCS
Q = FUNCS + ("X3",)
raw = json.load(open(os.path.join(P, "manifest", "low-raw.json")))
O = [LD.read_eval(os.path.join(P, "cpu", "onept-grid%d.txt" % g)) for g in range(3)]
Mm = [LD.read_eval(os.path.join(P, "cpu", "moments-grid%d.txt" % g)) for g in range(3)]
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
def coef(u, q):
    return u["coef"][q] if q in FUNCS else u["pieces"].get("X3", [0.0] * 5)
const = {q: (raw["constant_d3"][q] if q in FUNCS else raw["pieces_constants"]["X3"]) for q in Q}
det = {q: {g: {"value": list(const[q]), "error": [0.0] * 5} for g in GAUGES} for q in Q}
for ent in raw["det_integrals"]:
    for g in GAUGES:
        v, e = prod_err(ent["onept"], g)
        for q in Q:
            for N in range(5):
                c = coef(ent, q)[N]
                det[q][g]["value"][N] += c * v
                det[q][g]["error"][N] += abs(c) * e
low = {}
for r in raw["specs"]:
    if LD.noline(r["spec"]):
        ts = LD.noline_terms(r["spec"])
        vals = [sum(c * mval(a, qq) * mval(b, qq) * LD.zavg(m) for c, a, b, m in ts) for qq in range(3)]
        Iv, eI = vals[0], max(vals) - min(vals) + 1e-10 * abs(vals[0])
        for u in r["uses"]:
            for g in GAUGES:
                v, e = prod_err(u["onept"], g)
                for q in Q:
                    for N in range(5):
                        c = coef(u, q)[N]
                        det[q][g]["value"][N] += c * v * Iv
                        det[q][g]["error"][N] += abs(c) * (abs(v) * eI + e * abs(Iv))
        continue
    cg = {g: {q: [0.0] * 5 for q in Q} for g in GAUGES}
    for u in r["uses"]:
        for g in GAUGES:
            v, e = prod_err(u["onept"], g)
            for q in Q:
                for N in range(5):
                    cg[g][q][N] += coef(u, q)[N] * v
    low[r["id"]] = cg
# the proof: the functions as the package and ReBar have them
pdet = json.load(open(os.path.join(P, "det.json")))
ddet = max(abs(det[f][g]["value"][N] - pdet[f][g]["value"][N]) for f in FUNCS for g in GAUGES for N in range(5))
with lzma.open(os.path.join(I, "data", "d3-manifest-low.json.xz"), "rt") as fh:
    man = {x["id"]: x["coef"] for x in json.load(fh)["specs"]}
dcoef = max(abs(low[i][g][f][N] - man[i][g][f][N]) / max(1.0, abs(man[i][g][f][N]))
            for i in man for g in GAUGES for f in FUNCS for N in range(5))
print("functions: det.json reproduced to %.1e (absolute), the low coefficients of ReBar's manifest to %.1e (relative)"
      % (ddet, dcoef))
print("X3 det part, N = 0..4: dd %s; gd %s" % (
    " ".join("%.8f(%.1e)" % (v, e) for v, e in zip(det["X3"]["dd"]["value"], det["X3"]["dd"]["error"])),
    " ".join("%.8f" % v for v in det["X3"]["gd"]["value"])))
print("low specs with X3: %d of %d" % (sum(1 for i in low if any(abs(x) > 0 for g in GAUGES for x in low[i][g]["X3"])), len(low)))
json.dump({"about": "the vacuum piece X3 of d3 apart (tools/lowdet_x3.py from the low package "
                    "rbar-d3trop-gpu-low-2026-11-02 and its eval_d3 grids): det = its deterministic part per gauge and N "
                    "(value, error), low = the coefficient of X3 of every low spec per gauge and N (its one-point "
                    "factors included); the multi-point integrals carry theirs in data/d3-manifest-multipoint.json.xz",
           "proof": {"det_json_max_abs_dev": ddet, "low_coef_max_rel_dev": dcoef},
           "det": det["X3"], "low": {str(i): {g: low[i][g]["X3"] for g in GAUGES} for i in low}},
          open(OUT, "w"), indent=0)
print("wrote %s" % OUT)

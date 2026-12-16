#!/usr/bin/env python3
# lowlist.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The GPU runs of the tropical sampler: the rest of d3 (everything the multipoint manifest of the production package
# does not hold): the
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
"""lowlist.py -- the rest of d3 (everything the multipoint manifest of the production package does not hold): the
regrouped d = 3 integrals of the twelve O(t^3) pieces whose rule-M skeleton has 1 or 2 points, and the constant
(integral-free) part of every piece (run on the workstation, not on the cluster).

Input (read-only): regrouped3-d3.json of ../../higher/generate.py regroup (REBAR_TERMS), classify3 (rule M),
multipoint.val, cost3.weights (as tools/manifest.py); the production manifest (manifest/manifest.json: the 404
rule-M multipoint integrals).

Every integral is split into its factors: the connected components of its points under the lines (L, L_T, Y, R),
the (x_i - x_j)^2 weights and the index contractions (x_hat_i . x_hat_j).  Then
  - ONE-POINT factors (a point with self-loops H, H_T only, weight M:a:b:c = Phi^a r^b Phi'^c after the
    isotropic reduction): radial integrals int d^3x M(r) prod H(x,x), computed deterministically (eval_d3,
    job cpu/onept-job.txt, both translation gauges);
  - integrals made of one-point factors only: deterministic (det.json);
  - integrals with one multi-point factor (always exactly one; 0..1 one-point factors besides): the GPU, the
    multi-point factor sampled whole by the tropical sampler (trop3p key, extended: see src/trop3p.cpp), the
    one-point factors multiplied into its coefficient (gauge by gauge).
Per GPU spec: the coefficient in d3 of beta, eta_phi2, eta at N = 0..4, per gauge (dd, gd), = sum over the
integrals using it of coef * prod(one-point factors); the coefficient of every piece (with the one-point factors
left symbolic: 'factors').  Checks: production manifest + this list = the 4901 distinct integrals expected and, per
piece and N, the sum of the coefficients over both lists = the sum over the term list.

Spec key (trop3p, low version): 'n|w_0;..;w_n-1|edges|r2|sub|dots': w = '1' or factors joined by '*' (Phi, PhiK,
xdPhi = r Phi', x2 = r^2, rPhi = r Phi); edges 'i-jT', T = L, LT, H, HT (i = j), Y<abc> (a, b, c in L, T:
Y = K_a K_b K_c - G0^3), R (R = G0^3 - k0 delta, zero-momentum subtracted sunset); r2 'i-j' list ((x_i - x_j)^2);
dots 'i.j' list (x_hat_i . x_hat_j, one per index contraction between distinct points).

Outputs: manifest/low.json, lists/low.txt (driver list, samples filled by tools/lowplan.py), cpu/onept-job.txt,
cpu/onept-map.json, manifest/low-check.txt.
usage: python3 -B tools/lowlist.py job   (writes cpu/msym-job.txt, the six radial moments left as symbols)
       python3 -B tools/lowlist.py       (after the eval_d3 run of cpu/msym-job.txt, grid 0, into cpu/msym-g0.txt)
"""
import collections
import json
import math
import os
import sys

sys.dont_write_bytecode = True
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO, "instanton", "higher"))
# the regrouped term list and the outputs, as in manifest.py
D46 = os.environ.get("REBAR_TERMS") or os.path.join(REPO, "instanton", "generated", "higher")
import classify3 as CL  # noqa: E402
import cost3 as C3  # noqa: E402
import multipoint as MP  # noqa: E402
import reduce as RD  # noqa: E402
from termio import load_regrouped  # noqa: E402

HERE = os.environ.get("REBAR_TROPICAL_OUT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUNCS = ("beta", "eta_phi2", "eta")


# the radial moments M_a_b_0 = int d^3x Phi^a r^b left as symbols by regroup3 (eval_d3, cpu/msym-job.txt)
MSYM = {}


MSYM_NAMES = {1: "M_2_2_0", 2: "M_4_2_0", 3: "M_6_2_0", 4: "M_4_4_0", 5: "M_6_4_0", 6: "M_8_4_0"}


def msym_job():
    """cpu/msym-job.txt: the radial moments Phi^a r^b (components 0 and 7..9 are controls: Phi^2, Phi, Phi H, H)"""
    os.makedirs(os.path.join(HERE, "cpu"), exist_ok=True)
    with open(os.path.join(HERE, "cpu", "msym-job.txt"), "w") as fh:
        fh.write("C 0\nT1 1 (mono 2 0 0)\nE\n")
        for k, nm in sorted(MSYM_NAMES.items()):
            a, b, c = nm[2:].split("_")
            fh.write("C %d\nT1 1 (mono %s %s %s)\nE\n" % (k, a, b, c))
        fh.write("C 7\nT1 1 (mono 1 0 0)\nE\nC 8\nT1 1 (mul (mono 1 0 0) (fun HL))\nE\nC 9\nT1 1 (fun HL)\nE\n")


def load_msym():
    fn = os.path.join(HERE, "cpu", "msym-g0.txt")
    names = MSYM_NAMES
    for line in open(fn):
        p = line.split()
        if p and not p[0].startswith("#") and int(p[0]) in names:
            MSYM[names[int(p[0])]] = float(p[1])


def val(poly, N):
    v = dict(MP.D3)
    v.update(MSYM)
    v.update({"N": float(N), "cb1": 0.0, "cb2": 0.0, "cb3": 0.0, "cb4": 0.0})
    tot = 0.0
    for m, c in poly.t.items():
        x = float(c)
        for s, e in m:
            if s not in v:
                raise ValueError("unknown symbol %s" % s)
            x *= v[s] ** e
        tot += x
    return tot


KT = {"L": "L", "LT": "T"}


def factorise(key):
    """-> list of factors: ('one', (a, b, c), nH, nHT) or ('multi', spec_key, points)"""
    pts, edges, r2 = RD.expand(key)
    n = len(pts)
    par = list(range(n))

    def f(x):
        while par[x] != x:
            x = par[x]
        return x
    links = [(i, j) for i, j, t in edges if i != j] + [tuple(x) for x in r2]
    lab = collections.defaultdict(list)
    for p, fs in enumerate(pts):
        for fc in fs:
            for l in fc[1:]:
                lab[l].append(p)
    for l, ps in lab.items():
        assert len(ps) == 2, (key, l)
        if ps[0] != ps[1]:
            links.append(tuple(ps))
    for a, b in links:
        par[f(a)] = f(b)
    comps = collections.defaultdict(list)
    for p in range(n):
        comps[f(p)].append(p)
    out = []
    for c in sorted(comps.values()):
        if len(c) == 1:
            p = c[0]
            fs = pts[p]
            assert len(fs) == 1 and fs[0][0].startswith("M:"), (key, fs)
            abc = tuple(int(x) for x in fs[0][0][2:].split(":"))
            lo = [t for i, j, t in edges if i == p]
            assert all(i == j for i, j, t in edges if p in (i, j)) and lo
            out.append(("one", abc, lo.count("H"), lo.count("HT")))
            continue
        ren = {p: k for k, p in enumerate(c)}
        ws = []
        for p in c:
            fl = []
            for fc in pts[p]:
                nm = fc[0]
                if nm == "Phi":
                    fl.append("Phi")
                elif nm.startswith("Phi") and nm[3:].isdigit():
                    fl.append(nm)
                elif nm in ("xdPhi", "x2"):
                    assert len(fc) == 1
                    fl.append(nm)
                elif nm == "xPhi":
                    assert len(fc) == 2
                    fl.append("rPhi")          # x_i Phi = r Phi xh_i
                elif nm == "xxdPhi":
                    assert len(fc) == 3
                    fl.append("xdPhi")         # x_i d_j Phi = r Phi' xh_i xh_j
                else:
                    raise ValueError("weight %s in %s" % (nm, key))
            ws.append("*".join(fl) if fl else "1")
        es = []
        for i, j, t in edges:
            if i not in ren:
                continue
            if i == j:
                assert t in ("H", "HT"), t
                es.append("%d-%d%s" % (ren[i], ren[j], t))
            elif t in ("L", "LT"):
                es.append("%d-%d%s" % (ren[i], ren[j], t))
            elif t.startswith("Y:"):
                es.append("%d-%dY%s" % (ren[i], ren[j], "".join(KT[x] for x in t[2:].split("."))))
            elif t == "R":
                es.append("%d-%dR" % (ren[i], ren[j]))
            else:
                raise ValueError("edge %s" % t)
        rr = ["%d-%d" % (ren[a], ren[b]) for a, b in r2 if a in ren]
        ds = []
        for l, ps in sorted(lab.items()):
            if ps[0] != ps[1] and ps[0] in ren:
                a, b = sorted((ren[ps[0]], ren[ps[1]]))
                ds.append("%d.%d" % (a, b))
        out.append(("multi", (len(c), ";".join(ws), ",".join(es), ",".join(rr), ",".join(sorted(ds))), c))
    return out


def onept_expr(abc, nh, nht):
    a, b, c = abc
    return "(mul (mono %d %d %d)%s%s)" % (a, b, c, " (fun HL)" * nh, " (fun HT)" * nht)


def rate_of(w, es, v):
    r = 0
    for x in w.split("*"):
        if x in ("Phi", "xdPhi", "rPhi"):
            r += 1
        elif x.startswith("Phi") and x[3:].isdigit():
            r += int(x[3:])
    for e in es:
        a, rest = e.split("-")
        k = 0
        while rest[k].isdigit():
            k += 1
        if int(a) == int(rest[:k]) == v:
            r += 2
    return r


def main(argv):
    if argv and argv[0] == "job":
        msym_job()
        print("cpu/msym-job.txt: %d moments and 4 controls" % len(MSYM_NAMES))
        return
    load_msym()
    reg = load_regrouped(os.path.join(D46, "regrouped3-d3.json"))
    man = json.load(open(os.path.join(HERE, "manifest", "manifest.json")))
    prod_keys = set(x["key_gen3"] + "|" + str(x["sub"]) for x in man["integrals"])
    W = {N: C3.weights(N) for N in range(5)}
    coef = collections.defaultdict(dict)
    const = {}
    tot_piece = collections.defaultdict(lambda: [0.0] * 5)
    for pc, d in reg.items():
        if pc not in CL.NEW:
            continue
        for (key, sub), c in d.items():
            if c.iszero():
                continue
            if not key[0]:
                const[pc] = [val(c, N) for N in range(5)]
                continue
            v = [val(c, N) for N in range(5)]
            for N in range(5):
                tot_piece[pc][N] += v[N]
            if CL.analyse(key)["coreM"][0] < 3:
                coef[(key, sub)][pc] = v
    # the constant part of d3
    cconst = {f: [sum(W[N][f].get(p, 0) * const.get(p, [0] * 5)[N] for p in CL.NEW) for N in range(5)]
              for f in FUNCS}
    # factorise
    onept = {}            # (abc, nh, nht) -> id
    gpu = {}              # spec tuple -> record
    detl = []             # integrals of one-point factors only
    nfac = collections.Counter()
    for (key, sub), pcs in sorted(coef.items(), key=lambda kv: repr(kv[0])):
        fs = factorise(key)
        ones = [x for x in fs if x[0] == "one"]
        multi = [x for x in fs if x[0] == "multi"]
        assert len(multi) <= 1
        oid = []
        for _, abc, nh, nht in ones:
            k = (abc, nh, nht)
            if k not in onept:
                onept[k] = len(onept)
            oid.append(onept[k])
        cf = {f: [sum(W[N][f].get(p, 0) * v[N] for p, v in pcs.items()) for N in range(5)] for f in FUNCS}
        nfac[(len(multi), len(ones))] += 1
        ent = dict(key_gen3=repr(key), sub=bool(sub), pieces=pcs, coef=cf, onept=oid)
        if not multi:
            assert not sub
            detl.append(ent)
            continue
        sp = multi[0][1]
        spec = "%d|%s|%s|%s|%d|%s" % (sp[0], sp[1], sp[2], sp[3], 1 if sub else 0, sp[4])
        if spec not in gpu:
            gpu[spec] = dict(spec=spec, uses=[])
        gpu[spec]["uses"].append(ent)
    # one-point job for eval_d3
    os.makedirs(os.path.join(HERE, "cpu"), exist_ok=True)
    with open(os.path.join(HERE, "cpu", "onept-job.txt"), "w") as fj:
        for (abc, nh, nht), i in sorted(onept.items(), key=lambda kv: kv[1]):
            fj.write("C %d\nT1 1 %s\nE\n" % (i, onept_expr(abc, nh, nht)))
    json.dump({str(i): dict(M=list(abc), nH=nh, nHT=nht, expr=onept_expr(abc, nh, nht))
               for (abc, nh, nht), i in onept.items()}, open(os.path.join(HERE, "cpu", "onept-map.json"), "w"),
              indent=1)
    # GPU specs: ids, classes
    rows = sorted(gpu.values(), key=lambda r: (int(r["spec"].split("|")[0]), r["spec"]))
    for k, r in enumerate(rows):
        r["id"] = 5000 + k
        n, ws, es, r2, sub, dots = r["spec"].split("|")
        el = es.split(",") if es else []
        r["points"] = int(n)
        feats = []
        if any("Y" in e for e in el):
            feats.append("Y")
        if any(e.endswith("R") for e in el):
            feats.append("R")
        if sub == "1":
            feats.append("sub")
        if r2:
            feats.append("r2")
        if dots:
            feats.append("dot")
        r["cls"] = "%dp%s" % (int(n), ("-" + "-".join(feats)) if feats else "")
        r["nH"] = sum(1 for e in el if e.endswith("H") or e.endswith("HT"))
        wl = ws.split(";")
        r["rates"] = [rate_of(wl[v], el, v) for v in range(int(n))]
        # surrogate lines: L, LT 1 each, Y 2, R 1; root lines (mode A) one per vertex with rate > 0 (sub: 1)
        gl = sum(2 if "Y" in e else 1 for e in el if not (e.endswith("H") or e.endswith("HT")))
        r["lines"] = gl + (1 if sub == "1" else sum(1 for x in r["rates"] if x))
    text = []
    text.append("d3 rest (rule-M skeleton of 1 or 2 points) from regrouped3-d3.json: %d integrals (+ the %d of the "
                "production manifest = %d; expected 4901)" % (len(coef), len(man["integrals"]),
                                                                          len(coef) + len(man["integrals"])))
    text.append("factors (multi-point, one-point): %s" % dict(sorted(nfac.items())))
    text.append("one-point factors (distinct): %d -> cpu/onept-job.txt (eval_d3)" % len(onept))
    text.append("integrals of one-point factors only (det.json): %d" % len(detl))
    text.append("GPU specs (distinct multi-point factors): %d, used by %d integrals" % (
        len(rows), sum(len(r["uses"]) for r in rows)))
    cc = collections.Counter(r["cls"] for r in rows)
    text.append("  by class: " + ", ".join("%s %d" % kv for kv in sorted(cc.items())))
    text.append("  points: %s; max surrogate lines %d; with H/HT %d" % (
        dict(sorted(collections.Counter(r["points"] for r in rows).items())), max(r["lines"] for r in rows),
        sum(1 for r in rows if r["nH"])))
    # check per piece: production + this list (coefficients summed) = the term list
    sp = collections.defaultdict(lambda: [0.0] * 5)
    for x in man["integrals"]:
        for p, v in x["pieces"].items():
            for N in range(5):
                sp[p][N] += v[N]
    for (key, sub), pcs in coef.items():
        for p, v in pcs.items():
            for N in range(5):
                sp[p][N] += v[N]
    worst = 0.0
    text.append("check per piece, N = 0..4: sum of the integral coefficients (production + rest) - term list:")
    for p in sorted(CL.NEW):
        dl = [sp[p][N] - tot_piece[p][N] for N in range(5)]
        worst = max(worst, max(abs(x) for x in dl) / max(1e-300, max(abs(x) for x in tot_piece[p])))
        text.append("  %-6s total  %s  diff %s" % (p, " ".join("%+.6e" % x for x in tot_piece[p]),
                                                   " ".join("%+.1e" % x for x in dl)))
    text.append("  worst relative %.1e: %s" % (worst, "PASS" if worst < 1e-12 else "FAIL"))
    text.append("constant (integral-free) part of d3, N = 0..4 (both gauges):")
    for f in FUNCS:
        text.append("  %-9s %s" % (f, " ".join("%+.10e" % x for x in cconst[f])))
    text.append("pieces' constants: " + "; ".join("%s %s" % (p, " ".join("%+.6g" % x for x in v))
                                                 for p, v in sorted(const.items())))
    t = "\n".join(text) + "\n"
    sys.stdout.write(t)
    open(os.path.join(HERE, "manifest", "low-check.txt"), "w").write(t)
    doc = {
        "about": "d3 rest: the regrouped d = 3 integrals of regrouped3-d3.json (MPR, c3 = 0, delta "
                 "rotation gauge) whose rule-M skeleton has 1 or 2 points (the production manifest holds the "
                 ">= 3-point ones), factorised into one multi-point factor (the GPU spec) and one-point factors "
                 "(deterministic, cpu/onept-*). d3(f, N, g) = d3(w3 = 0)(f, N) + const(f, N) + det(f, N, g) + "
                 "sum_prod coef I + sum_low coef_g I_g.",
        "msym": MSYM, "constant_d3": cconst, "pieces_constants": const,
        "onept": {str(i): dict(M=list(abc), nH=nh, nHT=nht) for (abc, nh, nht), i in onept.items()},
        "det_integrals": detl,
        "specs": rows,
    }
    json.dump(doc, open(os.path.join(HERE, "manifest", "low-raw.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])

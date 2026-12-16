#!/usr/bin/env python3
# merge.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The GPU runs of the tropical sampler: assemble the multipoint part of d3 from the d3prod runs (any number of job
# directories).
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
"""merge.py -- assemble the multipoint part of d3 from the d3prod runs (any number of job directories).

  python3 tools/merge.py OUT1 [OUT2 ...] [--manifest manifest/manifest.json] [--det det.json] [--json merged.json]

Reads every OUT/state.txt (one line per finished class: integral, replica, mixture component, accumulators), drops
duplicate classes (the same (integral, replica, component) in two directories: the first is kept, a warning
printed), and per integral combines its complete replicas (all components present):
  replica estimate  m_r = sum_c pi_c mean_c (pi_c = 1/C: trop3p's shares; C = 1 except the subG0 terms),
  integral          I = sum_r N_r m_r / sum_r N_r  (N_r the samples of replica r: replicas may differ in size
                    after the re-plan),
  replica error     err^2 = sum_r N_r (m_r - I)^2 / ((R - 1) sum_r N_r)  (batch means with unequal batches),
in both gauges (dd: L_perp, gd: L_orth).  Then, per function (beta, eta_phi2, eta), N = 0..4 and gauge:
  d3_multi = sum_i coef_i[f][N] I_i,  err = sqrt(sum_i coef_i^2 err_i^2),
over the integrals of the manifest (missing ones are listed and the sum marked incomplete), and, with --det, det +
d3_multi (det.json of tools/lowdet.py: {"beta": {"dd": {"value": [5 values, N = 0..4], "error": [5]}, "gd": {...}},
"eta_phi2": ..., "eta": ...}: the constants, the integrals of one-point factors and the line-free two-point specs).
This is not d3: the low-point GPU part (lists/low.txt) and d3(w3 = 0) are not in it, so that its gauge difference is
not a check either; the totals are ../higher/d3.py's.
Also: per kappa class, the measured Var(w) against the manifest's prior and the measured device rates.
"""
import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUNCS = ("beta", "eta_phi2", "eta")
GAUGES = ("dd", "gd")


def ncomp(spec):
    n, ws, es, r2, sub = spec.split("|")
    if sub != "1":
        return 1
    pairs = set()
    for e in es.split(","):
        a, rest = e.split("-")
        k = 0
        while rest[k].isdigit():
            k += 1
        i, j = int(a), int(rest[:k])
        if i != j:
            pairs.add((min(i, j), max(i, j)))
    return len(pairs)


def load_states(dirs):
    cls = {}
    dup = 0
    for d in dirs:
        fn = os.path.join(d, "state.txt")
        if not os.path.exists(fn):
            print("warning: no %s" % fn)
            continue
        for line in open(fn):
            p = line.split()
            if not p or p[0].startswith("#") or len(p) != 21:
                continue
            k = (int(p[0]), int(p[1]), int(p[2]))
            v = dict(seed=int(p[3]), N=int(p[4]), n=float(p[5]), nbad=float(p[6]),
                     s0=float(p[7]) + float(p[8]), q0=float(p[9]) + float(p[10]),
                     s1=float(p[11]) + float(p[12]), q1=float(p[13]) + float(p[14]),
                     a=float(p[15]) + float(p[16]), q4=float(p[17]), maxw=float(p[18]), dev=float(p[19]),
                     wall=float(p[20]), src=d)
            if k in cls:
                dup += 1
                continue
            cls[k] = v
    if dup:
        print("warning: %d duplicate classes ignored (the same integral, replica and component in two directories)"
              % dup)
    return cls


def combine(cls, man):
    byid = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (i, r, c), v in cls.items():
        byid[i][r][c] = v
    res = {}
    for x in man["integrals"]:
        i = x["id"]
        if i not in byid:
            continue
        C = ncomp(x["spec"])
        reps = []
        for r, comps in byid[i].items():
            if len(comps) != C:
                continue
            m, N, vs, dev, ew1, ew2 = [0.0, 0.0], 0.0, 0.0, 0.0, 0.0, 0.0
            for c, v in comps.items():
                pc = 1.0 / C
                N += v["N"]
                dev += v["dev"]
                if v["n"] > 0:
                    mc = (v["s0"] / v["n"], v["s1"] / v["n"])
                    m[0] += pc * mc[0]
                    m[1] += pc * mc[1]
                    vs += pc * max(0.0, v["q0"] / v["n"] - mc[0] ** 2)
                if v["N"] > 0:
                    ew1 += pc * v["a"] / v["N"]
                    ew2 += pc * v["q0"] / v["N"]
            reps.append(dict(N=N, m=m, vs=vs, dev=dev, ew1=ew1, ew2=ew2))
        if not reps:
            continue
        R = len(reps)
        Nt = sum(r["N"] for r in reps)
        out = dict(R=R, N=Nt, dev=sum(r["dev"] for r in reps))
        for g in (0, 1):
            I = sum(r["N"] * r["m"][g] for r in reps) / Nt
            if R > 1:
                err = math.sqrt(sum(r["N"] * (r["m"][g] - I) ** 2 for r in reps) / (R - 1) / Nt)
            else:
                err = float("nan")
            out[GAUGES[g]] = (I, err)
        out["var"] = sum(r["N"] * r["vs"] for r in reps) / Nt
        out["ew1"] = sum(r["N"] * r["ew1"] for r in reps) / Nt
        out["ew2"] = sum(r["N"] * r["ew2"] for r in reps) / Nt
        # naive error (per-sample variance / samples), for the under-coverage check
        out["err_naive"] = math.sqrt(out["var"] / Nt) if Nt > 0 else float("nan")
        res[i] = out
    return res


def main(argv):
    dirs, manf, detf, jout = [], os.path.join(HERE, "manifest", "manifest.json"), None, None
    k = 0
    while k < len(argv):
        a = argv[k]
        if a == "--manifest":
            manf = argv[k + 1]
            k += 2
        elif a == "--det":
            detf = argv[k + 1]
            k += 2
        elif a == "--json":
            jout = argv[k + 1]
            k += 2
        else:
            dirs.append(a)
            k += 1
    if not dirs:
        print(__doc__)
        sys.exit(1)
    man = json.load(open(manf))
    cls = load_states(dirs)
    res = combine(cls, man)
    ids = [x["id"] for x in man["integrals"]]
    missing = [i for i in ids if i not in res]
    few = [i for i in ids if i in res and res[i]["R"] < 2]
    print("d3 multipoint part: %d of %d integrals with data (%d classes from %d directories); missing %d%s; with < 2 "
          "replicas (no replica error) %d" % (len(res), len(ids), len(cls), len(dirs), len(missing),
                                              (" (e.g. %s)" % ",".join(map(str, missing[:8]))) if missing else "",
                                              len(few)))
    det = json.load(open(detf)) if detf else None
    out = {"integrals": {}, "d3_multi": {}, "d3_total": {}}
    for i in ids:
        if i in res:
            out["integrals"][i] = res[i]
    print("\n%-9s %2s %-3s %24s %24s %s" % ("function", "N", "g", "d3 multipoint part", "det + multi",
                                              "sigma(multi) by kappa class: largest"))
    xi = {x["id"]: x for x in man["integrals"]}
    for f in FUNCS:
        out["d3_multi"][f] = {}
        out["d3_total"][f] = {}
        for g in GAUGES:
            vals, errs, tvals, terrs = [], [], [], []
            for N in range(5):
                s, e2 = 0.0, 0.0
                bycls = collections.defaultdict(float)
                for i in ids:
                    if i not in res:
                        continue
                    c = xi[i]["coef"][f][N]
                    I, err = res[i][g]
                    s += c * I
                    ee = (c * err) ** 2 if err == err else 0.0
                    e2 += ee
                    bycls[xi[i]["kappa_class"]] += ee
                vals.append(s)
                errs.append(math.sqrt(e2))
                tv, te = float("nan"), float("nan")
                if det:
                    d = det[f][g]
                    tv, te = d["value"][N] + s, math.sqrt(d["error"][N] ** 2 + e2)
                tvals.append(tv)
                terrs.append(te)
                top = sorted(bycls.items(), key=lambda kv: -kv[1])[:2]
                print("%-9s %2d %-3s %+12.4f +- %8.4f %+12.4f +- %8.4f %s%s" % (
                    f, N, g, s, math.sqrt(e2), tv, te, " ".join("%s %.3f" % (c, math.sqrt(v)) for c, v in top),
                    "" if not missing else "  INCOMPLETE"))
            out["d3_multi"][f][g] = {"value": vals, "error": errs}
            out["d3_total"][f][g] = {"value": tvals, "error": terrs}
        if det:
            for N in range(5):
                a, b = out["d3_total"][f]["dd"], out["d3_total"][f]["gd"]
                dlt = a["value"][N] - b["value"][N]
                print("   det + multi %s N = %d: dd - gd = %+.4f +- %.4f (errors added in quadrature; the two "
                      "gauges are correlated)" % (f, N, dlt, math.hypot(a["error"][N], b["error"][N])))
    # per kappa class: measured Var(w) against the prior, rates
    print("\nper kappa class: integrals with data, median of measured Var(w) / prior, replica / naive error (dd), "
          "device samples/s")
    by = collections.defaultdict(list)
    for i in ids:
        if i in res:
            by[xi[i]["kappa_class"]].append(i)
    for c, li in sorted(by.items()):
        rv = sorted(res[i]["var"] / xi[i]["var_prior"] for i in li if xi[i]["var_prior"] > 0)
        re = sorted(res[i]["dd"][1] / res[i]["err_naive"] for i in li if res[i]["R"] > 1 and res[i]["err_naive"] > 0)
        rate = sum(res[i]["N"] for i in li) / max(1e-9, sum(res[i]["dev"] for i in li))
        print("  %-10s %3d  Var/prior %.3g  err_rep/err_naive %.3g  rate %.3e /s" % (
            c, len(li), rv[len(rv) // 2] if rv else float("nan"), re[len(re) // 2] if re else float("nan"), rate))
    if jout:
        json.dump(out, open(jout, "w"), indent=1)
        print("\nwritten %s" % jout)


if __name__ == "__main__":
    main(sys.argv[1:])

#!/usr/bin/env python3
# lowplan.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The GPU runs of the tropical sampler: the prior Neyman allocation of the low part (workstation): from a pilot run of
# the emulated device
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
"""lowplan.py -- the prior Neyman allocation of the low part (workstation): from a pilot run of the emulated device
(d3prod --device emu, one replica, OUT/results.txt: per integral Var(w) of gauge dd and gd, emulated samples/s),
the samples of every GPU spec for sigma(d3) = SIGMA at N = 4, constraint on every function and gauge (|c| = max over
beta, eta_phi2, eta and dd, gd), time per sample = 1 / (emulated rate x X) with X = the H200 / one-emulator-thread
ratio (the pilot: 3.7e3-4.3e3 against the reference one-core rates; default 3700), floor 1e6 samples per replica.
Var(w) = max(dd, gd) from the pilot (1 replica: heavy tails are underestimated; the driver re-plans from 4 replicas).
Writes the samples into lists/low.txt and manifest/low.json; prints the expected H200-hours and the prior sigma(d3)
per function, gauge and N.
usage: python3 -B tools/lowplan.py PILOT_RESULTS.txt [SIGMA [X [FUNCS]]]   (FUNCS: the functions the allocation
       constrains, comma list, default beta,eta_phi2,eta; 'f/k' constrains f to k sigma; the prior sigma is printed
       for all three)
"""
import collections
import json
import math
import os
import sys

HERE = os.environ.get("REBAR_TROPICAL_OUT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUNCS = ("beta", "eta_phi2", "eta")
GAUGES = ("dd", "gd")


def main(argv):
    pil = {}
    for line in open(argv[0]):
        p = line.split()
        if not p or p[0].startswith("#"):
            continue
        # id class dim C reps samples dd err_rep err_naive gd err_rep err_naive Ew1 Ew2 Var Ew2g1 r k4 max1 nbad
        # dev_s rate_dev wall_s
        Ew2, Var, Ew2g, gd = float(p[13]), float(p[14]), float(p[15]), float(p[9])
        pil[int(p[0])] = dict(var=max(Var, Ew2g - gd * gd), rate=float(p[21]), nbad=float(p[19]),
                              dd=float(p[6]), gd=gd, max1=float(p[18]))
    sigma = float(argv[1]) if len(argv) > 1 else 2.0
    X = float(argv[2]) if len(argv) > 2 else 3700.0
    AF = argv[3].split(",") if len(argv) > 3 else list(FUNCS)
    man = json.load(open(os.path.join(HERE, "manifest", "low.json")))
    R = man["replicas"]
    rows = man["specs"]
    miss = [r["id"] for r in rows if r["id"] not in pil]
    if miss:
        print("warning: %d specs without pilot data (median prior used): %s" % (len(miss), miss[:10]))
    med_v = sorted(pil[i]["var"] for i in pil)[len(pil) // 2]
    med_r = sorted(pil[i]["rate"] for i in pil)[len(pil) // 2]
    for r in rows:
        q = pil.get(r["id"], dict(var=med_v, rate=med_r))
        r["var_prior"] = q["var"]
        r["tau"] = 1.0 / (max(q["rate"], 1.0) * X)
        # an entry 'f/k' constrains f to sigma * k (its coefficients divided by k)
        r["cmax"] = max(abs(r["coef"][g][f.split("/")[0]][4]) / (float(f.split("/")[1]) if "/" in f else 1.0)
                        for g in GAUGES for f in AF)
    S = sum(r["cmax"] * math.sqrt(r["var_prior"] * r["tau"]) for r in rows)
    for r in rows:
        nopt = r["cmax"] * math.sqrt(r["var_prior"] / r["tau"]) * S / sigma ** 2
        r["samples_neyman"] = nopt
        r["samples"] = max(nopt, R * 1e6)
    tot = sum(r["samples"] for r in rows)
    th = sum(r["samples"] * r["tau"] for r in rows) / 3600
    topt = S ** 2 / sigma ** 2 / 3600
    sig = {f: {g: [math.sqrt(sum(r["coef"][g][f][N] ** 2 * r["var_prior"] / r["samples"] for r in rows))
                   for N in range(5)] for g in GAUGES} for f in FUNCS}
    by = collections.defaultdict(lambda: [0, 0.0, 0.0])
    for r in rows:
        c = r["cls"].split("-")[0]
        by[c][0] += 1
        by[c][1] += r["samples"]
        by[c][2] += r["samples"] * r["tau"] / 3600
    L = ["low part: prior Neyman allocation for sigma(d3) = %g at N = 4 (all functions and gauges), pilot %s, "
         "H200 rate = emulated rate x %g; constraint on %s" % (sigma, argv[0], X, ",".join(AF)),
         "  optimum %.3g H200-hours; with the floor (1e6 per replica): %.4g samples = %.3g H200-hours for all %d "
         "replicas (%.2f min per replica)" % (topt, tot, th, R, th * 60 / R),
         "  by points: " + "; ".join("%s %d specs %.2e samples %.3g h" % (c, v[0], v[1], v[2])
                                     for c, v in sorted(by.items()))]
    for f in FUNCS:
        for g in GAUGES:
            L.append("  prior sigma(d3) low %-9s %s N = 0..4: %s" % (f, g, " ".join("%.3f" % x for x in sig[f][g])))
    top = sorted(rows, key=lambda r: -r["samples"] * r["tau"])[:8]
    L.append("  largest budgets (H200-s): " + ", ".join("%d %s %.0f" % (r["id"], r["cls"], r["samples"] * r["tau"])
                                                      for r in top))
    text = "\n".join(L) + "\n"
    sys.stdout.write(text)
    open(os.path.join(HERE, "manifest", "low-plan.txt"), "w").write(text)
    man["allocation"] = ("prior Neyman for sigma(d3) = %g at N = 4 (|c| = max over functions and gauges), Var(w) and "
                         "rates from the emulated pilot %s (rate x %g); floor 1e6 samples per replica; the driver "
                         "re-plans after 4 replicas" % (sigma, os.path.basename(argv[0]), X))
    man["sigma"] = sigma
    man["total_samples"] = tot
    man["h200_hours_prior"] = th
    man["prior_sigma_d3"] = sig
    for r in rows:
        r.pop("tau", None)
    json.dump(man, open(os.path.join(HERE, "manifest", "low.json"), "w"), indent=1)
    with open(os.path.join(HERE, "lists", "low.txt"), "w") as f:
        f.write("# low.txt -- the d3 low part (manifest/low.json): id class samples(all %d replicas, prior Neyman for "
                "sigma(d3) = %g at N = 4) cmax(max |coef| over beta, eta_phi2, eta and gauges at N = 4) key\n"
                % (R, sigma))
        for r in rows:
            f.write("%d %s %.6g %.6g %s\n" % (r["id"], r["cls"], r["samples"], r["cmax"], r["spec"]))


if __name__ == "__main__":
    main(sys.argv[1:])

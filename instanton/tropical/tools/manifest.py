#!/usr/bin/env python3
# manifest.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The GPU runs of the tropical sampler: the d3 multipoint manifest of the production package (run on the workstation,
# not on the cluster).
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
"""manifest.py -- the d3 multipoint manifest of the production package (run on the workstation, not on the cluster).

Input (read-only): the regrouped O(t^3) term list regrouped3-d3.json of ../../higher/generate.py regroup
(REBAR_TERMS; d = 3, MPR counterterm, c3 = 0, delta rotation gauge; regroup3.py), its classifier classify3.py (rules
V/M/G), multipoint.val (d = 3 instanton constants, cb1..cb4 = 0: MPR), cost3.weights (d(d3)/d(piece): the composition
of w4^(3), w2^(3), w2p^(3) and the sensitivities of sens3.py: A^3 = 6748.32 for beta and eta_phi2, 101355.6 w2p^(3) -
94607.3 w2^(3) for eta, paper scheme); the Var(w) measured on CPU for the integrals of ../lists/pilot.txt
(priors/vars.json) and the one-thread CPU rates of the sampler.

Selection (RULE M): every integral of the twelve O(t^3) pieces whose rule-M skeleton (leaves of any multiplicity
removed, two-valent single-line points contracted) has >= 3 points.  The tropical sampler integrates every point
of the integral itself (no leaf tables, no composite kernels: <= 6 points, all of them sampled), so the rule only
decides what is multipoint (this manifest, the GPU) and what is one- or two-point (the deterministic quadrature).

Per integral: the trop3 spec key (weights Phi^k, xdPhi = r Phi'(r), x2 = r^2, '1'; lines L, LT; self-loops
H = L - G0 and HT = L_T - G0 at coincidence; sub = prod K - prod G0), the coefficient of every piece at N = 0..4,
the coefficient in d3 of beta, eta_phi2, eta at N = 0..4 (the same in both gauges dd and gd), the kappa class
and the prior Neyman allocation for sigma(d3) = SIGMA at N = 4 (constraint: every function; |c| = max over them).

Outputs: manifest/manifest.json (documented), lists/prod.txt (the driver's list: id class samples cmax key),
manifest/manifest.txt (summary and checks).
usage: python3 -B tools/manifest.py [SIGMA]   (default 2)
"""
import collections
import json
import math
import os
import sys

sys.dont_write_bytecode = True
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO, "instanton", "higher"))
# the regrouped term list (make -C instanton terms, or REBAR_TERMS) and the outputs (REBAR_TROPICAL_OUT: manifest/,
# lists/, cpu/, det.json; default this directory)
D46 = os.environ.get("REBAR_TERMS") or os.path.join(REPO, "instanton", "generated", "higher")
PRIORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "priors")
import classify3 as CL  # noqa: E402
import cost3 as C3  # noqa: E402
import multipoint as MP  # noqa: E402
from termio import load_terms, load_regrouped  # noqa: E402

HERE = os.environ.get("REBAR_TROPICAL_OUT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIGMA = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
REPS = 32
FUNCS = ("beta", "eta_phi2", "eta")
# the one-thread CPU rates of the sampler per sampled dimension, samples/s
RATE = {6: 1.86e5, 9: 1.2e5, 12: 9.2e4, 15: 7.5e4}
# the measured Var(w) of the analogs and the weighted kappa per dimension (priors/kappa-w.json)
VAR = json.load(open(os.path.join(PRIORS, "vars.json")))
KAPW = json.load(open(os.path.join(PRIORS, "kappa-w.json")))["weighted"]


def val(poly, N):
    v = dict(MP.D3)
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


def spec_key(key, sub):
    desc, edges, r2, chains = key
    assert not r2 and not chains
    ws = []
    for d in desc:
        fs = []
        for f in d:
            if f == "Phi2":
                fs += ["Phi", "Phi"]
            elif f in ("Phi", "xdPhi", "x2"):
                fs.append(f)
            else:
                raise ValueError("weight %s" % f)
        ws.append("*".join(fs) if fs else "1")
    es = []
    for i, j, t in edges:
        if i == j:
            assert t in ("H", "HT"), t
        else:
            assert t in ("L", "LT"), t
        es.append("%d-%d%s" % (i, j, t))
    return "%d|%s|%s||%d" % (len(desc), ";".join(ws), ",".join(es), 1 if sub else 0)


def rate_of(d, edges, v):
    r = sum(1 for f in d if f in ("Phi", "xdPhi")) + 2 * sum(1 for f in d if f == "Phi2")
    r += 2 * sum(1 for i, j, t in edges if i == j == v)
    return r


def kclass(core):
    """the kappa class of a rule-M core (k points, multiplicities, degrees) and its measured analogs (priors/vars.json)"""
    k, mult, _deg = core
    dbl = any(m >= 2 for m in mult)
    if k == 3:
        return "tri", ["251", "284", "332", "335"], 1.0
    if k == 4:
        if mult == (1, 1, 2, 2):
            return "ring", ["227", "242", "318", "319"], 1.0
        if mult == (1, 1, 1, 1, 1, 1):
            return "tetra", ["228", "270", "320"], 1.0
        return "4pt-other", None, 1.0
    if k == 5:
        return ("wheel-dbl", ["501"], 4.0) if dbl else ("wheel", ["501"], 1.0)
    return ("hex-dbl", ["603"], 1.0) if dbl else ("hex", ["601", "602"], 1.0)


def kap_var(ids, dim):
    """mean of sqrt(Var) over the analogs (Var pooled per graph), squared: a per-sample Var(w) at the core size"""
    s = [math.sqrt(sum(VAR[i]) / len(VAR[i])) for i in ids]
    return (sum(s) / len(s)) ** 2


def main():
    reg = load_regrouped(os.path.join(D46, "regrouped3-d3.json"))
    coef = collections.defaultdict(dict)          # (key, sub) -> piece -> [c(N) N = 0..4]
    for pc, d in reg.items():
        if pc not in CL.NEW:
            continue
        for (key, sub), c in d.items():
            if key[0] and not c.iszero() and CL.analyse(key)["coreM"][0] >= 3:
                coef[(key, sub)][pc] = [val(c, N) for N in range(5)]
    W = {N: C3.weights(N) for N in range(5)}
    rows = []
    counts = collections.Counter()
    for (key, sub), pcs in coef.items():
        an = CL.analyse(key)
        core = an["coreM"]
        if core[0] < 3:
            continue
        counts[min(core[0], 6)] += 1
        cf = {f: [sum(W[N][f].get(p, 0) * v[N] for p, v in pcs.items()) for N in range(5)] for f in FUNCS}
        desc, edges = key[0], key[1]
        n = len(desc)
        rates = [rate_of(desc[v], edges, v) for v in range(n)]
        glines = sum(1 for i, j, t in edges if i != j)
        cls, ids, fac = kclass(core)
        cdim = 3 * min(core[0], 6) - 3
        if ids:
            var = kap_var(ids, cdim) * fac
            vsrc = "analogs %s%s" % (",".join(ids), " x%g" % fac if fac != 1 else "")
        else:
            var = KAPW[str(cdim)] * RATE[cdim]
            vsrc = "the weighted kappa of the dimension (priors/kappa-w.json)"
        rows.append(dict(key=key, sub=sub, spec=spec_key(key, sub), n=n, core=core, cdim=cdim, sdim=3 * (n - 1),
                         lines_G=glines, lines_root=sum(1 for r in rates if r) if not sub else 1, rates=rates,
                         pieces=pcs, coef=cf, cls=cls, var=var, vsrc=vsrc,
                         nH=sum(1 for i, j, t in edges if i == j)))
    # deterministic order: core points, sampled points, spec
    rows.sort(key=lambda r: (r["core"][0], r["n"], r["spec"]))
    for k, r in enumerate(rows):
        r["id"] = 1000 + k
    # Neyman allocation at N = 4, |c| = max over the functions; time per sample ~ 1/RATE[sampled dim]
    for r in rows:
        r["cmax"] = max(abs(r["coef"][f][4]) for f in FUNCS)
        r["tau"] = 1.0 / RATE[r["sdim"]]
    S = sum(r["cmax"] * math.sqrt(r["var"] * r["tau"]) for r in rows)
    for r in rows:
        r["nopt"] = r["cmax"] * math.sqrt(r["var"] / r["tau"]) * S / SIGMA ** 2
        # floor: 1e6 samples per replica (32e6 per integral) so that every integral is measured
        r["nalloc"] = max(r["nopt"], REPS * 1e6)
    core_s = S ** 2 / SIGMA ** 2
    # achieved sigma per function and N with the allocation (prior variances)
    sig = {f: [math.sqrt(sum(r["coef"][f][N] ** 2 * r["var"] / r["nalloc"] for r in rows)) for N in range(5)]
           for f in FUNCS}
    tot = sum(r["nalloc"] for r in rows)
    # checks against the expected figures: counts by rule-M core size; the cost figure from the
    # unregrouped list
    red = load_terms(os.path.join(D46, "terms3-red.json"))["terms"]
    ucoef = collections.defaultdict(lambda: collections.defaultdict(float))
    import gen3 as G3
    for q, byo in red.items():
        for o, ts in byo.items():
            pc = G3.PIECES[(q, o)]
            if pc not in CL.NEW:
                continue
            for t in ts:
                if t.key[0]:
                    ucoef[(t.key, t.subG0)][pc] += MP.val(t.coeff, 4)[0]
    def costh(cf_iter, kap):
        Sd = collections.defaultdict(float)
        for core, c in cf_iter:
            if core[0] < 3 or abs(c) < 1e-9:
                continue
            dim = 3 * min(core[0], 6) - 3
            Sd[dim] += abs(c) * math.sqrt(kap[str(dim)])
        return sum(Sd.values()) ** 2 / SIGMA ** 2 / 3600
    chk = {}
    for f in FUNCS:
        wt = W[4][f]
        u = costh(((CL.analyse(k[0])["coreM"], sum(wt.get(p, 0) * v for p, v in pcs.items()))
                   for k, pcs in ucoef.items()), KAPW)
        g = costh(((r["core"], r["coef"][f][4]) for r in rows), KAPW)
        chk[f] = (u, g)
    # sums of the d3 coefficients (a fingerprint of the manifest)
    csum = {f: [sum(r["coef"][f][N] for r in rows) for N in range(5)] for f in FUNCS}
    # outputs
    L = []
    L.append("d3 multipoint manifest: rule M (>= 3 points in the rule-M skeleton), regrouped3-d3.json (MPR, c3 = 0)")
    L.append("integrals: %d; by rule-M core points 3..6: %s (expected: 124/208/38/34 = 404)" % (
        len(rows), [counts[k] for k in (3, 4, 5, 6)]))
    L.append("sampled points 3..6: %s; subG0 %d; with H/HT self-loops %d; with x2 %d; with xdPhi %d; with Phi^2 %d" % (
        [sum(1 for r in rows if r["n"] == k) for k in (3, 4, 5, 6)], sum(1 for r in rows if r["sub"]),
        sum(1 for r in rows if r["nH"]), sum(1 for r in rows if "x2" in r["spec"]),
        sum(1 for r in rows if "xdPhi" in r["spec"]), sum(1 for r in rows if "Phi*Phi" in r["spec"])))
    L.append("max surrogate lines (G lines + root lines): %d" % max(r["lines_G"] + r["lines_root"] for r in rows))
    L.append("check of the cost model (the weighted kappa per dimension of priors/kappa-w.json, sigma %g, N = 4, core-hours at the reference CPU "
             "rates): unregrouped terms3-red (expected: beta 2.49e4) / this manifest (regrouped)" % SIGMA)
    for f in FUNCS:
        L.append("  %-9s %.4g / %.4g" % (f, chk[f][0], chk[f][1]))
    L.append("d(d3)/d(piece) at N = 4 (expected: eta = 6748.3 X3 - 2772.3 T5 + 497.5 S5 + 7.85 Q2_2 - 94.20 F2_2, "
             "eta_phi2 = 6748.3 X3 + 425.9 T5 + 6.72 F2_2):")
    for f in FUNCS:
        L.append("  %-9s %s" % (f, " ".join("%s %+.4g" % (p, W[4][f].get(p, 0)) for p in
                                            ("X3", "T5", "S5", "F2_2", "F2T_2", "Q2_2", "Q2T_2", "K3_1", "K4"))))
    L.append("sum of the d3 coefficients over the manifest, N = 0..4:")
    for f in FUNCS:
        L.append("  %-9s %s" % (f, " ".join("%+.6e" % x for x in csum[f])))
    L.append("Neyman allocation (|c| = max over beta, eta_phi2, eta at N = 4; per-class Var(w) from the measured analogs; "
             "time per sample 1/rate(sampled dim)): optimum %.4g core-hours at the reference CPU rates; with the floor of 1e6 "
             "samples per replica: %.4g samples in all = %.2f / %.2f H200-hours at 1e8 / 3e8 samples/s" % (
                 core_s / 3600, tot, tot / 1e8 / 3600, tot / 3e8 / 3600))
    for f in FUNCS:
        L.append("  prior sigma(d3) %-9s N = 0..4: %s" % (f, " ".join("%.3f" % x for x in sig[f])))
    bycls = collections.defaultdict(lambda: [0, 0.0])
    for r in rows:
        bycls[r["cls"]][0] += 1
        bycls[r["cls"]][1] += r["nalloc"]
    L.append("by class: " + "; ".join("%s %d integrals %.2e samples (%.0f%%)" % (c, v[0], v[1], 100 * v[1] / tot)
                                       for c, v in sorted(bycls.items(), key=lambda x: -x[1][1])))
    text = "\n".join(L) + "\n"
    sys.stdout.write(text)
    os.makedirs(os.path.join(HERE, "manifest"), exist_ok=True)
    open(os.path.join(HERE, "manifest", "manifest.txt"), "w").write(text)
    doc = {
        "about": "d3 multipoint manifest (rule M: >= 3 points in the rule-M skeleton of classify3), from "
                 "regrouped3-d3.json (d = 3, MPR counterterm cb = 0, c3 = 0, delta rotation gauge, "
                 "after the renormalised regrouping of regroup3.py).  d3(f, N) = deterministic one- and two-point "
                 "part + sum_i coef[f][N] * I_i, the same coefficients for both translation gauges (dd: L_perp, "
                 "gd: L_orth; L_T perp in both); I_i = int prod_v d^3x_v w_v(x_v) prod_lines K (- prod G0 if sub), "
                 "H(x,x) = [L - G0](x,x), HT(x,x) = [L_T - G0](x,x).",
        "spec_format": "trop3 key 'n|w_0;...;w_n-1|edges||sub': w = '1' or factors joined by '*' (Phi, xdPhi = r "
                       "Phi'(r), x2 = r^2); edges 'i-jT', T = L, LT (i != j) or H, HT (self-loops i = j)",
        "pieces_to_d3": "coef[f][N] = sum_piece W[f][piece](N) * pieces[piece][N] with W of cost3.weights: "
                        "beta = A^3 w4^(3), eta_phi2 = A^3 w2^(3), eta = 101355.6 w2p^(3) - 94607.3 w2^(3) "
                        "(paper scheme, sens3.py; A^3 = 6748.32), w4^(3) = X3 + 4T5/I1 + 2(3F2_2 + (N-1)F2T_2)/I1^2 "
                        "+ 4(K3_1 + (N-1)K3T_1)/I1^3 + (K4 + 2(N-1)K4T + (N^2-1)K4TT/3)/I1^4, w2^(3) = X3 + 2T5/I1 "
                        "+ (F2_2 + (N-1)F2T_2)/I1^2, w2p^(3) = X3 + T5/I1 + S5/J1 + (Q2_2 + (N-1)Q2T_2)/(2 I1 J1)",
        "constants": {k: MP.D3[k] for k in ("A", "I1", "I2", "I4", "J1")},
        "allocation": "Neyman for sigma(d3) = %g at N = 4, constraint on every function (|c| = max over beta, "
                      "eta_phi2, eta), Var(w) per kappa class from the measured analogs (tools/priors/vars.json; "
                      "12-D double-line x4), time per sample 1/rate(sampled dimension 3(n-1)) at the reference CPU "
                      "rates; floor 1e6 samples per replica; samples = all %d replicas together.  A prior only: the "
                      "driver re-plans from the measured variances and rates (--replan)." % (SIGMA, REPS),
        "sigma": SIGMA, "replicas": REPS, "total_samples": tot,
        "h200_hours": {"1e8/s": tot / 1e8 / 3600, "3e8/s": tot / 3e8 / 3600},
        "prior_sigma_d3": sig,
        "integrals": [{
            "id": r["id"], "spec": r["spec"], "sub": bool(r["sub"]), "points": r["n"], "sampled_dim": r["sdim"],
            "coreM": {"points": r["core"][0], "multiplicities": list(r["core"][1]), "degrees": list(r["core"][2])},
            "kappa_class": r["cls"], "var_prior": r["var"], "var_source": r["vsrc"],
            "key_gen3": repr(r["key"]),
            "pieces": r["pieces"], "coef": r["coef"], "cmax_N4": r["cmax"], "samples": r["nalloc"],
            "samples_neyman": r["nopt"]} for r in rows]}
    json.dump(doc, open(os.path.join(HERE, "manifest", "manifest.json"), "w"), indent=1)
    os.makedirs(os.path.join(HERE, "lists"), exist_ok=True)
    with open(os.path.join(HERE, "lists", "prod.txt"), "w") as f:
        f.write("# prod.txt -- the d3 multipoint integrals (manifest/manifest.json): id class samples(all %d replicas, "
                "prior Neyman for sigma(d3) = %g at N = 4) cmax(max |coef| over beta, eta_phi2, eta at N = 4) key\n"
                % (REPS, SIGMA))
        for r in rows:
            f.write("%d %s %.6g %.6g %s\n" % (r["id"], r["cls"], r["nalloc"], r["cmax"], r["spec"]))


if __name__ == "__main__":
    main()

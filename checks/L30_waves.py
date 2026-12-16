#!/usr/bin/env python3
# L30_waves.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L30: the integrator in partial waves (integrators/waves) on its known answers, the exact values of the
# triangles with a sunset that the instanton ledger holds recomputed, the sampler against the integrator on triangles
# without a sunset, every exact unit taken from its exact value and never from its registers, and the sampled estimates
# of the exact units against their exact values.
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
"""L30 -- the integrator in partial waves and the exact values of the triangles with a sunset.

Claim (the substitutions, row 14 of the table of the substitutions and its paragraph; instanton/ledger/README.md, 'Exact
values'; integrators/waves/README.md): the integrator in partial waves reproduces known answers; the exact values of
the triangles with a sunset in the ledger (two points of weight 1 tied by the sunset R and each by a line to a third
point, the line dressed with the sunset at coincidence, D(x) = (K R K)(x, x)) are what the repository's programs
compute, to far below the errors of the sampled estimates they replace; on triangles of single lines without a sunset
the stored sampled estimates agree with the integrator as their errors allow, which validates the sampler where both
are reliable; the assemblies of d3 and d4 take every such unit from its exact value and never from its registers; and
the registers of these units, which the ledger keeps, agree with their exact values as the heavy tails of the
default surrogate of the sunset (without --rsurr) allow: within their errors for d3, whose units were sampled with more samples
each, and with errors from the replicas too small by about a quarter for d4 (chi^2 / n near 1.6, the typical estimate
low in magnitude).  (The same units sampled with the cured surrogate, which the paper quotes, are check L31's.)
Inputs: integrators/waves (src, tools), instanton/numerics (inst.cpp), integrators/mpf/src (kern.hpp, leaf.h),
instanton/tropical (the kernel table, build/s3-h025.bin), instanton/ledger (the parts d3, d4, w1, w1s: units,
registers, plans, recipes, inputs exact), instanton/data (integrals-d3.json, d3-leaf-d3.json, d4-d3.json,
waves-rings.txt).
What runs:
  (a) rebar-integrate.waves-check: free 2000 (ln i_l, ln k_l against __float128 to l = 2000, their derivatives, g0_0
      and g0_1 against closed forms), grid 640 (the kernels on two radial grids), apply 12 (K_l f against a direct
      quadrature), brute 0 (one partial wave of a ring of three points against nested Gauss-Legendre), kern 640 200
      (D_l against Gel'fand-Yaglom, H = L - G0 against the table of the propagators, H(x, x) against inst's hcoinc,
      H2, HHT, HT2 against integrals-d3.json);
  (b) waves-jobs.py sunset on the ledger: the jobs whose SHA-256 every exact-values file records; waves-jobs.py
      rings: the 261 triangles of the validation;
  (c) rebar-integrate.waves-sunset at resolution B (p <= 40, l <= 6 p + 40, one thread) on those jobs: its
      self-tests (the spectral form of the sunset against kdiff, M(0) against D0 = -ln(4/3)/(128 pi^3), the scaled
      apply against Fluct::apply at l = 0, 1), and the B values of every exact-values file (bitwise on the machine
      that computed them; glibc 2.43 moved 22 of the 400 by at most 8.7e-16 relative, about four units in the last
      place); the stored A
      (p <= 60, l <= 8 p + 40) against B, and the error of each value against the error of the sampled estimate it
      replaces;
  (d) rebar-integrate.waves-ring at L = 80 on the 261 triangles: their values those of waves-rings.txt, the
      error of the tail in l, and the stored sampled estimates (the ledger's registers) against the computed values:
      chi^2 / n per gauge and of the gauge difference (the triangles whose two gauges differ);
  (e) the assemblies of d3 and d4 (ledger-assemble.py's functions): every exact unit's estimate its exact value with
      zero covariance, its sampled estimate that of its registers; and, with the registers of every exact unit
      replaced by a thousand times their values, the same d3 and d4 as d3-leaf-d3.json and d4-d3.json (the record of
      the comparison aside);
  (f) the pulls of the sampled estimates against the exact values (the assemblies' record), and the errors of the
      exact values summed through d3 and d4 against the statistical errors.
PASS: (a) the logarithms to 1e-10, their derivatives to 1e-15, g0 to 1e-12; the grids to 2e-12; the apply to 1e-12 of
Fluct::apply and 1e-9 of the direct quadrature (its printed digits); the partial wave to 5e-12 of the brute force; D_l
exact to 1e-12, the table to 5e-5 of max(|R|, 1e-3), H(x, x) to 3e-9 of its largest value, H2, HHT, HT2 within 1.05
their stored errors; (b) the jobs as recorded, 261 triangles; (c) the self-tests below 1e-12, every B value within
1e-12 relative of the stored one (the number of bitwise values printed),
|A - B| at most 1e-5 of the value in the median and 5e-3 at most (the largest at values that cancel); (d) the triangles
within 1e-12 relative (bitwise with glibc 2.43 too; the number printed), the error of the tail in l below 1e-9
of the value in the median and below 1e-3 of the sampled error, chi^2 / n
of each gauge and of the gauge difference within the 0.1% to 99.9% points of chi^2_n / n; (e) every exact unit from its
value, identical (relative 1e-12); (f) d3: chi^2 / n of each gauge within the 0.1% to 99.9% points of chi^2_n / n and
the mean signed pull within 3 / sqrt(n) of zero; d4: chi^2 / n
between 1.2 and 2.5 and no pull beyond 5 (the heavy tails of the default surrogate, not agreement with unbiased
Gaussian errors); every error of an exact value below 2% of that of the sampled estimate, and their sums through d3
and d4 below 1% of the statistical errors.  About 30 minutes on one thread (the brute force 5, resolution B 10, the
triangles 3, the assemblies of d3 and d4 12).
"""
import importlib.util
import json
import math
import os
import re
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the integrator in partial waves on its known answers, the exact values of the triangles with a sunset "
         "recomputed, the sampler against the integrator on the triangles without a sunset, every exact unit taken "
         "from its exact value and never from its registers, and the sampled estimates of the exact units against "
         "their exact values")
QUICK = False
WAVES = os.path.join(C.ROOT, "integrators", "waves")
TOOLS = os.path.join(C.ROOT, "instanton", "tools")
LEDGER = os.path.join(C.ROOT, "instanton", "ledger")
DATA = os.path.join(C.ROOT, "instanton", "data")
BIN = os.path.join(WAVES, "bin")
B_OPTS = ["-P", "40", "-f", "6", "-t", "1"]
N_RINGS = 261
TOL_B = 1e-12                       # (c), (d): the recomputed values against the stored ones, relative (docstring)


def load_py(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def chi2_points(n, p):
    """the p point of chi^2_n / n (Wilson-Hilferty)"""
    z = {0.001: -3.0902, 0.999: 3.0902}[p]
    a = 2.0 / (9 * n)
    return (1 - a + z * math.sqrt(a)) ** 3


def nums(s):
    return [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", s)]


def part_a(test, tab):
    def prog(*args):
        st, so, se = C.run([os.path.join(BIN, "rebar-integrate.waves-check")] + list(args), timeout=3600)
        if st:
            test(False, "rebar-integrate.waves-check %s: exit %d: %s" % (" ".join(args), st, se[-500:]))
        return so
    so = prog("free", "2000")
    a = [nums(x) for x in so.splitlines() if x.startswith("# all:")][0]
    g = nums([x for x in so.splitlines() if x.startswith("# g0_0")][0].split(":")[-1])
    test(max(a[:2]) <= 1e-10 and max(a[2:4]) <= 1e-15 and max(g) <= 1e-12,
         "(a) free functions to l = 2000 against __float128: ln i_l, ln k_l %.1e, %.1e; i_l'/i_l, k_l'/k_l %.1e, %.1e; "
         "g0_0, g0_1 against closed forms %.1e, %.1e" % (a[0], a[1], a[2], a[3], g[0], g[1]))
    so = prog("grid", "640")
    v = [max(nums(x)[1:]) for x in so.splitlines() if x and not x.startswith("#")]
    test(max(v) <= 2e-12, "(a) the kernels on the grids 36/24/0.25 and 40/28/0.25, l <= 640: %.1e" % max(v))
    so = prog("apply", "12")
    ap, dq = 0.0, 0.0
    for x in so.splitlines():
        if not x or x.startswith("#"):
            continue
        ap = max([ap] + [float(m) for m in re.findall(r"([-+0-9.e]+)\(r=", x)])
        m = re.search(r"\[direct ([^ ]+) kapply ([^ ]+) apply_free ([^ \]]+)\]", x)
        if m:
            dq = max(dq, abs(float(m.group(2)) - float(m.group(1))) / abs(float(m.group(1))))
    test(ap <= 1e-12 and dq <= 1e-9,
         "(a) K_l f, l <= 12: against inst's Fluct::apply %.1e of its largest value (L perp, L orth, L_T, G0), against "
         "a direct quadrature with the free logarithms %.1e (the digits printed)" % (ap, dq))
    so = prog("brute", "0")
    v = [nums(x) for x in so.splitlines() if x and not x.startswith("#")]
    br = max(r[-1] for r in v)
    test(br <= 5e-12, "(a) one partial wave of a ring of three points against nested Gauss-Legendre, l = %s: %.1e" % (
        ", ".join("%d" % r[0] for r in v), br))
    so = prog("kern", "640", "200", tab)
    L = so.splitlines()
    gy = max(nums(x.split("difference")[1])[0] for x in L if "Gel'fand-Yaglom" in x)
    tb = max(nums(x.split(":")[-1])[-1] for x in L if re.match(r"^(generic|near) ", x))
    rk = max(nums(x.split("max abs")[1])[0] for x in L if "rank: max abs" in x)
    # H(x, x) against hcoinc, per kernel (H_orth, H_perp, H_T): the largest difference over the largest |H|
    cols = [[], [], []]
    for x in L:
        if x and not x.startswith("#") and re.match(r"^\d", x) and len(nums(x)) == 9:
            r = nums(x)
            for c, (v, d) in enumerate(((r[1], r[2]), (r[4], r[5]), (r[6], r[7]))):
                cols[c].append((abs(v), abs(d)))
    hx = [max(d for v, d in c) / max(v for v, d in c) for c in cols]
    st = []
    for x in L:
        m = re.match(r"^(H2|HHT|HT2) .* ([-+.\deE]+) stored ([-+.\deE]+) \+- ([-+.\deE]+): diff", x)
        if m:
            st.append(abs(float(m.group(2)) - float(m.group(3))) / float(m.group(4)))
    test(gy <= 1e-12 and tb <= 5e-5 and rk <= 1e-14 and max(hx) <= 3e-9 and len(st) == 5 and max(st) <= 1.05,
         "(a) D_l against Gel'fand-Yaglom %.1e; H = L - G0 against the table of the propagators %.1e of max(|R|, "
         "1e-3) (its interpolation); L perp from its terms %.1e; H(x, x) against hcoinc %.1e of its largest value; H2, "
         "HHT, HT2 against integrals-d3.json at most %.2f of their stored errors (%d)" % (
             gy, tb, rk, max(hx), max(st), len(st)))


def exact_files(IL):
    orders = IL.load_orders(LEDGER)
    out = {}
    for part, P in orders["parts"].items():
        rec = P.get("inputs", {}).get("exact")
        if rec:
            out[part] = os.path.join(IL.part_dir(LEDGER, part), rec["file"])
    return out


def part_b(test, tmp, IL):
    jobs = os.path.join(tmp, "sunset.jobs")
    st, so, se = C.python(os.path.join(WAVES, "tools", "waves-jobs.py"), "sunset", jobs, "--ledger", LEDGER)
    if st:
        test(False, "(b) waves-jobs.py sunset: %s" % se[-500:])
        return None, None
    sha = C.sha256(jobs)
    rec = {}
    for part, fn in exact_files(IL).items():
        with IL.openf(fn) as fh:
            m = [re.search(r"SHA-256 ([0-9a-f]+)", x) for x in fh if x.startswith("# jobs:")]
        rec[part] = m[0].group(1) if m and m[0] else None
    test(rec and all(v == sha for v in rec.values()), "(b) the jobs of the triangles with a sunset (%s): SHA-256 %s, "
         "as the exact values of %s record" % (so.strip().split(":", 1)[-1].strip(), sha[:16], ", ".join(sorted(rec))))
    rings = os.path.join(tmp, "rings.jobs")
    st, so, se = C.python(os.path.join(WAVES, "tools", "waves-jobs.py"), "rings", rings, "--ledger", LEDGER)
    n = sum(1 for x in open(rings) if x.startswith("R ")) if not st else 0
    test(n == N_RINGS, "(b) the triangles without a sunset of the validation: %d (%s)" % (n, so.strip()))
    return jobs, rings


def part_c(test, tmp, IL, EX, jobs):
    res = os.path.join(tmp, "sun-B.res")
    t0 = time.time()
    st, so, se = C.run([os.path.join(BIN, "rebar-integrate.waves-sunset"), os.path.join(tmp, "sun-B.out")] + B_OPTS +
                       ["-j", jobs, res], timeout=7200)
    if st:
        test(False, "(c) rebar-integrate.waves-sunset: exit %d: %s" % (st, se[-500:]))
        return
    log = se
    sp = nums(re.search(r"max \|R/kdiff - 1\| ([^ ]+)", log).group(1))[0]
    md = nums(re.search(r"rel\. diff ([^)]+)\)", log).group(1))[0]
    m0 = nums(re.search(r"D0 = ([^ ]+)", log).group(1))[0]
    ap = nums(re.search(r"max \|diff\| / max ([^ \n]+)", log).group(1))[0]
    d0 = -math.log(4.0 / 3) / (128 * math.pi ** 3)
    test(sp <= 1e-12 and abs(md) <= 1e-12 and abs(m0 / d0 - 1) <= 1e-14 and ap <= 1e-12,
         "(c) resolution B (%.0f s): the spectral form of the sunset against kdiff %.1e, M(0) against D0 %.1e, D0 = "
         "%.15e = -ln(4/3)/(128 pi^3) (%.1e), the scaled apply against Fluct::apply at l = 0, 1 %.1e" % (
             time.time() - t0, sp, abs(md), m0, abs(m0 / d0 - 1), ap))
    # the B columns as waves-exact.py combines them, from the recomputed B alone
    out = os.path.join(tmp, "exactB")
    st, so, se = C.python(os.path.join(WAVES, "tools", "waves-exact.py"), jobs, res, res, out, "--ledger", LEDGER)
    if st:
        test(False, "(c) waves-exact.py: %s" % se[-500:])
        return
    same, tot, nb, wb, worst, rel = 0, 0, 0, 0.0, 0.0, []
    for part, fn in exact_files(IL).items():
        stored = {}
        with IL.openf(fn) as fh:
            for x in fh:
                p = x.split()
                if p and not p[0].startswith("#"):
                    stored[p[0]] = p
        with open(os.path.join(out, "exact-sunset-%s.txt" % part)) as fh:
            for x in fh:
                p = x.split()
                if not p or p[0].startswith("#"):
                    continue
                s = stored.get(p[0])
                tot += 2
                for k in (8, 9):
                    if s is not None:
                        x, y = float(p[k]), float(s[k])
                        same += s[k] == p[k]
                        nb += 1
                        wb = max(wb, abs(x - y) / max(abs(y), 1e-300) if x != y else 0.0)
        for p in stored.values():
            for g in (0, 1):
                a, b = float(p[6 + g]), float(p[8 + g])
                rel.append(abs(a - b) / max(abs(a), 1e-300))
    rel.sort()
    test(tot > 0 and nb == tot and wb <= TOL_B and rel[len(rel) // 2] <= 1e-5 and rel[-1] <= 5e-3,
         "(c) the B values of the exact-values files recomputed: %d of %d within %.1e relative (tolerance %.0e), %d "
         "bitwise; A against B: |A - B| / |A| %.1e in the median, %.1e at most" % (
             nb, tot, wb, TOL_B, same, rel[len(rel) // 2], rel[-1]))


def part_d(test, tmp, IL, rings):
    res = os.path.join(tmp, "rings.res")
    t0 = time.time()
    st, so, se = C.run([os.path.join(BIN, "rebar-integrate.waves-ring"), rings, res, "-L", "80", "-t", "1"],
                       timeout=7200)
    if st:
        test(False, "(d) rebar-integrate.waves-ring: exit %d: %s" % (st, se[-500:]))
        return
    val, txt = {}, {}
    for x in open(res):
        p = x.split()
        if p and not p[0].startswith("#"):
            val.setdefault(p[0], [None, None])[int(p[1])] = (float(p[2]), float(p[3]))
            txt[(p[0], p[1])] = p[2]
    stored = {}
    for x in open(os.path.join(DATA, "waves-rings.txt")):
        p = x.split()
        if p and not p[0].startswith("#"):
            stored[(p[0], p[1])] = p[2]
    wr = max([abs(float(txt[k]) - float(stored[k])) / max(abs(float(stored[k])), 1e-300) for k in txt if k in stored]
             + [0.0])
    test(set(stored) == set(txt) and wr <= TOL_B, "(d) the triangles recomputed against instanton/data/waves-rings.txt "
         "(which the paper reads): %d of %d values within %.1e relative (tolerance %.0e), %d bitwise" % (
             sum(1 for k in txt if k in stored), len(stored), wr, TOL_B,
             sum(1 for k in txt if stored.get(k) == txt[k])))
    rel = sorted(v[g][1] / max(abs(v[g][0]), 1e-300) for v in val.values() for g in (0, 1))
    tail = 0.0
    orders = IL.load_orders(LEDGER)
    z = {"dd": [], "gd": [], "dd-gd": []}
    for part in ("d3", "d4"):
        P = orders["parts"][part]
        units = IL.read_units(LEDGER, part, P["files"])
        stats = IL.Stats.read(LEDGER, part, P["files"], len(units))
        for pos, u in enumerate(units):
            tag = "%s:%d" % (part, u[0])
            if tag not in val:
                continue
            e = IL.estimate(stats.regs(pos))
            m = val[tag]
            for g, gn in enumerate(("dd", "gd")):
                z[gn].append((e["I"][g] - m[g][0]) / math.sqrt(e["C"][g][g]))
                tail = max(tail, m[g][1] / math.sqrt(e["C"][g][g]))
            if m[0][0] != m[1][0] and e["ediff2"] > 0:
                z["dd-gd"].append(((e["I"][0] - e["I"][1]) - (m[0][0] - m[1][0])) / math.sqrt(e["ediff2"]))
    ok = True
    txt = []
    for k, v in z.items():
        n = len(v)
        c2 = sum(t * t for t in v) / n
        lo, hi = chi2_points(n, 0.001), chi2_points(n, 0.999)
        ok = ok and lo <= c2 <= hi
        txt.append("%s n %d chi^2/n %.3f [%.2f, %.2f], largest |pull| %.2f" % (k, n, c2, lo, hi,
                                                                             max(abs(t) for t in v)))
    test(ok and len(z["dd"]) == N_RINGS and tail <= 1e-3 and rel[len(rel) // 2] <= 1e-9,
         "(d) the %d triangles without a sunset at L = 80 (%.0f s): the error of the tail in l %.1e of the value in "
         "the median, at most %.1e of it and %.1e of the error of the sampled estimate; the sampled estimates against "
         "them: %s" % (len(z["dd"]), time.time() - t0, rel[len(rel) // 2], rel[-1], tail, "; ".join(txt)))


def strip_exact(x):
    """the outputs without the record of the comparison (the sampled estimates of the exact units)"""
    x = json.loads(json.dumps(x))
    x.pop("exact", None)
    x.get("d3asm", {}).pop("exact", None)
    x.get("d3asm", {}).pop("registers_only", None)
    for k in ("notes",):
        x.pop(k, None)
    if "d3asm" in x:
        x["d3asm"].pop("notes", None)
    return x


def part_e(test, IL, LA, EX):
    """the exact units of d3 and d4, and the exact cores of the reduced units, from their values only: the registers
    of all of them spoiled (every Stats object read from now on tagged with its part, the registers of the exact ids of
    each part a thousand times off) leave the assemblies as published"""
    real_regs, real_read = IL.Stats.regs, IL.Stats.read
    orders = IL.load_orders(LEDGER)
    banned = set()
    for part, P in orders["parts"].items():
        ex = EX.of_part(LEDGER, part, P) if P["kind"] in ("d3", "d4", "w1") else {}
        if ex:
            pos = {u[0]: k for k, u in enumerate(IL.read_units(LEDGER, part, P["files"]))}
            banned |= {(part, pos[i]) for i in ex}

    def read(ledger, part, files, nunits, _real=real_read):
        st = _real(ledger, part, files, nunits)
        st.l30_part = part
        return st

    def spoiled(self, pos, _real=real_regs):
        out = _real(self, pos)
        if (getattr(self, "l30_part", None), pos) in banned:
            out = [(s, {k: (v * 1e3 if k.startswith("S_") else v * 1e6 if k.startswith("M_") else v)
                        for k, v in r.items()}) for s, r in out]
        return out
    for part, paper in (("d3", "d3-leaf-d3.json"), ("d4", "d4-d3.json")):
        pt = LA.Part(LEDGER, part)
        if not pt.exact:
            test(False, "(e) part %s has no exact values (assembly.exact)" % part)
            continue
        est = pt.estimates(list(pt.exact))
        good = 0
        for i, x in pt.exact.items():
            e = est.get(i)
            r = IL.estimate(pt.stats.regs(pt.pos[i]))
            good += (e is not None and e.get("exact") and e["I"] == x["I"] and e["C"] == [[0.0, 0.0], [0.0, 0.0]] and
                     e["ediff2"] == 0.0 and e["sampled"]["I"] == r["I"])
        cores = sorted({(r.part, k) for r in pt.sources.values() for k in r.exact})
        IL.Stats.read, IL.Stats.regs = staticmethod(read), spoiled
        try:
            ps = LA.Part(LEDGER, part)
            out = LA.assemble_d3(ps, with_registers=False)[0] if part == "d3" else LA.assemble_d4(ps)[0]
        finally:
            IL.Stats.read, IL.Stats.regs = staticmethod(real_read), real_regs
        with open(os.path.join(DATA, paper)) as fh:
            ref = json.load(fh)
        dev = LA.compare(strip_exact(out), strip_exact(ref))
        w = max([d for d, n in dev.values()] or [0.0])
        test(good == len(pt.exact) and w <= 1e-12,
             "(e) %s: %d units and %d cores from their exact values (%d units with value, zero covariance and sampled "
             "estimate as stated); with the registers of all of them a thousand times off, the assembly against %s: "
             "largest relative deviation %.2g" % (part, len(pt.exact), len(cores), good, paper, w))


def part_f(test, IL):
    with open(os.path.join(DATA, "d3-leaf-d3.json")) as fh:
        d3 = json.load(fh)
    with open(os.path.join(DATA, "d4-d3.json")) as fh:
        d4 = json.load(fh)
    r3, r4 = d3["d3asm"]["exact"], d4["exact"]
    ok3 = True
    for g in ("dd", "gd"):
        n = r3[g]["n"]
        ok3 = ok3 and chi2_points(n, 0.001) <= r3[g]["chi2_n"] <= chi2_points(n, 0.999) and \
            abs(r3[g]["mean_signed"]) <= 3 / math.sqrt(n)
    test(ok3, "(f) d3: the sampled estimates of its %d exact units against their exact values: %s" % (
        r3["units"], "; ".join("%s chi^2/n %.3f, largest |pull| %.2f, mean signed %+.3f" % (
            g, r3[g]["chi2_n"], r3[g]["max_z"], r3[g]["mean_signed"]) for g in ("dd", "gd"))))
    ok4 = all(1.2 <= r4[g]["chi2_n"] <= 2.5 and r4[g]["max_z"] <= 5 for g in ("dd", "gd"))
    test(ok4, "(f) d4: the same of its %d exact units: %s (heavy tails: the errors from the replicas too small)" % (
        r4["units"], "; ".join("%s chi^2/n %.3f, largest |pull| %.2f, mean signed %+.3f" % (
            g, r4[g]["chi2_n"], r4[g]["max_z"], r4[g]["mean_signed"]) for g in ("dd", "gd"))))
    e3 = max(r3["error"][f][g][N] / d3["N"][str(N)][g]["d3"][f]["error"] for f in ("beta", "eta_phi2", "eta")
             for g in ("dd", "gd") for N in range(5))
    e4 = max(r4["error"][f][g][N] / d4["d4"][f][g][N]["stat"] for f in ("beta", "eta_phi2", "eta")
             for g in ("dd", "gd") for N in range(5))
    test(e3 <= 0.01 and e4 <= 0.01 and max(r3["err_ratio_max"], r4["err_ratio_max"]) <= 0.02,
         "(f) the errors of the exact values: at most %.1e (d3), %.1e (d4) of the errors of the sampled estimates "
         "they replace; summed through d3 and d4, at most %.1e and %.1e of their errors" % (
             r3["err_ratio_max"], r4["err_ratio_max"], e3, e4))


def main():
    t0 = time.time()
    for d, goal in ((C.TROPICAL, ["table"]), (WAVES, [])):
        st, so, se = C.run(["make", "-s", "-C", d] + goal)
        if st:
            C.verdict("L30", False, "cannot build %s: %s" % (C.rel(d), se[-1500:]))
    tab = os.path.join(C.TROPICAL, "build", "s3-h025.bin")
    sys.path.insert(0, TOOLS)
    sys.path.insert(0, os.path.join(C.ROOT, "instanton", "higher"))
    sys.path.insert(0, os.path.join(C.ROOT, "instanton"))
    import instanton_ledger as IL  # noqa: E402
    import ledger_exact as EX  # noqa: E402
    LA = load_py("ledger_assemble", os.path.join(TOOLS, "ledger-assemble.py"))
    state = {"ok": True, "n": 0}

    def test(good, text):
        state["ok"] = state["ok"] and bool(good)
        state["n"] += 1
        print("  %s %s" % ("ok  " if good else "FAIL", text))
        sys.stdout.flush()
    part_a(test, tab)
    with tempfile.TemporaryDirectory(prefix="L30-") as tmp:
        jobs, rings = part_b(test, tmp, IL)
        if jobs:
            part_c(test, tmp, IL, EX, jobs)
        if rings:
            part_d(test, tmp, IL, rings)
    part_e(test, IL, LA, EX)
    part_f(test, IL)
    C.verdict("L30", state["ok"], "the integrator in partial waves on its known answers, the exact values of the "
              "triangles with a sunset recomputed, the sampler validated on the triangles without one, the exact "
              "units never from their registers, their sampled estimates against them as stated; %d statements; %.0f "
              "s" % (state["n"], time.time() - t0))


if __name__ == "__main__":
    main()

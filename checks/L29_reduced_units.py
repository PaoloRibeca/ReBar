#!/usr/bin/env python3
# L29_reduced_units.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L29: the reduced units of the instanton ledger (the points held by a single line integrated out by
# quadrature): the new leaf tables on known answers, the one-point integrals of the parts rebuilt, the plans and
# reductions of the parts consistent and reproduced by the repository's tools, every replaced unit taken from its
# reduced form and never from its registers, and the reduced forms against the stored units.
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
"""L29 -- the reduced units of the instanton ledger.

Claim (the substitutions; instanton/ledger/README.md, 'Reduced units'): the units of d3 and d4 in which
points held by a single line (L, L_T, Y or the line R, the free sunset with its counterterm) were integrated out by
quadrature are, in the ledger's parts of kind w1, linear forms in one-point integrals and in sampled cores; the leaf
tables they need (integrators/radial: the weight r of the tables of l = 1, the lines HL, HLT of the leaves of subG0
terms, the line R) give known answers; the one-point integrals of the parts are those that the repository's program
builds; the parts' plans, recipes and reductions are consistent and are what the repository's tools
(instanton/tools/w1-reduce.py, w1-plan.py, w1-supplement.py) produce from the units of d3 and d4; the assemblies of
d3 and d4 take every replaced unit from its reduced form and never read its registers; and the reduced forms agree
with the stored units on the same table as the errors estimated from their replicas allow.
Inputs: integrators/radial (src, tools/subplan.py, lfcombine.py), instanton/tropical (the kernel table), instanton/
ledger (the parts d3, d4, w1, w1s, w1-h025, w1s-h025), instanton/tools (w1-reduce.py, w1-plan.py, w1-supplement.py,
ledger_w1.py, ledger-assemble.py), instanton/data (d3-leaf-d3.json, d4-d3.json).
What runs:
  (a) the tables of a test plan on the kernel table of the runs (build/s3-h025.bin; rebar-integrate.radial, q 24): R x^2 =
      1/(144 pi^2) (int G0^3 z^2 d^3z); R 1 = 0 and R y = 0 (the weight r with a dot: R annihilates constants and
      linear functions); R applied to the Yukawa weight e^-s/(4 pi s) against a one-dimensional quadrature with the
      exact shell average; int R Phi d^3x = 0 against int Phi; and the l = 2 decomposition, int d^3y G0(|x - y|) w(y)
      (y_hat . a)(y_hat . b) = A (a . b) + B (a . x_hat)(b . x_hat), A = (T_0 - T_2) / 2, B = (3 T_2 - T_0) / 2,
      from the tables with 0 and 2 dots, against a brute-force product rule in (r', cos theta, phi);
  (b) per comparison part (w1-h025, w1s-h025), the sub-plan of its plan with one table of each new kind (weight r,
      lines HL, HLT, R, two dots, a Y line) and their descendants, built on the kernel table of the runs: its one-point
      integrals against the part's onept-h025, bitwise (those of w1-h025 were built by the program of
      rbar-w1leaf-cpu-2026-11-19, the repository's being that of rbar-w1leaf2-cpu-2026-11-19);
  (c) per part: every table the cores, the one-point lines and the recipe name is in its plan (the combined tables
      appended in recipe order), every factor of its reduction a one-point integral of its onept file or a core of
      its list, every reduced unit a unit of d3 or d4;
  (d) the reductions: w1-reduce.py --rules 1 on the units of w1's reduction and w1-plan.py --all-new --core-ids
      6000000; w1-reduce.py on every unit of d3 and d4, w1-supplement.py against the first, w1-plan.py --core-ids
      6100000: their plans, recipes, reductions and cores against the parts' inputs and lists (comment lines aside);
  (e) the assemblies of d3 and d4 (ledger-assemble.py's functions) with the registers of every replaced unit made
      unreadable (any read raises): the same d3 and d4 as instanton/data/d3-leaf-d3.json, d4-d3.json, every replaced
      unit from its reduced form (its source), and the first part of the replace list that holds a unit its source;
  (f) the comparison parts against the stored units (ledger_w1.compare_stored): per target, form and gauge, the mean
      pull, chi^2 / n and the counts beyond 3 and 4 errors against those of unbiased estimates with errors estimated
      from their replicas (Student's t).
PASS: (a) R x^2 to 1e-10, R 1 and R y below 1e-14, the Yukawa table to 1e-6 for r >= 1 (1e-5 at r = 0.3), int R Phi
below 1e-9 of int Phi, the l = 2 tables to 5e-5 of the brute force; (b) every one-point integral bitwise; (c) nothing
unresolved; (d) identical; (e) identical (relative 1e-12) and every replaced unit from its source; (f) per group with
n >= 20: |mean| <= 5 / sqrt(n), |chi^2 / n - expected| <= 5 sqrt(2 / n) + 0.05 (for the gauge difference of the one-point
forms, whose error carries the quadrature's accuracy as a bound, chi^2 / n - expected only), beyond 4 <= expected + 3
sqrt(expected) + 2.  About 7 minutes (the reductions 2, the assembly of d4 4).
"""
import importlib.util
import json
import lzma
import math
import os
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the reduced units of the instanton ledger: the new leaf tables on known answers, the one-point integrals of "
         "the parts rebuilt, the plans and reductions consistent and reproduced by the repository's tools, every "
         "replaced unit taken from its reduced form and never from its registers, and the reduced forms against the "
         "stored units within their stated bounds")
QUICK = False
RADIAL = os.path.join(C.ROOT, "integrators", "radial")
TOOLS = os.path.join(C.ROOT, "instanton", "tools")
LEDGER = os.path.join(C.ROOT, "instanton", "ledger")
DATA = os.path.join(C.ROOT, "instanton", "data")
Q = 24
# (a): T0 R x^2, T1 R 1, T2 R y (weight r, one dot), T3 R G0r, T4 G0r G, T5 G0r G with two dots, T6 R Phi, T7 R Phi
# with two dots; D0 int R G0r, D1 int R Phi, D2 int G0r, D3 int Phi
TEST_PLAN = ["T 0 0 x2 - R 0 0 -", "T 1 0 1 - R 0 0 -", "T 2 0 r - R 0 1 -", "T 3 1 G0r - R 0 0 -",
             "T 4 1 G0r - G 0 0 -", "T 5 1 G0r - G 0 2 -", "T 6 1 Phi - R 0 0 -", "T 7 1 Phi - R 0 2 -",
             "D 0 T3 -", "D 1 T6 -", "D 2 G0r -", "D 3 Phi -"]


def load_py(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def leafbuild(tab, tmp, plan, name):
    out, det = os.path.join(tmp, name + ".bin"), os.path.join(tmp, name + "-det.txt")
    st, so, se = C.run([os.path.join(RADIAL, "bin", "rebar-integrate.radial"), "--tab", tab, "--plan", plan,
                        "--q", str(Q), "--threads", C.THREADS, "--out", out, "--det", det])
    if st:
        print("leafbuild failed: %s" % se[-1500:])
        return None, None
    return out, det


def read_det(path):
    out = {}
    op = lzma.open if path.endswith(".xz") else open
    with op(path, "rt") as fh:
        for line in fh:
            p = line.split()
            if p and not p[0].startswith("#"):
                out[int(p[0])] = (p[1], p[2])
    return out


def panels(LC, edges, n):
    x, w = LC.gauss(n)
    for a, b in zip(edges[:-1], edges[1:]):
        for xi, wi in zip(x, w):
            yield a + (b - a) * xi, (b - a) * wi


def yuk(s):
    return math.exp(-s) / (4 * math.pi * s)


def r_yukawa(LC, r):
    """4 pi int rho^2 G0^3 [A - w(r)] d rho, A the exact shell average of the Yukawa weight"""
    tot = 0.0
    for rho, wr in panels(LC, sorted(set([0, 1e-3, 0.01, 0.05, 0.25, 1, 2.5, 5, 10, 20, r])), 32):
        if rho <= 0:
            continue
        A = (math.exp(-abs(r - rho)) - math.exp(-(r + rho))) / (8 * math.pi * r * rho)
        g3 = math.exp(-3 * rho) / (4 * math.pi * rho) ** 3
        tot += wr * 4 * math.pi * rho * rho * g3 * (A - yuk(r))
    return tot


def brute_l2(LC, r, a, b, n=48):
    """int d^3y G0(|x - y|) w(|y|) (y_hat . a)(y_hat . b), x = r z_hat, product rule in (r', cos theta, phi)"""
    tot = 0.0
    xs, ws = LC.gauss(n)
    for rp, wr in panels(LC, sorted(set([0, 0.25, 1, 2.5, 5, 10, 20, 40, r, max(r - 0.5, 0), r + 0.5])), n):
        if rp <= 0:
            continue
        for ct, wc in panels(LC, [-1, 0.5, 0.9, 0.99, 1], n):
            st = math.sqrt(max(0.0, 1 - ct * ct))
            d = math.sqrt(max(1e-300, r * r + rp * rp - 2 * r * rp * ct))
            base = wr * wc * rp * rp * yuk(d) * yuk(rp)
            for xp, wp in zip(xs, ws):
                ph = 2 * math.pi * xp
                y = (st * math.cos(ph), st * math.sin(ph), ct)
                tot += base * 2 * math.pi * wp * (y[0] * a[0] + y[1] * a[1] + y[2] * a[2]) * (
                    y[0] * b[0] + y[1] * b[1] + y[2] * b[2])
    return tot


def part_a(LC, tab, tmp):
    plan = os.path.join(tmp, "test-plan.txt")
    with open(plan, "w") as fh:
        fh.write("\n".join(TEST_PLAN) + "\n")
    leaf, det = leafbuild(tab, tmp, plan, "test")
    if leaf is None:
        return False, "leafbuild failed on the test plan"
    L = LC.Leaf(leaf)
    ok, worst = True, {}
    x2 = 1 / (144 * math.pi ** 2)
    worst["Rx2"] = max(abs(L.eval(0, r)[g] / x2 - 1) for r in (0.5, 2, 7, 13.9, 20) for g in (0, 1))
    worst["R1Ry"] = max(abs(L.eval(k, r)[g]) for k in (1, 2) for r in (0.5, 2, 7, 20) for g in (0, 1))
    yk = {r: abs(L.eval(3, r)[0] / r_yukawa(LC, r) - 1) for r in (0.3, 1, 3, 8, 15)}
    worst["yukawa"] = max(v for r, v in yk.items() if r >= 1)
    D = {k: float(v[0]) for k, v in read_det(det).items()}
    worst["intRPhi"] = abs(D[1] / D[3])
    l2 = []
    for r, a, b in ((1.0, (1, 0, 0), (1, 0, 0)), (1.0, (0.6, 0, 0.8), (0, 0.6, 0.8)),
                    (2.5, (0.36, 0.48, 0.8), (0.6, 0, 0.8)), (2.5, (0, 0, 1), (0, 0, 1))):
        T0, T2 = L.eval(4, r)[0], L.eval(5, r)[0]
        A, B = (T0 - T2) / 2, (3 * T2 - T0) / 2
        pred = A * sum(p * q for p, q in zip(a, b)) + B * a[2] * b[2]
        bf = brute_l2(LC, r, a, b)
        l2.append(abs(pred / bf - 1))
    worst["l2"] = max(l2)
    print("(a) R x^2 against 1/(144 pi^2): %.1e; R 1, R y: %.1e; R(Yukawa) against the 1-D quadrature: %.1e (r >= 1), "
          "%.1e (r = 0.3); int R Phi / int Phi %.1e; l = 2 against the brute force: %.1e" % (
              worst["Rx2"], worst["R1Ry"], worst["yukawa"], yk[0.3], worst["intRPhi"], worst["l2"]))
    ok = (worst["Rx2"] <= 1e-10 and worst["R1Ry"] <= 1e-14 and worst["yukawa"] <= 1e-6 and yk[0.3] <= 1e-5
          and worst["intRPhi"] <= 1e-9 and worst["l2"] <= 5e-5)
    return ok, "the tables on known answers %s" % ("PASS" if ok else "FAIL")


def kinds_of(p):
    """the new kinds a plan line T has: weight r, lines HL, HLT, R, Y, two dots"""
    w = p[3].split("*")
    lines = p[5].split(",")
    out = set()
    if "r" in w:
        out.add("r")
    for k in ("HL", "HLT", "R"):
        if k in lines:
            out.add(k)
    if any(x.startswith("Y") for x in lines):
        out.add("Y")
    if p[7] == "2":
        out.add("nd2")
    return out


def part_b(IL, tab, tmp):
    ok, notes = True, []
    for part in ("w1-h025", "w1s-h025"):
        P = IL.load_orders(LEDGER)["parts"][part]
        src = os.path.join(IL.part_dir(LEDGER, part), P["inputs"]["plan"]["file"])
        plan = os.path.join(tmp, "%s-plan.txt" % part)
        with lzma.open(src, "rt") as fi, open(plan, "w") as fo:
            fo.write(fi.read())
        pick, seen = [], set()
        for line in open(plan):
            p = line.split()
            if p and p[0] == "T":
                new = kinds_of(p) - seen
                if new:
                    pick.append(p[1])
                    seen |= new
        sub = os.path.join(tmp, "%s-sub.txt" % part)
        st, so, se = C.run([sys.executable, "-I", "-B", os.path.join(RADIAL, "tools", "subplan.py"), plan,
                            ",".join(pick), sub, "--dets", "40"])
        if st:
            return False, ["subplan.py failed: %s" % se[-500:]]
        leaf, det = leafbuild(tab, tmp, sub, part)
        if leaf is None:
            return False, ["leafbuild failed on %s" % part]
        mine = read_det(det)
        ref = read_det(os.path.join(IL.part_dir(LEDGER, part), P["onept"]["h025"]["file"]))
        same = sum(1 for i, v in mine.items() if ref.get(i) == v)
        print("(b) %s: tables %s (kinds %s) and descendants: %d one-point integrals, %d bitwise as the part's" % (
            part, ",".join(pick), ",".join(sorted(seen)), len(mine), same))
        ok = ok and len(mine) > 0 and same == len(mine)
        notes.append("%s %d/%d" % (part, same, len(mine)))
    return ok, notes


def part_c(IL):
    ok, notes = True, []
    orders = IL.load_orders(LEDGER)
    targets = {}
    for t in ("d3", "d4"):
        targets[t] = {u[0] for u in IL.read_units(LEDGER, t, orders["parts"][t]["files"])}
    for part, P in orders["parts"].items():
        if P["kind"] != "w1":
            continue
        d = IL.part_dir(LEDGER, part)
        tabs, ones = set(), set()
        with lzma.open(os.path.join(d, P["inputs"]["plan"]["file"]), "rt") as fh:
            for line in fh:
                p = line.split()
                if p and p[0] == "T":
                    tabs.add(int(p[1]))
                elif p and p[0] == "D":
                    ones.add(int(p[1]))
        with lzma.open(os.path.join(d, P["inputs"]["recipe"]["file"]), "rt") as fh:
            rec = [l for l in fh if l.strip() and not l.startswith("#")]
        nt = len(tabs)
        bad = 0 if tabs == set(range(nt)) else 1
        comb = set(range(nt, nt + len(rec)))
        for r in rec:
            bad += sum(1 for x in r.split("=", 1)[1].split() if x.startswith("T") and int(x[1:]) not in tabs)
        units = IL.read_units(LEDGER, part, P["files"])
        listed = {u[0] for u in units}
        for u in units:
            for x in u[4].split("|")[1].replace(";", "*").split("*"):
                if x.startswith("T") and int(x[1:]) not in tabs and int(x[1:]) not in comb:
                    bad += 1
        det = read_det(os.path.join(d, P["onept"][P["assembly"]["table"]]["file"]))
        nred = 0
        with lzma.open(os.path.join(d, P["inputs"]["reduction"]["file"]), "rt") as fh:
            for line in fh:
                p = line.split()
                if not p or p[0].startswith("#"):
                    continue
                nred += 1
                bad += p[0] not in targets or int(p[1]) not in targets[p[0]]
                for f in p[3:]:
                    bad += (f[0] == "Q" and (int(f[1:]) not in ones or int(f[1:]) not in det)) or \
                        (f[0] == "S" and int(f[1:]) not in listed)
        print("(c) %s: %d tables, %d combined, %d one-point lines (%d in onept-%s), %d cores, %d terms of reduced "
              "units: %d unresolved" % (part, nt, len(rec), len(ones), len(det), P["assembly"]["table"], len(units),
                                        nred, bad))
        ok = ok and bad == 0
        notes.append("%s %d" % (part, bad))
    return ok, notes


def lines_of(path):
    op = lzma.open if path.endswith(".xz") else open
    with op(path, "rt") as fh:
        return [l for l in fh if l.strip() and not l.startswith("#")]


def part_d(IL, tmp):
    orders = IL.load_orders(LEDGER)
    plan = os.path.join(LEDGER, "d4", orders["parts"]["d4"]["inputs"]["plan"]["file"])
    py = [sys.executable, "-I", "-B"]
    # the units of d3 and d4 with their keys: all, and those of the first reduction
    allu = os.path.join(tmp, "units-all.txt")
    with open(allu, "w") as fh:
        for t in ("d3", "d4"):
            for u in IL.read_units(LEDGER, t, orders["parts"][t]["files"]):
                fh.write("%s %d %s\n" % (t, u[0], u[4]))
    first = {(p.split()[0], int(p.split()[1])) for p in lines_of(os.path.join(
        IL.part_dir(LEDGER, "w1"), orders["parts"]["w1"]["inputs"]["reduction"]["file"]))}
    u1 = os.path.join(tmp, "units-w1.txt")
    with open(u1, "w") as fh:
        for line in open(allu):
            p = line.split()
            if (p[0], int(p[1])) in first:
                fh.write(line)
    steps = [[os.path.join(TOOLS, "w1-reduce.py"), u1, plan, os.path.join(tmp, "r1"), "--rules", "1"],
             [os.path.join(TOOLS, "w1-plan.py"), plan, os.path.join(tmp, "r1"), os.path.join(tmp, "p1"), "--all-new",
              "--core-ids", "6000000"],
             [os.path.join(TOOLS, "w1-reduce.py"), allu, plan, os.path.join(tmp, "r2")],
             [os.path.join(TOOLS, "w1-supplement.py"), os.path.join(tmp, "r2"), os.path.join(tmp, "r1", "decomp.txt"),
              os.path.join(tmp, "r1", "keys.txt"), os.path.join(tmp, "s2")],
             [os.path.join(TOOLS, "w1-plan.py"), plan, os.path.join(tmp, "s2"), os.path.join(tmp, "p2"), "--core-ids",
              "6100000"]]
    for s in steps:
        t0 = time.time()
        st, so, se = C.run(py + s)
        if st:
            return False, ["%s failed: %s" % (os.path.basename(s[0]), se[-800:])]
        print("(d) %s: %.0f s" % (os.path.basename(s[0]), time.time() - t0))
    ok, notes = True, []
    for part, out, base in (("w1", "p1", 6000000), ("w1s", "p2", 6100000)):
        P = orders["parts"][part]
        d = IL.part_dir(LEDGER, part)
        same = {"plan": lines_of(os.path.join(tmp, out, "plan.txt")) ==
                lines_of(os.path.join(d, P["inputs"]["plan"]["file"])),
                "recipe": lines_of(os.path.join(tmp, out, "recipe.txt")) ==
                lines_of(os.path.join(d, P["inputs"]["recipe"]["file"])),
                "reduction": lines_of(os.path.join(tmp, out, "decomp.txt")) ==
                lines_of(os.path.join(d, P["inputs"]["reduction"]["file"]))}
        keys = {base + int(l.split()[0]): l.split()[1] for l in lines_of(os.path.join(tmp, out, "keys.txt"))}
        same["cores"] = keys == {u[0]: u[4] for u in IL.read_units(LEDGER, part, P["files"])}
        print("(d) %s: %s" % (part, ", ".join("%s %s" % (k, "identical" if v else "DIFFERENT")
                                              for k, v in same.items())))
        ok = ok and all(same.values())
        notes.append("%s %s" % (part, "identical" if all(same.values()) else "DIFFERENT"))
    return ok, notes


def part_e(IL, LA):
    ok, notes = True, []
    real = IL.Stats.regs
    for part, paper in (("d3", "d3-leaf-d3.json"), ("d4", "d4-d3.json")):
        pt = LA.Part(LEDGER, part)
        names = pt.P["assembly"].get("replace", [])
        if not pt.sources:
            return False, ["part %s has no reduced units" % part]
        # the first part of the replace list that holds a unit is its source
        first = {}
        for name in names:
            r = LA.W1.Reduced(LEDGER, name)
            for u in r.units(part):
                first.setdefault(u, name)
        src_ok = all(pt.sources[u].part == first[u] for u in pt.sources) and set(pt.sources) == set(first)
        banned = {pt.pos[u] for u in pt.sources}
        reads = [0]

        def guarded(self, pos, _real=real, _banned=banned, _reads=reads):
            if self is pt.stats and pos in _banned:
                _reads[0] += 1
                raise RuntimeError("the registers of a replaced unit were read")
            return _real(self, pos)
        IL.Stats.regs = guarded
        try:
            if part == "d3":
                out = LA.assemble_d3(pt, with_registers=False)[0]
            else:
                out = LA.assemble_d4(pt)[0]
            err = None
        except RuntimeError as e:
            out, err = None, str(e)
        finally:
            IL.Stats.regs = real
        if out is None:
            print("(e) %s: %s" % (part, err))
            return False, ["%s: %s" % (part, err)]
        est = pt.estimates(list(pt.sources))
        from_src = sum(1 for u, e in est.items() if e.get("source") == pt.sources[u].part)
        with open(os.path.join(DATA, paper)) as fh:
            ref = json.load(fh)
        ref.get("d3asm", {}).pop("registers_only", None)       # d3 from the registers alone: not this assembly
        dev = LA.compare(json.loads(json.dumps(out)), ref)
        w = max([d for d, n in dev.values()] or [0.0])
        print("(e) %s: %d replaced units (%s), %d from their source, none of their registers read; the assembly "
              "against %s: largest relative deviation %.2g; the first part of the replace list the source: %s" % (
                  part, len(pt.sources), ", ".join(names), from_src, paper, w, "yes" if src_ok else "NO"))
        ok = ok and src_ok and from_src == len(pt.sources) and w <= 1e-12 and reads[0] == 0
        notes.append("%s %d" % (part, len(pt.sources)))
    return ok, notes


def part_f(W1):
    ok, notes = True, []
    for part in ("w1-h025", "w1s-h025"):
        groups, worst, small = W1.compare_stored(LEDGER, part)
        for k, g in groups.items():
            n = g["n"]
            if n < 20:
                print("(f) %s %-16s n %4d (below 20: not tested) chi^2/n %.3f" % (part, k, n, g["chi2_n"]))
                continue
            good = (abs(g["mean"]) <= 5 / math.sqrt(n) and
                    (g["chi2_n"] - g["expected_chi2_n"] if k.endswith("dd-gd") and "onept" in k else
                     abs(g["chi2_n"] - g["expected_chi2_n"])) <= 5 * math.sqrt(2.0 / n) + 0.05 and
                    g["beyond4"] <= g["expected_beyond4"] + 3 * math.sqrt(g["expected_beyond4"]) + 2)
            print("(f) %s %-16s n %5d mean %+.3f chi^2/n %.3f (expected %.3f) beyond 3 %3d (%.1f) beyond 4 %2d (%.2f): "
                  "%s" % (part, k, n, g["mean"], g["chi2_n"], g["expected_chi2_n"], g["beyond3"],
                          g["expected_beyond3"], g["beyond4"], g["expected_beyond4"], "PASS" if good else "FAIL"))
            ok = ok and good
        notes.append(part)
    return ok, notes


def main():
    t0 = time.time()
    for d, goal in ((C.TROPICAL, ["table"]), (RADIAL, [])):
        st, so, se = C.run(["make", "-s", "-C", d] + goal)
        if st:
            C.verdict("L29", False, "cannot build %s: %s" % (C.rel(d), se[-1500:]))
    tab = os.path.join(C.TROPICAL, "build", "s3-h025.bin")
    LC = load_py("lfcombine", os.path.join(RADIAL, "tools", "lfcombine.py"))
    sys.path.insert(0, TOOLS)
    sys.path.insert(0, os.path.join(C.ROOT, "instanton", "higher"))
    sys.path.insert(0, os.path.join(C.ROOT, "instanton"))
    import instanton_ledger as IL  # noqa: E402
    import ledger_w1 as W1  # noqa: E402
    LA = load_py("ledger_assemble", os.path.join(TOOLS, "ledger-assemble.py"))
    res = {}
    with tempfile.TemporaryDirectory(prefix="L29-") as tmp:
        res["a"] = part_a(LC, tab, tmp)
        res["b"] = part_b(IL, tab, tmp)
        res["c"] = part_c(IL)
        res["d"] = part_d(IL, tmp)
    res["e"] = part_e(IL, LA)
    res["f"] = part_f(W1)
    ok = all(v[0] for v in res.values())
    C.verdict("L29", ok, "the R and l = 2 tables on known answers; one-point integrals rebuilt bitwise (%s); plans "
              "consistent (%s); reductions reproduced (%s); replaced units from their reduced forms only (%s); the "
              "comparison with the stored units within its stated bounds; %s; %.0f s" % (
                  ", ".join(res["b"][1]), ", ".join(res["c"][1]), ", ".join(res["d"][1]), ", ".join(res["e"][1]),
                  ", ".join("(%s) %s" % (k, "PASS" if v[0] else "FAIL") for k, v in sorted(res.items())),
                  time.time() - t0))


if __name__ == "__main__":
    main()

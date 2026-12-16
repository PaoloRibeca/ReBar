#!/usr/bin/env python3
# L31_cured.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L31: the integrals with a sunset R sampled again with the cured surrogate of the R lines (integrators/mpf,
# --rsurr 2) into the instanton ledger's cured parts: the parts as the ledger's rules and the run's plan have them,
# every integral with a sunset on which d3 and d4 depend among them, the cured estimates of the integrals with exact
# values against those values within bounds stated beforehand, those of the others against their stored estimates
# within what estimates of infinite variance allow, d3 and d4 taking the cured keys from the cured parts alone, and
# the tails of the weights as recorded.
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
"""L31 -- the integrals with a sunset sampled with the cured surrogate.

Claim (the sampled integrals and the list of the checks; instanton/ledger/README.md,
'Cured parts'; integrators/mpf/README.md, 'The surrogate of the sunset'): the MPFs with a sunset R on which d3 and d4
depend are sampled with a surrogate of the R lines that keeps the variance of their weights finite (tail index 3),
in the ledger's parts of kind cured (d4-rsurr2, d3-rsurr2, w1-rsurr2, w1s-rsurr2), in 16 replicas or more each; the
ones that have exact values (integrators/waves, the parts' inputs exact) agree with them; d3 and d4 take the others
from these samples alone, never pooled with the registers of their own parts, which the ledger keeps; and those
registers, of infinite variance, agree with the cured estimates as far as such estimates can.

Inputs: instanton/ledger (orders.json; the parts d3, d4, w1, w1s and their cured parts: units, registers, inputs
exact and supersedes; the d4 inputs for the gradient), instanton/data/d4-d3.json, d3-leaf-d3.json (the assembly as the
paper reads it, with its record 'cured'), data/cured-tails.txt; instanton/tools (instanton_ledger.py, ledger_exact.py,
ledger_cured.py, ledger_w1.py, ledger-assemble.py, radial-tests.py's D4Gradient); the archive of the runs (outside git:
$REBAR_INSTANTON_ARCHIVE, or ../instanton-ledger-archive next to the repository) for (f).
What runs:
  (a) the parts: every source part names its cured part (assembly.cured), which is of kind cured, of that part, on its
      kernel table and leaf bundle (and leaf file), with the cured sampler string; its contributions complete, of
      the package rbar-d4sunset-gpu-2026-11-21, covering its list, with at least 16 replicas; its supersedes the
      roles of its keys, consistent with the source part (ledger_cured.Cured: every key a unit of it with the same
      key, validate exactly the keys with exact values, replace the others, none with a reduced form or vanishing by
      symmetry); the numbers of each role as the part's assembly records them;
  (b) the coverage: every key with an R line that d3 or d4 take from registers (their units that no reduction, exact
      value or symmetry replaces, and the cores of their reduced units) is replaced, but those on which neither
      depends (a zero gradient of d4, the d4_core of the assembly, and no coefficient in d3);
  (c) the validation: the cured estimates of the keys with exact values against them, per gauge, z = (I_cured -
      I_exact) / sqrt(C_cured + err_exact^2), recomputed from the registers and equal to the assemblies' records;
  (d) the replaced keys' cured estimates against their stored ones, z = (I_cured - I_stored) / sqrt(C_cured +
      C_stored), per gauge;
  (e) either-or: every replaced key of d3 and d4 (and core) estimated from its cured registers alone, its stored
      estimate kept beside; and with the registers of every replaced key in its source part and the cured registers
      of every validated key a thousand times off (S x 1e3, M x 1e6), the assemblies of d3 and d4 as published;
  (f) data/cured-tails.txt: its keys those of the cured parts, the SHA-256 of the state files it was computed from
      those of the parts' archived runs (orders.json); with the archive, its shares of the largest weight recomputed
      from the archived state files.
PASS (the bounds of (c) and (d) were set before the run's results were seen): (a), (b), (e), (f) as stated; (c) per
gauge over all the validated keys chi^2/n within [0.70, 1.80] (Student's t with 15 degrees of freedom gives 1.15
+- 0.13 for 200 pulls, the 99.9% interval [0.72, 1.58]; the upper bound allows the heavier fluctuations of errors
estimated from replicas whose fourth moment is infinite), no |z| beyond 6, and the mean pull signed by the exact
value within 0.30 of zero (four standard errors): no bias of the cure; (d) per gauge over the replaced keys the
robust scale of the pulls (1.4826 x the median |z|) within [0.5, 1.6], at most 8% of them beyond 3, and the mean
pull signed by the cured value at least -0.30: the stored errors, from replicas of an infinite variance, are lower
bounds and the stored estimates tend to be low in magnitude, so that only agreement in the bulk, few outliers and no
deficit of the cured estimates in magnitude can be demanded.  Without the archive, (f)'s recomputation is skipped:
SKIP.
"""
import json
import math
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the integrals with a sunset sampled with the cured surrogate: the ledger's cured parts as stated, every "
         "integral with a sunset on which d3 and d4 depend among them, the cured estimates against the exact values "
         "and against the stored estimates within the stated bounds, d3 and d4 taking them from the cured parts alone")
QUICK = False
INST = os.path.join(C.ROOT, "instanton")
TOOLS = os.path.join(INST, "tools")
DATA = os.path.join(INST, "data")
LEDGER = os.path.join(INST, "ledger")
TAILS = os.path.join(DATA, "cured-tails.txt")
SOURCES = ("d4", "d3", "w1", "w1s")
PACKAGE = "rbar-d4sunset-gpu-2026-11-21"
CURED_SAMPLER = "mode A mu 0.4 soft 0.5 adapt 3 lamcap 1, subG0: subnu artv 0 mart 1, R: rsurr 2"
MINREPS = 16
VAL = dict(chi2_lo=0.70, chi2_hi=1.80, zmax=6.0, mean=0.30)
STO = dict(scale_lo=0.5, scale_hi=1.6, beyond3=0.08, mean=-0.30)
GAUGES = ("dd", "gd")


def stats(z, sign):
    n = len(z)
    a = sorted(abs(t) for t in z)
    med = (a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])) if n else 0.0
    return dict(n=n, chi2_n=sum(t * t for t in z) / n if n else 0.0, max_z=a[-1] if n else 0.0,
                mean_signed=sum(t * s for t, s in zip(z, sign)) / n if n else 0.0, robust_scale=1.4826 * med,
                beyond3=sum(1 for t in a if t > 3))


def strip(x):
    """an assembly's output without its records of the comparisons (the cured and exact keys' samples) and notes"""
    x = json.loads(json.dumps(x))
    for d in (x, x.get("d3asm", {})):
        for k in ("cured", "exact", "registers_only", "notes"):
            d.pop(k, None)
    return x


def main():
    t0 = time.time()
    sys.path.insert(0, TOOLS)
    sys.path.insert(0, os.path.join(INST, "higher"))
    sys.path.insert(0, INST)
    import instanton_ledger as IL  # noqa: E402
    import ledger_exact as EX  # noqa: E402
    import ledger_cured as CU  # noqa: E402
    import ledger_w1 as W1  # noqa: E402
    LA = C.load("ledger_assemble", os.path.join(TOOLS, "ledger-assemble.py"))
    state = {"ok": True, "n": 0, "skip": None}

    def test(good, text):
        state["ok"] = state["ok"] and bool(good)
        state["n"] += 1
        print("  %s %s" % ("ok  " if good else "FAIL", text))
        sys.stdout.flush()
    orders = IL.load_orders(LEDGER)
    parts = orders["parts"]
    # --------------------------------------------------------------------------------------------- (a) the parts
    cured, units, keyof = {}, {}, {}
    for s in SOURCES:
        P = parts.get(s)
        names = P.get("assembly", {}).get("cured", []) if P else []
        name = "%s-rsurr2" % s
        Q = parts.get(name)
        if not P or names != [name] or not Q:
            test(False, "(a) part %s: assembly.cured %s, the cured part %s %s" % (s, names, name,
                                                                               "present" if Q else "absent"))
            continue
        units[s] = IL.read_units(LEDGER, s, P["files"])
        keyof[s] = {u[0]: u[4] for u in units[s]}
        try:
            cu = CU.Cured(LEDGER, s, P, units[s], minreps=MINREPS)
        except IL.LedgerError as e:
            test(False, "(a) %s: %s" % (name, e))
            continue
        cured[s] = cu
        cs = Q["contributions"]
        wrong = [what for what, ok in (
            ("kind", Q["kind"] == "cured"), ("of", Q["assembly"].get("of") == s),
            ("sampler", Q["sampler"] == CURED_SAMPLER),
            ("kernel table", Q["kernel"]["sha256"] == P["kernel"]["sha256"]),
            ("bundle", Q["bundle"]["sha256"] == P["bundle"]["sha256"]),
            ("leaf file", Q["bundle"].get("leaf", {}).get("sha256") == P["bundle"].get("leaf", {}).get("sha256")),
            ("contributions", bool(cs) and all(c["complete"] and c["reps"] >= MINREPS and c["coverage"] == "all" and
                                               (c.get("package") or {}).get("name") == PACKAGE and not c["forced"]
                                               for c in cs)),
            ("replaced", Q["assembly"].get("replace") == len(cu.replace)),
            ("validated", Q["assembly"].get("validate", 0) == len(cu.validate))) if not ok]
        test(not wrong,
             "(a) %s: kind %s of %s, the kernel table and bundle of %s, sampler %r; %d contribution(s) of %s, "
             "complete, %s replicas, the whole list; %d keys replaced and %d validated, as its assembly records and as "
             "%s's exact values say%s" % (name, Q["kind"], Q["assembly"].get("of"), s, Q["sampler"][-12:], len(cs),
                                          PACKAGE, "/".join(str(c["reps"]) for c in cs), len(cu.replace),
                                          len(cu.validate), s,
                                          "; NOT AS STATED: %s" % ", ".join(wrong) if wrong else ""))
    if len(cured) != len(SOURCES):
        C.verdict("L31", False, "the cured parts are not all in the ledger")
    # --------------------------------------------------------------------------------------------- (b) coverage
    t1 = time.time()
    RT = C.load("radial_tests", os.path.join(TOOLS, "radial-tests.py"))
    G = RT.D4Gradient(LEDGER)
    pt4, pt3 = LA.Part(LEDGER, "d4"), LA.Part(LEDGER, "d3")
    kgrad = {}
    for pt in (pt4, pt3):
        for uid, r in pt.sources.items():
            g = G.unit.get(uid) if pt.part == "d4" else None
            for k, a in r.forms[(pt.part, uid)][1].items():
                x = kgrad.setdefault((r.part, k), [False, False])
                if pt.part == "d4" and g is not None:
                    x[0] = x[0] or any(gj * a[j // LA.K] != 0 for j, gj in enumerate(g))
                if pt.part == "d3" and any(a):
                    x[1] = True
    need, free = [], []
    for pt in (pt4, pt3):
        s = pt.part
        for u in pt.units:
            i = u[0]
            if i in pt.sources or i in pt.exact or (pt.zero and W1.vanishes(u[4])) or not W1.has_r(u[4]):
                continue
            dep = any(G.unit.get(i, [0.0])) if s == "d4" else True
            (need if dep else free).append((s, i))
    exs, reds = {}, {}
    for (p, k), (d4dep, d3dep) in kgrad.items():
        if p not in reds:
            reds[p] = next(r for x in (pt4, pt3) for r in x.sources.values() if r.part == p)
            exs[p] = EX.of_part(LEDGER, p, parts[p])
        r, ex = reds[p], exs[p]
        key = r.ktext[k]
        if k in ex or k in r.zeroed or not W1.has_r(key):
            continue
        (need if (d4dep or d3dep) else free).append((p, k))
    missing = [(s, i) for s, i in need if s not in cured or i not in cured[s].replace]
    extra = [(s, i) for s in cured for i in cured[s].replace if (s, i) not in set(need)]
    test(not missing and not extra,
         "(b) the keys with an R line that d3 and d4 take from registers and on which they depend: %d, every one "
         "replaced (%d missing, %d replaced keys not among them); %d others on which neither depends (%.0f s)" % (
             len(need), len(missing), len(extra), len(free), time.time() - t1))
    if missing or extra:
        print("    missing e.g. %s; extra e.g. %s" % (missing[:5], extra[:5]))
    # ------------------------------------------------------------------------------------------- (c) validation
    val = {g: ([], []) for g in GAUGES}
    per, mine = {}, {}
    for s, cu in cured.items():
        ex = EX.of_part(LEDGER, s, parts[s], units[s])
        for i, c in cu.validate.items():
            x = ex[i]
            for g, gn in enumerate(GAUGES):
                z = (c["I"][g] - x["I"][g]) / math.sqrt(c["C"][g][g] + x["err"][g] ** 2)
                val[gn][0].append(z)
                val[gn][1].append(1.0 if x["I"][g] >= 0 else -1.0)
                per.setdefault((s, gn), []).append(z)
                mine.setdefault("%s:%d" % (s, i), []).append(z)
    vs = {gn: stats(*val[gn]) for gn in GAUGES}
    good = all(VAL["chi2_lo"] <= vs[g]["chi2_n"] <= VAL["chi2_hi"] and vs[g]["max_z"] <= VAL["zmax"] and
               abs(vs[g]["mean_signed"]) <= VAL["mean"] for g in GAUGES)
    test(good, "(c) the %d keys with exact values, their cured estimates against them: %s (bounds: chi^2/n in "
         "[%.2f, %.2f], |z| <= %.0f, |mean signed| <= %.2f); per part %s" % (
             vs["dd"]["n"], "; ".join("%s chi^2/n %.3f, largest |z| %.2f, mean signed %+.3f" % (
                 g, vs[g]["chi2_n"], vs[g]["max_z"], vs[g]["mean_signed"]) for g in GAUGES), VAL["chi2_lo"],
             VAL["chi2_hi"], VAL["zmax"], VAL["mean"], ", ".join("%s %s n %d chi^2/n %.2f" % (
                 s, g, len(z), sum(t * t for t in z) / len(z)) for (s, g), z in sorted(per.items()) if z)))
    with open(os.path.join(DATA, "d4-d3.json")) as fh:
        d4 = json.load(fh)
    with open(os.path.join(DATA, "d3-leaf-d3.json")) as fh:
        d3 = json.load(fh)
    r4, r3 = d4.get("cured"), d3.get("d3asm", {}).get("cured")
    theirs = {}
    for r in (r4, r3):
        theirs.update((r or {}).get("validation", {}).get("pulls", {}))
    worst = max([abs(a - b) for k, z in mine.items() for a, b in zip(z, theirs.get(k, [float("inf")] * 2))] or
                [float("inf")])
    test(set(theirs) == set(mine) and worst <= 1e-12, "(c) the assemblies' records (d4-d3.json, d3-leaf-d3.json: "
         "cured.validation) hold the same pulls of the same %d keys (largest difference %.1e)" % (len(mine), worst))
    # ------------------------------------------------------------------------------------- (d) against stored
    sto = {g: ([], []) for g in GAUGES}
    for s, cu in cured.items():
        P = parts[s]
        st = IL.Stats.read(LEDGER, s, P["files"], len(units[s]))
        pos = {u[0]: k for k, u in enumerate(units[s])}
        for i, c in cu.replace.items():
            regs = st.regs(pos[i])
            if not regs:
                continue
            e = IL.estimate(regs)
            for g, gn in enumerate(GAUGES):
                v = c["C"][g][g] + e["C"][g][g]
                if v > 0:
                    sto[gn][0].append((c["I"][g] - e["I"][g]) / math.sqrt(v))
                    sto[gn][1].append(1.0 if c["I"][g] >= 0 else -1.0)
    ss = {gn: stats(*sto[gn]) for gn in GAUGES}
    good = all(STO["scale_lo"] <= ss[g]["robust_scale"] <= STO["scale_hi"] and
               ss[g]["beyond3"] <= STO["beyond3"] * ss[g]["n"] and ss[g]["mean_signed"] >= STO["mean"]
               for g in GAUGES)
    test(good, "(d) the %d replaced keys, their cured estimates against their stored ones: %s (bounds: robust scale "
         "in [%.1f, %.1f], at most %.0f%% beyond 3, mean signed >= %.2f)" % (
             ss["dd"]["n"], "; ".join("%s robust scale %.2f, chi^2/n %.2f, beyond 3 %d, largest |z| %.2f, mean signed "
                                      "%+.3f" % (g, ss[g]["robust_scale"], ss[g]["chi2_n"], ss[g]["beyond3"],
                                                 ss[g]["max_z"], ss[g]["mean_signed"]) for g in GAUGES),
             STO["scale_lo"], STO["scale_hi"], 100 * STO["beyond3"], STO["mean"]))
    # -------------------------------------------------------------------------------------------- (e) either-or
    t1 = time.time()
    good, nrep, ncore, seen = 0, 0, 0, set()
    for pt in (pt4, pt3):
        if not pt.cured:
            continue
        est = pt.estimates(list(pt.cured.replace))
        for i, c in pt.cured.replace.items():
            e = est.get(i)
            r = pt.stats.regs(pt.pos[i])
            nrep += 1
            good += (e is not None and e.get("cured") and e["I"] == c["I"] and e["C"] == c["C"] and
                     (e["stored"] is None if not r else e["stored"]["I"] == IL.estimate(r)["I"]))
        for r in {id(x): x for x in pt.sources.values()}.values():
            if r.cured:
                for k, c in r.cured.replace.items():
                    if (r.part, k) in seen:
                        continue
                    seen.add((r.part, k))
                    ncore += 1
                    good += r.keys[k].get("cured") is True and r.keys[k]["I"] == c["I"]
    real_regs, real_read = IL.Stats.regs, IL.Stats.read
    banned = set()
    for s, cu in cured.items():
        pos = {u[0]: k for k, u in enumerate(units[s])}
        banned |= {(s, pos[i]) for i in cu.replace}
        name = "%s-rsurr2" % s
        qpos = {u[0]: k for k, u in enumerate(IL.read_units(LEDGER, name, parts[name]["files"]))}
        banned |= {(name, qpos[i]) for i in cu.validate}

    def read(ledger, part, files, nunits, _real=real_read):
        st = _real(ledger, part, files, nunits)
        st.l31_part = part
        return st

    def spoiled(self, pos, _real=real_regs):
        out = _real(self, pos)
        if (getattr(self, "l31_part", None), pos) in banned:
            out = [(s, {k: (v * 1e3 if k.startswith("S_") else v * 1e6 if k.startswith("M_") or k.startswith("Q2_")
                            else v) for k, v in r.items()}) for s, r in out]
        return out
    devs = {}
    IL.Stats.read, IL.Stats.regs = staticmethod(read), spoiled
    try:
        for part, ref in (("d3", d3), ("d4", d4)):
            ps = LA.Part(LEDGER, part)
            out = LA.assemble_d3(ps, with_registers=False)[0] if part == "d3" else LA.assemble_d4(ps)[0]
            dev = LA.compare(strip(out), strip(ref))
            devs[part] = max([d for d, n in dev.values()] or [0.0])
    finally:
        IL.Stats.read, IL.Stats.regs = staticmethod(real_read), real_regs
    test(good == nrep + ncore and all(v <= 1e-12 for v in devs.values()) and len(devs) == 2,
         "(e) %d replaced units and %d replaced cores from their cured registers alone, their stored estimates kept "
         "beside (%d as stated); with the registers of the %d replaced keys in their source parts and the cured ones "
         "of the validated keys a thousand times off, the assemblies against those published: largest relative "
         "deviation %s (%.0f s)" % (nrep, ncore, good, len([b for b in banned if not b[0].endswith("-rsurr2")]),
                                    ", ".join("%s %.2g" % kv for kv in sorted(devs.items())), time.time() - t1))
    # -------------------------------------------------------------------------------------------- (f) the tails
    rows, heads = {}, []
    if os.path.exists(TAILS):
        with open(TAILS) as fh:
            for line in fh:
                p = line.split()
                if line.startswith("# ") and "sha256" in line and "prod/state.txt" in line:
                    heads.append(p)
                elif p and not p[0].startswith("#"):
                    rows[(p[0], int(p[1]))] = p
    want = {("%s-rsurr2" % s, i) for s, cu in cured.items() for i in list(cu.replace) + list(cu.validate)}
    recorded = {}
    for s in cured:
        for c in parts["%s-rsurr2" % s]["contributions"]:
            for j in c["jobs"]:
                recorded[j["files"].get("state.txt.xz")] = (s, c, j)
    shaok = bool(heads) and all(h[-1] in recorded for h in heads) and len(heads) == len(recorded)
    test(set(rows) == want and shaok, "(f) %s: %d keys, those of the cured parts (%s); computed from %d state files, "
         "their SHA-256 those of the archived runs: %s" % (C.rel(TAILS), len(rows), "the same" if set(rows) == want
                                                          else "DIFFERENT", len(heads), "yes" if shaok else "NO"))
    archive = IL.ARCHIVE
    nchk, worst = 0, 0.0
    jobs_all = [(s, c) for s in cured for c in parts["%s-rsurr2" % s]["contributions"]]
    if all(IL.archived_jobs(archive, "%s-rsurr2" % s, c) is not None for s, c in jobs_all):
        share = {}
        for s, c in jobs_all:
            name = "%s-rsurr2" % s
            for job in IL.archived_jobs(archive, name, c):
                with IL.openf(job.paths["state"]) as fh:
                    for line in fh:
                        q = line.split()
                        if len(q) == 21:
                            w2 = float(q[9]) + float(q[10])
                            share.setdefault((name, int(q[0])), []).append(float(q[18]) ** 2 / w2 if w2 > 0 else 0.0)
        for k, v in share.items():
            v.sort()
            n = len(v)
            med = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
            r = rows.get(k)
            nchk += 1
            if r is None:
                worst = float("inf")
                continue
            for a, b in ((v[-1], float(r[5])), (med, float(r[6]))):
                worst = max(worst, abs(a - b) / max(abs(b), 1e-300) if a != b else 0.0)
        test(nchk == len(want) and worst <= 1e-5, "(f) the shares of the largest weight recomputed from the archived "
             "state files of %d keys: largest relative difference %.1e (the file's 6 digits)" % (nchk, worst))
    else:
        state["skip"] = ("the archive of the cured parts' runs (%s, or $REBAR_INSTANTON_ARCHIVE) for (f)" %
                         C.rel(archive))
        print("  skip (f): the archived state files of the cured parts are not under %s" % archive)
    tv = [float(r[7]) for r in rows.values() if r[2] == "validate" and r[7] not in ("nan", "inf")]
    tr = [float(r[7]) for r in rows.values() if r[2] == "replace" and r[7] not in ("nan", "inf")]
    sh = sorted(float(r[5]) for r in rows.values())
    med = lambda x: sorted(x)[len(x) // 2] if x else float("nan")  # noqa: E731
    print("  note: tail index (binned Hill, k ~ 1000) median %.2f over the validated keys, %.2f over the replaced; the "
          "largest weight's share of a class's sum of w^2, median over the keys of their largest %.3f, largest %.3f "
          "(printed, not tested)" % (med(tv), med(tr), med(sh), sh[-1] if sh else float("nan")))
    C.verdict("L31", state["ok"], "the cured parts as stated, every integral with a sunset on which d3 and d4 depend "
              "among them; validation chi^2/n %.2f/%.2f (dd/gd, %d keys), against the stored robust scale %.2f/%.2f "
              "(%d keys); d3 and d4 from the cured registers alone; %d statements; %.0f s" % (
                  vs["dd"]["chi2_n"], vs["gd"]["chi2_n"], vs["dd"]["n"], ss["dd"]["robust_scale"],
                  ss["gd"]["robust_scale"], ss["dd"]["n"], state["n"], time.time() - t0), skip=state["skip"])


if __name__ == "__main__":
    main()

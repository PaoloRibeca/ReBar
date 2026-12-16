#!/usr/bin/env python3
# L24_mpf_sampler.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L24: the sampler of the multi-point factors of d3 and d4 (integrators/mpf) and the integrator of their radial
# integrals (integrators/radial): their sources are those of the packages that made the runs of the instanton
# ledger (token for token; in the public tree sixteen of them with rewritten comments), the sampler's emulated device reproduces the host
# reference sample by sample and the H200's own replicas, its estimates agree with the ledger's, and the radial
# integrator (leafbuild) rebuilds the ledger's one-point integrals.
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
"""L24 -- the sampler of the multi-point factors of d3 and d4, and the builder of their leaf tables.

Claim (the evaluation of d4 and the recomputation of d3 with leaf integration): the multi-point
factors (MPFs) of the instanton ledger (instanton/ledger/d3, d4) were sampled on H200 GPUs by the program of
integrators/mpf (d3prod-gpu in the packages, now rebar-integrate.mpf-gpu), whose device code (src/d3dev.h, compiled
by nvcc with --fmad=false and on the host as an emulated device) reproduces the host reference trop3p
(rebar-integrate.mpf-ref) sample by sample, and their leaf tables and one-point integrals were built on CPUs by
leafbuild, the program of integrators/radial (rebar-integrate.radial); the sources there are, token for token, those of
the packages that made the runs, but for integrators/radial/src/leafbuild.cpp, the program of the package that built
the tables of the reduced units (rbar-w1leaf2-cpu-2026-11-19) with the lines it adds laid out to the house
conventions: the same tokens, and the tables of the runs of d3 and d4 as before.  In the public tree the comments
of sixteen imported files (every source of integrators/mpf but tools/leafcheck.py, and src/leafbuild.cpp,
plans/leafplan-d3.txt, validation/node-ref-det.txt, validation/node-plan.txt, tools/lfcombine.py and tools/leafio.py
of integrators/radial) were rewritten after the import, and three of them have a few messages rewritten: apart from
those messages the code is the packages' token for token, and their lines of IMPORTED.sha256 are those of the public
files.  The sampler's option --rsurr (the
surrogate of the R lines; src/d3prod.cpp and src/trop3p.cpp are those of the package of the cured parts,
rbar-d4sunset-gpu-2026-11-21) is off by default, and off the programs reproduce those before it (bit for bit on
the machine that recorded them, to the round-off of the libm on another); with
--rsurr 2 the emulated device reproduces the host reference with the cured surrogate sample by sample, the option is
recorded, and the triangles with a sunset agree with their exact values.

Inputs: integrators/mpf (src, cuda, tools, IMPORTED.sha256), integrators/radial (src, tools, plans/leafplan-d3.txt,
validation, IMPORTED.sha256), integrators/tropical/include/rbar (Philox), instanton/tropical (the kernel table
build/s3-h025.bin), instanton/ledger (orders.json, the registers, lists and onept-h025.txt.xz of d3 and d4,
d4/inputs/leafplan-all.txt.xz), instanton/tools/instanton_ledger.py; for (d), the archive of the runs (outside git:
$REBAR_INSTANTON_ARCHIVE, or ../instanton-ledger-archive next to the repository).
What runs:
  (a) the SHA-256 of every imported file against the IMPORTED.sha256 of integrators/mpf and integrators/radial (the
      entries of the packages' own manifests, leafbuild.cpp's that of the file, and those of the sixteen files with
      rewritten comments those of the public files); make -C integrators/mpf cpu ref,
      make -C integrators/radial, and make -C instanton/tropical table for the kernel table of every run (SHA-256
      b6d86d4b...; check L13 rebuilds it from the instanton library), compared with it as L13 does (its fingerprint,
      within 1e-15 of each part's largest value per entry: another libm changes the last bits of some entries);
  (b) leafbuild: tables 0, 1, 2 of the global leaf plan at the Gauss order of the runs (q 24), cut out by the
      package's tools/subplan.py, and every one-point integral of d4 and of d3 that needs no other table (33 + 33),
      against the ledger's onept-h025 files (built on the cluster's CPU nodes); table 2 against the CPU package's
      reference (validation/node-ref.bin, its table 0, built on the author's workstation).  With REBAR_L24_FULL=1
      also the package's node check: validation/node-plan.txt (9 tables of levels 1-4, 40 one-point integrals)
      against node-ref.bin and node-ref-det.txt, and its 40 one-point integrals against the ledger;
  (c) d3prod on the emulated device with the tables of (b): one unit of every class of the d4 and d3 lists whose
      leaf tables are among 0, 1, 2 (REBAR_L24_FULL=1: up to four per class), with the start-up self-test of the
      runs (1024 samples of every class: per-sample weights and Hepp-sector hashes equal to trop3p's sample(),
      bitwise), the refcheck (2000 samples per unit against trop3p's host loop) and the package's leafcheck;
  (d) replica 0 of 6 units of d4 and 3 of d3 (subtracted products with 1 and 3 mixture components, H and HT
      self-loops, an R line, dot factors, the tables T0 and T2, 2 to 4 points), rerun on the emulated device
      with the production's seed and samples, against the H200's own state lines in the archive (the production
      runs: the contribution of each part with replicas from 0);
  (e) 7 units of d4 and 3 of d3 with light tails (the largest weight of the ledger's runs carries less than 1e-4
      of their sum of w^2, so that replica errors at 1e5 samples are reliable; the H, HT, Y and R lines, the
      (x_i - x_j)^2 and dot factors, the tables T1 and T2, 2 to 4 points), sampled afresh (seeds 90001 and 91001 +
      replica, independent of every run of the ledger; 16 replicas of 1e5 samples, REBAR_L24_FULL=1: 4e5) against
      the ledger's estimates, its runs pooled as the assembly pools them, both gauges (counted as two degrees of
      freedom, as in L17, although they coincide for some units).  (Units with heavy tails, such as the
      subtracted products, need far more samples per replica for honest errors: (d) covers them.)
  (f) the option --rsurr off (its default): every state line of the runs of (d) and (e) (REBAR_L24_FULL=1: of (d)
      only) against those of the programs before the option, integrators/mpf/validation/rsurr0-states.txt (recorded
      on the author's workstation with this check's REBAR_L24_RECORD=FILE and REBAR_L24_MPF=DIR, DIR the sources of
      integrators/mpf before the option): the seeds and counts, and the sums as (d) compares them (each compensated
      sum s + c, q4 and the largest |w|; the compensation terms c alone hold round-off, and another libm changes them
      by up to 9e2 of themselves);
  (g) --rsurr 2: the units of (c) again, the start-up self-test (1024 samples of every class, the cured surrogate)
      and the refcheck, the units with an R line among them counted;
  (h) --rsurr 2: four triangles with a sunset of d4 whose exact values the ledger holds (404, 367, 368, 330: no
      leaf table, one component), 8 replicas of 2e5 samples (seed 99001 + replica, as the exact check of the run's
      package, whose fourth triangle, 2625, needs a leaf table not built here); results.txt's settings end in ', R:
      rsurr 2' and state.txt starts with the '#' line of those
      settings; the same output directory resumed without the option is refused.
PASS: (a) every hash, the table within that tolerance; (b) every one-point integral within 1e-12 relative of the
ledger's (the CPU package's node-check tolerance: another compiler or libm changes the last bits only) and table 2
within 1e-12 of the reference; (c) every class and unit PASS; (d) the seeds and sample counts equal, the sums of w and
w^2 (both gauges), of |w| and w^4 and the largest |w| within 1e-9 relative (the GPU differs from the emulated device
only by its libm); (e) chi^2 with p-value > 1e-3, every |pull| < 4.5, every tail below 1e-4; (f) every class present,
the seeds and counts equal and the sums within 1e-12 relative (bitwise on the workstation that recorded them; the number
of bitwise lines printed); (g) every class and unit PASS, bitwise; (h) every pull (both gauges, the error of the exact
value added) within 5 and every replica error below 2% of the value (at these sizes the default surrogate, without --rsurr, is off by
several per cent), the settings recorded and the resumption refused.  Without the archive (d) is skipped: SKIP.
"""
import lzma
import math
import os
import re
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the sampler of the multi-point factors of d3 and d4 and its leaf builder: the packages' sources, the "
         "emulated device equal to the host reference and to the H200's replicas, estimates as the ledger's, the "
         "one-point integrals rebuilt to the last bits, and the option of the cured surrogate of the sunset off as "
         "the programs before it and on equal to the host reference and to exact values")
QUICK = False
# the sampler: rebar-integrate.mpf-cpu (d3prod), -ref (trop3p); REBAR_L24_MPF: another copy of its sources (the
# recording of (f)'s reference with the programs before the option)
MPF = os.environ.get("REBAR_L24_MPF") or os.path.join(C.ROOT, "integrators", "mpf")
RSURR0 = os.path.join(C.ROOT, "integrators", "mpf", "validation", "rsurr0-states.txt")  # (f): the programs before it
EXACT = (404, 367, 368, 330)        # (h): triangles with a sunset of d4 with exact values, no leaf table
TOL_RSURR0 = 1e-12                  # (f): another libm changes the last bits only
RADIAL = os.path.join(C.ROOT, "integrators", "radial")   # the leaf tables: rebar-integrate.radial (leafbuild)
LEDGER = os.path.join(C.ROOT, "instanton", "ledger")
TABLES = (0, 1, 2)                  # the leaf tables built here: the first three of the global plan, of level 1
Q = 24                              # the Gauss order of the runs' leaf bundle
TOL_ONEPT = 1e-12                   # the CPU package's node check
TOL_STATE = 1e-9                    # the H200's replica against the emulated device's
REPLAY = {"d4": (3, 277, 420, 2583, 3811, 2514), "d3": (3005002, 3006007, 3006664)}
FRESH = {"d4": (3806, 3402, 212, 25163, 6320, 1240, 2765), "d3": (3005293, 3006206, 3005650)}
SEED_NEW = {"d4": 90001, "d3": 91001}
REPS_NEW = 16
TAIL = 1e-4                         # (e): the largest weight of the ledger's runs carries less of their sum of w^2


def tables_of(key):
    """the leaf tables T<k> of a unit's key (its weights)"""
    return set(int(x) for x in re.findall(r"(?<![A-Za-z0-9])T([0-9]+)(?![0-9])", key.split("|")[1]))


def onept(path):
    """{id: (I_dd, I_gd) as printed} of a one-point file"""
    out = {}
    with (lzma.open(path, "rt") if path.endswith(".xz") else open(path)) as fh:
        for line in fh:
            p = line.split()
            if p and not p[0].startswith("#"):
                out[int(p[0])] = (p[1], p[2])
    return out


def compare_onept(mine, ref):
    """(compared, bitwise, largest relative difference) over the ids of mine"""
    n, same, worst = 0, 0, 0.0
    for i, v in mine.items():
        r = ref[i]
        n += 1
        same += v == r
        for a, b in zip(v, r):
            x, y = float(a), float(b)
            worst = max(worst, abs(x - y) / max(abs(y), 1e-300))
    return n, same, worst


def leafbuild(tab, tmp, plan, name):
    """leafbuild's tables and one-point integrals of a plan: (leaf file, one-point file) or (None, None)"""
    out, det = os.path.join(tmp, name + ".bin"), os.path.join(tmp, name + "-det.txt")
    st, so, se = C.run([os.path.join(RADIAL, "bin", "rebar-integrate.radial"), "--tab", tab, "--plan", plan,
                        "--q", str(Q), "--threads", C.THREADS, "--out", out, "--det", det])
    if st:
        print("leafbuild failed: %s" % se[-1500:])
        return None, None
    return out, det


def d3prod(tab, leaf, tmp, name, lines, extra):
    """d3prod on the emulated device over a list: (exit status, output directory, list file)"""
    lst, out = os.path.join(tmp, name + ".txt"), os.path.join(tmp, name)
    with open(lst, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    st, so, se = C.run([os.path.join(MPF, "bin", "rebar-integrate.mpf-cpu"), "--list", lst, "--tab", tab, "--leaf",
                        leaf, "--out", out, "--device", "emu", "--threads", C.THREADS] + extra)
    if st:
        print("d3prod failed (exit %d): %s" % (st, (so + se)[-1500:]))
    return st, out, lst


def ledger_estimates(IL, part, pos):
    """{id: (IL.estimate, tail)} of the units pos ({id: list position}) over the registers of every run of the part;
    tail = maxw^2 / sum w^2 (gauge dd; sum w^2 = N (V + I^2) with V = N Var(I)), the share of the largest weight"""
    orders = IL.load_orders(LEDGER)["parts"][part]
    want, rows, seeds = set(pos.values()), {}, None
    for f in orders["files"]:
        if not f["name"].startswith("stats-"):
            continue
        with open(os.path.join(IL.part_dir(LEDGER, part), f["name"])) as fh:
            hdr = next(fh).rstrip("\n").split("\t")
            seeds = [int(c.split(":")[1]) for c in hdr[::IL.NREG]]
            for k, line in enumerate(fh):
                if f["first"] + k in want:
                    p = line.rstrip("\n").split("\t")
                    rows[f["first"] + k] = [None if p[j * IL.NREG] == "" else
                                            "\t".join(p[j * IL.NREG:(j + 1) * IL.NREG]) for j in range(len(seeds))]
    out = {}
    for i, k in pos.items():
        regs = IL.Stats(seeds, [rows[k]]).regs(0)
        e = IL.estimate(regs)
        out[i] = (e, max(r["maxw"] for s, r in regs) ** 2 / (e["N"] * (e["N"] * e["C"][0][0] + e["I"][0] ** 2)))
    return out


def states(path):
    """{(id, rep, comp): fields} of a state file (the lines of 21 fields; the first occurrence wins)"""
    out = {}
    if os.path.exists(path):
        with (lzma.open(path, "rt") if path.endswith(".xz") else open(path)) as fh:
            for line in fh:
                p = line.split()
                if len(p) == 21:
                    out.setdefault((int(p[0]), int(p[1]), int(p[2])), p)
    return out


def archived(IL, jobs, want):
    """the H200's state lines of replica 0 of the units want ({id: components}) from the archived jobs of a run
    (a state file is written in rounds, replica 0 of every unit first: the search stops when all are found)"""
    out = {}
    for job in jobs:
        ids = set(u[0] for u in IL.read_list(job.paths["list"]))
        need = {(i, c) for i, nc in want.items() if i in ids for c in range(nc)}
        if not need:
            continue
        with IL.openf(job.paths["state"]) as fh:
            for line in fh:
                p = line.split()
                if len(p) == 21 and p[1] == "0" and (int(p[0]), int(p[2])) in need:
                    out[(int(p[0]), 0, int(p[2]))] = p
                    need.discard((int(p[0]), int(p[2])))
                    if not need:
                        break
    return out


def state_diff(a, b):
    """the largest relative difference of the sums of two state lines, or None if a seed or a count differs"""
    if a[3:7] != b[3:7]:                                    # seed N n nbad
        return None
    worst = 0.0
    for k in (7, 9, 11, 13, 15):                            # (s0, c0), (q0, qc0), (s1, c1), (q1, qc1), (a, ac)
        x, y = float(a[k]) + float(a[k + 1]), float(b[k]) + float(b[k + 1])
        worst = max(worst, abs(x - y) / max(abs(y), 1e-300))
    for k in (17, 18):                                      # q4, maxw
        x, y = float(a[k]), float(b[k])
        worst = max(worst, abs(x - y) / max(abs(y), 1e-300))
    return worst


def estimates(st, ncomp):
    """{id: (complete replicas, [(I, var) per gauge])} from state lines: per replica the mean over its components of
    (s + c) / n with the weight of its planned samples, the variance of the mean from the replicas' scatter (the
    assemblers' estimator)"""
    reps = {}
    for (i, r, c), p in st.items():
        reps.setdefault(i, {}).setdefault(r, {})[c] = p
    out = {}
    for i, R in reps.items():
        ms = []
        for r, comps in sorted(R.items()):
            if len(comps) == ncomp[i]:
                ms.append((sum(float(p[4]) for p in comps.values()),
                           [sum((float(p[k]) + float(p[k + 1])) / int(p[5]) for p in comps.values()) / ncomp[i]
                            for k in (7, 11)]))
        W = sum(w for w, m in ms)
        res = []
        for g in (0, 1):
            I = sum(w * m[g] for w, m in ms) / W
            res.append((I, sum(w * (m[g] - I) ** 2 for w, m in ms) / ((len(ms) - 1) * W) if len(ms) > 1 else 0.0))
        out[i] = (len(ms), res)
    return out


def compare_off(mine, ref):
    """(f): the state lines of the runs with the option off against those of the programs before it: (classes,
    bitwise, largest relative difference of the sums as state_diff compares them, the classes missing or with other
    seeds or counts)"""
    n, same, worst, bad = 0, 0, 0.0, []
    for name, st in mine.items():
        for k, p in st.items():
            r = ref.get((name,) + k)
            n += 1
            if r is None or r[:4] != p[3:7]:
                bad.append("%s %d/%d/%d" % ((name,) + k))
                continue
            same += r[4:] == p[7:19]
            worst = max(worst, state_diff(p, p[:3] + r))
    want = sum(1 for k in ref if k[0] in mine)
    if want != n:
        bad.append("%d classes of the reference, %d run" % (want, n))
    return n, same, worst, bad


def main():
    t0 = time.time()
    full = os.environ.get("REBAR_L24_FULL") == "1"
    record = os.environ.get("REBAR_L24_RECORD")
    off = {}                                                 # (f): the state lines of the runs of (d) and (e)
    IL = C.load("instanton_ledger", os.path.join(C.ROOT, "instanton", "tools", "instanton_ledger.py"))
    # ------------------------------------------------------------------------------------ (a) sources and builds
    bad, nimp = [], 0
    for d in (MPF, RADIAL):
        for line in open(os.path.join(d, "IMPORTED.sha256")):
            h, f = line.split()
            nimp += 1
            if C.sha256(os.path.join(d, f)) != h:
                bad.append(C.rel(os.path.join(d, f)))
    st, so, se = C.run(["make", "-s", "-C", C.TROPICAL, "table"])
    if st:
        C.verdict("L24", False, "cannot build the kernel table (make -C instanton/tropical table): %s" % se[-1500:])
    for d, goals in ((MPF, ["cpu", "ref"]), (RADIAL, [])):
        st, so, se = C.run(["make", "-s", "-C", d] + goals)
        if st:
            C.verdict("L24", False, "cannot build %s: %s" % (C.rel(d), se[-1500:]))
    tab = os.path.join(C.TROPICAL, "build", "s3-h025.bin")
    okt, bitwise, tw = C.table_check(tab)
    oka = not bad and okt
    print("(a) %d imported files: %s; kernel table %s against the runs': %s, block sums within %.1e of the largest "
          "value per entry (tolerance %.0e)%s" % (
              nimp, "SHA-256 as IMPORTED.sha256" if not bad else "DIFFERENT: " + ", ".join(bad), C.rel(tab),
              "bitwise" if bitwise else "not bitwise", tw, C.TABLE_TOL, "" if okt else ": DIFFERENT"))
    # the units of the two lists, in list order
    units, pos = {}, {}
    for part in ("d4", "d3"):
        pos[part] = {}
        for k, u in enumerate(IL.read_units(LEDGER, part, IL.load_orders(LEDGER)["parts"][part]["files"])):
            units[u[0]] = u
            pos[part][u[0]] = k
    with tempfile.TemporaryDirectory() as tmp:
        # ---------------------------------------------------------------------------------------- (b) leafbuild
        t1 = time.time()
        plan4 = os.path.join(tmp, "leafplan-all.txt")
        with lzma.open(os.path.join(LEDGER, "d4", "inputs", "leafplan-all.txt.xz"), "rb") as fi, \
                open(plan4, "wb") as fo:
            fo.write(fi.read())
        sub, sub3, mp = (os.path.join(tmp, x) for x in ("sub.txt", "sub-d3.txt", "map.txt"))
        st, so, se = C.python(os.path.join(RADIAL, "tools", "subplan.py"), plan4, ",".join(map(str, TABLES)), sub,
                              "--map", mp, "--donly", os.path.join(RADIAL, "plans", "leafplan-d3.txt"), sub3,
                              10 ** 9)
        ident = st == 0 and all(p[0] == p[1] for p in (l.split() for l in open(mp)) if p and p[0][0] != "#")
        if st == 0:
            with open(sub, "a") as fo:
                fo.writelines(l for l in open(sub3) if l.startswith("D "))
        leaf, det = leafbuild(tab, tmp, sub, "leaf") if st == 0 else (None, None)
        if not leaf:
            C.verdict("L24", False, "leafbuild failed: no leaf tables for the sampler")
        okb, res, mine = ident, [], onept(det)
        for part in ("d4", "d3"):
            m = {i: v for i, v in mine.items() if (i >= 3000000) == (part == "d3")}
            n, same, worst = compare_onept(m, onept(os.path.join(LEDGER, part, "onept-h025.txt.xz")))
            res.append((part, n, same, worst))
            okb = okb and n >= 30 and worst <= TOL_ONEPT
        with open(mp + "2", "w") as fh:
            fh.write("2 0\n")
        st, so, se = C.python(os.path.join(RADIAL, "tools", "leafcmp.py"), leaf,
                              os.path.join(RADIAL, "validation", "node-ref.bin"), "--map", mp + "2", "--tol",
                              TOL_ONEPT)
        okb = okb and st == 0
        print("(b) leafbuild, tables %s of the global plan at q %d (%.0f s; their global numbering kept: %s)" % (
            ",".join(map(str, TABLES)), Q, time.time() - t1, "yes" if ident else "NO"))
        for part, n, same, worst in res:
            print("    %s: %d one-point integrals against the ledger's onept-h025: %d bitwise, largest relative "
                  "difference %.1e" % (part, n, same, worst))
        print("    table 2 against validation/node-ref.bin's table 0: %s" % so.strip())
        if full:
            t1 = time.time()
            nb, nd = leafbuild(tab, tmp, os.path.join(RADIAL, "validation", "node-plan.txt"), "node")
            okn = bool(nb)
            if nb:
                st, so, se = C.python(os.path.join(RADIAL, "tools", "leafcmp.py"), nb,
                                      os.path.join(RADIAL, "validation", "node-ref.bin"), "--tol", TOL_ONEPT)
                m = onept(nd)
                n1, s1, w1 = compare_onept(m, onept(os.path.join(RADIAL, "validation", "node-ref-det.txt")))
                n2, s2, w2 = compare_onept(m, onept(os.path.join(LEDGER, "d4", "onept-h025.txt.xz")))
                okn = st == 0 and w1 <= TOL_ONEPT and w2 <= TOL_ONEPT
                print("    node check (%.0f s): %s; %d one-point integrals: against node-ref-det.txt %d bitwise "
                      "(largest %.1e), against the ledger %d bitwise (largest %.1e)" % (
                          time.time() - t1, so.strip(), n1, s1, w1, s2, w2))
            okb = okb and okn
        # ------------------------------------------------------------------------- (c) self-test and refcheck
        t1 = time.time()
        lines, per = [], {}
        for i, u in units.items():
            if tables_of(u[4]) <= set(TABLES) and per.get(u[1], 0) < (4 if full else 1):
                per[u[1]] = per.get(u[1], 0) + 1
                lines.append("%d %s %s %s %s" % u[:5])
        st, out, lst = d3prod(tab, leaf, tmp, "selftest", lines, ["--selftest", "1024", "--refcheck", "2000",
                                                                  "--probe", "1", "--noabort"])
        stl, sol, sel = C.python(os.path.join(MPF, "tools", "leafcheck.py"), leaf, lst)
        rl = open(os.path.join(out, "run.log")).read() if os.path.exists(os.path.join(out, "run.log")) else ""
        m1 = re.search(r"self-test: (\d+) classes PASS, (\d+) FAIL", rl)
        m2 = re.search(r"refcheck: (\d+) integrals PASS, (\d+) FAIL", rl)
        okc = bool(m1 and m2) and m1.group(2) == "0" and m2.group(2) == "0" and int(m2.group(1)) == len(lines) and \
            "bitwise" in rl and stl == 0
        print("(c) d3prod, emulated device, %d units of %d classes of d4 and d3 (%.0f s): %s; %s" % (
            len(lines), len(per), time.time() - t1, m1.group(0) if m1 else "no self-test",
            m2.group(0) if m2 else "no refcheck"))
        for line in rl.splitlines():
            if line.startswith("self-test ("):
                print("    " + line)
        print("    " + (sol or sel).strip())
        # --------------------------------------------------------------------------- (d) the H200's replicas
        t1 = time.time()
        okd, skip, worst, nd = True, None, 0.0, 0
        print("(d) replica 0 of %s units of d4 and d3, rerun with the production's seed and samples, against the "
              "archive %s:" % ("+".join(str(len(v)) for v in REPLAY.values()), C.rel(IL.ARCHIVE)))
        for part, ids in REPLAY.items():
            orders = IL.load_orders(LEDGER)["parts"][part]
            prod = [c for c in orders["contributions"] if c["first"] == 0 and c["part_label"] == part][0]
            jobs = IL.archived_jobs(IL.ARCHIVE, part, prod)
            if jobs is None:
                skip = "the archive of the runs (%s, or $REBAR_INSTANTON_ARCHIVE) for the H200's replicas" % \
                    C.rel(IL.ARCHIVE)
                print("    %s: %s is not in the archive: not compared" % (part, prod["id"]))
                continue
            ref = archived(IL, jobs, {i: units[i][5] for i in ids})
            byN = {}                                        # the production's prior plan: list samples x SCALE / REPS
            for i in ids:
                byN.setdefault("%d" % round(float(units[i][2]) * float(prod["scale"]) / prod["reps"]), set()).add(i)
            for N, grp in sorted(byN.items()):
                st, out, lst = d3prod(tab, leaf, tmp, "replay-%s-%s" % (part, N),
                                      ["%d %s %s %s %s" % units[i][:5] for i in ids if i in grp],
                                      ["--reps", str(prod["reps"]), "--first", "0", "--last", "1", "--nrep", N,
                                       "--seed", str(prod["seed"]), "--replan", "0", "--selftest", "0"])
                new = states(os.path.join(out, "state.txt"))
                off["replay-%s-%s" % (part, N)] = new
                for i in [i for i in ids if i in grp]:
                    for c in range(units[i][5]):
                        a, b = new.get((i, 0, c)), ref.get((i, 0, c))
                        d = state_diff(a, b) if a and b else None
                        nd += 1
                        okd = okd and d is not None and d <= TOL_STATE
                        worst = max(worst, d if d is not None else float("inf"))
                        print("    %s %-8d comp %d  %-40s %s seed %s N %s: %s" % (
                            part, i, c, units[i][4][:40], prod["id"], b[3] if b else "?", b[4] if b else "?",
                            "largest relative difference %.1e" % d if d is not None else "DIFFERENT (or missing)"))
            missing = [i for i in ids if any((i, 0, c) not in ref for c in range(units[i][5]))]
            if missing:
                okd = False
                print("    %s: not found in %s: %s" % (part, prod["id"], missing))
        print("    %d classes (%.0f s)" % (nd, time.time() - t1))
        # ------------------------------------------------------------------------------ (e) against the ledger
        t1 = time.time()
        nrep = "400000" if full else "100000"
        chi, nn, wp, wt = 0.0, 0, 0.0, 0.0
        print("(e) %s units with light tails sampled afresh (seed %s + replica, %d replicas of %s samples) against the "
              "ledger's estimates (every run of the part; tail = the largest weight's share of sum w^2 in the ledger's "
              "runs; pulls dd/gd):" % ("+".join(str(len(v)) for v in FRESH.values()),
                                       " and ".join("%d (%s)" % (SEED_NEW[p], p) for p in FRESH), REPS_NEW, nrep))
        for part, ids in FRESH.items():
            L = ledger_estimates(IL, part, {i: pos[part][i] for i in ids})
            st, out, lst = d3prod(tab, leaf, tmp, "new-%s" % part, ["%d %s %s %s %s" % units[i][:5] for i in ids],
                                  ["--reps", str(REPS_NEW), "--first", "0", "--last", str(REPS_NEW), "--nrep", nrep,
                                   "--seed", str(SEED_NEW[part]), "--replan", "0", "--selftest", "0"])
            if not full:
                off["new-%s" % part] = states(os.path.join(out, "state.txt"))
            E = estimates(states(os.path.join(out, "state.txt")), {i: units[i][5] for i in ids})
            for i in ids:
                est, tail = L[i]
                wt = max(wt, tail)
                if i not in E or E[i][0] != REPS_NEW:
                    chi = float("inf")
                    print("    %s %d: no complete run" % (part, i))
                    continue
                pulls = []
                for g in (0, 1):
                    x, v = E[i][1][g]
                    z = (x - est["I"][g]) / (v + est["C"][g][g]) ** 0.5
                    pulls.append(z)
                    chi += z * z
                    nn += 1
                    wp = max(wp, abs(z))
                print("    %s %-8d %-34s tail %.0e ledger dd %+.6e +- %.1e (%d replicas), here %+.6e +- %.1e  "
                      "%+.2f/%+.2f" % (part, i, units[i][4][:34], tail, est["I"][0], est["C"][0][0] ** 0.5, est["R"],
                                       E[i][1][0][0], E[i][1][0][1] ** 0.5, pulls[0], pulls[1]))
        p = IL.chi2_sf(chi, nn) if nn and chi != float("inf") else 0.0
        oke = p > 1e-3 and wp < 4.5 and wt < TAIL
        print("    chi^2 = %.1f / %d, p-value %.2f, largest |pull| %.2f, largest tail %.0e (%.0f s)" % (
            chi, nn, p, wp, wt, time.time() - t1))
        if record:
            # the reference of (f), from the programs of MPF (REBAR_L24_MPF: the sources before the option)
            with open(record, "w") as fh:
                fh.write("# rsurr0-states.txt: the state lines of check L24's runs (d) and (e) with the programs of "
                         "integrators/mpf before the option --rsurr (rbar-d4trop-gpu-eta-2026-11-06's d3prod.cpp, "
                         "rbar-w1core-gpu-2026-11-19's trop3p.cpp), the emulated device on the author's workstation "
                         "(REBAR_L24_RECORD); per line the run, then the 19 fields of a state line before the device "
                         "and wall seconds\n# run id rep comp seed N n nbad s0 c0 q0 qc0 s1 c1 q1 qc1 a ac q4 maxw\n")
                for name in sorted(off):
                    for k in sorted(off[name]):
                        fh.write("%s %s\n" % (name, " ".join(off[name][k][:19])))
            print("L24: RECORDED the state lines of %d runs (%d classes) into %s; no verdict" % (
                len(off), sum(len(v) for v in off.values()), record))
            return
        # ------------------------------------------------------------------- (f) the option off: as before it
        ref = {}
        with open(RSURR0) as fh:
            for line in fh:
                q = line.split()
                if q and not q[0].startswith("#"):
                    ref[(q[0], int(q[1]), int(q[2]), int(q[3]))] = q[4:]
        nf, sf, wf, bf = compare_off(off, ref)
        okf = not bf and nf > 0 and wf <= TOL_RSURR0
        print("(f) the option --rsurr off: %d classes of the runs of (d) and (e) against %s: %d bitwise, largest "
              "relative difference %.1e%s" % (nf, C.rel(RSURR0), sf, wf, "; DIFFERENT: " + ", ".join(bf[:5]) if bf
                                               else ""))
        # ------------------------------------------------------------ (g) --rsurr 2: device against the host
        t1 = time.time()
        nr = sum(1 for x in lines if re.search(r"\d-\d+R(,|\|)", x.split()[4]))
        st, out, lst = d3prod(tab, leaf, tmp, "selftest-rsurr2", lines, ["--selftest", "1024", "--refcheck", "2000",
                                                                        "--probe", "1", "--noabort", "--rsurr", "2"])
        rl = open(os.path.join(out, "run.log")).read() if os.path.exists(os.path.join(out, "run.log")) else ""
        g1 = re.search(r"self-test: (\d+) classes PASS, (\d+) FAIL", rl)
        g2 = re.search(r"refcheck: (\d+) integrals PASS, (\d+) FAIL", rl)
        okg = bool(g1 and g2) and g1.group(2) == "0" and g2.group(2) == "0" and int(g2.group(1)) == len(lines) and \
            "bitwise" in rl and "R: rsurr 2" in rl
        print("(g) --rsurr 2, the %d units of (c), %d of them with an R line (%.0f s): %s; %s" % (
            len(lines), nr, time.time() - t1, g1.group(0) if g1 else "no self-test", g2.group(0) if g2 else
            "no refcheck"))
        # ------------------------------------------------------ (h) --rsurr 2: triangles with exact values
        t1 = time.time()
        EX = C.load("ledger_exact", os.path.join(C.ROOT, "instanton", "tools", "ledger_exact.py"))
        P4 = IL.load_orders(LEDGER)["parts"]["d4"]
        xv, _ = EX.read(os.path.join(IL.part_dir(LEDGER, "d4"), P4["inputs"]["exact"]["file"]))
        st, out, lst = d3prod(tab, leaf, tmp, "exact-rsurr2", ["%d %s %s %s %s" % units[i][:5] for i in EXACT],
                              ["--reps", "8", "--first", "0", "--last", "8", "--nrep", "200000", "--seed", "99001",
                               "--replan", "0", "--selftest", "0", "--rsurr", "2"])
        E = estimates(states(os.path.join(out, "state.txt")), {i: units[i][5] for i in EXACT})
        okh, zmax, emax = st == 0, 0.0, 0.0
        for i in EXACT:
            if i not in E or E[i][0] != 8:
                okh = False
                print("    d4 %d: no complete run" % i)
                continue
            zs = []
            for g in (0, 1):
                x, v = E[i][1][g]
                z = (x - xv[i]["I"][g]) / math.sqrt(v + xv[i]["err"][g] ** 2)
                e = math.sqrt(v) / abs(xv[i]["I"][g])
                zs.append(z)
                zmax, emax = max(zmax, abs(z)), max(emax, e)
            print("    d4 %-5d %-34s exact dd %+.6e, cured %+.6e +- %.1e (%.2f%%); pulls %+.2f/%+.2f" % (
                i, units[i][4][:34], xv[i]["I"][0], E[i][1][0][0], math.sqrt(E[i][1][0][1]),
                100 * math.sqrt(E[i][1][0][1]) / abs(xv[i]["I"][0]), zs[0], zs[1]))
        res1 = open(os.path.join(out, "results.txt")).readline() if os.path.exists(os.path.join(out, "results.txt")) \
            else ""
        st1 = open(os.path.join(out, "state.txt")).readline() if os.path.exists(os.path.join(out, "state.txt")) else ""
        rec = ", R: rsurr 2; seed" in res1 and st1.startswith("# d3prod state; settings: ") and "R: rsurr 2" in st1
        st2, so2, se2 = C.run([os.path.join(MPF, "bin", "rebar-integrate.mpf-cpu"), "--list", lst, "--tab", tab,
                               "--leaf", leaf, "--out", out, "--device", "emu", "--threads", C.THREADS, "--reps", "8",
                               "--first", "0", "--last", "8", "--nrep", "200000", "--seed", "99001", "--replan", "0",
                               "--selftest", "0"])
        refused = st2 != 0 and "holds classes of the settings" in (so2 + se2)
        okh = okh and zmax <= 5 and emax <= 0.02 and rec and refused
        print("(h) --rsurr 2, %d triangles with a sunset, 8 replicas of 2e5 samples (%.0f s): largest |pull| %.2f, "
              "largest replica error %.2f%% of the value; settings %s; the directory resumed without the option: %s"
              % (len(EXACT), time.time() - t1, zmax, 100 * emax, "recorded" if rec else "NOT RECORDED",
                 "refused" if refused else "NOT REFUSED (exit %d)" % st2))
    ok = oka and okb and okc and okd and oke and okf and okg and okh
    C.verdict("L24", ok, "%d imported files as the packages' (sixteen with rewritten comments); leafbuild: %s "
              "one-point integrals of d4+d3 within %.0e "
              "of the ledger's (%s bitwise); emulated device = host on %d units (%s classes, bitwise); %d classes of "
              "the H200 runs reproduced (largest relative difference %.0e); %d units against the ledger, chi^2 "
              "%.1f/%d; the option --rsurr off: %d classes as before it (%d bitwise); on: %s classes bitwise against "
              "the host, %d triangles with a sunset within %.2f of their exact values; %.0f s" % (
                  nimp, "+".join(str(r[1]) for r in res), TOL_ONEPT, "+".join(str(r[2]) for r in res), len(lines),
                  m1.group(1) if m1 else "?", nd, worst, nn // 2, chi, nn, nf, sf, g1.group(1) if g1 else "?",
                  len(EXACT), zmax, time.time() - t0), skip=skip)


if __name__ == "__main__":
    main()

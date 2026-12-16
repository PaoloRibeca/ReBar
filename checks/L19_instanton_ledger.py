#!/usr/bin/env python3
# L19_instanton_ledger.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L19: the instanton ledger: its registers are what orders.json records, the archive rebuilds them, and d3 and d4
# follow from them.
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
"""L19 -- the instanton ledger: its registers are what orders.json records, the archive rebuilds them, and d3 and d4
follow from them.

Claim (the recomputed d3 and d4; instanton/ledger/README.md): the sampled multi-point factors of
d3 and d4 are kept in the instanton ledger (instanton/ledger: per part, per unit and run the sufficient statistics of
the replicas, with the inputs of the assembly, the one-point integrals on the kernel tables and the paired measurement
of the kernel-table correction); every file is the one orders.json records (SHA-256); the registers' sums of samples
and replicas are the manifest's, every run covers the units its manifest entry says, the runs are independent (no
replica number or seed in common) and agree with each other where they overlap (the merge tests, recomputed here from
the registers, passing rule 7: each pull judged under Student's t with its Welch-Satterthwaite degrees of freedom,
p > 1e-6 for the chi^2 of the normal deviates and for the largest of them after the Bonferroni count); the archive
of the runs (outside git, $REBAR_INSTANTON_ARCHIVE or ../instanton-ledger-archive next to the repository, or next to
the main repository from a git worktree), when present, rebuilds every register file byte for byte and the manifest
entry by entry (ledger-replay.py); and the assembly from the registers (ledger-assemble.py), without the products of
lower-order pieces of the w^(n) that the reference assemblers left out (its --compare), reproduces the frozen results
of the reference assemblers (instanton/data/d4-d3-reference.json: the assembly of the first three runs of d4;
data/d3-leaf-d3-reference.json: d3asm.py on the d3 run), every value and every error term, to 1e-12 relative while
the ledger holds exactly the contributions the reference was computed from (its reference_runs; with runs merged
since, the reference is superseded and the assembly is held to the replay and to the paper's copy), and with those
products is what the paper reads (data/d4-d3.json, data/d3-leaf-d3.json, regenerated from the ledger by make -C
instanton ledger).  The parts of kind w1 (the sampled cores of the reduced units, and their runs on the kernel table of
d3 and d4 for the comparison) are held to the same records, sums, tests and replay; they have no assembly of their own:
d3 and d4 take the reduced units from them (assembly.replace), and check L29 holds the reduced units to the stored
ones; so are the parts of kind cured (the integrals with a sunset sampled again with the cured surrogate of the R
lines), which d3 and d4 read through assembly.cured and check L31 holds to the exact values and to the stored
units.  The merge refuses a run that fails one of its rules and writes nothing; --force merges it in spite of rules
3 to 7, recorded in its manifest entry, and never in spite of rules 1 and 2 or of a seed base already merged, where
it says that nothing was merged (tested on a copy of part w1s with its last run, from the archive: a key changed, the
run again, a new seed base).  Where the assembly takes the integrals that vanish by symmetry as zero
(assembly.symmetry_zero; ledger_w1.vanishes: a group of points tied to the others by an odd number of dots only),
their sampled estimates are consistent with zero.

Inputs: instanton/ledger (orders.json, <part>/units-*.tsv, stats-*.tsv, inputs/, onept-*.txt.xz, tablecorr-*);
instanton/data/d4-d3-reference.json, d3-leaf-d3-reference.json, d4-d3.json, d3-leaf-d3.json, d3-gpu-table.txt.xz,
d3-manifest-*.json.xz, d3-det.json; instanton/generated/d2-d3.json, d3-d3.json; instanton/tools (instanton_ledger.py,
ledger-assemble.py, ledger-replay.py), instanton/higher (sens4.py, compose4.py, d3.py, compose3.py, tablecorr.py,
engine.py); instanton/data/d3-pieces3.json.
PASS: every SHA-256 as recorded; per part sum W = the contributions' samples and sum R = their replicas, coverage as
recorded, totals recomputed; replica and seed ranges disjoint; every merge test recomputed from the registers equal
to the recorded one (both statistics: the rule's and the errors taken as exact) and passing rule 7 as
instanton_ledger.merge_test_failures judges it (its p > 1e-6, chi^2 and Bonferroni, in both gauges; a test recorded
without the rule's statistic fails); replay identical (files and manifest); d4 reproduced to
1e-12 against its frozen reference (when the reference is superseded, the runs merged since it exactly those that
SUPERSEDED_BY records) and equal to what the paper reads; d3 likewise when its one-point integrals are in
the ledger (SKIP with the reason otherwise: IMPORT NEEDED); the refusals and --force as above (SKIP of that test
without the archive); the integrals taken as zero by symmetry with chi^2 / n of their pulls against zero within 5
sqrt(2 / n) + 0.1 of 1 and every |z| below 4.5.
"""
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

CLAIM = ("the instanton ledger: every file as orders.json records it, the registers' sums the manifest's, the runs "
         "independent and in agreement (merge tests recomputed), the archive (when present) rebuilds the registers "
         "bit for bit, and the assembly from the registers, without the products of lower-order pieces, reproduces "
         "the frozen reference results of d4 (data/d4-d3-reference.json) and d3 (data/d3-leaf-d3-reference.json) to "
         "1e-12, and with them is what the paper reads")
QUICK = False
INST = os.path.join(C.ROOT, "instanton")
TOOLS = os.path.join(INST, "tools")
DATA = os.path.join(INST, "data")
REF = {"d4": "d4-d3-reference.json", "d3": "d3-leaf-d3-reference.json"}     # frozen: the reference assemblers' results
PAPER = {"d4": "d4-d3.json", "d3": "d3-leaf-d3.json"}                        # what paper.py reads (the ledger's output)
ACCEPT = 1e-12
# the runs merged since a frozen reference was computed (the reference is then superseded): what the check expects
SUPERSEDED_BY = {"d4-d3-reference.json": ["20261108-d4-seed10001", "20261108-d4-seed8001", "20261120-d4-seed90001",
                                         "20261122-d4-seed100001"],
                 "d3-leaf-d3-reference.json": ["20261118-d3-seed70001", "20261120-d3-seed93001"]}
FORCE_PART = "w1s"   # the part whose last run, from the archive, the test of the merge's refusals merges again


def force_rules(IL, ledger, archive):
    """the refusals of the merge and --force, on a copy of part FORCE_PART with its last run again (README, 'Merging a
    run'): (a) a job's list with another key for a unit (rule 2): refused with --force, saying that nothing was merged,
    and nothing written; (b) the same run (its seed base already has a column group): likewise; (c) the run with a new
    seed base in its settings (its classes then fail rule 3 and its replicas rule 5): refused without --force,
    nothing written, and merged with it, as forced with the reasons in its entry, its registers those of the run's own
    column group.  (ok, text) or (None, the reason for a skip)"""
    import shutil
    orders = IL.load_orders(ledger)
    P = orders["parts"].get(FORCE_PART)
    if not P or not P["contributions"]:
        return None, "no part %s with runs" % FORCE_PART
    c = P["contributions"][-1]
    src = os.path.join(archive, FORCE_PART, c["id"])
    if IL.archived_jobs(archive, FORCE_PART, c) is None:
        return None, "the archive of %s/%s (%s) for the test of --force" % (FORCE_PART, c["id"], C.rel(archive))
    tmp = tempfile.mkdtemp(prefix="L19-force-")
    out = []

    def setup(name):
        led = os.path.join(tmp, name, "ledger")
        os.makedirs(led)
        shutil.copy(IL.orders_path(ledger), led)
        shutil.copytree(IL.part_dir(ledger, FORCE_PART), IL.part_dir(led, FORCE_PART))
        run = os.path.join(tmp, name, "run")
        shutil.copytree(src, run)
        return led, run

    def state(led):
        d = IL.part_dir(led, FORCE_PART)
        return sorted((f, C.sha256(os.path.join(d, f))) for f in os.listdir(d)
                      if os.path.isfile(os.path.join(d, f))) + [C.sha256(IL.orders_path(led))]

    def merge(led, run, force):
        jobs = [IL.Job.from_archive(run, j["job"]) for j in c["jobs"]]
        status, rep = IL.merge_run(led, os.path.join(tmp, "archive"), FORCE_PART, jobs, cid="L19-force-test",
                                   force=force, do_archive=False)
        return status, list(rep)
    try:
        ok = True
        # (a) rule 2
        led, run = setup("a")
        lst = os.path.join(run, "j%d.list.txt" % c["jobs"][0]["job"])
        with open(lst) as fh:
            L = fh.read().split("\n")
        p = L[0].split()
        L[0] = " ".join(p[:4] + [p[4] + "x"])
        with open(lst, "w") as fh:
            fh.write("\n".join(L))
        before = state(led)
        st, rep = merge(led, run, True)
        good = st == "refused" and "nothing was merged" in rep[-1] and state(led) == before
        ok = ok and good
        out.append("(a) another key, --force: %s, %s" % (st, "nothing written" if state(led) == before else "WRITTEN"))
        # (b) the seed base already merged
        led, run = setup("b")
        before = state(led)
        st, rep = merge(led, run, True)
        good = st == "refused" and "nothing was merged" in rep[-1] and state(led) == before
        ok = ok and good
        out.append("(b) the run again, --force: %s, %s" % (
            st, "nothing written" if state(led) == before else "WRITTEN"))
        # (c) a new seed base: rules 3 and 5 fail
        led, run = setup("c")
        seed = max(x["seed"] + x["first"] + x["reps"] for p_ in orders["parts"].values()
                   for x in p_["contributions"]) + 1000
        for j in c["jobs"]:
            fn = os.path.join(run, "j%d.settings.txt" % j["job"])
            with open(fn) as fh:
                t = fh.read()
            with open(fn, "w") as fh:
                fh.write(re.sub(r"(?m)^SEED \d+$", "SEED %d" % seed, t))
        before = state(led)
        st0, rep0 = merge(led, run, False)
        good0 = st0 == "refused" and state(led) == before
        st, rep = merge(led, run, True)
        o2 = IL.load_orders(led)["parts"][FORCE_PART]
        e = o2["contributions"][-1]
        units = IL.read_units(led, FORCE_PART, o2["files"])
        stats = IL.Stats.read(led, FORCE_PART, o2["files"], len(units))
        same = stats.seeds[-1] == seed and all(
            dict(stats.regs(pos)).get(seed) == dict(stats.regs(pos)).get(c["seed"]) for pos in range(len(units)))
        good = (good0 and st == "forced" and e["forced"] and e["seed"] == seed and same
                and any(w.startswith("forced: ") for w in e["warnings"]))
        ok = ok and good
        out.append("(c) a new seed base: %s without --force (%s), %s with it (%d reasons recorded, registers %s)" % (
            st0, "nothing written" if good0 else "WRITTEN", st, sum(w.startswith("forced: ") for w in e["warnings"]),
            "those of the run's own column group" if same else "DIFFERENT"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return ok, "; ".join(out)


def recheck_merge_tests(IL, P, stats, units):
    """the merge test of every contribution recomputed from the registers (the run alone against the runs before
    it, as merge_run computed it, IL.merge_test) and compared with the recorded one, both statistics (the rule's,
    'student', and the errors taken as exact): (largest relative difference, tests compared)"""
    worst, n = 0.0, 0
    seeds = [c["seed"] for c in P["contributions"]]
    for k, c in enumerate(P["contributions"]):
        if k == 0:
            continue
        before = set(seeds[:k])
        new, prev = {}, {}
        for pos in range(len(units)):
            regs = stats.regs(pos)
            mine = [(s, r) for s, r in regs if s == c["seed"]]
            old = [(s, r) for s, r in regs if s in before]
            if mine and old:
                new[pos] = IL.estimate(mine)
                prev[pos] = IL.estimate(old)
        test = IL.merge_test(new, prev) if new else None
        rec = c.get("check")
        if (test is None) != (rec is None):
            return float("inf"), n
        if test is None:
            continue
        for gn in IL.GAUGES:
            a, b = test[gn], rec[gn]
            n += 1
            sa, sb = a["student"], b.get("student") or {}
            if (a["dof"] != b["dof"] or sa["rule"] != sb.get("rule")
                    or [x["n"] for x in sa["strata"]] != [x["n"] for x in sb.get("strata", [])]):
                worst = float("inf")
                continue
            pairs = [(a[k], b[k]) for k in ("chi2", "max_z")]
            pairs += [(sa[k], sb[k]) for k in ("sum_u2", "max_u", "sum_Ez2", "nu_min", "nu_median")]
            pairs += [(x["sum_u2"], y["sum_u2"]) for x, y in zip(sa["strata"], sb["strata"])]
            for x, y in pairs:
                if x is None or y is None:
                    worst = max(worst, 0.0 if x is y else float("inf"))
                else:
                    worst = max(worst, abs(x - y) / max(abs(y), 1e-300) if x != y else 0.0)
    return worst, n


def main():
    t0 = time.time()
    IL = C.load("instanton_ledger", os.path.join(TOOLS, "instanton_ledger.py"))
    LA = C.load("ledger_assemble", os.path.join(TOOLS, "ledger-assemble.py"))
    ledger, archive = IL.LEDGER, IL.ARCHIVE
    orders = IL.load_orders(ledger)
    ok = True
    # ------------------------------------------------------------------------------ the files as recorded
    nfiles, badsha = 0, []
    for part, P in orders["parts"].items():
        d = IL.part_dir(ledger, part)
        recs = [(f["name"], f["sha256"]) for f in P["files"]]
        recs.append((P["list"]["file"], P["list"]["sha256"]))
        recs += [(v["file"], v["sha256"]) for v in P["inputs"].values()]
        recs += [(v["file"], v["sha256"]) for v in P["onept"].values() if v.get("present")]
        tc = P.get("tablecorr", {})
        if tc.get("file"):
            p = os.path.join(d, tc["file"])
            recs.append((p if os.path.exists(p) else os.path.join(INST, tc["file"]), tc["sha256"]))
        for name, sha in recs:
            p = name if os.path.isabs(name) else os.path.join(d, name)
            nfiles += 1
            if not os.path.exists(p) or C.sha256(p) != sha:
                badsha.append("%s/%s" % (part, os.path.basename(name)))
    if badsha:
        ok = False
    print("files: %d recorded in orders.json, SHA-256 %s" % (nfiles, "all as recorded" if not badsha else
                                                             "DIFFERENT: " + ", ".join(badsha)))
    # --------------------------------------------------------------------- the registers against the manifest
    worst_p, worst_exact = (1.0, ""), (1.0, "")
    worst_mt, n_mt = 0.0, 0
    for part, P in orders["parts"].items():
        units = IL.read_units(ledger, part, P["files"])
        stats = IL.Stats.read(ledger, part, P["files"], len(units))
        rows = orders.get("rows", IL.ROWS)
        shape = [(f["first"], f["rows"]) for f in P["files"] if f["name"].startswith("stats-")] == IL.file_ranges(
            len(units), rows) and len(units) == P["list"]["units"]
        seeds = [c["seed"] for c in P["contributions"]]
        if stats.seeds != seeds:
            ok = False
            print("%s: column groups %s, contributions %s: DIFFERENT" % (part, stats.seeds, seeds))
        per = {s: dict(W=0, R=0, units=0, ids=[]) for s in seeds}
        for pos in range(len(units)):
            for seed, r in stats.regs(pos):
                a = per[seed]
                a["W"] += int(r["W"])
                a["R"] += r["R"]
                a["units"] += 1
                a["ids"].append(units[pos][0])
        lines = []
        for c in P["contributions"]:
            a = per[c["seed"]]
            cov = c["coverage"]
            digest = IL.sha256_text("\n".join(str(i) for i in a["ids"]) + "\n")
            covok = ((cov == "all" and a["units"] == len(units))
                     or (cov != "all" and a["units"] == cov["units"] and digest == cov["sha256"]))
            rok = (a["R"] == sum(r * n for r, n in c["replicas"])
                   and (not c["complete"] or a["R"] == c["reps"] * a["units"]))
            good = a["W"] == c["samples"] and rok and covok and a["units"] == c["units"]
            ok = ok and good
            lines.append("%s: %d units (%s), %d replicas, %.4g samples%s" % (
                c["id"], a["units"], "the whole list" if cov == "all" else "a sub-list", a["R"], a["W"],
                "" if good else " DIFFERENT from the manifest"))
            for gn, ch in (c.get("check") or {}).items():
                st = ch.get("student") or {}
                if ch["dof"] and st.get("rule") == IL.MERGE_RULE:
                    for key in ("p", "p_bonferroni"):
                        if st[key] < worst_p[0]:
                            worst_p = (st[key], "%s %s %s" % (c["id"], gn, key))
                        if ch[key] < worst_exact[0]:
                            worst_exact = (ch[key], "%s %s %s" % (c["id"], gn, key))
            for why in IL.merge_test_failures(c.get("check")):
                ok = False
                lines.append("  %s: FAIL" % why)
        # the merge tests recomputed from the registers
        w, n = recheck_merge_tests(IL, P, stats, units)
        worst_mt, n_mt = max(worst_mt, w), n_mt + n
        if w > ACCEPT:
            ok = False
            lines.append("merge tests recomputed from the registers DIFFER from the recorded ones (%.2g)" % w)
        # independence
        for i, a in enumerate(P["contributions"]):
            for b in P["contributions"][:i]:
                if a["first"] < b["first"] + b["reps"] and b["first"] < a["first"] + a["reps"]:
                    ok = False
                    lines.append("replica numbers of %s and %s overlap" % (a["id"], b["id"]))
                a0, a1 = a["seed"] + a["first"], a["seed"] + a["first"] + a["reps"] - 1
                b0, b1 = b["seed"] + b["first"], b["seed"] + b["first"] + b["reps"] - 1
                if a0 <= b1 and b0 <= a1:
                    ok = False
                    lines.append("seeds of %s and %s overlap" % (a["id"], b["id"]))
        tot = IL.totals(stats, units)
        tok = tot == P["totals"]
        ok = ok and shape and tok
        print("part %s (kind %s): %d units in %d files%s; %d run(s): %s; totals %s" % (
            part, P["kind"], len(units), len(P["files"]), "" if shape else " (SHAPE DIFFERENT)", len(seeds),
            "; ".join(lines), "recomputed as recorded" if tok else "DIFFERENT: %s vs %s" % (tot, P["totals"])))
    print("merge tests: %d recomputed from the registers, largest relative difference from the recorded %.2g; "
          "smallest p of rule 7 (%s) %.3g (%s); with the errors taken as exact (not judged) %.3g (%s)" % (
              n_mt, worst_mt, IL.MERGE_RULE, worst_p[0], worst_p[1], worst_exact[0], worst_exact[1]))
    # ------------------------------------------------------------------------------------------- the replay
    skip = []
    replayed = []
    for part, P in orders["parts"].items():
        missing = [c["id"] for c in P["contributions"] if IL.archived_jobs(archive, part, c) is None]
        if missing:
            skip.append("the archive of the runs of part %s (%s, or $REBAR_INSTANTON_ARCHIVE) for the replay"
                        % (part, C.rel(archive)))
            print("part %s: no archive of %s under %s: replay not possible" % (part, ", ".join(missing), archive))
            continue
        rc, out, err = C.python(os.path.join(TOOLS, "ledger-replay.py"), "--part", part, "--archive", archive,
                                timeout=3600)
        last = [x for x in out.strip().splitlines() if x.startswith("replay of part")]
        print("  " + (last[-1] if last else (out.strip().splitlines() or [err.strip()])[-1]))
        if rc != 0:
            ok = False
            for line in out.strip().splitlines():
                if line.startswith("DIFFERENT"):
                    print("  " + line)
        else:
            replayed.append("%s from %s" % (part, C.rel(archive)))
    # ------------------------------------------------------------------------------ the refusals and --force
    fok, ftext = force_rules(IL, ledger, archive)
    print("the merge's refusals and --force (a copy of part %s): %s" % (FORCE_PART, ftext))
    if fok is None:
        skip.append(ftext)
    elif not fok:
        ok = False
    # ------------------------------------------------------------------------------------------- the assembly
    repro = []
    tmpdir = tempfile.mkdtemp(prefix="L19-")
    for part, P in orders["parts"].items():
        if P["kind"] in ("w1", "cured"):
            # the reduced units and the cured parts: no assembly of their own to hold to a reference; they enter those
            # of d3 and d4 (assembly.replace, assembly.cured), which are held below, and checks L29 and L31 hold their
            # comparisons with the stored units
            continue
        ref = os.path.join(DATA, REF[P["kind"]])
        paper = os.path.join(DATA, PAPER[P["kind"]])
        if P["kind"] == "d3" and not P.get("onept", {}).get("h025", {}).get("present"):
            skip.append("the one-point integrals of d3 in the ledger (%s/%s/onept-h025.txt.xz, IMPORT NEEDED: expected "
                        "SHA-256 %s)" % (C.rel(ledger), part,
                                         (P["onept"].get("h025", {}).get("expected_sha256") or "?")[:16]))
            print("part %s: its one-point integrals are not in the ledger: the assembly cannot be compared with %s"
                  % (part, C.rel(ref)))
            continue
        mine = os.path.join(tmpdir, "%s.json" % part)
        rc, out, err = C.python(os.path.join(TOOLS, "ledger-assemble.py"), "--part", part, "--quiet",
                                "--json", mine, "--compare", ref, timeout=3600)
        for line in out.strip().splitlines():
            if line.startswith("compare"):
                print("  " + line)
        m = re.search(r"compare: largest relative deviation (\S+) over (\d+) numbers", out)
        superseded = "SUPERSEDED" in out
        if rc != 0 or not m or (float(m.group(1)) > ACCEPT and not superseded):
            ok = False
            tail = (err.strip() or out.strip()).splitlines()
            print("  part %s: the assembly does not reproduce %s (%s)" % (
                part, C.rel(ref), tail[-1] if tail else "no output"))
            continue
        if superseded:
            # the frozen reference predates runs merged since: the assembly is then held to the replay of the
            # registers (above) and to what the paper reads (below); the comparison does not switch itself off
            # silently: the runs merged since the reference must be exactly those recorded in SUPERSEDED_BY, so that a
            # new run (or a reference refrozen) is a change of this file
            ms = re.search(r"the reference was computed from (.*?) and the ledger now holds (.*?): SUPERSEDED", out)
            since = sorted(set(ms.group(2).split(", ")) - set(ms.group(1).split(", "))) if ms else None
            if since != SUPERSEDED_BY.get(REF[P["kind"]]):
                ok = False
                print("  part %s: %s superseded by %s, where this check records %s: FAIL (update SUPERSEDED_BY, or "
                      "refreeze the reference)" % (part, C.rel(ref), since, SUPERSEDED_BY.get(REF[P["kind"]])))
            repro.append("%s superseded by the runs merged since, as recorded (%s; the replay and the paper's copy "
                         "hold)" % (C.rel(ref), ", ".join(since or [])))
        else:
            repro.append("%s to %.2g over %s numbers" % (C.rel(ref), float(m.group(1)), m.group(2)))
        # what the paper reads must be the ledger's assembly
        with open(mine) as fh:
            a = json.load(fh)
        with open(paper) as fh:
            b = json.load(fh)
        dev = LA.compare(a, b)
        w = max([d for d, n in dev.values()] or [0.0])
        nn = sum(n for d, n in dev.values())
        print("  %s against the assembly: largest relative deviation %.3g over %d numbers: %s" % (
            C.rel(paper), w, nn, "PASS" if w <= ACCEPT else "FAIL (make -C instanton ledger regenerates it)"))
        if w > ACCEPT:
            ok = False
        else:
            repro.append("%s = the assembly" % C.rel(paper))
    for name in os.listdir(tmpdir):
        os.remove(os.path.join(tmpdir, name))
    os.rmdir(tmpdir)
    # the units and cores taken as zero by symmetry (assembly.symmetry_zero): the rule tested on their sampled
    # estimates against zero (chi^2 / n within 5 sqrt(2 / n) + 0.1 of 1, the largest |z| below 4.5)
    for part, P in orders["parts"].items():
        if not P.get("assembly", {}).get("symmetry_zero"):
            continue
        with open(os.path.join(DATA, PAPER[P["kind"]])) as fh:
            js = json.load(fh)
        rec = js.get("symmetry_zero") if P["kind"] == "d4" else js.get("d3asm", {}).get("symmetry_zero")
        if rec is None:
            ok = False
            print("part %s: assembly.symmetry_zero, but %s has no record of it: FAIL" % (part, PAPER[P["kind"]]))
            continue
        good = all(rec[gn]["n"] == 0 or (abs(rec[gn]["chi2_n"] - 1) <= 5 * math.sqrt(2.0 / rec[gn]["n"]) + 0.1
                                         and rec[gn]["max_z"] <= 4.5) for gn in IL.GAUGES)
        ok = ok and good
        print("part %s: %d units and %d cores taken as zero by symmetry; their sampled estimates against zero: %s: %s"
              % (part, rec["units"], rec["cores"], "; ".join("%s n %d, chi^2/n %.3f, largest |z| %.2f" % (
                  gn, rec[gn]["n"], rec[gn]["chi2_n"], rec[gn]["max_z"]) for gn in IL.GAUGES),
                 "consistent" if good else "NOT CONSISTENT: FAIL"))
        repro.append("%s: %d + %d integrals zero by symmetry, their samples consistent with zero" % (
            part, rec["units"], rec["cores"]))
    print("time %.0f s" % (time.time() - t0))
    C.verdict("L19", ok, "%d files as recorded; %d parts: registers = manifests, runs independent, %d merge tests "
              "recomputed, p >= %.2g; replay %s; the merge's refusals and --force %s; assembly reproduces %s" % (
                  nfiles, len(orders["parts"]), n_mt, worst_p[0],
                  "identical (%s)" % ", ".join(replayed) if replayed else "not run",
                  "as documented" if fok else "not tested" if fok is None else "NOT AS DOCUMENTED",
                  "; ".join(repro) if repro else "nothing"), skip="; ".join(skip) if skip else None)


if __name__ == "__main__":
    main()

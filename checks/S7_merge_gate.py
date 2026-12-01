#!/usr/bin/env python3
# S7_merge_gate.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check S7: the merge gate of the ledger (rule 6 with the errors inflated by their own uncertainty) leaves the
# ten-loop ledger as it was, accepts the o6 production run against
# its pilot, refuses a shifted run, and a batch with a refused run merges the others.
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
"""S7 -- the merge gate: honest for heavy tails, untouched for the ten-loop ledger.

Claim (doc/LEDGER.md, "Merging a batch" rule 6 and "Heavy tails"): the merge test compares a run with the pool
through z = (v - V)/sqrt(e_eff^2 + E_eff^2), each error inflated by its own uncertainty, e_eff^2 = e^2 (1 + (kappa -
1)/(4 n)) (kappa the class's kurtosis, n its samples: the relative standard deviation of the error is about
sqrt((kappa - 1)/(4 n))).  The ten-loop orders (b, h, c: kappa/n ~ 1e-4 at ten loops, up to a few 1e-3 at seven) are
not affected:
their registers replay byte for byte and their recorded merge tests move by less than 5e-3 relative in chi^2
(measured: at most 2.0e-3, c7).  The production run of o6 (15466 classes, refused by the plain statistic with
chi^2/dof 1.061, p 8.4e-8 against a pilot whose classes sit at the 16384-sample floor with kurtosis up to 3.6e4)
passes against that pilot with the inflated statistic (chi^2/dof 1.050, p 9e-6); the pilot is taken from
the archive, since the ledger leaves a pilot out of an order with production runs ("Heavy tails", measure 3).  A
run shifted by 5 sigma_eff on 1% of its classes is refused.  A batch in which a run is refused merges the runs after it (the chunks written by the abandoned first pass are read again: the
register files of orders.json describe the files on disk until the transaction commits).

Inputs: ledger/ (orders.json, the registers), the archive of the runs next to it (ledger-archive/<order>/<id>.json.xz,
outside git; SKIP without it), integrators/tropical/data/lists.  (c) and (d) take the o6 production run from the archive (the
first o6 contribution whose seed is below the pilots' 900000) or, before it is merged, from $REBAR_O6_RUN (its run
JSON, plain or .xz, or the job's eos-results tarball), and its pilot from the archive (the archived o6 runs with a
seed of 900000 or more); SKIP for those parts without them.
What runs:
  (a) series/rebar-merge.py --replay into a scratch directory: every stats and weights file byte for byte;
  (b) the merge tests recorded in the manifests of the b/h/c orders against those the replay recomputed with the
      inflated statistic: the largest relative difference in chi^2 (must be < 5e-3) and every verdict the same (the
      s/o/x orders are reported too; their tests were recorded under the rules the entry says);
  (c) a scratch ledger holding the o6 pilot run(s) of the archive, the production run dry-run against it: rule 6
      must pass; its p-value is reported;
  (d) the production run with 1% of its tested classes shifted by 5 sigma_eff (the checkpoint dropped, a fresh seed),
      dry-run against the same pool: refused by rule 6;
  (e) a scratch ledger of b4 with rows = 8 (its 27 graphs in four chunks): the replica r1 merged, then the batch
      [r2 with omega_scale 1.0 (rule 1 fails), r3]: r2 refused, r3 accepted, --check and --replay clean.
PASS: (a) identical, (b) < 5e-3 and the same verdicts, (c) accepted with p > 1e-6, (d) refused, (e) as stated."""
import glob, json, math, os, re, shutil, sys, tarfile, tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the merge gate: the errors inflated by their own uncertainty leave the ten-loop ledger "
         "as it was (registers byte for byte, merge tests to 5e-3 with the same verdicts), the o6 production run passes "
         "against its pilot, a run shifted by 5 sigma_eff on 1% of its classes is refused, a batch with a refused run "
         "merges the others (doc/LEDGER.md rule 6, Heavy tails)")
QUICK = False   # the replay of the archive takes minutes
P_MIN = 1e-6
REL_MAX = 5e-3           # the largest relative change of a recorded b/h/c chi^2 under the inflated statistic (measured
                         # 2.0e-3, c7 replica 2, 2026-11-08: kappa/n of a seven-loop class is up to a few 1e-3)
PILOT_SEED = 900000      # the EOS pilots' seeds are 900000 + i (integrators/tropical/eos/README)
POLICY_KEYS = ("kind", "L", "list", "list_sha256", "graphs", "target_rel", "closed", "rows")
CONS = re.compile(r"consistency: chi2 ([0-9.e+-]+) / (\d+) classes \(chi2/dof ([0-9.e+-]+), p = ([0-9.e+-]+)\); largest \|z\| ([0-9.]+) "
                  r"\(Bonferroni p = ([0-9.e+-]+)\)")


def merge(ledger, archive, *args):
    st, so, se = C.python(os.path.join(C.SERIES, "rebar-merge.py"), "--ledger", ledger, "--archive", archive, *args)
    return st, so + se


def scratch_ledger(tmp, name, entry, rows=None):
    """a ledger directory with one planned order (the entry's policy keys) and no seeds"""
    RL = C.series_module("rebar_ledger")
    d = os.path.join(tmp, name)
    os.makedirs(d)
    e = {k: entry[k] for k in POLICY_KEYS if k in entry}
    if rows:
        e["rows"] = rows
    e["contributions"] = []
    e["status"] = RL.order_status(e)
    RL.write_if_changed(os.path.join(d, "orders.json"), RL.dump_json({"format": RL.FORMAT3, "orders": {RL.order_name(e["kind"], e["L"]): e}}))
    return d


def o6_production(RL, entry, archive):
    """(path of the o6 production run, [(archive path, id) of its pilot run(s)], source) or None.  The pilots are the
    archived o6 runs whose seed is PILOT_SEED or more: the archive keeps every run merged, also a pilot that the
    ledger left out of the order (doc/LEDGER.md "Heavy tails", measure 3)."""
    adir = os.path.dirname(RL.archive_path(C.LEDGER, "o6", "x", archive))
    seeds = [(f[:-len(".json.xz")], re.search(r"-seed(\d+)\.json\.xz$", f)) for f in sorted(os.listdir(adir))] if os.path.isdir(adir) else []
    pool = [(os.path.join(adir, cid + ".json.xz"), cid) for cid, m in seeds if m and int(m.group(1)) >= PILOT_SEED]
    if not pool:
        return None
    for c in entry.get("contributions", []):
        if re.match(r"^\d+$", str(c["seed"])) and int(c["seed"]) < PILOT_SEED:
            return RL.archive_path(C.LEDGER, "o6", c["id"], archive), pool, "the archive (%s)" % c["id"]
    p = os.environ.get("REBAR_O6_RUN")
    if p and os.path.exists(p):
        return p, pool, "$REBAR_O6_RUN"
    return None


def unpack_run(path, tmp):
    """a run JSON as given, or runs/*.json out of a results tarball"""
    if not path.endswith(".tar.gz"):
        return path
    with tarfile.open(path) as tf:
        names = [m for m in tf.getmembers() if re.match(r"^runs/[^/]+\.json$", m.name)]
        if not names:
            raise RuntimeError("%s holds no runs/*.json" % path)
        tf.extract(names[0], tmp)
        return os.path.join(tmp, names[0].name)


def main():
    RL = C.series_module("rebar_ledger")
    MG = C.load("rebar_merge", os.path.join(C.SERIES, "rebar-merge.py"))
    top = RL.load_orders(C.LEDGER)
    if top.get("format") != RL.FORMAT3:
        C.verdict("S7", True, "%s is a format-1 ledger" % C.rel(C.LEDGER), skip="a format-3 ledger (doc/LEDGER.md)")
    archive = RL.archive_dir(C.LEDGER)
    if not os.path.isdir(archive):
        print("no archive at %s: nothing of (a)-(e) can run" % archive)
        C.verdict("S7", True, "the archive of the runs is not here", skip="the archive of the runs (%s)" % C.rel(archive))
    tmp = tempfile.mkdtemp(prefix="rebar-S7-")
    ok, parts = True, []
    try:
        # (a) the registers replay byte for byte; (b) the recorded merge tests against the recomputed ones
        out = os.path.join(tmp, "replay")
        st, text = merge(C.LEDGER, archive, "--replay", out)
        lines = [x for x in text.strip().splitlines() if x.startswith("replay of")]
        last = lines[-1] if lines else text.strip()[-400:]
        print("(a) rebar-merge.py --replay: %s" % last)
        same = st == 0 and "identical to the ledger, bit for bit" in last
        ok = ok and same
        parts.append("registers %s" % ("identical" if same else "DIFFERENT"))
        if os.path.exists(os.path.join(out, "orders.json")):
            rep = RL.load_orders(out)
            worst = {}
            for o, e in top["orders"].items():
                kind = e["kind"]
                group = "b/h/c" if kind in RL.RG_KINDS else "s/o/x"
                by = {c["id"]: c for c in rep["orders"].get(o, {}).get("contributions", [])}
                for c in e.get("contributions", []):
                    a, b = c.get("check_detail") or {}, (by.get(c["id"]) or {}).get("check_detail") or {}
                    if not a.get("dof"):
                        continue
                    rel = abs(a["chi2"] - b.get("chi2", float("nan"))) / a["chi2"] if a["chi2"] else (0.0 if not b.get("chi2") else float("inf"))
                    bad = lambda d: not d or d.get("p", 0) < P_MIN or d.get("p_bonferroni", 0) < P_MIN
                    w = worst.setdefault(group, [0, 0.0, None, []])
                    w[0] += 1
                    if not rel <= w[1]:
                        w[1], w[2] = rel, "%s %s" % (o, c["id"])
                    if bad(a) != bad(b):
                        w[3].append(c["id"])
            for g in ("b/h/c", "s/o/x"):
                if g in worst:
                    n, rel, who, verd = worst[g]
                    print("(b) %s: %d recorded merge tests; largest relative difference in chi^2 %.2e (%s); verdicts %s" % (
                        g, n, rel, who, "all the same" if not verd else "DIFFER for " + ", ".join(verd)))
            n, rel, who, verd = worst.get("b/h/c", [0, 0.0, None, []])
            same_verdicts = not verd and not worst.get("s/o/x", [0, 0, 0, []])[3]
            ok = ok and rel < REL_MAX and same_verdicts
            parts.append("%d b/h/c merge tests reproduced to %.1e relative in chi^2 (%s %.0e), verdicts %s" % (
                n, rel, "<" if rel < REL_MAX else ">=", REL_MAX, "unchanged" if same_verdicts else "CHANGED"))
        else:
            ok = False
            parts.append("no replayed orders.json")
        shutil.rmtree(out, ignore_errors=True)
        # (c) the o6 production run against the contributions before it; (d) the shifted run
        prod = o6_production(RL, top["orders"].get("o6", {}), archive) if "o6" in top["orders"] else None
        skip = None
        if not prod:
            print("(c, d) not run: no o6 pilot in the archive, or no o6 production run in it and no $REBAR_O6_RUN")
            skip = "the o6 pilot and production runs (in the archive once merged, or $REBAR_O6_RUN)"
        else:
            path, pool, source = prod
            run = unpack_run(path, tmp)
            d = scratch_ledger(tmp, "o6-pool", top["orders"]["o6"])
            arch = os.path.join(tmp, "o6-archive")
            for p, cid in pool:
                st, text = merge(d, arch, "--force", "--id", cid, p)
                if st > 1:
                    raise RuntimeError("the pool of o6 could not be built: %s" % text[-500:])
            e6 = RL.load_orders(d)["orders"]["o6"]
            print("(c) pool: %d o6 pilot run(s) from the archive, %d classes pooled, %s; the production run from %s" % (
                len(pool), e6.get("classes") or 0, RL.fmt_ve(e6["sum"], e6["err"]) if e6.get("sum") else "no sum", source))
            st, text = merge(d, arch, "--dry-run", run)
            m = CONS.search(text)
            would = "dry run: would merge" in text and "FAIL" not in text
            print("(c) %s" % (m.group(0) if m else text.strip()[-300:]))
            print("(c) verdict: %s (status %d)" % ("accepted" if would else "REFUSED", st))
            p6 = float(m.group(4)) if m else float("nan")
            ok = ok and would and st == 0 and p6 > P_MIN
            parts.append("o6 production against its pilot: %s, chi^2/dof %s, p %s, Bonferroni p %s" % (
                "accepted" if would else "REFUSED", m.group(3) if m else "?", m.group(4) if m else "?", m.group(6) if m else "?"))
            # (d) every 100th tested class shifted by 5 sigma_eff
            R = RL.read_contribution(run)
            R.pop("checkpoint", None)
            R["seed"] = "999999"
            poolc = {r["nickel"]: r for r in RL.iter_classes(d, "o6", fields=("nickel", "value", "error", "kurtosis", "n"))}
            tested = [c for c in R["classes"] if c.get("n") and c["nickel"] in poolc]
            shifted = 0
            for c in tested[::100]:
                q = poolc[c["nickel"]]
                e2 = (c["pref"] * c["sd_w"]) ** 2 / c["n"] * MG.inflation(c.get("kurtosis"), c["n"])
                E2 = q["error"] ** 2 * MG.inflation(q.get("kurtosis"), q.get("n"))
                c["mean_w"] += 5 * math.sqrt(e2 + E2) / c["pref"]
                shifted += 1
            bad = os.path.join(tmp, "o6-shifted.json")
            with open(bad, "w") as fh:
                json.dump(R, fh)
            del R
            st, text = merge(d, arch, "--dry-run", bad)
            m = CONS.search(text)
            refused = "inconsistent with the ledger" in text and st == 1
            print("(d) %d of %d tested classes shifted by 5 sigma_eff: %s" % (shifted, len(tested), m.group(0) if m else text.strip()[-300:]))
            print("(d) verdict: %s" % ("refused by rule 6" if refused else "NOT REFUSED"))
            ok = ok and refused
            parts.append("1%% of the classes shifted by 5 sigma_eff: %s (chi^2/dof %s, p %s)" % (
                "refused" if refused else "NOT refused", m.group(3) if m else "?", m.group(4) if m else "?"))
        # (e) a batch with a refused run on a multi-chunk order
        b4 = top["orders"].get("b4", {})
        reps = {}
        for c in b4.get("contributions", []):
            m = re.search(r"-(r[123])-seed", c["id"])
            if m and m.group(1) not in reps:
                reps[m.group(1)] = RL.archive_path(C.LEDGER, "b4", c["id"], archive)
        if len(reps) < 3 or not all(os.path.exists(p) for p in reps.values()):
            print("(e) not run: the b4 replicas r1, r2, r3 are not in the archive")
            skip = skip or "the archived b4 replicas r1-r3"
        else:
            d = scratch_ledger(tmp, "b4-chunks", b4, rows=8)
            arch = os.path.join(tmp, "b4-archive")
            st1, t1 = merge(d, arch, reps["r1"])
            R = RL.read_contribution(reps["r2"])
            R["omega_scale"] = 1.0
            r2 = os.path.join(tmp, "r2-tampered.json")
            with open(r2, "w") as fh:
                json.dump(R, fh)
            del R
            st2, t2 = merge(d, arch, r2, reps["r3"])
            files = [f["file"] for f in RL.load_orders(d)["orders"]["b4"].get("files", {}).get("stats", [])]
            acc = [l for l in t2.splitlines() if l.startswith("accepted")]
            ref = [l for l in t2.splitlines() if l.startswith("refused")]
            st3, t3 = merge(d, arch, "--check")
            st4, t4 = merge(d, arch, "--replay")
            good = (st1 == 0 and st2 == 1 and len(acc) == 1 and "seed5003" in acc[0] and len(ref) == 1 and "omega_scale" in t2
                    and "LedgerError" not in t2 and len(files) >= 3 and st3 == 0 and st4 == 0 and "bit for bit" in t4)
            print("(e) b4 with rows = 8: %d stats chunks; r1 merged (status %d); batch [r2 tampered, r3]: status %d, %d accepted (%s), %d refused%s; "
                  "--check %s; --replay %s" % (len(files), st1, st2, len(acc), acc[0].split()[1] if acc else "-", len(ref),
                                               "; LedgerError" if "LedgerError" in t2 else "", "ok" if st3 == 0 else "FAILED",
                                               "identical" if st4 == 0 else "DIFFERENT"))
            ok = ok and good
            parts.append("a batch with a refused run on a four-chunk order merges the other run (%s)" % ("yes" if good else "NO"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    C.verdict("S7", ok, "; ".join(parts), skip=skip)


if __name__ == "__main__":
    main()

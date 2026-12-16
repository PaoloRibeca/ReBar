#!/usr/bin/env python3
# ledger-merge.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Opens a part of the instanton ledger (instanton/ledger/README.md), imports its assembly inputs, and folds a run of
# d3prod (its jobs' output directories or results tarballs) into the part's registers: the run is checked against the
# part (bundle, kernel table, sampler settings, lists, seeds and replica numbers, completeness, self-tests, the merge
# test against the runs before it), archived as received outside git with its SHA-256, and its per-unit registers
# become a column group of the stats files; orders.json records the contribution.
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
"""ledger-merge.py -- open a part, import its inputs, fold a run into the instanton ledger.

usage: ledger-merge.py --part PART --open SPEC.json [--ledger DIR]
       ledger-merge.py --part PART --import SPEC.json [--ledger DIR]
       ledger-merge.py --part PART [--id ID] [--package NAME=SHA256] [--note TEXT] [--allow-partial] [--force]
                       [--no-archive] [--ledger DIR] [--archive DIR] [--scratch DIR] JOBDIR|TARBALL [...]

SPEC.json (--open): kind (d3 | d4 | w1 | cured), accepts (the PART values of settings.txt the part takes), list (the production
list, copied into <part>/inputs/), list_from, bundle {sha256, label, q, ...}, kernel {file, sha256, h, nr, nth, svar,
hsub, mu}, sampler (the settings string of results.txt), assembly (the choices ledger-assemble.py reads).
SPEC.json (--import): inputs {name: {path, from, xz}}, onept {table: {path, from} | {expected_sha256, from}} (a path
whose SHA-256 is not the one expected, by the spec or by the part's entry, is refused), tablecorr {path | file, key,
from, runs}, assembly.
A run: the job directories (settings.txt, list.txt, bundle/bundle.txt, launch.log, prod/{state.txt,results.txt,run.log})
or results tarballs (extracted into --scratch).  The rules are in instanton/ledger/README.md, 'Merging a run': a
failed rule refuses the run; --force merges it in spite of rules 3 to 7 (recorded in the manifest), never of rules 1
and 2, a seed base already merged or an id merged with other files (then nothing is merged, exit 1); --allow-partial
takes fewer jobs than NJOBS and units with fewer than REPS complete replicas (the incomplete replicas are dropped, as
the assemblers do), never a state file with a line cut short or a compressed one that ends early (truncated or
corrupt: refused).  A partial merge is final: the complete run can be folded neither under the same id (other files)
nor under a new one (its replicas and seeds overlap).  The id defaults to <yyyymmdd of the first job's
start>-<part>-seed<SEED>.  Exit status: 0 merged (with --force too) or nothing to do, 1 refused or an error.  The
ledger defaults to instanton/ledger, the archive to $REBAR_INSTANTON_ARCHIVE or ../instanton-ledger-archive next to
the repository root (in a git worktree, next to the main repository when the worktree has none)."""
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instanton_ledger as IL  # noqa: E402


def main(argv):
    o = dict(part="", open="", **{"import": ""}, id="", package="", note="", ledger=IL.LEDGER, archive=IL.ARCHIVE,
             scratch="")
    flags = {"allow-partial": False, "force": False, "no-archive": False}
    args = []
    k = 0
    while k < len(argv):
        a = argv[k]
        if a.startswith("--") and a[2:] in flags:
            flags[a[2:]] = True
            k += 1
        elif a.startswith("--") and a[2:] in o:
            if k + 1 >= len(argv):
                raise SystemExit(__doc__)
            o[a[2:]] = argv[k + 1]
            k += 2
        elif a.startswith("--"):
            raise SystemExit("unknown option %s\n%s" % (a, __doc__))
        else:
            args.append(a)
            k += 1
    if not o["part"]:
        raise SystemExit(__doc__)
    if o["open"]:
        entry = IL.open_part(o["ledger"], o["part"], IL.load_json(o["open"]))
        print("part %s opened: kind %s, %d units in %d file(s), list %s" % (
            o["part"], entry["kind"], entry["list"]["units"], len(entry["files"]), entry["list"]["sha256"][:16]))
        return 0
    if o["import"]:
        entry = IL.import_inputs(o["ledger"], o["part"], IL.load_json(o["import"]))
        for name, rec in entry["inputs"].items():
            print("input %s: %s %s" % (name, rec["file"], rec["sha256"][:16]))
        for table, rec in entry["onept"].items():
            print("onept %s: %s %s" % (table, rec["file"], rec["sha256"][:16] if rec.get("present") else
                                       "NOT PRESENT (expected %s)" % (rec.get("expected_sha256") or "?")[:16]))
        if entry.get("tablecorr"):
            print("tablecorr: %s %s (key %s)" % (entry["tablecorr"]["file"], entry["tablecorr"]["sha256"][:16],
                                                 entry["tablecorr"]["key"]))
        return 0
    if not args:
        raise SystemExit(__doc__)
    package = None
    if o["package"]:
        name, _, sha = o["package"].partition("=")
        package = dict(name=name, sha256=sha)
    scratch = o["scratch"] or None
    tmp = tempfile.mkdtemp(prefix="ledger-merge-", dir=scratch)
    try:
        jobs = IL.open_jobs(args, tmp)
        jobs.sort(key=lambda j: j.job())
        status, out = IL.merge_run(o["ledger"], o["archive"], o["part"], jobs, cid=o["id"] or None, package=package,
                                   note=o["note"], allow_partial=flags["allow-partial"], force=flags["force"],
                                   do_archive=not flags["no-archive"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.stdout.write("\n".join(out) + "\n")
    return 0 if status in ("merged", "noop", "forced") else 1


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except IL.LedgerError as e:
        sys.stderr.write("ledger-merge.py: %s\n" % e)
        sys.exit(1)

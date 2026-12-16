#!/usr/bin/env python3
# ledger-replay.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Rebuilds a part of the instanton ledger from the archive (instanton/ledger/README.md): an empty part opened from
# the same list and description, every archived contribution folded in manifest order by the merge itself, and the
# result compared with the ledger byte for byte (every units- and stats- file) and entry by entry (the manifest,
# the time of the merge excluded).  The ledger is a function of the archive, or this tool says where it is not.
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
"""ledger-replay.py -- rebuild a part from the archive and compare it with the ledger.

usage: ledger-replay.py --part PART [--ledger DIR] [--archive DIR] [--scratch DIR] [--keep]

Exit status 0: every file and manifest entry reproduced; 1: a difference (listed); 2: the archive of a contribution
is not there (nothing compared).  --keep leaves the rebuilt ledger in the scratch directory (printed)."""
import os
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instanton_ledger as IL  # noqa: E402

SKIP_KEYS = ("merged_utc",)


def replay(ledger, archive, part, scratch=None, keep=False, say=print):
    orders = IL.load_orders(ledger)
    if part not in orders["parts"]:
        raise IL.LedgerError("part %s is not in the ledger" % part)
    P = orders["parts"][part]
    missing = [c["id"] for c in P["contributions"] if IL.archived_jobs(archive, part, c) is None]
    if missing:
        say("the archive %s has no copy of: %s" % (archive, ", ".join(missing)))
        return 2
    tmp = tempfile.mkdtemp(prefix="ledger-replay-", dir=scratch)
    try:
        spec = dict(kind=P["kind"], accepts=P["accepts"],
                    list=os.path.join(IL.part_dir(ledger, part), P["list"]["file"]),
                    list_from=P["list"].get("from", ""), bundle=P["bundle"], kernel=P["kernel"],
                    sampler=P["sampler"], assembly=P.get("assembly", {}))
        IL.open_part(tmp, part, spec)
        o2 = IL.load_orders(tmp)
        for k in ("inputs", "onept", "tablecorr"):
            o2["parts"][part][k] = P.get(k, {})
        IL.save_orders(tmp, o2)
        for c in P["contributions"]:
            jobs = IL.archived_jobs(archive, part, c)
            jobs.sort(key=lambda j: j.job())
            status, out = IL.merge_run(tmp, archive, part, jobs, cid=c["id"], package=c.get("package"),
                                       note=c.get("note", ""),
                                       allow_partial=bool(c.get("warnings")) or not c["complete"],
                                       force=c.get("forced", False), do_archive=False, replay=True)
            say("  %s: %s" % (c["id"], status))
            if status not in ("merged", "forced"):
                for line in out:
                    say("    " + line)
                return 1
        Q = IL.load_orders(tmp)["parts"][part]
        badf, badm = [], []
        mine = {f["name"]: f for f in Q["files"]}
        for f in P["files"]:
            g = mine.get(f["name"])
            a = IL.sha256_file(os.path.join(IL.part_dir(ledger, part), f["name"]))
            b = IL.sha256_file(os.path.join(IL.part_dir(tmp, part), f["name"])) if g else None
            if g is None or a != b or f["sha256"] != a or g["sha256"] != b:
                badf.append("%s: ledger %s (orders.json %s), replay %s" % (f["name"], a[:16], f["sha256"][:16],
                                                                            (b or "missing")[:16]))
        if len(mine) != len(P["files"]):
            badf.append("the replay wrote %d files, the ledger has %d" % (len(mine), len(P["files"])))
        if len(Q["contributions"]) != len(P["contributions"]):
            badm.append("%d contributions replayed of %d" % (len(Q["contributions"]), len(P["contributions"])))
        for a, b in zip(P["contributions"], Q["contributions"]):
            for k in a:
                if k in SKIP_KEYS:
                    continue
                x, y = a[k], b.get(k)
                if k == "jobs":           # the archive names a job j<k>, the run as received by its directory
                    x = [dict((kk, v) for kk, v in j.items() if kk != "name") for j in x]
                    y = [dict((kk, v) for kk, v in j.items() if kk != "name") for j in (y or [])]
                if x != y:
                    badm.append("contribution %s: %s differs (ledger %r, replay %r)" % (
                        a["id"], k, str(x)[:60], str(y)[:60]))
        if P["totals"] != Q["totals"]:
            badm.append("totals differ: ledger %s, replay %s" % (P["totals"], Q["totals"]))
        bad = badf + badm
        for line in bad:
            say("DIFFERENT: " + line)
        say("replay of part %s: %d contribution(s), %d file(s) %s, manifest %s" % (
            part, len(P["contributions"]), len(P["files"]), "identical" if not badf else "DIFFERENT",
            "identical (merged_utc and the jobs' directory names excluded)" if not badm else "DIFFERENT (see above)"))
        if keep:
            say("rebuilt ledger kept in %s" % tmp)
        return 1 if bad else 0
    finally:
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)


def main(argv):
    o = dict(part="", ledger=IL.LEDGER, archive=IL.ARCHIVE, scratch="")
    keep = False
    k = 0
    while k < len(argv):
        a = argv[k]
        if a == "--keep":
            keep = True
            k += 1
        elif a.startswith("--") and a[2:] in o and k + 1 < len(argv):
            o[a[2:]] = argv[k + 1]
            k += 2
        else:
            raise SystemExit(__doc__)
    if not o["part"]:
        raise SystemExit(__doc__)
    return replay(o["ledger"], o["archive"], o["part"], o["scratch"] or None, keep)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except IL.LedgerError as e:
        sys.stderr.write("ledger-replay.py: %s\n" % e)
        sys.exit(1)

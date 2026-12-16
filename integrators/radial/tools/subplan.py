#!/usr/bin/env python3
# subplan.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# A self-contained sub-plan of a leaf plan, for tests: the chosen tables with all their descendants, renumbered in
# the plan's order (children first), and the D lines whose tables are all among them (renumbered T<k>), from the plan
# itself or from a D-only plan that uses its tables.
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
"""subplan.py PLAN IDS OUT [--dets N] [--donly FILE OUT2 N2] [--map MAP]
  IDS: comma list of table ids of PLAN (with their descendants);
  OUT: the sub-plan (tables renumbered 0.., at most N of PLAN's D lines that use only those tables, default all);
  --donly: at most N2 D lines of the D-only plan FILE that use only those tables, renumbered, to OUT2 (D lines only);
  --map: 'old new' per table."""
import sys


def main(argv):
    opt, args, i = {}, [], 0
    while i < len(argv):
        if argv[i] == "--dets" or argv[i] == "--map":
            opt[argv[i]] = argv[i + 1]
            i += 2
        elif argv[i] == "--donly":
            opt["--donly"] = argv[i + 1:i + 4]
            i += 4
        else:
            args.append(argv[i])
            i += 1
    plan, ids, out = args
    tl, dl = {}, []
    for line in open(plan):
        p = line.split()
        if p and p[0] == "T":
            tl[int(p[1])] = p
        elif p and p[0] == "D":
            dl.append(p)
    keep = set()
    stack = [int(x) for x in ids.split(",")]
    while stack:
        k = stack.pop()
        if k in keep:
            continue
        keep.add(k)
        if tl[k][8] != "-":
            stack += [int(x) for x in tl[k][8].split(",")]
    new = {k: j for j, k in enumerate(sorted(keep))}

    def remap_weight(w):
        out = []
        for x in w.split("*"):
            if x.startswith("T"):
                if int(x[1:]) not in new:
                    return None
                out.append("T%d" % new[int(x[1:])])
            else:
                out.append(x)
        return "*".join(out)

    def dlines(src, n):
        res = []
        for p in src:
            w = remap_weight(p[2])
            if w is not None and any(x.startswith("T") for x in p[2].split("*")):
                res.append("D %s %s %s" % (p[1], w, p[3]))
            if len(res) >= n:
                break
        return res
    lines = ["# subplan.py %s %s: %d tables" % (plan, ids, len(keep))]
    for k in sorted(keep):
        p = list(tl[k])
        p[1] = str(new[k])
        if p[8] != "-":
            p[8] = ",".join(str(new[int(x)]) for x in p[8].split(","))
        lines.append(" ".join(p))
    lines += dlines(dl, int(opt.get("--dets", 10 ** 9)))
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    if "--donly" in opt:
        fn, out2, n2 = opt["--donly"]
        src = [line.split() for line in open(fn) if line.startswith("D ")]
        with open(out2, "w") as fh:
            fh.write("# subplan.py %s: D lines of %s on its tables\n" % (out, fn))
            fh.write("".join(x + "\n" for x in dlines(src, int(n2))))
    if "--map" in opt:
        with open(opt["--map"], "w") as fh:
            fh.write("".join("%d %d\n" % (k, new[k]) for k in sorted(keep)))
    print("%s: %d tables, %d D lines" % (out, len(keep), sum(1 for x in lines if x.startswith("D "))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

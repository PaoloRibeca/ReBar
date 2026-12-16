#!/usr/bin/env python3
# leafcmp.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The tables two leaf-table files have in common (whole-plan RBLEAF3 or part RBLEAFP1 files, in any combination),
# compared node by node: how many are bitwise identical, and per table the largest |F_a - F_b| over both gauges
# relative to the table's max |F| (the grids must agree).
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
"""leafcmp.py A B [--map FILE] [--tol T] [--all]: tables of A and B with the same id (or B's id = map[A's id]:
FILE has lines 'idA idB'); prints the summary (and every table with --all); exit 1 if a common table differs by more
than T relative (default 0: bitwise)."""
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leafio  # noqa: E402


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    opt = {}
    i = 0
    while i < len(argv):
        if argv[i] in ("--map", "--tol"):
            opt[argv[i]] = argv[i + 1]
            args.remove(argv[i + 1])
            i += 2
        else:
            opt[argv[i]] = True
            i += 1
    a, b = leafio.load(args[0]), leafio.load(args[1])
    for key in ("n", "im", "blk", "h", "c"):
        if a[key] != b[key]:
            print("grids differ: %s %r against %r" % (key, a[key], b[key]))
            return 1
    mp = {k: k for k in a["ids"]}
    if "--map" in opt:
        mp = {}
        for line in open(opt["--map"]):
            p = line.split()
            if p and not p[0].startswith("#"):
                mp[int(p[0])] = int(p[1])
    tol = float(opt.get("--tol", 0))
    common = [k for k in a["ids"] if k in mp and mp[k] in b["v"]]
    same, worst, wk = 0, 0.0, None
    for k in common:
        va, vb = a["v"][k], b["v"][mp[k]]
        if a["kappa"][k] != b["kappa"][mp[k]]:
            print("table %d: kappa %d against %d" % (k, a["kappa"][k], b["kappa"][mp[k]]))
            return 1
        if va == vb:
            same += 1
        m = a["m"]
        rel = 0.0
        for g in (0, 1):
            mx = max(abs(x) for x in va[g * m:(g + 1) * m]) or 1.0
            d = max(abs(x - y) for x, y in zip(va[g * m:(g + 1) * m], vb[g * m:(g + 1) * m]))
            rel = max(rel, d / mx)
        if "--all" in opt:
            print("T%d -> T%d kappa %d: max |dF|/max|F| %.3e" % (k, mp[k], a["kappa"][k], rel))
        if rel > worst or wk is None:
            worst, wk = rel, k
    print("%d common tables (%d in A, %d in B): %d bitwise identical; largest relative difference %.3e (table %s)"
          % (len(common), len(a["ids"]), len(b["ids"]), same, worst, wk))
    return 0 if common and worst <= tol else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

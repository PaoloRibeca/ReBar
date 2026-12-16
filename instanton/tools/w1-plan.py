#!/usr/bin/env python3
# w1-plan.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The self-contained leaf plan of a reduction (w1-reduce.py's output directory; instanton/ledger/README.md, 'Reduced
# units'): from the existing global plan, the tables the reduced units need (those of their cores, of the one-point
# lines and of the combined tables, and recursively their children), renumbered 0, 1, ... children first (the
# existing ones in their order, then the new ones), so that integrators/radial builds exactly these; the cores, the
# one-point lines and the recipe rewritten with the new ids, the combined table C<k> becoming T<N + j>, j the position
# of C<k> in the recipe (N the plan's tables: integrators/radial/tools/lfcombine.py appends them in recipe order).
# --core-ids BASE writes the reduction with the cores' ids of the list of the ledger's part (S<BASE + k>), as the
# part's input 'reduction' holds it; --all-new takes every new table of the reduction, used or not, as the first run
# (the part w1) did.
#   w1-plan.py PLAN REDDIR OUTDIR [--core-ids BASE] [--all-new]
# Writes OUTDIR/plan.txt (T and D lines), recipe.txt, keys.txt, decomp.txt, idmap.txt ('old new').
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
import lzma
import os
import re
import shutil
import sys


def tlines(path):
    out = {}
    op = lzma.open if path.endswith(".xz") else open
    with op(path, "rt") as fh:
        for line in fh:
            p = line.split()
            if p and p[0] == "T":
                out[int(p[1])] = p
    return out


def main():
    plan, red, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    T = tlines(plan) if plan else {}
    new = tlines(os.path.join(red, "plan-new.txt"))
    T.update(new)
    D = [l.split() for l in open(os.path.join(red, "plan-new.txt")) if l.startswith("D ")]
    keys = [l.split(None, 1) for l in open(os.path.join(red, "keys.txt")) if l.strip()]
    rec = [l.rstrip("\n") for l in open(os.path.join(red, "recipe.txt")) if l.strip() and not l.startswith("#")]
    need = set()

    def add(k):
        if k in need:
            return
        need.add(k)
        if T[k][8] != "-":
            for c in T[k][8].split(","):
                add(int(c))
    for text in [k[1] for k in keys] + [" ".join(d[2:]) for d in D] + rec:
        for m in re.findall(r"T(\d+)", text):
            add(int(m))
    if "--all-new" in sys.argv:
        for k in new:
            add(k)
    order = sorted(need)
    idmap = {o: n for n, o in enumerate(order)}
    N = len(order)
    # the combined tables are appended in recipe order: C<k> is T<N + its position> (a filtered recipe, e.g.
    # w1-supplement.py's, keeps only some of the names, so the position is not k)
    cpos = {int(r.split("=", 1)[0].strip()[1:]): j for j, r in enumerate(rec)}

    def sub(text):
        text = re.sub(r"T(\d+)", lambda m: "T%d" % idmap[int(m.group(1))], text)
        return re.sub(r"C(\d+)", lambda m: "T%d" % (N + cpos[int(m.group(1))]), text)
    with open(os.path.join(out, "plan.txt"), "w") as fh:
        fh.write("# w1-plan.py: %d leaf tables (%d existing, %d new), %d one-point lines; combined tables from "
                 "T%d\n" % (
            N, sum(1 for k in order if k not in new), sum(1 for k in order if k in new), len(D), N))
        for o in order:
            p = list(T[o])
            p[1] = str(idmap[o])
            if p[8] != "-":
                p[8] = ",".join(str(idmap[int(c)]) for c in p[8].split(","))
            fh.write(" ".join(p) + "\n")
        for d in D:
            fh.write("D %s %s %s\n" % (d[1], sub(d[2]), d[3]))
    with open(os.path.join(out, "recipe.txt"), "w") as fh:
        for r in rec:
            name, expr = r.split("=", 1)
            fh.write("%s = %s\n" % (name.strip(), re.sub(r"T(\d+)", lambda m: "T%d" % idmap[int(m.group(1))],
                                                       expr.strip())))
    with open(os.path.join(out, "keys.txt"), "w") as fh:
        for j, k in keys:
            fh.write("%s %s\n" % (j, sub(k.strip())))
    with open(os.path.join(out, "idmap.txt"), "w") as fh:
        for o in order:
            fh.write("%d %d\n" % (o, idmap[o]))
    if "--core-ids" not in sys.argv:
        shutil.copy(os.path.join(red, "decomp.txt"), os.path.join(out, "decomp.txt"))
    else:
        base = int(sys.argv[sys.argv.index("--core-ids") + 1])
        with open(os.path.join(out, "decomp.txt"), "w") as fh:
            fh.write("# part id coef factors: the reduced form of a unit of d3 or d4, a sum of terms coef x prod Q<k> "
                     "(the one-point integral k) x S<id> (at most one: the core id of the list, %d + k)\n" % base)
            for line in open(os.path.join(red, "decomp.txt")):
                p = line.split()
                if p and not p[0].startswith("#"):
                    fh.write(" ".join(p[:3] + [("S%d" % (base + int(f[1:]))) if f[0] == "S" else f for f in p[3:]])
                             + "\n")
    print("w1-plan: %d tables (%d existing, %d new), %d one-point lines, %d keys, %d combined tables -> %s" % (
        N, sum(1 for k in order if k not in new), len(new), len(D), len(keys), len(rec), out))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# w1-supplement.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The second reduction of the instanton ledger as a supplement to the first (instanton/ledger/README.md, 'Reduced
# units'): from w1-reduce.py's reduction of every unit (rules 2) the units that the first reduction (rules 1, the part
# w1) did not reduce, or that a rule of the second (an R-held leaf or an l = 2 table: units-reduced.txt's flag)
# reduces further, with only the one-point lines, cores and combined tables they use (w1-plan.py then takes the
# tables in use): the part w1s; and the cores of the first that only the supplement's units used (their samples are
# then not used: for every unit the assembly takes the first part of its replace list that holds it).
#   w1-supplement.py RED2 V1DECOMP V1KEYS OUTDIR
# Writes OUTDIR/{plan-new.txt, keys.txt, recipe.txt, decomp.txt, units.txt, superseded-v1-keys.txt} and prints counts.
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
import collections
import os
import re
import sys


def main():
    red, v1dec, v1keys, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    v1 = collections.defaultdict(list)
    for line in open(v1dec):
        p = line.split()
        if p and not p[0].startswith("#"):
            v1[p[0], int(p[1])].append(p[3:])
    flag = {}
    for line in open(os.path.join(red, "units-reduced.txt")):
        p = line.split()
        if p and not p[0].startswith("#"):
            flag[p[0], int(p[1])] = p[2] == "1"
    supp = {k for k, f in flag.items() if f or k not in v1}
    dec = [l.split() for l in open(os.path.join(red, "decomp.txt")) if l.strip() and not l.startswith("#")]
    dec = [p for p in dec if (p[0], int(p[1])) in supp]
    qs = {int(f[1:]) for p in dec for f in p[3:] if f.startswith("Q")}
    ss = {int(f[1:]) for p in dec for f in p[3:] if f.startswith("S")}
    keys = {}
    for line in open(os.path.join(red, "keys.txt")):
        j, k = line.split()
        if int(j) in ss:
            keys[int(j)] = k
    cs = {int(m) for k in keys.values() for m in re.findall(r"C(\d+)", k)}
    rec = [l.rstrip("\n") for l in open(os.path.join(red, "recipe.txt")) if l.strip() and not l.startswith("#")]
    with open(os.path.join(out, "plan-new.txt"), "w") as fh:
        for line in open(os.path.join(red, "plan-new.txt")):
            p = line.split()
            if p and p[0] == "D" and int(p[1]) not in qs:
                continue
            fh.write(line)
    with open(os.path.join(out, "keys.txt"), "w") as fh:
        for j in sorted(keys):
            fh.write("%d %s\n" % (j, keys[j]))
    with open(os.path.join(out, "recipe.txt"), "w") as fh:
        fh.write("# w1-supplement.py: the combined tables the supplement's keys use (names as in version 2's "
                 "reduction)\n")
        for r in rec:
            if int(r.split("=")[0].strip()[1:]) in cs:
                fh.write(r + "\n")
    with open(os.path.join(out, "decomp.txt"), "w") as fh:
        fh.write("# part id coef factors (version 2, the supplement's units)\n")
        for p in dec:
            fh.write(" ".join(p) + "\n")
    with open(os.path.join(out, "units.txt"), "w") as fh:
        fh.write("# part id in_v1 (the supplement's units: 1 = it supersedes version 1's form)\n")
        for k in sorted(supp):
            fh.write("%s %d %d\n" % (k[0], k[1], 1 if k in v1 else 0))
    # version 1's keys used only by superseded units
    used = collections.defaultdict(set)
    for k, terms in v1.items():
        for fs in terms:
            for f in fs:
                if f.startswith("S"):
                    used[int(f[1:])].add(k)
    sup = sorted(j for j, us in used.items() if us <= supp)
    with open(os.path.join(out, "superseded-v1-keys.txt"), "w") as fh:
        fh.write("# the first reduction's cores (its keys.txt ids; the part w1's list ids 6000000 + k) used only "
                 "by the supplement's units\n")
        for j in sup:
            fh.write("%d\n" % j)
    cnt = collections.Counter((k[0], k in v1) for k in supp)
    print("w1-supplement: %d units (%s); %d one-point lines, %d keys, %d combined tables; %d of version 1's keys "
          "superseded"
          % (len(supp), ", ".join("%s %s %d" % (p, "superseding v1" if f else "new", n) for (p, f), n in
                                  sorted(cnt.items())), len(qs), len(keys), len(cs), len(sup)))


if __name__ == "__main__":
    main()

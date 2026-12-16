#!/usr/bin/env python3
# waves-exact.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The exact values of the triangles with a sunset, as inputs of the parts of the instanton ledger: from the results
# of rebar-integrate.waves-sunset at two resolutions (A, the finer, whose values are taken, and B), on the jobs of
# waves-jobs.py sunset, one file per part (d3, d4, w1, w1s), a line 'id key I_dd I_gd err_dd err_gd A_dd A_gd B_dd
# B_gd' per unit or core, the terms of a combined table of a reduction's recipe summed with their coefficients; the
# error of a value, per gauge, the larger of A's own (the change of its p integral from 3/4 of its range, |v(P) -
# v(3P/4)|) and of |A - B|, summed in absolute value over the terms.  The header holds the provenance: the program and
# the SHA-256 of its sources, the two settings, the jobs file.  A part without such units gets no file.
#   waves-exact.py JOBS RES_A RES_B OUTDIR [--ledger DIR]
# writes OUTDIR/exact-sunset-PART.txt (ledger-merge.py --import compresses it into the part's inputs/).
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
"""waves-exact.py -- the exact values of the triangles with a sunset, per part of the instanton ledger."""
import collections
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import waveslib as WL  # noqa: E402

IL = WL.IL
WAVES = os.path.dirname(HERE)
SOURCES = [os.path.join(WAVES, "src", f) for f in ("pw.hpp", "jobs.hpp", "sunset.cpp")] + \
    [os.path.join(WL.ROOT, "instanton", "numerics", f) for f in ("inst.cpp", "inst.hpp")]


def read_res(fn):
    """{tag: [(value, err) dd, gd]} and the first header line"""
    out, head = collections.OrderedDict(), ""
    with open(fn) as fh:
        for line in fh:
            if line.startswith("#"):
                head = head or line.strip()
                continue
            p = line.split()
            if not p:
                continue
            out.setdefault(p[0], [None, None])[int(p[1])] = (float(p[2]), float(p[3]))
    return out, head


def main(argv):
    if len(argv) < 4:
        raise SystemExit("usage: waves-exact.py JOBS RES_A RES_B OUTDIR [--ledger DIR]")
    jobs, ra, rb, outdir = argv[:4]
    ledger = argv[argv.index("--ledger") + 1] if "--ledger" in argv else IL.LEDGER
    A, ha = read_res(ra)
    B, hb = read_res(rb)
    found = WL.sunset_units(ledger)
    os.makedirs(outdir, exist_ok=True)
    rel = lambda p: os.path.relpath(p, WL.ROOT)  # noqa: E731
    for part, (plan, rows) in found.items():
        lines = []
        for uid, key, terms, why, t in rows:
            if terms is None:
                continue
            tags = (["%s:%d" % (part, uid)] if len(terms) == 1 and terms[0][0] == 1.0 else
                    ["%s:%d:%d" % (part, uid, k) for k in range(len(terms))])
            v = {x: [0.0, 0.0] for x in ("I", "err", "A", "B")}
            for (c, w), tag in zip(terms, tags):
                if tag not in A or tag not in B or None in A[tag] or None in B[tag]:
                    raise SystemExit("waves-exact.py: %s not in both results" % tag)
                for g in (0, 1):
                    a, ea = A[tag][g]
                    b = B[tag][g][0]
                    v["A"][g] += c * a
                    v["B"][g] += c * b
                    v["I"][g] += c * a
                    v["err"][g] += abs(c) * max(ea, abs(a - b))
            lines.append("%d %s %s" % (uid, key, " ".join("%.17g" % v[x][g] for x in ("I", "err", "A", "B")
                                                          for g in (0, 1))))
        if not lines:
            continue
        fn = os.path.join(outdir, "exact-sunset-%s.txt" % part)
        with open(fn, "w") as fo:
            fo.write("# waves-exact.py: the exact values of the triangles with a sunset of part %s, %d units "
                     "(integrators/waves, rebar-integrate.waves-sunset)\n" % (part, len(lines)))
            fo.write("# sources: %s\n" % ", ".join("%s %s" % (rel(s), IL.sha256_file(s)) for s in SOURCES))
            fo.write("# jobs: waves-jobs.py sunset, SHA-256 %s\n" % IL.sha256_file(jobs))
            fo.write("# A (the values): %s\n# B: %s\n" % (ha.lstrip("# "), hb.lstrip("# ")))
            fo.write("# error per gauge: max(A's own, |A - B|), summed in absolute value over the terms of a combined "
                     "table\n# id key I_dd I_gd err_dd err_gd A_dd A_gd B_dd B_gd\n")
            fo.write("\n".join(lines) + "\n")
        print("waves-exact.py: %s, %d units" % (fn, len(lines)))


if __name__ == "__main__":
    main(sys.argv[1:])

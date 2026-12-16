#!/usr/bin/env python3
# compare.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Compares two files in the schema of instanton/data/integrals-d3.json (a recomputation by
# `integrals full` or `integrals quick` against the stored reference): every integral of every gauge
# must agree within the sum of the two error estimates, the constants to the digits of the less
# precise file, and the independent recomputation, when both files have one, to 1e-12 relative.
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
"""usage: compare.py NEW STORED [--only NAME,...]

Prints, for every gauge and integral, the two values, their difference and the tolerance (the sum of
the two errors), then the constants and the independent values; exit status 0 if everything agrees,
1 otherwise.  --only restricts the comparison to the integrals named.  Python >= 3.6, standard
library only."""
import json, sys

ORDER = "DH SL R H2 KP uPH F2 PH sH Q2 DHT DTT PT KT HHT HT2 uPHT F2T sT Q2T ST".split()


def digits_tolerance(a, b):
    """half a unit in the last digit of the shorter of two decimal strings, and at least 1e-14
    relative if either has no more digits than a double (the constants of the double-precision
    instanton, written when FLINT is missing)"""
    def ulp(s):
        m = s.lower().split("e")[0]
        exp = int(s.lower().split("e")[1]) if "e" in s.lower() else 0
        dec = len(m.split(".")[1]) if "." in m else 0
        return 10.0 ** (exp - dec)

    def digits(s):
        return len(s.lower().split("e")[0].replace("-", "").replace(".", "").lstrip("0"))
    tol = 0.5 * max(ulp(a), ulp(b))
    if min(digits(a), digits(b)) <= 17:
        tol = max(tol, 1e-14 * abs(float(b)))
    return tol


def compare(new, old, only=None):
    """rows (kind, gauge, name, new, old, diff, tol, ok) and the overall verdict"""
    rows = []
    for g in old["gauges"]:
        for n in ORDER:
            if only and n not in only:
                continue
            (a, ea), (b, eb) = new["gauges"][g][n], old["gauges"][g][n]
            rows.append(("integral", g, n, a, b, a - b, ea + eb, abs(a - b) <= ea + eb))
    for n, b in old["constants"].items():
        a = new["constants"][n]
        tol = digits_tolerance(a, b) * 1.0001
        rows.append(("constant", "", n, float(a), float(b), float(a) - float(b), tol,
                     abs(float(a) - float(b)) <= tol))
    if "independent" in new and "independent" in old:
        for n, b in old["independent"].items():
            a = new["independent"][n]
            tol = 1e-12 * abs(b)
            rows.append(("independent", "", n, a, b, a - b, tol, abs(a - b) <= tol))
    return rows, all(r[-1] for r in rows)


def main(argv):
    only = None
    if "--only" in argv:
        i = argv.index("--only")
        only = set(argv[i + 1].split(","))
        argv = argv[:i] + argv[i + 2:]
    if len(argv) != 2:
        print(__doc__)
        return 2
    with open(argv[0]) as fh:
        new = json.load(fh)
    with open(argv[1]) as fh:
        old = json.load(fh)
    rows, ok = compare(new, old, only)
    print("%-11s %-18s %-5s %24s %24s %10s %9s" % ("kind", "gauge", "name", "new", "stored", "diff", "tol"))
    for kind, g, n, a, b, d, t, good in rows:
        print("%-11s %-18s %-5s %24.17g %24.17g %10.1e %9.1e%s" % (kind, g, n, a, b, d, t, "" if good else "  DIFFERS"))
    bad = [r for r in rows if not r[-1]]
    print("%d of %d agree%s" % (len(rows) - len(bad), len(rows), "" if not bad else "; differing: " +
                                 ", ".join("%s %s" % (r[1], r[2]) for r in bad)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

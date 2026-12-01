#!/usr/bin/env python3
# classes.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The class tables that groupweights reads: for every order of the ledger, one line per pooled class with its Nickel
# index, its O(N) weight polynomial as exact fractions, its integral and the error of the integral, read through
# series/rebar_ledger.py.  The orders whose sums are exact (rebar_ledger.exact_low) get their exact integrals: B1 and
# C1, which are not in the ledger, as their one class each, B2, H2 and C2 with the integral of their one class fixed
# by the exact sum, all with error 0.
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
"""classes.py -- the class tables of groups/ from the ledger.

usage: classes.py --out DIR [--ledger DIR] [ORDER ...]

Writes DIR/<order>.tsv for the orders named (default: b1-b10, h2-h10, c1-c10), each line
    nickel <TAB> weight polynomial (exact fractions, N^0 first) <TAB> integral <TAB> error
after a '#' header that names the order, its source and the SHA-256 of the ledger's orders.json.  The integral of a
class is the ledger's pooled value (pref times the mean weight), its error pref sd / sqrt(n); the sum of an order at
any N is sum_G weight_G(N) integral_G.  Exact orders: B1 = (N+8)/12 is the bubble ee11|ee| of the list gamma4_L1,
S_G = 3/2 with O(N) factor (N+8)/9, integral 1/2; C1 = (N+2)/12 the tadpole ee0| with two insertions on its line,
S_G = 1/2 (gamma2_L1_with_selfloops) with factor (N+2)/3, integral 1/2; B2, H2, C2 are the one class of their order
in the ledger, whose integral is the exact sum at N = 1 over S_G.  Every exact order is checked to reproduce
rebar_ledger.exact_low at N = 0 .. 4 exactly.
"""
import hashlib, os, sys
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "series"))
import rebar_ledger as RL  # noqa: E402

ORDERS = ["b%d" % L for L in range(1, 11)] + ["h%d" % L for L in range(2, 11)] + ["c%d" % L for L in range(1, 11)]
# The exact sums at N = 1 and their polynomials in N (rebar_ledger.exact_low)
EXACT = {"b1": (Fr(3, 4), (Fr(8, 12), Fr(1, 12))), "b2": (Fr(1, 2), (Fr(22, 54), Fr(5, 54))),
         "h2": (Fr(1, 81), (Fr(2, 243), Fr(1, 243))), "c1": (Fr(1, 4), (Fr(2, 12), Fr(1, 12))),
         "c2": (Fr(1, 12), (Fr(2, 36), Fr(1, 36)))}
# The one-loop classes, which the ledger does not hold: nickel, weight polynomial S_G T_G(N)
ONELOOP = {"b1": ("ee11|ee|", (Fr(4, 3), Fr(1, 6))), "c1": ("ee0|", (Fr(1, 3), Fr(1, 6)))}


def fractions(text):
    return [Fr(x) for x in text.split(",")]


def exact_rows(ledger, order):
    """[(nickel, weight fractions, integral, 0)] of an exact order, checked against the exact sum"""
    total, polyN = EXACT[order]
    if order in ONELOOP:
        nk, wp = ONELOOP[order]
        rows = [(nk, list(wp))]
    else:
        rows = [(r["nickel"], fractions(r["weight_fractions"]))
                for r in RL.iter_classes(ledger, order, fields=("nickel", "weight_fractions"))]
    if len(rows) != 1:
        raise SystemExit("classes.py: %s has %d classes, not one" % (order, len(rows)))
    nk, wp = rows[0]
    I = total / sum(wp)
    for N in range(5):
        if sum(w * N ** k for k, w in enumerate(wp)) * I != polyN[0] + polyN[1] * N:
            raise SystemExit("classes.py: %s: the exact class does not give the exact sum at N = %d" % (order, N))
    if any(abs(float(polyN[0] + polyN[1] * N) - RL.exact_low(N)[(order[0], int(order[1:]))]) > 1e-15 for N in range(5)):
        raise SystemExit("classes.py: %s: EXACT differs from rebar_ledger.exact_low" % order)
    return [(nk, ",".join(str(w) for w in wp), repr(float(I)), "0")]


def ledger_rows(ledger, order):
    for r in RL.iter_classes(ledger, order, fields=("nickel", "weight_fractions", "value", "error")):
        if r["value"] is None or r["error"] is None:
            raise SystemExit("classes.py: %s: class %s has no finite integral or error" % (order, r["nickel"]))
        yield (r["nickel"], r["weight_fractions"], repr(r["value"]), repr(r["error"]))


def main(argv):
    out, ledger, want = None, RL.LEDGER, []
    it = iter(argv)
    for a in it:
        if a == "--out":
            out = next(it)
        elif a == "--ledger":
            ledger = next(it)
        elif a in ORDERS:
            want.append(a)
        else:
            print(__doc__)
            return 2
    if not out:
        print(__doc__)
        return 2
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(ledger, "orders.json"), "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    for o in want or ORDERS:
        src = "exact" if o in EXACT else "ledger"
        rows = exact_rows(ledger, o) if o in EXACT else ledger_rows(ledger, o)
        path = os.path.join(out, o + ".tsv")
        n = 0
        with open(path + ".tmp", "w") as fh:
            fh.write("# %s: %s classes (nickel, weight polynomial, integral, error); ledger orders.json SHA-256 %s\n"
                     % (o, src, sha))
            for r in rows:
                fh.write("\t".join(r) + "\n")
                n += 1
        os.replace(path + ".tmp", path)
        print("%s: %d classes (%s)" % (o, n, src), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

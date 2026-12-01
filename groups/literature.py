#!/usr/bin/env python3
# literature.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The published series of the cubic and O(n) x O(2) models, as stored in results/checks/groups/ (Carmona, Pelissetto
# and Vicari 2000; Sberveglieri and Spada's Phi4tools 2024; Pelissetto, Rossi and Vicari 2001; the sources of a
# model are listed in its model file, models/<model>.json; also Pelissetto and Vicari 2000, the MN model, whose M = 1
# is the cubic model), and the comparison of the coefficients of rg.py with them, entry by entry and at every N of
# the tables, with the pull statistics by loop order.  A library of paper.py and of the checks T2-T4 and T9; run
# alone, it prints the comparison.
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
"""literature.py -- the published cubic and O(n) x O(2) series and the comparison with ours.

usage: literature.py [--generated DIR]

Data (results/checks/groups/, their headers give the sources): cpv-cubic.tsv, phi4tools-cubic.tsv, prv-onm.tsv,
one row per power of N of an entry (table, i, j, factor 1 or N-1, power, coefficient, error); pv-mn.tsv, the MN model,
one row per term, whose factor M^k (a power of M) is 1 for the cubic model, M = 1.  Coefficients typeset
with a decimal point carry, besides the error printed with them (Phi4tools), half a unit of their last digit for
the rounding, added in quadrature; fractions are exact.  An entry at N is the sum of its terms; its error the errors
of its terms added in quadrature.

Comparison: for every entry of a source and every N of our tables, pull = (ours - theirs) / sqrt(err_ours^2 +
err_theirs^2) and relative deviation |ours - theirs| / |theirs|, grouped by table and loop order (beta at total degree
n: n - 1 loops; eta, eta_phi2 at n: n loops).  Exact entries (the one- and two-loop terms, and PRV's entries with
the factor N - 1 at N = 1) are compared by their deviation alone.  The pulls of different entries and N share their
inputs and are correlated.
"""
import json, math, os, sys
from decimal import Decimal
from fractions import Fraction

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "results", "checks", "groups")
MODELS = os.path.join(HERE, "models")
_models = {}


def model(group):
    """the model file models/<group>.json, as JSON"""
    if group not in _models:
        with open(os.path.join(MODELS, group + ".json")) as fh:
            _models[group] = json.load(fh)
    return _models[group]


# {model: ((name, file of DATA), ...)} for the models whose files list published series
SOURCES = {g: tuple(tuple(x) for x in model(g)["literature"]) for g in
           sorted(p[:-5] for p in os.listdir(MODELS) if p.endswith(".json")) if model(g).get("literature")}


def load(name):
    """{table: {(i, j): [(factor, power, value, error, exact)]}}"""
    out = {}
    with open(os.path.join(DATA, name)) as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("table\t"):
                continue
            t, i, j, f, p, v, e = line.rstrip("\n").split("\t")
            if "/" in v or ("." not in v and "E" not in v.upper()):
                val, err, exact = float(Fraction(v)), 0.0, True
            else:
                d = Decimal(v)
                half = Decimal(1).scaleb(d.as_tuple().exponent) / 2
                err = math.hypot(float(Decimal(e)) if e else 0.0, float(half))
                val, exact = float(d), False
            out.setdefault(t, {}).setdefault((int(i), int(j)), []).append((f, int(p), val, err, exact))
    return out


def at(terms, N):
    """(value, error, exact) of an entry at N: exact if its terms are, or if it vanishes there by its factor N - 1; a
    factor M^k (MN model) is 1 (M = 1, the cubic model)"""
    v, e2 = 0.0, 0.0
    for f, p, x, e, ex in terms:
        if f not in ("1", "N-1") and not (f == "M" or f.startswith("M^")):
            raise ValueError("literature.py: factor '%s'" % f)
        m = N ** p * ((N - 1) if f == "N-1" else 1)
        v += x * m
        e2 += (e * m) ** 2
    return v, math.sqrt(e2), all(t[4] for t in terms) or all(t[0] == "N-1" for t in terms) and N == 1


def degree(group, t, i, j):
    """total degree of entry (i, j) of table t in the couplings: i + j plus the shift of the table in the model file"""
    return i + j + sum(model(group)["tables"][t]["shift"])


def loops(group, t, i, j):
    n = degree(group, t, i, j)
    return n - 1 if t in ("bu", "bv") else n


def compare(res, group, source, lit):
    """[(table, i, j, N, loops, ours, err_ours, theirs, err_theirs, pull or None, relative deviation)] for the
    entries both have"""
    rows = []
    for t, d in lit.items():
        for (i, j), terms in sorted(d.items(), key=lambda kv: (degree(group, t, *kv[0]), -kv[0][0])):
            key = "%d,%d" % (i, j)
            for Nk, tab in res["N"].items():
                if key not in tab.get(t, {}):
                    continue
                N = float(Nk)
                ours, eo = tab[t][key]
                theirs, et, exact = at(terms, N)
                tot = math.hypot(eo, et)
                pull = (ours - theirs) / tot if tot > 0 and not exact else None
                rel = abs(ours - theirs) / abs(theirs) if theirs else abs(ours - theirs)
                rows.append((t, i, j, N, loops(group, t, i, j), ours, eo, theirs, et, pull, rel))
    return rows


def summary(rows):
    """{(table, loops): {n, max_pull, mean_pull, max_rel, exact}} and the worst entry of each group"""
    out = {}
    for r in rows:
        k = (r[0], r[4])
        s = out.setdefault(k, {"n": 0, "pulls": [], "max_rel": 0.0, "worst": None})
        s["n"] += 1
        s["max_rel"] = max(s["max_rel"], r[10])
        if r[9] is not None:
            s["pulls"].append(r[9])
            if s["worst"] is None or abs(r[9]) > abs(s["worst"][9]):
                s["worst"] = r
    for s in out.values():
        p = s.pop("pulls")
        s["exact"] = not p
        s["max_pull"] = max(abs(x) for x in p) if p else None
        s["mean_pull"] = sum(p) / len(p) if p else None
    return out


def report(group, res):
    L = []
    for name, fn in SOURCES[group]:
        rows = compare(res, group, name, load(fn))
        L.append("%s against %s (%s; N = %s): %d entries x N" % (group, name, fn, ", ".join(res["N"]), len(rows)))
        for (t, l), s in sorted(summary(rows).items(), key=lambda kv: (kv[0][1], kv[0][0])):
            if s["exact"]:
                L.append("  %-4s L=%d  %3d exact      max relative deviation %.1e" % (t, l, s["n"], s["max_rel"]))
            else:
                w = s["worst"]
                L.append("  %-4s L=%d  %3d  max |pull| %4.2f  mean pull %+5.2f  max rel. dev. %.1e  (worst %d,%d at N = %g: "
                         "%.10g(%.2g) against %.10g(%.2g))" % (t, l, s["n"], s["max_pull"], s["mean_pull"], s["max_rel"],
                                                             w[1], w[2], w[3], w[5], w[6], w[7], w[8]))
    return "\n".join(L) + "\n"


def main(argv):
    gen = os.path.join(HERE, "generated")
    it = iter(argv)
    for a in it:
        if a == "--generated":
            gen = next(it)
        else:
            print(__doc__)
            return 2
    for group in SOURCES:
        p = os.path.join(gen, "%s-coefficients.json" % group)
        if os.path.exists(p):
            with open(p) as fh:
                sys.stdout.write(report(group, json.load(fh)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

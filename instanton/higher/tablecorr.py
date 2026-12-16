#!/usr/bin/env python3
# tablecorr.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The correction of the table of the propagators for the integrals of the GPU runs of d2 and d3 in d = 3: the reader of data/d3-gpu-table.txt.xz (per integral and gauge the integral on the h = 0.025 table, the
# differences D1, D2, Da between the four tables and the correction C to the continuum, with the replica errors; the
# totals of the merge), the variance of any linear combination of the two gauges of an integral, the correction at
# order 2, and the measured orders of convergence of the classes of integrals.  Used by d2.py, d3.py, gauges3.py,
# ../paper.py, the tools of the instanton ledger (../tools) and checks L8, L11, L12, L18, L19, L27, L33, L34.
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
"""tablecorr.py -- the table correction of the integrals of the GPU runs (data/d3-gpu-table.txt.xz).

usage: tablecorr.py     (prints the measured orders of the classes and the totals of the file)

The runs took the propagators from one table, of step h = 0.025 in the radius (65 angular nodes); every integral was
sampled again with the same samples on the tables of steps h/2, h/4 and of step h with 129 angular nodes, so that
D1 = I(h/2) - I(h), D2 = I(h/4) - I(h/2) and Da = I(h, 129) - I(h) have the small errors of paired differences.  The
error of the table is a h + b h^4: b h^4 that of the cubic interpolation, a h that of the continuation of the kernels
beyond the edge of the table (r_max = 14.08), which starts from the table's third-to-last node, a radius that moves
with the step; the integrals with weight beyond the edge (a factor (x_i - x_j)^2 or a
weight x^2 on a point held by a single line) have a sizeable a.  With D1 = a1 + b1, D2 = a1/2 + b1/16 the correction to
the continuum is C = 2 a1 + 16/15 b1 + 16/15 Da = 14/15 D1 + 32/15 D2 + 16/15 Da (TWO_TERM), what read() returns as C
for every integral; the files store C4 = D1 + 16/15 (D2 + Da), Richardson for an error of order h^4 alone (ORDER4: the
runs' correction, kept as C4; c4() - C is the change that it would make), and at order 2 it would be D1 + 4/3 (D2 +
Da) (c2()); on the table extended to r = 24, which has the same step and angular nodes and no edge where the integrals
have weight (the reduced units of the instanton ledger), it is 16/15 (b1 + Da), b1 = (8 D1 - 16 D2) / 7 (interior()).
The errors come from the scatter of 8 replicas, and those of C4(dd), C4(gd) and C4(dd) - C4(gd) give the
variance of any combination a C(dd) + b C(gd) of the two gauges of one integral: a^2 V(dd) + b^2 V(gd) + 2 a b Cov,
Cov = (V(dd) + V(gd) - V(dd - gd)) / 2, as for the replica scatter itself (a quadratic form in the replica values);
the files do not hold the covariances of D1, D2, Da, and the errors of TWO_TERM's C are those of C4 scaled by the
ratio of the errors of the two combinations computed as if D1, D2, Da were independent (an approximation; the error
of the correction is below 0.5% of the statistical error of d3 and d4).  The order of a class: least squares of D2
against D1 over its integrals with |D1| > 3 errors, weighted by the errors of D2, D2/D1 = 2^-p, as the merge printed
it.
"""
import collections
import lzma
import math
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import inputs as IN  # noqa: E402

GAUGES = ("dd", "gd")
FIELDS = ("C", "I", "D1", "D2", "Da")
ORDER4 = (1.0, 16.0 / 15.0, 16.0 / 15.0)               # C4 = D1 + 16/15 D2 + 16/15 Da: an error b h^4
TWO_TERM = (14.0 / 15.0, 32.0 / 15.0, 16.0 / 15.0)     # C = 14/15 D1 + 32/15 D2 + 16/15 Da: an error a h + b h^4
INTERIOR = (128.0 / 105.0, -256.0 / 105.0, 16.0 / 15.0)  # 16/15 (b1 + Da), b1 = (8 D1 - 16 D2) / 7: without the edge


def comb(c, D1, D2, Da):
    """the correction c[0] D1 + c[1] D2 + c[2] Da"""
    return c[0] * D1 + c[1] * D2 + c[2] * Da


def ecomb(c, e1, e2, ea):
    """its error with D1, D2, Da independent"""
    return math.sqrt((c[0] * e1) ** 2 + (c[1] * e2) ** 2 + (c[2] * ea) ** 2)


def two_term(x):
    """the correction of integral x (read from the file, its C the stored C4) replaced by TWO_TERM's: x[g]['C4'],
    x['diff4'] the stored ones, x[g]['C'], x['diff'] TWO_TERM's (errors scaled, the module's docstring)"""
    sc = []
    for g in GAUGES:
        y = x[g]
        y["C4"] = y["C"]
        e4 = ecomb(ORDER4, y["D1"][1], y["D2"][1], y["Da"][1])
        s = ecomb(TWO_TERM, y["D1"][1], y["D2"][1], y["Da"][1]) / e4 if e4 > 0 else 1.0
        y["C"] = (comb(TWO_TERM, y["D1"][0], y["D2"][0], y["Da"][0]), y["C4"][1] * s)
        sc.append(s)
    x["diff4"] = x["diff"]
    x["diff"] = (x["dd"]["C"][0] - x["gd"]["C"][0], x["diff4"][1] * max(sc))


def interior(x):
    """a copy of integral x (a record of read()) whose correction is that of an integral on the table extended to r =
    24, which has the same step and angular nodes and no edge where the integrals have weight: the parts of the
    interpolation in the step and of the angular nodes, 16/15 (b1 + Da), b1 = (8 D1 - 16 D2) / 7 (INTERIOR), the
    edge's a h gone.  C and C4 are both that (the change at order 4 is then 0), the errors from those of D1, D2, Da
    as if independent, the gauge difference's scaled as two_term() scales it"""
    y = {k: v for k, v in x.items() if k not in GAUGES}
    sc = []
    for g in GAUGES:
        z = dict(x[g])
        e4 = ecomb(ORDER4, z["D1"][1], z["D2"][1], z["Da"][1])
        ei = ecomb(INTERIOR, z["D1"][1], z["D2"][1], z["Da"][1])
        z["C"] = z["C4"] = (comb(INTERIOR, z["D1"][0], z["D2"][0], z["Da"][0]), ei)
        sc.append(ei / e4 if e4 > 0 else 1.0)
        y[g] = z
    y["diff"] = y["diff4"] = (y["dd"]["C"][0] - y["gd"]["C"][0], x["diff4"][1] * max(sc))
    return y


def exact(x):
    """a copy of integral x (a record of read()) without a correction: the integral is taken from its exact value,
    the continuum value, which no kernel table enters (C, C4 and their gauge difference zero, without error)"""
    y = {k: v for k, v in x.items() if k not in GAUGES}
    for g in GAUGES:
        z = dict(x[g])
        z["C"] = z["C4"] = (0.0, 0.0)
        y[g] = z
    y["diff"] = y["diff4"] = (0.0, 0.0)
    return y


def read(path=None):
    """-> {'integrals': {id: {'list', 'class', 'R', 'N', 'dd': {C, C4, I, D1, D2, Da: (value, error), 'p': order or
    None}, 'gd': ..., 'diff': (C(dd) - C(gd), error), 'diff4': the same of C4}}, 'totals': {(order, 'd2', key, N, gauge):
    (value, error), (order, 'd3', function, N, gauge): ((multipoint, error), (low, error)), (order, 'd3', function, N,
    'dd-gd'): (value, error)}, 'tables': [lines], 'archives': {name: sha256}}; C the correction applied (TWO_TERM), C4
    the stored one (ORDER4, Richardson at order 4: the runs' correction, and that of the totals of the merge)"""
    out = {"integrals": {}, "totals": {}, "tables": [], "archives": {}}
    sec = None
    with lzma.open(path or IN.data_path("d3-gpu-table.txt.xz"), "rt") as fh:
        for line in fh:
            if line.startswith("## "):
                sec = line.split()[1]
                continue
            p = line.split()
            if not p or p[0].startswith("#"):
                continue
            if sec == "integrals":
                x = {"list": p[1], "class": p[2], "R": int(p[3]), "N": int(p[4])}
                k = 5
                for g in GAUGES:
                    x[g] = {}
                    for f in FIELDS:
                        x[g][f] = (float(p[k]), float(p[k + 1]))
                        k += 2
                    x[g]["p"] = None if p[k] == "-" else float(p[k])
                    k += 1
                x["diff"] = (float(p[k]), float(p[k + 1]))
                assert k + 2 == len(p), line
                two_term(x)
                out["integrals"][int(p[0])] = x
            elif sec == "totals":
                key = (p[0], p[1], p[2], int(p[3]), p[4])
                v = [float(t) for t in p[5:]]
                out["totals"][key] = ((v[0], v[1]), (v[2], v[3])) if len(v) == 4 else (v[0], v[1])
            elif sec == "tables":
                out["tables"].append(line.rstrip("\n"))
            elif sec == "archives":
                out["archives"][p[1]] = p[0]
    return out


def c2(x, g):
    """the correction of integral x in gauge g with Richardson at order 2 (the totals of the merge at order 2)"""
    y = x[g]
    return y["D1"][0] + 4.0 / 3.0 * (y["D2"][0] + y["Da"][0])


def c4(x, g):
    """the correction of integral x in gauge g with Richardson at order 4 (the stored C4, the runs')"""
    return x[g]["C4"][0]


def var(x, a, b, stored=False):
    """the variance of a C(dd) + b C(gd) of integral x (replica scatter); stored: that of a C4(dd) + b C4(gd)"""
    c, d = ("C4", "diff4") if stored else ("C", "diff")
    vd, vg, vx = x["dd"][c][1] ** 2, x["gd"][c][1] ** 2, x[d][1] ** 2
    return a * a * vd + b * b * vg + a * b * (vd + vg - vx)


def orders(data, group):
    """{(group(x), gauge): (D2/D1, its error, the number of integrals)}: least squares over the integrals with |D1| >
    3 errors, weighted by the errors of D2"""
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for x in data["integrals"].values():
        for g in GAUGES:
            (a, ea), (b, eb) = x[g]["D1"], x[g]["D2"]
            if eb > 0 and abs(a) > 3 * ea:
                z = acc[group(x), g]
                z[0] += a * b / eb ** 2
                z[1] += a * a / eb ** 2
                z[2] += 1
    return {k: (s / t, 1 / math.sqrt(t), n) for k, (s, t, n) in acc.items()}


def order(r):
    """the order p of D2/D1 = 2^-p (None when D2/D1 <= 0)"""
    return -math.log(r, 2) if r > 0 else None


def angular(data, group):
    """{(group(x), gauge): Da/D1}: least squares over the integrals with |D1| > 3 errors, weighted by the errors of
    Da"""
    acc = collections.defaultdict(lambda: [0.0, 0.0])
    for x in data["integrals"].values():
        for g in GAUGES:
            (a, ea), (b, eb) = x[g]["D1"], x[g]["Da"]
            if eb > 0 and abs(a) > 3 * ea:
                z = acc[group(x), g]
                z[0] += a * b / eb ** 2
                z[1] += a * a / eb ** 2
    return {k: s / t for k, (s, t) in acc.items()}


def r2(x):
    """the group of an integral: with factors (x_i - x_j)^2 ('r2' in its class) or not"""
    return "r2" if "r2" in x["class"] else "other"


def main():
    T = read()
    I = T["integrals"]
    print("%d integrals: %s" % (len(I), " ".join("%s %d" % kv for kv in sorted(collections.Counter(
        x["list"] for x in I.values()).items()))))
    for name, grp in (("class", lambda x: x["class"]), ("group", r2)):
        o, a = orders(T, grp), angular(T, grp)
        print("measured order per %s (D2/D1 = 2^-p) and Da/D1:" % name)
        for k in sorted(o):
            r, e, n = o[k]
            p = order(r)
            print("  %-10s %s %5d  D2/D1 %+.4f +- %.4f  p %s  Da/D1 %+.4f" % (k[0], k[1], n, r, e,
                                                                          "%.2f" % p if p else "-", a.get(k, 0.0)))


if __name__ == "__main__":
    main()

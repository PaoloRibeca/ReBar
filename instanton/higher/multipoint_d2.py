#!/usr/bin/env python3
# multipoint_d2.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The 11 three- and four-point integrals of the vacuum part of d2 in d = 3 by lattice Monte
# Carlo, the double check of the values of the tropical sampler (data/d2-multipoint-gpu-d3.txt.xz): their values from
# the stored runs of qmc.cpp (data/d2-multipoint-runs-d3.txt), as stored in data/d2-multipoint-d3.txt, those on the
# h = 0.025 table alone and the change to the h = 0.0125 table, and the settings of the runs.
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
"""multipoint_d2.py -- the 11 multi-point integrals of d2 from the stored runs of qmc.cpp.

usage: multipoint_d2.py [RUNS]     (default RUNS: data/d2-multipoint-runs-d3.txt; the text goes to stdout and is
                                    data/d2-multipoint-d3.txt)

The runs (qmc.cpp, its estimates combined as below): every integral on the h = 0.025
table, 20 random shifts of a rank-1 lattice per channel; the rings and the tetrahedra twice, with independent
randomisations (seeds), which are combined by inverse variance with the error scaled by the Birge ratio when they
disagree beyond their errors; then the change from the h = 0.025 to the h = 0.0125 table at the same points (10
shifts) is added, with the error sqrt(stat^2 + stat(delta)^2 + (delta/15)^2) (h^4 convergence of the interpolation).
The multi-point part of X2 is sum_i coef_i(N) I_i.
"""
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(HERE), "data", "d2-multipoint-runs-d3.txt")
IDS = [251, 284, 332, 335, 227, 242, 318, 319, 228, 270, 320]
KEYS = {227: "4|Phi;Phi;Phi;Phi|0-1L,0-1L,0-2L,1-3L,2-3L,2-3L||0",
        228: "4|Phi;Phi;Phi;Phi|0-1L,0-2L,0-3L,1-2L,1-3L,2-3L||0",
        242: "4|Phi;Phi;Phi;Phi|0-1L,0-1L,0-2L,1-3L,2-3LT,2-3LT||0",
        251: "3|1;Phi;Phi|0-1L,0-1L,0-2L,0-2L,1-2L||0",
        270: "4|Phi;Phi;Phi;Phi|0-1L,0-2L,0-3L,1-2LT,1-3LT,2-3LT||0",
        284: "3|1;Phi;Phi|0-1L,0-1L,0-2LT,0-2LT,1-2L||0",
        318: "4|Phi;Phi;Phi;Phi|0-1L,0-1LT,0-2LT,1-3LT,2-3L,2-3LT||0",
        319: "4|Phi;Phi;Phi;Phi|0-1L,0-2LT,0-2LT,1-3LT,1-3LT,2-3L||0",
        320: "4|Phi;Phi;Phi;Phi|0-1L,0-2LT,0-3LT,1-2LT,1-3LT,2-3L||0",
        332: "3|1;Phi;Phi|0-1L,0-1LT,0-2L,0-2LT,1-2LT||0",
        335: "3|1;Phi;Phi|0-1LT,0-1LT,0-2LT,0-2LT,1-2L||0"}
# the qmc options of the runs: the class settings, and per run the shifts, lattice size and seed
CLASS = {"tri": "--forests --rpl 0.5 --b1 2 --b2 4 --aiter 4 --alloc --vbins 30 --viter 6 --vtrain 4000",
         "ring": "--forests --rpl 0.5 --b1 3 --b2 3 --aiter 4 --alloc --vbins 30 --viter 6 --vtrain 4000",
         "tetra": "--forests --rpl 0.5 --b1 3 --aiter 4 --alloc --vbins 30 --viter 6 --vtrain 4000"}
COEF = {251: lambda N: 27, 284: lambda N: 6 * N - 6, 332: lambda N: 4 * N - 4, 335: lambda N: N * N - 1,
        227: lambda N: 81, 242: lambda N: 18 * N - 18, 318: lambda N: 4 * N - 4, 319: lambda N: (N - 1) ** 2,
        228: lambda N: 54, 270: lambda N: 8 * N - 8, 320: lambda N: 2 * N - 2}
CS = {251: "27", 284: "6(N-1)", 332: "4(N-1)", 335: "N^2-1", 227: "81", 242: "18(N-1)", 318: "4(N-1)",
      319: "(N-1)^2", 228: "54", 270: "8(N-1)", 320: "2(N-1)"}
A = 18.8972513025462


def sections(path):
    """the runs file -> {run: [lines]}"""
    out, cur = {}, None
    for line in open(path):
        if line.startswith("## "):
            cur = line[3:].strip()
            out[cur] = []
        elif cur is not None:
            out[cur].append(line.rstrip("\n"))
    return out


def read(lines):
    out = {}
    for l in lines:
        m = re.match(r"\s*(\d+) (.{26}) dd (\S+) (\S+) gd (\S+) (\S+)\s+(\d+)s", l)
        if m and "nan" not in l:
            i = int(m.group(1))
            out[i] = (m.group(2).strip(), float(m.group(3)), float(m.group(4)), float(m.group(5)), float(m.group(6)),
                      int(m.group(7)))
    return out


def options(lines):
    """the options of the passes of a run: [(ids, options)]"""
    out = []
    for l in lines:
        m = re.match(r"# \S+ \S+ \S+ opts (.*)$", l)
        if m:
            out.append([[], m.group(1)])
        elif out and re.match(r"\s*\d+ ", l):
            out[-1][0].append(int(l.split()[0]))
    return out


def combine(runs, text):
    """inverse-variance mean of several production passes (dd, gd separately); times added"""
    out = {}
    runs = [r for r in runs if r]
    for i in set().union(*[set(r) for r in runs]):
        xs = [r[i] for r in runs if i in r]

        def wm(k, e):
            # inverse-variance mean; error scaled by the Birge ratio sqrt(chi2/dof) when above 1
            w = [1 / x[e] ** 2 for x in xs]
            m = sum(wi * x[k] for wi, x in zip(w, xs)) / sum(w)
            chi2 = sum(wi * (x[k] - m) ** 2 for wi, x in zip(w, xs))
            return m, sum(w) ** -0.5 * max(1., (chi2 / max(1, len(xs) - 1)) ** 0.5)
        dd, edd = wm(1, 2)
        gd, egd = wm(3, 4)
        out[i] = (xs[0][0], dd, edd, gd, egd, sum(x[5] for x in xs))
        if len(xs) > 1:
            text.append("# %d: %d runs, dd %s, gd %s" % (
                i, len(xs), " ".join("%.7e(%.0e)" % (x[1], x[2]) for x in xs),
                " ".join("%.7e(%.0e)" % (x[3], x[4]) for x in xs)))
    return out


def table_h025(path=RUNS):
    """-> ({id: (dd, err, gd, err)} of the production passes alone, on the h = 0.025 table, combined as in values(),
    {id: (dd, err, gd, err)} of the change to the h = 0.0125 table)"""
    S = sections(path)
    P = combine([read(S[k]) for k in ("d3-prod", "d3-prod2", "d3-prod1b")], [])
    D = read(S["d3-tabdiff"])
    return {i: P[i][1:5] for i in P}, {i: D[i][1:5] for i in D}


def values(path=RUNS):
    """-> (text of data/d2-multipoint-d3.txt, {id: (dd, err, gd, err, shift dd, shift gd)})"""
    S = sections(path)
    text = []
    P = combine([read(S[k]) for k in ("d3-prod", "d3-prod2", "d3-prod1b")], text)
    D = read(S["d3-tabdiff"])
    fin = {}
    text.append("%3s %-26s %-8s %-30s %-30s %s" % ("id", "integral", "X2 coef", "delta-delta (dd)",
                                                   "gaussian-delta (gd)", "time, table shift dd/gd"))
    for i in IDS:
        if i not in P:
            continue
        name, dd, edd, gd, egd, t = P[i]
        sd = sg = esd = esg = 0
        if i in D:
            _, sd, esd, sg, esg, _ = D[i]
        vd, vg = dd + sd, gd + sg
        ed = (edd ** 2 + esd ** 2 + (sd / 15) ** 2) ** 0.5
        eg = (egd ** 2 + esg ** 2 + (sg / 15) ** 2) ** 0.5
        fin[i] = (vd, ed, vg, eg, sd, sg)
        text.append("%3d %-26s %-8s %.8e +- %.1e (%.0e)  %.8e +- %.1e (%.0e)  %4ds  %+.1e/%+.1e%s" % (
            i, name, CS[i], vd, ed, ed / abs(vd), vg, eg, eg / abs(vg), t, sd, sg, "" if i in D else " (no diff)"))
    text.append("\nmulti-point part of X2, sum_i coef_i(N) I_i:")
    for N in range(5):
        sd = sum(COEF[i](N) * fin[i][0] for i in fin)
        ed = sum((COEF[i](N) * fin[i][1]) ** 2 for i in fin) ** 0.5
        sg = sum(COEF[i](N) * fin[i][2] for i in fin)
        eg = sum((COEF[i](N) * fin[i][3]) ** 2 for i in fin) ** 0.5
        text.append("  N = %d: dd %+.8f +- %.1e   gd %+.8f +- %.1e   (A^2 x err: %.1e, %.1e)" % (
            N, sd, ed, sg, eg, A ** 2 * ed, A ** 2 * eg))
    return "\n".join(text) + "\n", fin


def main(argv):
    text, fin = values(argv[0] if argv else RUNS)
    sys.stdout.write(text)


if __name__ == "__main__":
    main(sys.argv[1:])

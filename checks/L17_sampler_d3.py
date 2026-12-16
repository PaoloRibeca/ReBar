#!/usr/bin/env python3
# L17_sampler_d3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L17: the tropical sampler in d = 3, with the interpolated propagators of the GPU runs, against the quadrature
# of 39 components of d2 that carry the features of the four-loop integrals.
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
"""L17 -- the tropical sampler in d = 3 against the quadrature, on 39 components of d2.

Claim (the evaluation of d3 in d = 3): the host reference of the sampler (trop3p), with the
propagators interpolated from the table of the GPU runs, reproduces in d = 3 the quadrature values of 39 integrals
of d2 that carry the features of the four-loop integrals (16: subtracted products, H and H_T self-loops, x^2, x Phi'
and Phi^2 weights, weightless points; 23: subtracted sunsets R and Y, (x_i - x_j)^2 weights, x_hat . x_hat
contractions, r Phi weights), in both translation gauges, within its statistical errors: chi^2 = 101.5 for 96 and
71.6 for 92 degrees of freedom (three seeds of 4e6 samples, two of 2e6).

Inputs: instanton/data/d3-sampler-quadrature.txt.xz (the keys and the stored runs of trop3p), d2-integrals-d3.txt.xz
(run d3R-g0-q16-c160: the quadrature); instanton/tropical (trop3p, the table build/s3-h025.bin).
What runs: trop3p, seed 1, on every fourth component of each group (all components and seeds with REBAR_L17_FULL=1,
about 10 minutes on two threads), which must reproduce the stored runs to their printed digits; the chi^2 of the
stored runs against the quadrature, per seed and gauge (dd and gd of one run are correlated: they are counted as
two degrees of freedom), and the combined pulls.
PASS: the recomputed runs identical to the stored ones; each chi^2 with p-value > 1e-3 (Wilson-Hilferty); every
|pull| of the seed-combined values below 3.
"""
import lzma
import math
import os
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the tropical sampler in d = 3 with the interpolated propagators reproduces the quadrature of 39 components "
         "of d2 with every feature of the four-loop integrals (chi^2)")
QUICK = True
DATA = os.path.join(C.ROOT, "instanton", "data")
OPTS = ["--d", "3", "--adapt", "3", "--mu", "0.4", "--soft", "0.5", "--lamcap", "1", "--subnu", "--artv", "0",
        "--mart", "1"]
GROUPS = {"prod": ("4e6", (1, 2, 3)), "low": ("2e6", (1, 2))}


def sections(path):
    out, cur = {}, None
    with lzma.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("## "):
                cur = line[3:].strip()
                out[cur] = []
            elif cur is not None:
                out[cur].append(line.rstrip("\n"))
    return out


def results(lines):
    """trop3p output -> {id: (line fields)}"""
    return {int(l.split()[0]): l.split() for l in lines if l.strip() and not l.startswith("#") and
            l.split()[1] != "extra"}


def _run(cmd):
    return C.run(cmd)


def pvalue(chi, n):
    z = ((chi / n) ** (1 / 3) - (1 - 2 / (9 * n))) / math.sqrt(2 / (9 * n))
    return 0.5 * math.erfc(z / math.sqrt(2))


def main():
    t0 = time.time()
    full = os.environ.get("REBAR_L17_FULL") == "1"
    S = sections(os.path.join(DATA, "d3-sampler-quadrature.txt.xz"))
    Q = {}
    with lzma.open(os.path.join(DATA, "d2-integrals-d3.txt.xz"), "rt") as fh:
        run = None
        for line in fh:
            if line.startswith("## "):
                run = line[3:].strip()
            elif run == "d3R-g0-q16-c160" and line.strip() and not line.startswith("#"):
                p = line.split()
                nl = (len(p) - 1) // 2 - 2
                Q[int(p[0])] = (float(p[1 + 2 + nl]), float(p[1]))          # (dd = gauge 1, gd = gauge 0)
    B = C.tropical_binaries()
    if not B:
        C.verdict("L17", False, "cannot build instanton/tropical")
    # (a) recompute: the same program, seeds and samples reproduce the stored runs
    same, nrun = True, 0
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for g, (n, seeds) in GROUPS.items():
            keys = [l for l in S["keys-" + g] if l.strip()]
            pick = keys if full else keys[::4]
            kf = os.path.join(tmp, "keys-%s.txt" % g)
            with open(kf, "w") as fh:
                fh.write("\n".join(pick) + "\n")
            for s in (seeds if full else seeds[:1]):
                jobs.append((g, n, s, kf, os.path.join(tmp, "%s-s%d.txt" % (g, s)), len(pick)))
        C.pmap(_run, [[B["trop3p"], j[3], j[4], "--tab", B["table"]] + OPTS + ["--n", j[1], "--seed", str(j[2])]
                      for j in jobs])
        print("(a) trop3p rerun (%s; %.0f s):" % ("every component and seed" if full else "seed 1, every fourth "
                                                  "component", time.time() - t0))
        for g, n, s, kf, out, k in jobs:
            new, old = results(open(out).readlines()), results(S["%s-s%d" % (g, s)])
            ok = all(new[i][3:7] == old[i][3:7] for i in new) and len(new) == k
            same = same and ok
            nrun += len(new)
            print("    %-4s seed %d, %s samples, %2d components: %s" % (g, s, n, len(new),
                                                                       "= the stored run" if ok else "DIFFERENT"))
    # (b) the chi^2 of the stored runs against the quadrature
    okb, tot, rels = True, [], []
    print("(b) the stored runs against the quadrature (pulls per seed dd/gd; seed-combined pulls):")
    for g, (n, seeds) in GROUPS.items():
        runs = [results(S["%s-s%d" % (g, s)]) for s in seeds]
        chi, nn, worst = 0.0, 0, 0.0
        for l in S["keys-" + g]:
            if not l.strip():
                continue
            i, key = int(l.split()[0]), l.split()[1]
            q = Q[i]
            pulls, comb = [], []
            for gg in (0, 1):
                v = [(float(r[i][3 + 2 * gg]), float(r[i][4 + 2 * gg])) for r in runs]
                for x, e in v:
                    chi += ((x - q[gg]) / e) ** 2
                    nn += 1
                w = sum(1 / e ** 2 for x, e in v)
                m = sum(x / e ** 2 for x, e in v) / w
                rels.append(1 / math.sqrt(w) / abs(q[gg]))
                comb.append((m - q[gg]) * math.sqrt(w))
            worst = max(worst, abs(comb[0]), abs(comb[1]))
            for r in runs:
                pulls.append("%+.2f/%+.2f" % tuple((float(r[i][3 + 2 * gg]) - q[gg]) / float(r[i][4 + 2 * gg])
                                                   for gg in (0, 1)))
            print("    %3d %-40s quadrature dd %+.6e gd %+.6e | %s | combined %+.2f/%+.2f" % (
                i, key[:40], q[0], q[1], " ".join(pulls), comb[0], comb[1]))
        p = pvalue(chi, nn)
        okb = okb and p > 1e-3 and worst < 3
        tot.append((g, chi, nn, p, worst))
        print("    %s: chi^2 = %.1f / %d, p-value %.2f, largest combined |pull| %.2f" % (g, chi, nn, p, worst))
    print("    relative errors of the seed-combined values: %.1e to %.1e" % (min(rels), max(rels)))
    C.verdict("L17", same and okb, "%d recomputed integrals = the stored runs; chi^2 %s; relative errors %.0e to "
              "%.0e; %.0f s" % (nrun, ", ".join("%.1f/%d" % (c, n) for g, c, n, p, w in tot), min(rels), max(rels),
                                time.time() - t0))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# L15_d2integrals.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L15: the stored d = 3 integrals of d2 are reproduced by the programs of the repository: a sample of the
# quadrature by eval_d3, the Monte Carlo integrals from their stored runs and a sample of those runs by qmc.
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
"""L15 -- the d = 3 integrals of d2: a sample recomputed, the Monte Carlo values rebuilt from their runs.

Claim (the second correction d2): the stored integrals of d2 come from the programs
of the repository.  The 275 integrals of quadrature (data/d2-integrals-d3.txt.xz) are those of instanton/higher's
eval_d3 on the recipes of data/d2-jobs-d3.txt.xz; the lattice values of the 11 three- and four-point integrals
(data/d2-multipoint-d3.txt, the double check of those of the GPU run, L11) follow from the stored passes of
instanton/higher's qmc (data/d2-multipoint-runs-d3.txt): two passes of the rings and tetrahedra combined by inverse
variance (Birge-scaled when they disagree), plus the change from the h = 0.025 to the h = 0.0125 table of the
propagators at the same points; and qmc reproduces those passes.

Inputs: instanton/higher (eval_d3.cpp, comp.hpp, qmc.cpp, multipoint_d2.py), instanton/numerics/inst.cpp,
instanton/tropical (src/kern.hpp, the table build/s3-h025.bin); instanton/data/d2-jobs-d3.txt.xz,
d2-integrals-d3.txt.xz, d2-multipoint-runs-d3.txt, d2-multipoint-d3.txt.
What runs:
  (a) eval_d3 (central setting of the stored run d3R-g0-q12-c160: grid 0, LH 320, quadrature 12/12/10, cutoffs 40,
      80, 160) on a sample of the components, one of each kind of recipe (one-point integrals, a product, a two-point
      integral of K_a K_b and of a subtracted sunset R; with REBAR_L15_FULL=1 also Y, W, HR, K2s and a composite
      kernel K w K), and on the whole job of the radial moments (run d3-extra-g0);
  (b) multipoint_d2.py: data/d2-multipoint-d3.txt rebuilt byte for byte from the stored passes;
  (c) qmc on the production pass of the triangle 251 (20 shifts of 262147 points; with REBAR_L15_FULL=1 the four
      triangles), whose printed digits must equal the stored pass; it also prints the error of the gauge difference
      dd - gd from its per-shift values, which the stored passes do not hold.
PASS: (a) every value at every cutoff within 1e-11 relative of the stored run (the order of the threads' sums
changes the last digits); the moments within 1e-12 relative, relative to 1e-4 of the largest moment for those that
vanish (four identities whose values, 1e-14, are round-off: glibc 2.43 moved them by at most 5e-18, 2.5e-16 of that
scale, and left the other twelve identical); (b) identical; (c) identical to the printed digits.
"""
import lzma
import os
import re
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the d = 3 integrals of d2: a sample of the quadrature recomputed by eval_d3, the Monte Carlo values rebuilt "
         "from their stored runs, and a sample of those runs reproduced by qmc")
QUICK = True
DATA = os.path.join(C.ROOT, "instanton", "data")
QUICK_COMPS = [0, 1, 5, 22, 2, 88]
FULL_COMPS = QUICK_COMPS + [89, 64, 279, 281, 283]


def sections(path):
    out, cur = {}, None
    with lzma.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("## "):
                cur = line[3:].strip()
                out[cur] = []
            elif cur is not None:
                out[cur].append(line)
    return out


def blocks(lines):
    """job lines -> {component: text}"""
    out = {}
    for b in "".join(lines).split("\nE\n"):
        b = b.strip("\n")
        if b:
            out[int(b.split("\n")[0].split()[1])] = b + "\nE\n"
    return out


def rows(lines):
    return {int(l.split()[0]): l.split() for l in lines if l.strip() and not l.startswith("#")}


def quadrature(tmp, full):
    exe = C.eval_d3()
    if not exe:
        return False, "cannot build eval_d3"
    jobs = sections(os.path.join(DATA, "d2-jobs-d3.txt.xz"))
    runs = sections(os.path.join(DATA, "d2-integrals-d3.txt.xz"))
    comps = FULL_COMPS if full else QUICK_COMPS
    B = blocks(jobs["job-d3"])
    job = os.path.join(tmp, "job.txt")
    with open(job, "w") as fh:
        fh.write("".join(B[c] for c in comps))
    t1 = time.time()
    out = os.path.join(tmp, "out.txt")
    st, so, se = C.run([exe, job, out, "-g", "0", "-L", "320", "-q", "12", "12", "10", "-c", "40,80,160", "-t",
                        C.THREADS])
    if st:
        return False, "eval_d3 failed: %s" % se[-500:]
    ref = rows(runs["d3R-g0-q12-c160"])
    new = rows(open(out).readlines())
    kinds = {}
    for c in comps:
        k = [l.split()[2].split(":")[0] if l.startswith("T2") else l.split()[0] for l in B[c].split("\n")[1:-2]]
        kinds[c] = ",".join(sorted(set(k)))
    worst = 0.0
    print("(a) eval_d3 on %d components (%.0f s), against the stored run d3R-g0-q12-c160 (gauge 0 = gaussian-delta, "
          "gauge 1 = delta-delta):" % (len(comps), time.time() - t1))
    for c in comps:
        a, b = new[c], ref[c]
        dev = max(abs(float(x) - float(y)) / max(abs(float(y)), 1e-300)
                  for x, y in zip(a[1:], b[1:]) if float(y) != 0 and "e" in y)
        worst = max(worst, dev)
        print("    %3d %-14s gd %+.15e dd %+.15e  largest relative difference %.1e" % (
            c, kinds[c], float(a[1]), float(a[1 + 2 + 3]), dev))
    # the radial moments: the whole job
    jx = os.path.join(tmp, "extra.txt")
    with open(jx, "w") as fh:
        fh.write("".join(jobs["job-d3-extra"]))
    ox = os.path.join(tmp, "extra-out.txt")
    st, so, se = C.run([exe, jx, ox, "-g", "0", "-L", "320", "-1"])
    ident = not st and open(ox).read() == "".join(runs["d3-extra-g0"])
    old, new = rows(runs["d3-extra-g0"]), rows(open(ox).readlines()) if not st else {}
    G = max(abs(float(x)) for r in old.values() for x in r[1:])
    wm = max((abs(float(x) - float(y)) / max(abs(float(y)), 1e-4 * G) for i in old if i in new
              for x, y in zip(new[i][1:], old[i][1:])), default=float("inf"))
    same = not st and set(new) == set(old) and all(len(new[i]) == len(old[i]) for i in old) and wm <= 1e-12
    print("    the %d radial moments of d3-extra-g0: %s" % (
        len(old), "identical" if ident else "within %.1e of themselves (of 1e-4 of the largest, %.1e, for those that "
        "vanish)%s" % (wm, G, "" if same else ": DIFFERENT")))
    return worst <= 1e-11 and same, "eval_d3: %d components within %.0e, moments %s" % (
        len(comps), worst, "identical" if ident else "within %.0e" % wm if same else "different")


def multipoint(tmp, full):
    MP = C.load("multipoint_d2", os.path.join(C.HIGHER, "multipoint_d2.py"))
    text, fin = MP.values()
    okb = text == open(os.path.join(DATA, "d2-multipoint-d3.txt")).read()
    print("(b) data/d2-multipoint-d3.txt from the stored passes (multipoint_d2.py): %s" % (
        "identical" if okb else "DIFFERENT"))
    rel = sorted((abs(fin[i][4 + g] / fin[i][2 * g]), i, g) for i in fin for g in (0, 1))
    print("    the change h = 0.025 -> 0.0125 of the table, relative to the value: %.1e to %.1e; above 2e-5: %s" % (
        rel[0][0], rel[-1][0], ", ".join("%d %s %.1e" % (i, ("dd", "gd")[g], r) for r, i, g in rel if r > 2e-5)))
    S = MP.sections(MP.RUNS)
    runs = [MP.read(S[k]) for k in ("d3-prod", "d3-prod2", "d3-prod1b")]
    pulls = []
    for i in MP.IDS:
        xs = [r[i] for r in runs if i in r]
        if len(xs) > 1:
            pulls += [(abs(xs[0][k] - xs[1][k]) / (xs[0][k + 1] ** 2 + xs[1][k + 1] ** 2) ** 0.5, i, k) for k in (1, 3)]
    pulls.sort()
    print("    two passes of %d integrals: they differ by %.2f to %.2f standard deviations; Birge-scaled (above 1): %s" % (
        len(pulls) // 2, pulls[0][0], pulls[-1][0],
        ", ".join("%d %s %.2f" % (i, "dd" if k == 1 else "gd", x) for x, i, k in pulls if x > 1)))
    exe = C.qmc()
    B = C.tropical_binaries()
    if not exe or not B:
        return False, "cannot build qmc or the table"
    passes = MP.options(S["d3-prod"])
    stored = MP.read(S["d3-prod"])
    ids = [251, 284, 332, 335] if full else [251]
    okc = True
    print("(c) qmc on the stored production pass (d3-prod), the h = 0.025 table:")
    for i in ids:
        opts = [o for ii, o in passes if i in ii][0]
        t1 = time.time()
        st, so, se = C.run([exe, B["table"], MP.KEYS[i]] + opts.split() + ["--threads", C.THREADS])
        m = re.search(r"dd (\S+) (\S+) gd (\S+) (\S+)", so)
        g = re.search(r"gauge difference dd - gd (\S+) (\S+)", so)
        if st or not m or not g:
            print("    %d: qmc failed %s" % (i, se[-300:]))
            okc = False
            continue
        dd, edd, gd, egd = map(float, m.groups())
        new = "dd %.10e %.2e gd %.10e %.2e" % (dd, edd, gd, egd)
        s = stored[i]
        old = "dd %.10e %.2e gd %.10e %.2e" % s[1:5]
        same = new == old
        okc = okc and same
        print("    %d %-16s %s (%.0f s): %s; dd - gd %+.6e, error from its %s shifts %.2e (naive sqrt(edd^2 + "
              "egd^2) %.2e)" % (i, s[0], new, time.time() - t1, "= the stored pass" if same else "STORED: " + old,
                                float(g.group(1)), opts.split()[1], float(g.group(2)), (edd ** 2 + egd ** 2) ** 0.5))
    return okb and okc, "multipoint values rebuilt %s; qmc = the stored pass for %s" % (
        "identically" if okb else "DIFFERENTLY", ",".join(map(str, ids)))


def main():
    t0 = time.time()
    full = os.environ.get("REBAR_L15_FULL") == "1"
    with tempfile.TemporaryDirectory() as tmp:
        oka, sa = quadrature(tmp, full)
        okb, sb = multipoint(tmp, full)
    C.verdict("L15", oka and okb, "%s; %s; %.0f s" % (sa, sb, time.time() - t0))


if __name__ == "__main__":
    main()

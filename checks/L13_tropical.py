#!/usr/bin/env python3
# L13_tropical.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L13: the tropical sampler of the four-loop integrals: its table is the one the GPUs used, its emulated device
# reproduces the host reference sample by sample, and in d = 1 it reproduces the exact integrals within its errors.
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
"""L13 -- the tropical sampler: the table, the device against the host, and d = 1 against the exact integrals.

Claim (the evaluation of d3 in d = 3): the 4292 four-loop integrals of the GPU runs are sampled
by the program of instanton/tropical, whose device code (src/d3dev.h, compiled for the GPU by nvcc with --fmad=false
and on the host as an emulated device) reproduces the host reference trop3p (src/trop3p.cpp) per sample, so that
the host reference, testable on a workstation, stands for the GPU; the reference reproduces, in d = 1 where the
propagators are known in closed form, the exact values of the same integrals within its statistical errors; and
the propagator table of the runs is rebuilt from the instanton library (bit for bit with the libm of the runs'
machine, to the last bits of its entries with another).

Inputs: instanton/tropical (src, Makefile, lists/prod.txt, low.txt), instanton/numerics/inst.cpp (the table),
integrators/tropical/include/rbar (Philox); instanton/data/d3-manifest-multipoint.json.xz; instanton/higher/eval2_d1.cpp.
What runs:
  (a) make -C instanton/tropical cpu trop3p table: build/s3-h025.bin against the table of the GPU runs (SHA-256
      b6d86d4b...) through its fingerprint (checks/common.py, TABLE_RUNS: the header, and per part the sums and the
      sums of absolute values of blocks of 65536 entries): another libm changes the last bits of some entries (glibc
      2.43: 31043 of the 2036385 entries of the remainder of L, by at most 1.05e-16 of its largest value, and 1302 of
      that of L_T, by 7.2e-17; the SHA-256 differs), so the block sums must agree within 1e-15 of the part's largest
      value per entry; whether the table is bitwise that of the runs is printed;
  (b) d3prod on the emulated device, every 20th integral of the two lists (with REBAR_L13_FULL=1 all of them):
      its start-up self-test (1024 samples of every class: per-sample weights and Hepp-sector hashes of the device
      program equal to trop3p's sample(), bitwise) and its refcheck (2000 samples per integral, device against
      trop3p's host loop);
  (c) d = 1: multi-point integrals of the manifest with at most 4 points chosen by feature (subG0 terms with the
      mixture of their surrogates, H and HT self-loops, x2, x dPhi and Phi^2 weights, plain ones; quick: 12 of
      them, full: 38), trop3p with the settings of the d = 1 validation (2e5 samples, quick; 1e6 and two seeds,
      full) against eval2_d1, in the gauges delta-delta and gaussian-delta (the self-loops expanded, H = L(x,x)
      - 1/2); the chi^2 of the pulls.
PASS: (a) the header equal and the block sums within that tolerance; (b) every class and integral PASS; (c) chi^2 with
p-value > 1e-3 and every |pull| < 4.5.
"""
import itertools
import json
import lzma
import math
import os
import re
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the tropical sampler: the table of the GPU runs rebuilt to the last bits, the emulated device equal to the "
         "host reference per sample, and d = 1 integrals against their exact values within the errors")
QUICK = True
TROP_D1 = ["--mu", "0.4", "--soft", "0.7", "--mart", "0.5", "--adapt", "3", "--subnu", "--artv", "0"]


def parse(key):
    n, ws, es, r2, sub = key.split("|")[:5]
    edges = []
    for e in es.split(","):
        a, rest = e.split("-")
        k = 0
        while rest[k].isdigit():
            k += 1
        edges.append((int(a), int(rest[:k]), rest[k:]))
    return int(n), ws.split(";"), edges, sub == "1"


def select(full):
    with lzma.open(os.path.join(C.ROOT, "instanton", "data", "d3-manifest-multipoint.json.xz"), "rt") as fh:
        m = json.load(fh)
    quota = {"sub": 5, "H": 8, "HT": 8, "x2": 5, "xd": 6, "P2": 4, "plain": 2} if full else \
        {"sub": 2, "H": 2, "HT": 2, "x2": 2, "xd": 2, "P2": 1, "plain": 1}
    picks = []
    for x in m["integrals"]:
        if x["points"] > 4:
            continue
        n, ws, edges, sub = parse(x["spec"])
        types = set(t for i, j, t in edges if i == j)
        f = "sub" if sub else "HT" if "HT" in types else "H" if "H" in types else \
            "x2" if any("x2" in w for w in ws) else "xd" if any("xdPhi" in w for w in ws) else \
            "P2" if any("Phi*Phi" in w for w in ws) else "plain"
        if quota.get(f, 0) > 0:
            quota[f] -= 1
            picks.append((x, f))
    return picks


def d1_check(B, tmp, full):
    picks = select(full)
    expand = {}
    keys, specs = os.path.join(tmp, "keys.txt"), os.path.join(tmp, "specs.txt")
    with open(keys, "w") as fk, open(specs, "w") as fs:
        for x, f in picks:
            fk.write("%d %s\n" % (x["id"], x["spec"]))
            n, ws, edges, sub = parse(x["spec"])
            loops = [e for e in edges if e[0] == e[1]]
            rest = [e for e in edges if e[0] != e[1]]
            terms = []
            for k in range(len(loops) + 1):
                for A in itertools.combinations(range(len(loops)), k):
                    sid = x["id"] * 100 + len(terms)
                    es = rest + [(loops[a][0], loops[a][0], "L" if loops[a][2] == "H" else "LT") for a in A]
                    fs.write("%d %d %s %d %s 0 %d\n" % (sid, n, " ".join(ws), len(es),
                                                        " ".join("%d %d %s" % e for e in es), 1 if sub else 0))
                    terms.append((sid, (-0.5) ** (len(loops) - k)))
            expand[x["id"]] = dict(feature=f, spec=x["spec"], terms=terms)
    exe = C.eval_d1()
    st, so, se = C.run([exe, specs, os.path.join(tmp, "exact.txt"), "--gauges", "0,1"])
    ex = {}
    for line in open(os.path.join(tmp, "exact.txt")):
        p = line.split()
        if len(p) >= 3 and not line.startswith("#"):
            ex[int(p[0])] = (float(p[1]), float(p[2]))
    n, seeds = ("1e6", (1, 2)) if full else ("2e5", (1,))
    runs = []
    for s in seeds:
        out = os.path.join(tmp, "trop-s%d.txt" % s)
        C.run([B["trop3p"], keys, out] + TROP_D1 + ["--n", n, "--seed", str(s)])
        r = {}
        for line in open(out):
            p = line.split()
            if line.startswith("#") or len(p) < 7 or p[1] == "extra":
                continue
            r[int(p[0])] = (float(p[3]), float(p[4]), float(p[5]), float(p[6]))
        runs.append(r)
    chi, nn, worst = 0.0, 0, 0.0
    print("(c) d = 1, trop3p (%s samples, seeds %s) against eval2_d1; pulls in the gauges delta-delta / gaussian-delta"
          % (n, ",".join(map(str, seeds))))
    for i, v in sorted(expand.items()):
        e = [sum(c * ex[t][g] for t, c in v["terms"]) for g in (0, 1)]
        pulls = []
        for r in runs:
            a = r[i]
            p0, p1 = (a[0] - e[0]) / a[1], (a[2] - e[1]) / a[3]
            pulls.append("%+.2f/%+.2f" % (p0, p1))
            chi += p0 * p0 + p1 * p1
            nn += 2
            worst = max(worst, abs(p0), abs(p1))
        print("    %-5d %-6s %-44s exact %+.9e %+.9e  %s" % (i, v["feature"], v["spec"][:44], e[0], e[1], " ".join(pulls)))
    z = ((chi / nn) ** (1 / 3) - (1 - 2 / (9 * nn))) / math.sqrt(2 / (9 * nn))
    p = 0.5 * math.erfc(z / math.sqrt(2))
    print("    chi^2 = %.1f / %d, p-value %.2f (Wilson-Hilferty), largest |pull| %.2f" % (chi, nn, p, worst))
    return p > 1e-3 and worst < 4.5, chi, nn, len(expand)


def main():
    t0 = time.time()
    full = os.environ.get("REBAR_L13_FULL") == "1"
    B = C.tropical_binaries()
    if not B:
        C.verdict("L13", False, "cannot build instanton/tropical")
    oka, bitwise, tw = C.table_check(B["table"])
    print("(a) build/s3-h025.bin against the table of the GPU runs: %s; its block sums within %.1e of the largest "
          "value per entry (tolerance %.0e)%s" % ("bitwise, SHA-256 %s..." % C.TABLE_SHA256[:16] if bitwise else
                                                  "not bitwise", tw, C.TABLE_TOL, "" if oka else ": DIFFERENT"))
    with tempfile.TemporaryDirectory() as tmp:
        lst = os.path.join(tmp, "list.txt")
        k = 0
        with open(lst, "w") as fh:
            for name in ("prod.txt", "low.txt"):
                lines = [l for l in open(os.path.join(C.TROPICAL, "lists", name)) if not l.startswith("#") and l.strip()]
                for j, line in enumerate(lines):
                    if full or j % 20 == 0:
                        fh.write(line)
                        k += 1
        t1 = time.time()
        st, so, se = C.run([B["d3prod"], "--list", lst, "--tab", B["table"], "--out", os.path.join(tmp, "o"), "--device",
                            "emu", "--threads", C.THREADS, "--selftest", "1024", "--refcheck", "2000", "--probe", "1",
                            "--noabort"])
        log = open(os.path.join(tmp, "o", "run.log")).read() if os.path.exists(os.path.join(tmp, "o", "run.log")) else ""
        m1 = re.search(r"self-test: (\d+) classes PASS, (\d+) FAIL", log)
        m2 = re.search(r"refcheck: (\d+) integrals PASS, (\d+) FAIL", log)
        okb = bool(m1 and m2) and m1.group(2) == "0" and m2.group(2) == "0" and int(m2.group(1)) == k and \
            "bitwise" in log
        print("(b) d3prod, emulated device, %d integrals (%.0f s): %s; %s" % (
            k, time.time() - t1, m1.group(0) if m1 else "no self-test", m2.group(0) if m2 else "no refcheck"))
        for line in log.splitlines():
            if line.startswith("self-test ("):
                print("    " + line)
        okc, chi, nn, ni = d1_check(B, tmp, full)
    ok = oka and okb and okc
    C.verdict("L13", ok, "table as the GPU runs' (%s); emulated device = host on %d integrals (%s classes, bitwise); "
              "d = 1: %d integrals, chi^2 %.1f/%d; %.0f s" % ("bitwise" if bitwise else "within %.0e" % C.TABLE_TOL, k,
                                                               m1.group(1) if m1 else "?", ni, chi, nn,
                                                               time.time() - t0))


if __name__ == "__main__":
    main()

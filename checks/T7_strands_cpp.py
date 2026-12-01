#!/usr/bin/env python3
# T7_strands_cpp.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check T7: the C++ strand engine groups/src/strands.h prints the group factors of theories/strands.py (the complex
# field of U(n) x U(m) included), and from the group files of the cubic and O(n) x O(2) models gives the counts of the
# hard-wired counters of groupweights.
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
"""T7 -- the generic strand engine (groups/build/rebar-forge.groups), which makes the sums of groups/, checked by
theories/strands.py and by the hard-wired counters of groupweights.

Claim: groups/src/strands.{h,cpp}, the production engine of groups/ (make -C groups), computes from the group files
(theories/groups) the group factor of a graph exactly as theories/strands.py prints it, and from cubic.json and
OnxOm.json (m = 2) the counts cnt(t, k, j) of every class and the sums of every order that the hard-wired counters
groups/src/cubic.cpp and onm.cpp, independent of the group files, give through groupweights.

Inputs: groups/src/strands.h, strands.cpp, strands_main.cpp with tensors.cpp, cubic.cpp, onm.cpp and the exact
arithmetic and JSON reader of theories/src (exact.cpp, json.cpp), built into checks/build/strands; theories/strands.py;
theories/groups/{ON,cubic,OnxOm,QCD,QED,UnxUm}.json; the class tables
groups/build/classes/<o>.tsv (made by groups/classes.py if missing, as G7 does); groupweights (as G7); the QCD and QED
graphs of check G7.
What runs:
  (a) theories/strands.py and strands, both with --stats (the time removed), on every class of b1-b5, h2-h5, c1-c5 with
      ON.json, cubic.json, OnxOm.json (m = 2 and m symbolic) and UnxUm.json (the complex field, summed over the
      arrangements of Phi and Phibar), on every 50th class of b6 and every 25th of h6 and c6 with UnxUm.json, and on
      every QCD (T_F = 1/2 and T_F = 1) and QED graph of G7; with UnxUm.json the C++ engine keeps one of every two
      conjugate states (Phi <-> Phibar) and theories/strands.py both, so its largest number of states is half;
  (b) strands --classes --model --order --counts --sums and groupweights --counts --sums on every class of b1-b6, h2-h6,
      c1-c6, for the cubic and the O(n) x O(2) model: the counts of every class, the exact checks of the counters run
      on the engine's counts, and the sums of every order (the JSON that groups/rg.py reads).
PASS: every output identical, character for character (with UnxUm.json, but for the number of states, half in C++).
"""
import contextlib
import io
import os
import re
import shutil
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the generic strand engine that makes the sums of groups/ gives the group factors of theories/strands.py, the "
         "arrangements of a complex field included, and the counts and sums of the hard-wired cubic and O(n) x O(2) "
         "counters of groupweights, from the group files")
QUICK = False
SMALL = ["b%d" % L for L in range(1, 6)] + ["h%d" % L for L in range(2, 6)] + ["c%d" % L for L in range(1, 6)]
ORDERS = ["b%d" % L for L in range(1, 7)] + ["h%d" % L for L in range(2, 7)] + ["c%d" % L for L in range(1, 7)]
GROUPS = os.path.join(C.ROOT, "theories", "groups")
TIME = re.compile(r"; [0-9.]+ s$", re.M)
STATES = re.compile(r"largest number of states (\d+)")
# The files whose states come in conjugate pairs (Phi <-> Phibar), and the classes at six loops taken with UnxUm.json
# (every k-th of a table).
CONJUGATE = ("UnxUm.json",)
SIX = {"b6": 50, "h6": 25, "c6": 25}


def strands_binary():
    """groups/build/rebar-forge.groups compiled into checks/build/strands, rebuilt when a source or a header changed"""
    src, shared = os.path.join(C.GROUPS, "src"), os.path.join(C.ROOT, "theories", "src")
    out = os.path.join(C.BUILD, "strands")
    headers = [os.path.join(src, h) for h in ("strands.h", "tensors.h")] + \
        [os.path.join(shared, h) for h in ("exact.h", "json.h")]
    if os.path.exists(out) and any(os.path.getmtime(out) < os.path.getmtime(h) for h in headers):
        os.remove(out)
    sources = [os.path.join(src, f) for f in ("strands_main.cpp", "strands.cpp", "tensors.cpp", "cubic.cpp", "onm.cpp")]
    sources += [os.path.join(shared, f) for f in ("exact.cpp", "json.cpp")]
    return C._compile(out, sources, ["-fopenmp"])


def part_a(S, G7, exe, work, problems):
    """the two engines on the same graphs"""
    cases = []
    nk = [x for o in SMALL for x, _ in G7.class_table(o, work)[1]]
    for g, sets in (("ON.json", []), ("cubic.json", []), ("OnxOm.json", ["m=2"]), ("OnxOm.json", []),
                    ("UnxUm.json", [])):
        cases += [(g, sets, ["--nickel", x]) for x in nk]
    cases += [("UnxUm.json", [], ["--nickel", x]) for o in SIX for x, _ in G7.class_table(o, work)[1][::SIX[o]]]
    for _, graphs, _, _ in G7.qcd_graphs():
        for t in (graphs if isinstance(graphs, list) else [graphs]):
            cases += [("QCD.json", [], ["--graph", t]), ("QCD.json", ["T_F=1"], ["--graph", t])]
    cases += [("QED.json", [], ["--graph", t]) for _, t, _, _ in G7.qed_graphs()]
    per, tpy, tcc = {}, 0.0, 0.0
    for g, sets, args in cases:
        argv = [os.path.join(GROUPS, g)] + [y for s in sets for y in ("--set", s)] + args + ["--stats"]
        t0 = time.time()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                S.main(argv)
            py = buf.getvalue()
        except Exception as e:  # noqa: BLE001
            py = buf.getvalue() + "error: %s\n" % e
        t1 = time.time()
        st, so, se = C.run([exe] + argv)
        cc = so + ("" if not st else "error: %s\n" % se.strip())
        tcc += time.time() - t1
        tpy += t1 - t0
        k = per.setdefault(g + ("" if not sets else " " + ",".join(sets)), [0, 0])
        k[0] += 1
        py, cc = TIME.sub("", py), TIME.sub("", cc)
        if g in CONJUGATE:
            # the C++ engine keeps one of every two conjugate states, theories/strands.py both
            sp, sc = STATES.search(py), STATES.search(cc)
            if sp and sc and int(sp.group(1)) == 2 * int(sc.group(1)):
                py, cc = STATES.sub("", py), STATES.sub("", cc)
        if py != cc:
            k[1] += 1
            problems.append("%s %s %s: theories/strands.py and strands differ" % (g, " ".join(sets), " ".join(args)))
    for key, (a, b) in sorted(per.items()):
        print("      %-20s %4d graphs, %d different" % (key, a, b))
    print("  (a) %d graphs: theories/strands.py %.1f s, strands %.1f s (process start-up included)" % (
        len(cases), tpy, tcc))
    return len(cases)


def part_b(G7, exe, gw, work, problems):
    """per class the counts, per order the sums, of strands and of groupweights"""
    n, ns, t0 = 0, 0, time.time()
    for model, g, sets in (("cubic", "cubic.json", []), ("onm", "OnxOm.json", ["--set", "m=2"])):
        nm = 0
        for o in ORDERS:
            table, rows = G7.class_table(o, work)
            out = {p: [os.path.join(work, "%s-%s-%s.%s" % (p, model, o, x)) for x in ("counts", "json")]
                   for p in ("gw", "st")}
            st1, _, se1 = C.run([gw, model, o[0], o[1:], table, "--m", "2", "--counts", out["gw"][0], "--sums",
                                 out["gw"][1]])
            st2, _, se2 = C.run([exe, os.path.join(GROUPS, g)] + sets + ["--classes", table, "--model", model,
                                                                          "--order", o, "--counts", out["st"][0],
                                                                          "--sums", out["st"][1]])
            if st1 or st2:
                problems.append("%s %s: exit status %d (groupweights), %d (strands): %s" % (
                    model, o, st1, st2, (se1 + se2)[-300:]))
                continue
            with open(out["gw"][0]) as fa, open(out["st"][0]) as fb:
                la, lb = fa.read().splitlines(), fb.read().splitlines()
            bad = sum(1 for x, y in zip(la, lb) if x != y) + abs(len(la) - len(lb))
            if bad or len(la) != len(rows):
                problems.append("%s %s: %d of %d classes with different counts" % (model, o, bad, len(rows)))
            with open(out["gw"][1]) as fa, open(out["st"][1]) as fb:
                if fa.read() != fb.read():
                    problems.append("%s %s: the sums of strands and of groupweights differ" % (model, o))
            nm += len(la)
            ns += 1
        print("  (b) %-5s %d classes of %s: the counts and the sums of groupweights" % (model, nm, ", ".join(ORDERS)))
        n += nm
    print("      %.1f s" % (time.time() - t0))
    return n, ns


def main():
    S = C.load("strands", os.path.join(C.ROOT, "theories", "strands.py"))
    G7 = C.load("G7_strands", os.path.join(C.HERE, "G7_strands.py"))
    exe = strands_binary()
    if not exe:
        C.verdict("T7", False, "groups/src/strands*.cpp could not be built (g++ with C++17 and OpenMP)")
    gw = C.groupweights()
    if not gw:
        C.verdict("T7", False, "groupweights could not be built (g++ with C++17 and OpenMP)")
    problems = []
    work = tempfile.mkdtemp(prefix="T7_")
    try:
        t0 = time.time()
        na = part_a(S, G7, exe, work, problems)
        nb, ns = part_b(G7, exe, gw, work, problems)
        print("  %.1f s in all" % (time.time() - t0))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for p in problems[:20]:
        print("  " + p)
    C.verdict("T7", not problems, "%d graphs as theories/strands.py; %d classes with the counts, %d orders with "
              "the sums of the counters%s" % (na, nb, ns, "" if not problems else "; %d DIFFERENCES" % len(problems)))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# G8_forge.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check G8: the compiled generator of graphs, theories/bin/rebar-forge.graphs, gives the graphs and weights of theories/forge.py,
# the integrator's lists of the phi^4 functions, the O(N) weights of the ledger's classes with the group factor of
# the strand engine, and, where instanton/ is present, the term list of the expansion around the instanton.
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
"""G8 -- the compiled generator of graphs (theories/bin/rebar-forge.graphs) against forge.py, the lists, the tables and topogen.py.

Claim (theories/src/forge.h): theories/src/forge.{h,cpp}, the core of theories/forge.py in C++ with the canonical form
of theories/identifier.py, generates from the bare topologies and the theory file the same graphs with the same exact
weights and the same identifiers, driven only by data: the functions of a theory file, or pieces described as data
(instanton/topological/topogen.py --describe); with --group the weight of a graph times its group factor from the
strand engine of groups/src.

Inputs: theories/src/*.cpp and groups/src/strands.cpp (built into checks/build/forge); graphs/bin/topologies (built
by make -C graphs); theories/forge.py, identifier.py, rules.py, phi4-zm.json, groups/ON.json; the integrator's lists
integrators/tropical/data/lists/gamma<E>_L<L>.txt (or .txt.xz) and, for REBAR_G8_FULL, graphs/lists/9-loop-4 and 10-loop-4; the
class tables groups/build/classes/<o>.tsv (made by groups/classes.py if missing, as G7 does); where instanton/ is
present, topogen.py and the cached term list of check L14 (checks/build/cache/higher-<hash>/pieces.json).
What runs:
  (a) forge and forge.py on Gamma4 at 1..6 vertices and Gamma2 at 2..6 of theories/phi4-zm.json: the outputs
      (identifier TAB weight, sorted) character for character;
  (b) forge on Gamma4 at 1..6 loops and Gamma2 at 2..8 (REBAR_G8_FULL=1: with --1pi also Gamma4 at 7 and 8 loops and
      Gamma2 at 9 and 10, several minutes; and Gamma4 at 9 and 10 loops with --1pi --topologies-from the stored
      topologies graphs/lists/<L>-loop-4, forge streaming its lines to a sort on disk in the work directory and the
      list converted by REBAR_JOBS processes, sorted and compared streamed: 9 loops 197022 graphs, forge 40 s and
      50 MB, 5 min in all; 10 loops 1593254 graphs, forge 7 min with 4 MB and 264 MB for its sort, the conversion
      35 min with two processes of 80 MB each, 45 min and 1.1 GB of temporary files in all): the set of the
      identifiers equals that of the integrator's list (its Nickel indices named by identifier.py), every weight is
      (-1)^V S_G where the list carries S_G, and forge --1pi gives the same output as forge at 6 loops (Gamma4) and 8
      (Gamma2);
  (c) forge --group theories/groups/ON.json on the same functions through b6 and h6: for every class of the
      ledger's tables, its graph is generated and (-1)^V times the coefficient of u^V of its weight is the table's
      weight polynomial S_G T_G(N);
  (d) if instanton/ and the cached list are present: topogen.py --describe for every piece and order through
      relative O(t^3), forge --pieces on it, and the term list equal to the cached pieces.json of topogen.py, term
      for term and in its text (the generator field aside); skipped otherwise (check L14 writes the cached list:
      run it first).
PASS: every comparison equal.
"""
import contextlib
import hashlib
import heapq
import io
import json
import lzma
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the compiled generator theories/bin/rebar-forge.graphs gives the graphs, weights and identifiers of theories/forge.py, "
         "the integrator's lists, the ledger's O(N) weights with the strand engine, and the term list of topogen.py")
QUICK = False
FULL = os.environ.get("REBAR_G8_FULL") == "1"
THEORIES = os.path.join(C.ROOT, "theories")
PHI4 = os.path.join(THEORIES, "phi4-zm.json")
TOPOLOGIES = os.path.join(C.ROOT, "graphs", "bin", "topologies")


def forge_binary():
    """theories/src compiled into checks/build/forge, rebuilt when a source or a header changed"""
    src, gsrc = os.path.join(THEORIES, "src"), os.path.join(C.GROUPS, "src")
    out = os.path.join(C.BUILD, "forge")
    headers = [os.path.join(src, h) for h in ("forge.h", "canon.h", "exact.h", "json.h")] + \
        [os.path.join(gsrc, "strands.h")]
    if os.path.exists(out) and any(os.path.getmtime(out) < os.path.getmtime(h) for h in headers):
        os.remove(out)
    sources = [os.path.join(src, f) for f in ("forge_main.cpp", "forge.cpp", "canon.cpp", "exact.cpp", "json.cpp")]
    return C._compile(out, sources + [os.path.join(gsrc, "strands.cpp")], ["-O3"])


def run_forge(exe, args):
    st, so, se = C.run([exe] + args, env=dict(C.ENV, REBAR_TOPOLOGIES=TOPOLOGIES))
    if st:
        raise RuntimeError("forge %s: %s" % (" ".join(args), se[-500:]))
    return so


def part_a(FG, RU, exe, problems):
    rules = RU.load(PHI4)
    n, tpy, tcc = 0, 0.0, 0.0
    for name, lo in (("Gamma4", 1), ("Gamma2", 2)):
        for V in range(lo, 7):
            t0 = time.time()
            out = FG.forge(rules, name, V)[0]
            py = "".join("%s\t%s\n" % (k, out[k]) for k in sorted(out))
            t1 = time.time()
            cc = run_forge(exe, [PHI4, name, str(V)])
            tcc += time.time() - t1
            tpy += t1 - t0
            n += len(out)
            if py != cc:
                problems.append("(a) %s at %d vertices: forge and forge.py differ" % (name, V))
    print("  (a) %d graphs of Gamma4 (1..6 vertices) and Gamma2 (2..6) as forge.py: forge.py %.1f s, forge %.1f s"
          % (n, tpy, tcc))
    return n


def parse(text):
    out = {}
    for line in text.splitlines():
        k, w = line.split("\t", 1)
        out[k] = w
    return out


def part_b(FG, ID, exe, work, problems):
    n = 0
    # forge.py's route to 6 and 8 loops, then (REBAR_G8_FULL) the direct 1PI enumeration (--1pi)
    plan = [("Gamma4", 4, range(1, 7), []), ("Gamma2", 2, range(2, 9), [])]
    if FULL:
        plan += [("Gamma4", 4, range(7, 9), ["--1pi"]), ("Gamma2", 2, range(9, 11), ["--1pi"])]
    for name, E, loops, opts in plan:
        for L in loops:
            V = L - 1 + E // 2
            t0 = time.time()
            text = run_forge(exe, [PHI4, name, str(V)] + opts)
            got = {k: Fraction(w) for k, w in parse(text).items()}
            dt = time.time() - t0
            if L in (6, 8) and not opts and text != run_forge(exe, [PHI4, name, str(V), "--1pi"]):
                problems.append("(b) %s at %d loops: forge --1pi differs from forge" % (name, L))
            lst = {ID.identifier(ID.from_nickel(nk)): S for nk, S in FG.read_list(E, L)}
            missing, extra = set(lst) - set(got), set(got) - set(lst)
            bad = [k for k, S in lst.items() if k in got and S is not None and got[k] != (-1) ** V * S]
            weighted = sum(1 for S in lst.values() if S is not None)
            if missing or extra or bad:
                problems.append("(b) %s at %d loops: %d missing, %d extra, %d weights different" % (
                    name, L, len(missing), len(extra), len(bad)))
            print("      %s at %d loops%s: %d graphs (%d with S_G in the list), forge %.1f s" % (
                name, L, " (--1pi)" if opts else "", len(got), weighted, dt))
            n += len(lst)
    if FULL:
        n += part_b_stored(exe, work, problems)
    print("  (b) %d graphs as the integrator's lists" % n)
    return n


def convert_part(job):
    """(list, part, nparts, out): the identifier and S_G (as forge.py read_list reads them) of every nparts-th graph
    of an integrator list, one line each, into out; a worker of C.pmap"""
    path, part, nparts, out = job
    ID = C.load("identifier", os.path.join(THEORIES, "identifier.py"))
    n = 0
    with (lzma.open(path, "rt") if path.endswith(".xz") else open(path)) as fh, open(out, "w") as o:
        for k, line in enumerate(fh):
            p = line.rstrip("\n").split("\t")
            if k % nparts != part or len(p) < 3 or "|" not in p[1] or line.startswith("#"):
                continue
            S = Fraction(p[2]).limit_denominator(10 ** 6) if any(x.startswith("1VR=") for x in p) else None
            o.write("%s\t%s\n" % (ID.identifier(ID.from_nickel(p[1])), S))
            n += 1
    return n


def sorted_lines(path):
    with open(path) as fh:
        for line in fh:
            yield tuple(line.rstrip("\n").split("\t"))


def compare_sorted(forge_out, V, parts):
    """forge's sorted output against the sorted parts of a converted list, streamed: (graphs of forge, of the list,
    of the list with S_G, missing, extra, weights different, identifiers repeated in the list)"""
    a, b = sorted_lines(forge_out), heapq.merge(*[sorted_lines(p) for p in parts])
    c = dict.fromkeys(("na", "nb", "weighted", "missing", "extra", "bad", "dup"), 0)
    x, y, last = next(a, None), next(b, None), None
    while x is not None or y is not None:
        if y is not None and y[0] == last:
            c["dup"] += 1
            y = next(b, None)
        elif y is None or (x is not None and x[0] < y[0]):
            c["extra"] += 1
            c["na"] += 1
            x = next(a, None)
        elif x is None or y[0] < x[0]:
            c["missing"] += 1
            c["nb"] += 1
            last, y = y[0], next(b, None)
        else:
            c["na"] += 1
            c["nb"] += 1
            if y[1] != "None":
                c["weighted"] += 1
                c["bad"] += Fraction(x[1]) != (-1) ** V * Fraction(y[1])
            last, x, y = y[0], next(a, None), next(b, None)
    return c


def part_b_stored(exe, work, problems, loops=(9, 10)):
    """REBAR_G8_FULL: Gamma4 at 9 and 10 loops from the stored lists of graphs/lists (forge --1pi --topologies-from),
    against the integrator's lists converted by REBAR_JOBS worker processes and compared streamed"""
    n = 0
    for L in loops:
        V = L + 1
        listfile = os.path.join(C.ROOT, "integrators", "tropical", "data", "lists", "gamma4_L%d.txt" % L)
        listfile += "" if os.path.exists(listfile) else ".xz"
        out = os.path.join(work, "forge-%d.out" % L)
        t0 = time.time()
        with open(out, "w") as fh:
            p = subprocess.run([exe, PHI4, "Gamma4", str(V), "--1pi", "--topologies-from",
                                os.path.join(C.ROOT, "graphs", "lists", "%d-loop-4" % L)], stdout=fh,
                               stderr=subprocess.PIPE, universal_newlines=True,
                               env=dict(C.ENV, TMPDIR=work, REBAR_TOPOLOGIES=TOPOLOGIES))
        if p.returncode:
            raise RuntimeError("forge Gamma4 %d: %s" % (V, p.stderr[-500:]))
        dt, t1 = time.time() - t0, time.time()
        parts = [os.path.join(work, "c%d-%d.txt" % (L, k)) for k in range(max(1, C.JOBS))]
        C.pmap(convert_part, [(listfile, k, len(parts), q) for k, q in enumerate(parts)])
        for q in parts:
            st, so, se = C.run(["sort", "-S", "256M", "-T", work, "-o", q + ".s", q], env=dict(C.ENV, LC_ALL="C"))
            if st:
                raise RuntimeError("sort %s: %s" % (q, se[-300:]))
            os.remove(q)
        c = compare_sorted(out, V, [q + ".s" for q in parts])
        for q in [q + ".s" for q in parts] + [out]:
            os.remove(q)
        if c["missing"] or c["extra"] or c["bad"] or c["dup"]:
            problems.append("(b) Gamma4 at %d loops from the stored list: %d missing, %d extra, %d weights different, "
                            "%d repeated" % (L, c["missing"], c["extra"], c["bad"], c["dup"]))
        print("      Gamma4 at %d loops (--1pi --topologies-from graphs/lists/%d-loop-4): %d graphs (%d with S_G in "
              "the list), forge %.0f s, the list converted and compared %.0f s" % (
                  L, L, c["na"], c["weighted"], dt, time.time() - t1))
        n += c["nb"]
    return n


def part_c(ID, S, G7, exe, work, problems):
    on = os.path.join(THEORIES, "groups", "ON.json")
    u, N = S.Poly.symbol("u"), S.Poly.symbol("N")
    n, extra = 0, 0
    for kind, name, orders in (("b", "Gamma4", range(1, 7)), ("h", "Gamma2", range(2, 7))):
        for L in orders:
            V = L + 1 if kind == "b" else L
            got = parse(run_forge(exe, [PHI4, name, str(V), "--group", on]))
            _, rows = G7.class_table("%s%d" % (kind, L), work)
            seen = set()
            for nk, wp in rows:
                k = ID.identifier(ID.from_nickel(nk))
                seen.add(k)
                want = sum((x * N ** j for j, x in enumerate(wp)), S.Poly())
                if k not in got:
                    problems.append("(c) %s%d %s: not generated" % (kind, L, nk))
                    continue
                c = (S.parse_poly(got[k]) * (-1) ** V).coefficient(u=V)
                if c != want:
                    problems.append("(c) %s%d %s: %s, the table %s" % (kind, L, nk, c, want))
                n += 1
            extra += len(set(got) - seen)
    print("  (c) %d classes of b1-b6, h2-h6 with the table's weight S_G T_G(N) (forge --group ON.json); %d graphs "
          "generated are not classes of the ledger's tables" % (n, extra))
    return n


def cached_pieces():
    """the cached term list of topogen.py (checks/common.py higher_terms, without generating it), or None"""
    if not os.path.isdir(os.path.join(C.ROOT, "instanton", "topological")):
        return None
    h = hashlib.sha256(b"higher")
    for f in C.GENERATOR:
        p = os.path.join(C.HIGHER, f)
        if not os.path.exists(p):
            return None
        h.update(C.sha256(p).encode())
    p = os.path.join(C.CACHE, "higher-%s" % h.hexdigest()[:16], "pieces.json")
    return p if os.path.exists(p) else None


def part_d(exe, work, problems):
    ref = cached_pieces()
    if ref is None:
        print("  (d) skipped: no instanton/ or no cached term list of topogen.py")
        return None
    desc, out = os.path.join(work, "t3.desc.json"), os.path.join(work, "t3.json")
    st, so, se = C.python(os.path.join(C.ROOT, "instanton", "topological", "topogen.py"), "--describe", desc)
    if st:
        raise RuntimeError("topogen.py --describe: %s" % se[-500:])
    t0 = time.time()
    run_forge(exe, ["--pieces", desc, "-o", out])
    dt = time.time() - t0
    A, B = json.load(open(ref)), json.load(open(out))
    nterms = 0
    for piece, byo in A["terms"].items():
        for o, terms in byo.items():
            ta = {t["id"]: t["coeff"] for t in terms}
            tb = {t["id"]: t["coeff"] for t in B["terms"].get(piece, {}).get(o, [])}
            nterms += len(ta)
            if ta != tb or A["counts"][piece][o] != B["counts"].get(piece, {}).get(o):
                problems.append("(d) %s at eps^%s: the terms or counts differ" % (piece, o))
    strip = re.compile(r'"generator": "[^"]*", ')
    same = strip.sub("", open(ref).read()) == strip.sub("", open(out).read())
    if not same:
        problems.append("(d) the text of the term list differs")
    print("  (d) %d terms of %d pieces and orders through relative O(t^3) as topogen.py's cached list (counts and "
          "text included): forge %.1f s" % (nterms, sum(len(v) for v in A["terms"].values()), dt))
    return nterms


def main():
    st, so, se = C.run(["make", "-s", "-C", os.path.join(C.ROOT, "graphs"), "bin/topologies"])
    if st:
        C.verdict("G8", False, "graphs/bin/topologies could not be built: %s" % se[-300:])
    exe = forge_binary()
    if not exe:
        C.verdict("G8", False, "theories/src could not be built (g++ with C++17)")
    FG = C.load("forge", os.path.join(THEORIES, "forge.py"))
    ID = C.load("identifier", os.path.join(THEORIES, "identifier.py"))
    RU = C.load("rules", os.path.join(THEORIES, "rules.py"))
    S = C.load("strands", os.path.join(THEORIES, "strands.py"))
    G7 = C.load("G7_strands", os.path.join(C.HERE, "G7_strands.py"))
    problems = []
    work = tempfile.mkdtemp(prefix="G8_")
    try:
        t0 = time.time()
        with contextlib.redirect_stderr(io.StringIO()):
            na = part_a(FG, RU, exe, problems)
        nb = part_b(FG, ID, exe, work, problems)
        nc = part_c(ID, S, G7, exe, work, problems)
        nd = part_d(exe, work, problems)
        print("  %.1f s in all" % (time.time() - t0))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for p in problems[:20]:
        print("  " + p)
    C.verdict("G8", not problems, "%d graphs as forge.py, %d as the lists, %d classes with the O(N) weights, %s%s" % (
        na, nb, nc, "%d terms as topogen.py" % nd if nd is not None else "topogen.py not compared (no cached term list: run L14 first)",
        "" if not problems else "; %d DIFFERENCES" % len(problems)))


if __name__ == "__main__":
    main()

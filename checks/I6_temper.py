#!/usr/bin/env python3
# I6_temper.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check I6: the programs of the transformation layer apply the rule files as check I5's reference and the
# integrator do, and two strategies of a rule of the kind choose give the same zero-dimensional total.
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
"""I6 -- the transformation programs apply the rule files as check I5's reference and the integrator do.

Claim (transformations/README.md): transformations/bin/rebar-temper.forests applies a rule of the kind sum in the
decoration form (transformations/phi4-renormalization.json) to a list of graphs, with the kinds of
integrators/tropical/kinds.json, from the two files alone: for every graph its candidate parts, its configurations
of the dots, its forests summed over them, the power and the prefactor of its integrand, a graph with a self-loop
zero where the rule says so and a graph refused outside the orders of its kind; and transformations/bin/
rebar-temper.graphs applies a rule of the kind choose in the materialized form (transformations/phi4-bubbles.json:
a one-loop bubble replaced by a line B whose zero-dimensional value is 1) so that every strategy gives the same
zero-dimensional total.
Inputs: the three rule and kinds files, the lists integrators/tropical/data/lists/gamma<legs>_L<L>[_with_selfloops].txt,
check I5's reference (checks/I5_schemes.py: predict), the integrator (`rebar-integrate.tropical-cpu info` and
`survey`), theories/identifier.py, and theories/bin/rebar-forge.graphs for the exact weights (make -C graphs
bin/topologies, make -C theories).
What is done:
  (a) for every kind and every order that I5 covers (from its lowest to five loops, three for six legs or more;
      the two-point lists with self-loops where they exist), every graph of the list: lines, loops, parts,
      configurations, forests, power and prefactor of rebar-temper.forests equal I5's predict(); the graphs with a
      self-loop are zero exactly where the rule says it (intermediate); the orders outside a kind refused; and the
      decoration (--decoration) of b, h, c and int2d at four loops, set by set: its parts are I5's, its orders those
      of the degree table, its configurations and multiplicities the multisets of the dots, and its forests of every
      configuration the compatible sets of the parts, enumerated here.
  (b) for every kind, from its lowest order to REBAR_I6_MAXLOOPS (default 6; 8 with REBAR_I6_FULL=1; three loops
      for six legs or more, four with REBAR_I6_FULL=1), the integrator on the same list (with self-loops where
      it is stored, except for the bare kinds, whose last order the file states for the integrator's own graphs,
      without self-loops: with one the bare two-point integral diverges at three loops already): through six
      loops `info` (lines, loops, parts, configurations, forests, power, prefactor of every class it builds; the
      graphs it drops are the zero ones or vanish after its pruning), beyond `survey` (parts and forests of every
      graph, nothing kept: the tables of `info` do not fit in memory at seven and eight loops; a class beyond the
      limits of the 16-line binary, which `survey` does not hand on as `info` does, surveyed again by the 18-line
      one when `make cpu` has built it, else counted apart); the orders refused by both.
  (c) the zero-dimensional test of the rule bubble: on every list gamma4_L1-L8 and gamma2_L2-L8 (the weights read
      exactly) and on the graphs of rebar-forge.graphs (Gamma4 and Gamma2 through five loops, exact signed weights,
      whose identifiers rebar-temper.graphs must reproduce), each strategy of the file; the total of the output,
      every graph its weight times B^(lines B), as a polynomial in B; at B = 1 (the value the file gives) it equals
      the total weight of the input for every strategy; through six loops (eight with REBAR_I6_FULL=1) every new
      graph is canonical for theories/identifier.py and, its lines B expanded into two lines G, it is the graph it
      came from (the same graphs covered); the side condition of the rule bubble-renormalized is recomputed
      match by match from I5's parts (through five loops); and rebar-temper.forests, given the identifiers of
      rebar-forge.graphs, gives the numbers it gives on the Nickel lists (b, h).
PASS: every number equal (the prefactor to 1e-12), every zero, drop and refusal as stated, every total equal at the
stated value of B, the same graphs covered, the side condition as recomputed.
"""
import fractions, itertools, json, math, os, re, shutil, sys, tempfile, time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the transformation programs (transformations/bin/rebar-temper.forests and rebar-temper.graphs) apply the "
         "rule files as check I5's reference and the integrator do, and the strategies of a choose rule give the same "
         "zero-dimensional total")
QUICK = False
TRANS = os.path.join(C.ROOT, "transformations")
FORESTS = os.path.join(TRANS, "bin", "rebar-temper.forests")
GRAPHS = os.path.join(TRANS, "bin", "rebar-temper.graphs")
RULES = os.path.join(TRANS, "phi4-renormalization.json")
BUBBLES = os.path.join(TRANS, "phi4-bubbles.json")
KINDS = os.path.join(C.INTEGRATOR, "kinds.json")
FORGE = os.path.join(C.ROOT, "theories", "bin", "rebar-forge.graphs")
PHI4 = os.path.join(C.ROOT, "theories", "phi4-zm.json")
FULL = os.environ.get("REBAR_I6_FULL", "") not in ("", "0")
MAXL = int(os.environ.get("REBAR_I6_MAXLOOPS", "8" if FULL else "6"))
INFO_MAX = 6


def lst(legs, L, selfloops=False):
    """the list of a number of legs and an order (with self-loops if asked and stored), or None"""
    p = os.path.join(C.LISTS, "gamma%d_L%d%s.txt" % (legs, L, "_with_selfloops" if selfloops else ""))
    return p if os.path.exists(p) else None


def best_list(legs, L):
    """for two legs the list with self-loops where it is stored (a superset), else the plain one"""
    return (lst(legs, L, True) if legs == 2 else None) or lst(legs, L)


def temper(kind, path, tmp):
    """rebar-temper.forests on a list: {graph: row}, row = (lines, loops, parts, configurations, forests, power,
    prefactor, value) as text"""
    out = os.path.join(tmp, "summary.txt")
    st, so, se = C.run([FORESTS, RULES, "--kinds", KINDS, "--kind", kind, "--summary", out, path])
    if st:
        raise RuntimeError("rebar-temper.forests --kind %s %s: %s" % (kind, C.rel(path), se.strip()[-300:]))
    rows = {}
    with open(out) as fh:
        for line in fh:
            if not line.startswith("#"):
                f = line.rstrip("\n").split("\t")
                rows[f[0]] = f[1:]
    return rows


def part_a(kinds, rules, I5, tmp):
    """the numbers of every graph against I5's predict()"""
    ngraphs, nkinds, fine, done_kinds = 0, 0, True, []
    for name, kind in kinds.items():
        rule = rules[kind["rule"]]
        lo, hi = kind["min_loops"], kind.get("max_loops")
        done, bad = [], []
        for L in range(1, (5 if kind["legs"] <= 4 else 3) + 1):
            path = best_list(kind["legs"], L)
            if not path or (L < lo and kind["rule"] == "bare"):
                continue
            rows = temper(name, path, tmp)
            out_of_range = L < lo or (hi is not None and L > hi)
            nzero = 0
            for nk, r in rows.items():
                ngraphs += 1
                if out_of_range:
                    if r[7] != "refused":
                        bad.append("%s L=%d: %s, outside the orders of the kind" % (nk, L, r[7]))
                    continue
                V, lines, ext = I5.graph(nk)
                selfloop = any(u == v for u, v in lines)
                if rule.get("selfloops") == "vanish" and selfloop:
                    nzero += 1
                    if r[7] != "zero":
                        bad.append("%s: %s, the rule makes it zero" % (nk, r[7]))
                    continue
                if r[7] != "-":
                    bad.append("%s: %s" % (nk, r[7]))
                    continue
                p = I5.predict(nk, kind, rule)
                got = dict(l=int(r[0]), L=int(r[1]), nparts=int(r[2]), ndots=int(r[3]), nforests=int(r[4]))
                for k in got:
                    if got[k] != p[k]:
                        bad.append("%s %s: %s, I5 gives %s" % (nk, k, got[k], p[k]))
                if abs(float(r[5]) - p["pw"]) > 1e-12 or abs(float(r[6]) - p["pref"]) > 1e-12 * abs(p["pref"]):
                    bad.append("%s power or prefactor: %s %s, I5 gives %s %s" % (nk, r[5], r[6], p["pw"], p["pref"]))
            done.append("%d (%d%s%s)" % (L, len(rows), ", refused" if out_of_range else "",
                                         ", %d zero" % nzero if nzero else ""))
        if done:
            nkinds += 1
            done_kinds.append(name)
            print("(a) %-6s legs %2d, dots %d, derivative %d, rule %-13s: loops (graphs) %s: %s" % (
                name, kind["legs"], kind["dots"], kind["derivative"], kind["rule"], ", ".join(done),
                "equal" if not bad else "%d DIFFERENT, e.g. %s" % (len(bad), "; ".join(bad[:3]))))
        fine = fine and not bad
    return fine, ngraphs, nkinds


def part_a_decoration(kinds, rules, I5, tmp):
    """the decoration (--decoration) of b, h, c and int2d at four loops against I5's parts, the degree table and
    the compatible sets enumerated here, set by set"""
    bad, ngraphs, nforests = [], 0, 0
    for name in ("b", "h", "c", "int2d"):
        kind, rule = kinds[name], rules[kinds[name]["rule"]]
        path, deco = best_list(kind["legs"], 4), os.path.join(tmp, "deco.jsonl")
        st, so, se = C.run([FORESTS, RULES, "--kinds", KINDS, "--kind", name, "--summary",
                            os.path.join(tmp, "summary.txt"), "--decoration", deco, path])
        if st:
            bad.append("%s: %s" % (name, se.strip()[-300:]))
            continue
        with open(deco) as fh:
            objs = [json.loads(l) for l in fh]
        if objs[0].get("format") != "rebar-decoration 1" or objs[0]["kind"]["name"] != name:
            bad.append("%s: header %s" % (name, objs[0]))
        for d in objs[1:]:
            ngraphs += 1
            V, lines, ext = I5.graph(d["graph"])
            if d["value"] == "zero":
                if not (rule.get("selfloops") == "vanish" and any(u == v for u, v in lines)):
                    bad.append("%s %s: zero" % (name, d["graph"]))
                continue
            parts = [(frozenset(p["lines"]), frozenset(p["vertices"]), p["legs"]) for p in d["parts"]]
            if [tuple(x) for x in d["lines"]] != lines or sorted(map(sorted, (p[0] for p in parts))) != \
                    sorted(sorted(c[0]) for c in I5.candidates(V, lines, ext, rule)):
                bad.append("%s %s: lines or parts" % (name, d["graph"]))
                continue
            nd = kind["dots"]
            cfgs = [[]] if nd == 0 else [[e] for e in range(len(lines))] if nd == 1 else \
                [list(c) for c in itertools.combinations_with_replacement(range(len(lines)), 2)]
            if [c["dots"] for c in d["configurations"]] != cfgs:
                bad.append("%s %s: configurations" % (name, d["graph"]))
                continue
            total = 0
            for c in d["configurations"]:
                deg = [rule["degree"][str(p[2])] for p in parts]
                k = [sum(1 for e in c["dots"] if e in p[0]) for p in parts]
                mult = math.factorial(nd)
                for e in set(c["dots"]):
                    mult //= math.factorial(c["dots"].count(e))
                if c["orders"] != [deg[i][k[i]] if k[i] < len(deg[i]) else -1 for i in range(len(parts))] or \
                        c["multiplicity"] != mult:
                    bad.append("%s %s %s: orders or multiplicity" % (name, d["graph"], c["dots"]))
                act = [i for i, o in enumerate(c["orders"]) if o >= 0]
                want = set()
                for n in range(len(act) + 1):
                    for F in itertools.combinations(act, n):
                        if all(parts[a][0] <= parts[b][0] or parts[b][0] <= parts[a][0] or not (parts[a][1] & parts[b][1])
                               for a, b in itertools.combinations(F, 2)):
                            want.add(frozenset(F))
                got = [frozenset(F) for F in c["forests"]]
                if set(got) != want or len(got) != len(want):
                    bad.append("%s %s %s: %d forests, %d compatible sets" % (name, d["graph"], c["dots"], len(got),
                                                                             len(want)))
                total += len(got)
            nforests += total
            if total != d["forests"]:
                bad.append("%s %s: %d forests listed, %d counted" % (name, d["graph"], total, d["forests"]))
    print("(a) the decoration of b, h, c, int2d at four loops: %d graphs, %d forests: %s" % (
        ngraphs, nforests, "parts, configurations, orders and forests as I5's parts, the degree table and the "
        "compatible sets, set by set" if not bad else "%d DIFFERENT, e.g. %s" % (len(bad), "; ".join(bad[:3]))))
    return not bad, ngraphs


def part_b(kinds, rules, exe, tmp):
    """the numbers of every class against the integrator's info (survey beyond six loops)"""
    nclass, nkinds, fine = 0, 0, True
    t0 = time.time()
    for name, kind in kinds.items():
        lo, hi = kind["min_loops"], kind.get("max_loops")
        top = MAXL if kind["legs"] <= 4 else (4 if FULL else 3)
        done, bad = [], []
        for L in range(max(1, lo - 1), top + 1):
            # Below the lowest order (the plain list, the rules that subtract) and just above the last one: refused.
            # The bare kinds on the plain lists, the integrator's own graphs: their last order is stated for those
            # (with a self-loop the bare two-point integral diverges already at three loops, e112|e2|2|).
            plain = L < lo or L > 5 or kind["rule"] == "bare"
            path = lst(kind["legs"], L) if plain else best_list(kind["legs"], L)
            if not path or (L < lo and kind["rule"] == "bare") or (hi is not None and L > hi + 1):
                continue
            rows = temper(name, path, tmp)
            out_of_range = L < lo or (hi is not None and L > hi)
            if L <= INFO_MAX or out_of_range:
                js = os.path.join(tmp, "info.json")
                if os.path.exists(js):
                    os.remove(js)
                st, so, se = C.run([exe, "info", "--kind", name, "--loops", str(L), "--list", path, "--out", js])
                if out_of_range:
                    built = 0
                    if st == 0 and os.path.exists(js):
                        with open(js) as fh:
                            built = len(json.load(fh)["classes"])
                    mine = sum(1 for r in rows.values() if r[7] == "refused")
                    if built or mine != len(rows):
                        bad.append("L=%d: the integrator built %d classes, rebar-temper.forests refused %d of %d" % (
                            L, built, mine, len(rows)))
                    done.append("%d (refused)" % L)
                    continue
                if st or not os.path.exists(js):
                    bad.append("L=%d: info failed: %s" % (L, (se or so)[-300:].strip()))
                    continue
                with open(js) as fh:
                    J = json.load(fh)
                for c in J["classes"]:
                    r = rows.get(c["nickel"])
                    if r is None or r[7] != "-":
                        bad.append("%s: a class of the integrator, %s here" % (c["nickel"], r[7] if r else "absent"))
                        continue
                    got = dict(l=int(r[0]), L=int(r[1]), nparts=int(r[2]), ndots=int(r[3]), nforests=int(r[4]))
                    for k in got:
                        if got[k] != c[k]:
                            bad.append("%s %s: %s, the integrator %s" % (c["nickel"], k, got[k], c[k]))
                    if abs(float(r[5]) - c["pw"]) > 1e-12 or abs(float(r[6]) - c["pref"]) > 1e-12 * abs(c["pref"]):
                        bad.append("%s power or prefactor: %s %s, the integrator %s %s" % (
                            c["nickel"], r[5], r[6], c["pw"], c["pref"]))
                # The graphs it drops: the zero ones (tadpoles of the intermediate scheme) or those that vanish
                # after its pruning, which this program decorates.
                dropped = {d["nickel"]: d["reason"] for d in J["dropped"]}
                zero = {nk for nk, r in rows.items() if r[7] == "zero"}
                tad = {nk for nk, why in dropped.items() if why.startswith("tadpole")}
                if zero != tad:
                    bad.append("L=%d: %d graphs zero here, %d dropped as tadpoles by the integrator" % (
                        L, len(zero), len(tad)))
                other = set(dropped) - tad
                if any(not dropped[nk].startswith("vanishes") for nk in other) or \
                        len(J["classes"]) + len(dropped) != len(rows):
                    bad.append("L=%d: %d classes and %d dropped for %d graphs" % (L, len(J["classes"]), len(dropped),
                                                                                 len(rows)))
                nclass += len(J["classes"])
                done.append("%d (%d + %d vanishing%s)" % (L, len(J["classes"]), len(other),
                                                          ", %d zero" % len(zero) if zero else ""))
            else:
                # survey does not re-execute the binary of larger limits (as info does): a class beyond the limits of
                # this one is surveyed again by it where it exists (make cpu builds it), else counted apart. Its exit
                # status is not read: it is 4 also when its own diagnostic finds one-vertex-reducible classes that do
                # not vanish, as they should not in the intermediate scheme; an error is an ERROR line.
                n, limit, out, big = 0, [], [], 0
                st, so, se = C.run([exe, "survey", "--kind", name, "--loops", str(L), "--list", path])
                for line in so.splitlines():
                    f = line.split("\t")
                    if line.startswith("#") or len(f) < 4:
                        continue
                    if f[2] == "ERROR" and re.match(r"too many (atoms|lines)|atom with too many", f[3]):
                        limit.append(f[1])
                    else:
                        out.append(f)
                if limit and os.access(exe + "-e18", os.X_OK):
                    sub = os.path.join(tmp, "limit.txt")
                    with open(sub, "w") as fh:
                        fh.write("".join("%s\n" % nk for nk in limit))
                    st, so, se = C.run([exe + "-e18", "survey", "--kind", name, "--loops", str(L), "--list", sub])
                    out += [line.split("\t") for line in so.splitlines() if not line.startswith("#")]
                    big, limit = len(limit), []
                if not out and not limit:
                    bad.append("L=%d: survey failed: %s" % (L, se[-300:].strip()))
                for f in out:
                    r = rows.get(f[1])
                    if f[2] == "ERROR" or r is None:
                        bad.append("%s: %s" % (f[1], "\t".join(f)[-200:]))
                        continue
                    if r[7] == "zero":
                        continue
                    n += 1
                    if (int(r[2]), int(r[4])) != (int(f[4]), int(f[5])):
                        bad.append("%s parts, forests: %s %s, the integrator %s %s" % (f[1], r[2], r[4], f[4], f[5]))
                if n + len(limit) != sum(1 for r in rows.values() if r[7] == "-"):
                    bad.append("L=%d: %d graphs surveyed, %d decorated here" % (L, n, len(rows)))
                nclass += n
                done.append("%d (%d, survey%s%s)" % (L, n, ", %d of them by the 18-line binary" % big if big else "",
                                                       "; %d beyond the limits of this binary, not compared: %s" % (
                                                           len(limit), " ".join(limit)) if limit else ""))
        if done:
            nkinds += 1
            print("(b) %-6s rule %-13s: loops (classes) %s: %s" % (
                name, kind["rule"], ", ".join(done), "equal" if not bad else "%d DIFFERENT, e.g. %s" % (
                    len(bad), "; ".join(bad[:3]))))
            sys.stdout.flush()
        fine = fine and not bad
    return fine, nclass, nkinds, time.time() - t0


def weight(text):
    """the exact weight of a list (12 significant digits) or of the generator (a rational)"""
    if "/" in text or "." not in text:
        return fractions.Fraction(text)
    f = fractions.Fraction(text).limit_denominator(10 ** 7)
    if "%.12g" % float(f) != "%.12g" % float(text):
        raise ValueError("no rational for the weight %s" % text)
    return f


def run_graphs(rule, strategy, path, tmp):
    """rebar-temper.graphs: ([(identifier, weight)], trace rows, summary)"""
    tr = os.path.join(tmp, "trace.txt")
    st, so, se = C.run([GRAPHS, BUBBLES, "--rule", rule, "--strategy", strategy, "--trace", tr, path])
    if st:
        raise RuntimeError("rebar-temper.graphs %s %s %s: %s" % (rule, strategy, C.rel(path), se.strip()[-300:]))
    out = [(l.split("\t")[0], fractions.Fraction(l.split("\t")[1])) for l in so.splitlines() if l.strip()]
    with open(tr) as fh:
        rows = [l.rstrip("\n").split("\t") for l in fh if not l.startswith("#")]
    return out, rows, se.strip().splitlines()[-1]


def part_c(rules, I5, tmp):
    """the zero-dimensional test of the rule bubble, the same graphs covered, the side condition"""
    gg = C.gaugraph()   # noqa: F841 (identifier.py imports it)
    ID = C.load("identifier", os.path.join(C.ROOT, "theories", "identifier.py"))
    with open(BUBBLES) as fh:
        B = json.load(fh)
    bub, ren = B["rules"]["bubble"], B["rules"]["bubble-renormalized"]
    zval = fractions.Fraction(B["lines"][bub["replacement"]["line"]]["zero_dimensional"])
    line = bub["replacement"]["line"]
    fine, notes, nlists, ngraphs = True, [], 0, 0
    inputs = [("gamma4_L%d" % L, lst(4, L), L) for L in range(1, 9)] + [("gamma2_L%d" % L, lst(2, L), L)
                                                                        for L in range(2, 9)]
    # The graphs of the generator, with exact signed weights and their identifiers.
    st, nforge = 1, 0
    if not os.access(FORGE, os.X_OK):
        st, so, se = C.run(["make", "-s", "-C", os.path.join(C.ROOT, "graphs"), "bin/topologies"])
        st = st or C.run(["make", "-s", "-C", os.path.join(C.ROOT, "theories")])[0]
    forge_ok = os.access(FORGE, os.X_OK)
    if forge_ok:
        for fn, legs, top in (("Gamma4", 4, 5), ("Gamma2", 2, 5)):
            for L in range(1 if legs == 4 else 2, top + 1):
                V = L + legs // 2 - 1
                p = os.path.join(tmp, "forge-%s-%d.txt" % (fn, L))
                st, so, se = C.run([FORGE, PHI4, fn, str(V)])
                if st:
                    fine = False
                    notes.append("rebar-forge.graphs %s %d failed" % (fn, V))
                    continue
                with open(p, "w") as fh:
                    fh.write(so)
                inputs.append(("forge %s V=%d" % (fn, V), p, L))
                # rebar-temper.forests reads the identifiers: the numbers of the Nickel list, graph for graph
                kind = "b" if legs == 4 else "h"
                if sorted(temper(kind, p, tmp).values()) != sorted(temper(kind, lst(legs, L), tmp).values()):
                    fine = False
                    notes.append("%s %d: rebar-temper.forests --kind %s gives other numbers on the identifiers" % (
                        fn, V, kind))
                nforge += 1
    else:
        notes.append("theories/bin/rebar-forge.graphs not built: the exact signed weights of the generator not tested")
    rt_max = 8 if FULL else 6
    nround = 0
    for label, path, L in inputs:
        if not path:
            continue
        with open(path) as fh:
            win = {}
            for l in fh:
                f = [x for x in re.split(r"\s+", l.strip()) if x]
                k = next((i for i, x in enumerate(f) if "|" in x or x.startswith("[V=")), None)
                if k is not None:
                    win[f[k]] = weight(f[k + 1])
        total_in = sum(win.values())
        polys, results, nrep = {}, {}, {}
        for s in bub["strategies"]:
            out, rows, summ = run_graphs("bubble", s, path, tmp)
            poly = {}
            nrep[s] = 0
            for ident, w in out:
                n = re.findall(r":([A-Za-z0-9_]+)(?=[,;\]])", ident).count(line)
                poly[n] = poly.get(n, 0) + w
                nrep[s] += n
            polys[s] = poly
            results[s] = out
            total = sum(w * zval ** n for n, w in poly.items())
            if total != total_in or len(rows) != len(win):
                fine = False
                notes.append("%s %s: total %s at %s = %s, the input %s" % (label, s, total, line, zval, total_in))
            if label.startswith("forge"):
                diff = [r[0] for r in rows if r[1] != r[0]]
                if diff:
                    fine = False
                    notes.append("%s: %d identifiers not reproduced, e.g. %s" % (label, len(diff), diff[0]))
            if L <= rt_max and not label.startswith("forge"):
                # Every new graph canonical for identifier.py; its lines B expanded, the graph it came from.
                back = {}
                for ident, w in out:
                    g = ID.from_text(ident)
                    if ID.identifier(g) != ident:
                        fine = False
                        notes.append("%s %s: %s is not canonical" % (label, s, ident))
                        break
                    edges = []
                    for i, j, c in g.edges:
                        edges += [(i, j, "G"), (i, j, "G")] if c == line else [(i, j, c)]
                    e = ID.identifier(ID.Graph(g.vertices, sorted(edges), []))
                    back[e] = back.get(e, 0) + w
                want = {}
                for nk, w in win.items():
                    e = ID.identifier(ID.from_nickel(nk))
                    want[e] = want.get(e, 0) + w
                nround += len(out)
                if back != want:
                    fine = False
                    notes.append("%s %s: the expanded graphs are not the list" % (label, s))
        # The strategies as polynomials in B: equal at the value of the file; the lists that are the same.
        nlists += 1
        ngraphs += len(win)
        ss = bub["strategies"]
        same = [[t for t in ss if results[t] == results[s]] for s in ss]
        groups = [g for k, g in enumerate(same) if g[0] == ss[k]]
        print("(c) %-17s %6d graphs, total %s: %s" % (label, len(win), total_in, "; ".join(
            "%s: %d bubbles replaced, %s" % (", ".join(g), nrep[g[0]], " + ".join(
                "(%s) %s^%d" % (polys[g[0]][n], line, n) for n in sorted(polys[g[0]])) if len(win) < 4 else
                "%d distinct powers of %s" % (len(polys[g[0]]), line)) for g in groups)))
        sys.stdout.flush()
    # The side condition, recomputed from I5's parts through five loops.
    nside, nfail = 0, 0
    if ren["side_condition"]["rules"] != os.path.basename(RULES):
        C.verdict("I6", False, "the side condition names %s, this check reads %s" % (ren["side_condition"]["rules"],
                                                                                     os.path.basename(RULES)))
    zm = rules[ren["side_condition"]["rule"]]
    for legs, Ls in ((4, range(1, 6)), (2, range(2, 6))):
        for L in Ls:
            path = lst(legs, L)
            out, rows, summ = run_graphs("bubble-renormalized", ren["strategies"][0], path, tmp)
            for r in rows:
                V, lines, ext = I5.graph(r[0])
                parts = I5.candidates(V, lines, ext, zm)
                allowed = 0
                pairs = [(a, b) for a in range(len(lines)) for b in range(a + 1, len(lines))
                         if set(lines[a]) == set(lines[b]) and lines[a][0] != lines[a][1]]
                for a, b in pairs:
                    S, Vm = frozenset((a, b)), frozenset(lines[a])
                    if all(P[0] == S or S <= P[0] or P[0] <= S or not (P[1] & Vm) for P in parts):
                        allowed += 1
                nside += len(pairs)
                nfail += len(pairs) - allowed
                if (int(r[2]), int(r[3])) != (len(pairs), allowed):
                    fine = False
                    notes.append("%s: matches %s, allowed %s; recomputed %d, %d" % (r[0], r[2], r[3], len(pairs),
                                                                                   allowed))
    print("(c) side condition of bubble-renormalized (gamma4_L1-L5, gamma2_L2-L5): %d bubbles, %d overlapped by "
          "another part of %s and left to the decoration: %s" % (nside, nfail, ren["side_condition"]["rule"],
                                                                 "as recomputed" if fine else "DIFFERENT"))
    if forge_ok:
        print("(c) rebar-temper.forests on the identifiers of rebar-forge.graphs (%d lists, b and h): the numbers of the "
              "Nickel lists" % nforge)
    for n in notes[:10]:
        print("    " + n)
    return fine, nlists, ngraphs, nround, nside, nfail, forge_ok


def main():
    t0 = time.time()
    st, so, se = C.run(["make", "-s", "-C", TRANS])
    if st or not (os.access(FORESTS, os.X_OK) and os.access(GRAPHS, os.X_OK)):
        C.verdict("I6", False, "make -C transformations failed: %s" % se[-300:])
    with open(KINDS) as fh:
        kinds = json.load(fh)["kinds"]
    with open(RULES) as fh:
        rules = json.load(fh)["rules"]
    I5 = C.load("I5_schemes", os.path.join(C.HERE, "I5_schemes.py"))
    tmp = tempfile.mkdtemp(prefix="I6-")
    oka, na, ka = part_a(kinds, rules, I5, tmp)
    okd, nd = part_a_decoration(kinds, rules, I5, tmp)
    oka = oka and okd
    ta = time.time() - t0
    exe = C.cpu_binary()
    if exe:
        okb, nb, kb, tb = part_b(kinds, rules, exe, tmp)
    else:
        okb, nb, kb, tb = True, 0, 0, 0
    t1 = time.time()
    okc, nl, nc, nr, ns, nf, forge_ok = part_c(rules, I5, tmp)
    tc = time.time() - t1
    summary = ("(a) %d graphs of %d kinds through 5 loops as I5's reference, the decoration of %d set by set (%.0f s); "
               "(b) %s; (c) %d lists (%d graphs): "
               "the zero-dimensional totals of the strategies of bubble equal the input's at B = 1, %d new graphs "
               "canonical and expanding to their graphs, the side condition as recomputed on %d bubbles (%d left to the "
               "decoration) (%.0f s)" % (
                   na, ka, nd, ta, "%d classes of %d kinds through %d loops as the integrator builds them (%.0f s)" % (
                       nb, kb, MAXL, tb) if exe else "the integrator not built", nl, nc, nr, ns, nf, tc))
    skip = None if exe and forge_ok else ("the CPU binary" if not exe else "theories/bin/rebar-forge.graphs")
    shutil.rmtree(tmp, ignore_errors=True)
    C.verdict("I6", oka and okb and okc, summary, skip=skip)


if __name__ == "__main__":
    main()

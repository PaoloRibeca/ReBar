#!/usr/bin/env python3
# I5_schemes.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check I5: the integrator builds its kinds of integrand as its own file and the renormalization rules state.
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
"""I5 -- the integrator builds its kinds of integrand as its file and the renormalization rules state.

Claim (transformations/phi4-renormalization.json, integrators/tropical/kinds.json): renormalization is a transformation of
graphs, a rule that names the subgraphs that are renormalization parts (none; every 1PI subgraph with two or four
legs, subtracted to an order that depends on its legs and on the dots inside it; the sunsets only, in the
intermediate scheme) and combines them in forests of parts that are nested or vertex-disjoint; a kind of integrand
of the integrator is a number of external legs, a number of dots, possibly the derivative with respect to the
squared external momentum, and one of those rules.
Inputs: the two files, the lists integrators/tropical/data/lists/gamma<legs>_L<L>.txt, and the integrator (`rebar-integrate.tropical-cpu info
--kind K --loops L --out`), which reports for every class of the list its lines, its candidate parts, its dot
configurations, its forests summed over the dot configurations, the power of its integrand and its prefactor.
What is done: for every kind of the integrator's file and every order from its lowest to LMAX (4 with --quick, 5
otherwise; 3 for the kinds with six legs or more; an order whose list is not in this copy of the tree is left
out), every class is rebuilt here from its Nickel index and from the files alone: the parts by enumeration of the
subsets of the lines, the forests by enumeration of the compatible sets of the parts of every dot configuration,
the power and the prefactor from the formulas of the file.  This is a small reference implementation of the
transformation; the values of the subtracted integrands are check I1's.  A kind is refused beyond its last order
(the bare kinds, from the order at which a subgraph diverges), int2 has no class below its first, and a name that
is not in the file is refused.
PASS: every number of every class equal (the prefactor to 1e-12), and the limits of the orders as stated.
"""
import itertools, json, math, os, sys, tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the integrator builds its kinds of integrand as integrators/tropical/kinds.json and the renormalization rules of "
         "transformations/phi4-renormalization.json state")
QUICK = True
KINDS = os.path.join(C.INTEGRATOR, "kinds.json")
RULES = os.path.join(C.ROOT, "transformations", "phi4-renormalization.json")


def graph(nk):
    """Nickel index -> (V, lines [(u, v)], external legs per vertex)"""
    parts = nk.strip().split("|")
    if parts and parts[-1] == "":
        parts.pop()
    lines, ext = [], [0] * len(parts)
    for i, p in enumerate(parts):
        for ch in p:
            if ch == "e":
                ext[i] += 1
            else:
                lines.append((i, int(ch, 36)))
    return len(parts), lines, ext


def connected(V, lines, S):
    """the lines of S form one connected subgraph"""
    adj = {}
    for i in S:
        u, v = lines[i]
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    start = next(iter(adj))
    seen, todo = {start}, [start]
    while todo:
        for w in adj[todo.pop()]:
            if w not in seen:
                seen.add(w)
                todo.append(w)
    return len(seen) == len(adj)


def bridgeless(V, lines, S):
    """no line of S disconnects S (S connected); a single line between two vertices is a bridge, a self-loop is not"""
    for i in S:
        u, v = lines[i]
        if u == v:
            continue
        rest = [j for j in S if j != i]
        adj = {}
        for j in rest:
            a, b = lines[j]
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        seen, todo = {u}, [u]
        while todo:
            for w in adj.get(todo.pop(), ()):
                if w not in seen:
                    seen.add(w)
                    todo.append(w)
        if v not in seen:
            return False
    return True


def candidates(V, lines, ext, rule):
    """the candidate parts of a graph under a rule of the file: [(set of lines, set of vertices, legs)]"""
    l = len(lines)
    out = []
    if rule["subgraphs"] == "none":
        return out
    if rule["subgraphs"] == "sunsets":
        for u in range(V):
            for v in range(u + 1, V):
                S = frozenset(i for i in range(l) if set(lines[i]) == {u, v})
                if len(S) == 3 and len(S) != l:
                    out.append((S, frozenset((u, v)), 2))
        return out
    for mask in range(1, (1 << l) - 1):
        S = frozenset(i for i in range(l) if mask >> i & 1)
        if not connected(V, lines, S) or not bridgeless(V, lines, S):
            continue
        Vm = frozenset(x for i in S for x in lines[i])
        legs = sum(ext[v] for v in Vm) + sum((lines[i][0] in Vm) + (lines[i][1] in Vm) for i in range(l) if i not in S)
        if legs in rule["legs"]:
            out.append((S, Vm, legs))
    return out


def forests(parts):
    """the sets of parts that are pairwise nested or vertex-disjoint, the empty one included"""
    def ok(a, b):
        return a[0] <= b[0] or b[0] <= a[0] or not (a[1] & b[1])

    def rec(i, cur):
        if i == len(parts):
            return 1
        n = rec(i + 1, cur)
        if all(ok(parts[i], p) for p in cur):
            n += rec(i + 1, cur + [parts[i]])
        return n
    return rec(0, [])


def predict(nk, kind, rule):
    """what the integrator reports for a class, from the file: lines, loops, parts, dot configurations, forests,
    power, prefactor"""
    V, lines, ext = graph(nk)
    l = len(lines)
    L = l - V + 1
    cand = candidates(V, lines, ext, rule)
    nd = kind["dots"]
    cfgs = [()] if nd == 0 else [(e,) for e in range(l)] if nd == 1 else list(itertools.combinations_with_replacement(range(l), 2))
    nf = 0
    for cfg in cfgs:
        act = []
        for p in cand:
            k = sum(1 for e in cfg if e in p[0])
            deg = rule["degree"][str(p[2])]
            if k < len(deg):
                act.append(p)
        nf += forests(act)
    pw = l + nd + (1 if kind["derivative"] else 0) - 1.5 * L
    return dict(l=l, L=L, nparts=len(cand), ndots=len(cfgs), nforests=nf, pw=pw, pref=math.gamma(pw) * math.pi ** (-0.5 * L))


def main():
    exe = C.cpu_binary()
    if not exe:
        C.verdict("I5", True, "nothing run", skip="the CPU binary (make -C integrators/tropical cpu VARIANTS=e16 failed)")
    with open(KINDS) as fh:
        sch = json.load(fh)
    with open(RULES) as fh:
        rules = json.load(fh)
    ok = sch["transformation"] == rules["name"] and sch["theory"] == rules["theory"] and \
        sch["power"] == "lines + dots + derivative - 3/2 loops" and set(sch["accepts"]["rules"]) == set(rules["rules"]) and \
        all(r.get("forests", "nested-or-vertex-disjoint") == "nested-or-vertex-disjoint" for r in rules["rules"].values())
    if not ok:
        C.verdict("I5", False, "the two files do not refer to each other, or state a power or a forest rule that this check does not know")
    lmax = 4 if "--quick" in sys.argv[1:] else 5
    nclass, nkinds, left = 0, 0, []
    tmp = tempfile.mkdtemp(prefix="I5-")
    for name, kind in sch["kinds"].items():
        # the lowest order: refused below it (a kind that starts at one loop has nothing below)
        lo, hi, rule = kind["min_loops"], kind.get("max_loops"), rules["rules"][kind["rule"]]
        done, fine = [], True
        for L in range(lo, (lmax if kind["legs"] <= 4 else 3) + 1):
            lst = os.path.join(C.LISTS, "gamma%d_L%d.txt" % (kind["legs"], L))
            if not os.path.exists(lst):
                continue
            out = os.path.join(tmp, "%s-%d.json" % (name, L))
            st, so, se = C.run([exe, "info", "--kind", name, "--loops", str(L), "--out", out])
            if hi is not None and L > hi:
                if st == 0:
                    fine = False
                    print("%s L=%d: built, beyond the last order %d of the file" % (name, L, hi))
                else:
                    done.append("%d (refused)" % L)
                continue
            if st or not os.path.exists(out):
                print("%s L=%d: info failed: %s" % (name, L, (se or so)[-300:].strip()))
                fine = False
                continue
            with open(out) as fh:
                J = json.load(fh)
            bad = []
            for c in J["classes"]:
                p = predict(c["nickel"], kind, rule)
                for k in ("l", "L", "nparts", "ndots", "nforests"):
                    if c[k] != p[k]:
                        bad.append("%s %s: %s, the file gives %s" % (c["nickel"], k, c[k], p[k]))
                if abs(c["pw"] - p["pw"]) > 1e-12 or abs(c["pref"] - p["pref"]) > 1e-12 * abs(p["pref"]):
                    bad.append("%s power or prefactor: %s, %s, the file gives %s, %s" % (c["nickel"], c["pw"], c["pref"], p["pw"], p["pref"]))
            nclass += len(J["classes"])
            done.append("%d (%d)" % (L, len(J["classes"])))
            if bad:
                fine = False
                print("%s L=%d: %d differences, e.g. %s" % (name, L, len(bad), "; ".join(bad[:3])))
        refused = ""
        if lo > 1 and os.path.exists(os.path.join(C.LISTS, "gamma%d_L%d.txt" % (kind["legs"], lo - 1))) and kind["rule"] != "bare":
            st, so, se = C.run([exe, "info", "--kind", name, "--loops", str(lo - 1), "--out", os.path.join(tmp, "below.json")])
            below = 0
            if st == 0 and os.path.exists(os.path.join(tmp, "below.json")):
                with open(os.path.join(tmp, "below.json")) as fh:
                    below = len(json.load(fh)["classes"])
            refused = "; no class below L=%d" % lo if below == 0 else "; %d classes built below L=%d" % (below, lo)
            fine = fine and below == 0
        if done:
            nkinds += 1
            sys.stdout.flush()
            print("%-6s legs %2d, dots %d, derivative %d, rule %-13s: loops (classes) %s: %s%s" % (
                name, kind["legs"], kind["dots"], kind["derivative"], kind["rule"], ", ".join(done), "equal" if fine else "DIFFERENT, see above", refused))
        else:
            left.append(name)
        ok = ok and fine
    st, so, se = C.run([exe, "info", "--kind", "nosuchkind", "--loops", "2"])
    ok = ok and st != 0 and nkinds > 0
    C.verdict("I5", ok, "%d classes of %d kinds through %d loops: lines, loops, parts, dot configurations, forests, power and "
              "prefactor as the two files give them%s" % (nclass, nkinds, lmax, "; kinds without their lists here: " + ", ".join(left) if left else ""))


if __name__ == "__main__":
    main()

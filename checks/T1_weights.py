#!/usr/bin/env python3
# T1_weights.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check T1: the tensor weights of the cubic and O(n) x O(2) models are exact for every class of the ledger.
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
"""T1 -- the tensor weights of the cubic and O(n) x O(2) models are exact for every class of the ledger.

Claim (paper, Sec. "Other symmetry groups"; groups/README.md): the integral of a class does not depend on the symmetry
group, so the ledger gives the RG functions of the cubic and O(n) x O(2) models once every class carries its tensor
weight; these weights, counted exactly in N by groups/src (groupweights), reduce at v = 0 to the ledger's exact O(N)
weight polynomials, and obey the exact identities of the two models, for every class (the 1,686,674 classes of
b1-b10, h2-h10, c1-c10 of both).

Inputs: the ledger (through series/rebar_ledger.py and groups/classes.py), groups/src/*.cpp, groups/rg.py,
groups/generated/{cubic,onm}-sums.json (the sums of the complete run, with its counts of the exact checks: for the
O(n) x O(2) b10, those of the order made on a CPU cluster and stored in results/checks/groups/orders/onm/, which check
T9 verifies).
What runs:
  (a) groupweights is built into checks/build and run with --counts on the cubic orders b1-b7, h2-h8, c1-c8 and the
      O(n) x O(2) orders b1-b6, h2-h8, c1-c8 (REBAR_T1_FULL=1: every order of the stored sums but the stored orders of
      results/checks/groups/orders/, which would take tens of CPU-hours and more memory than the counter has here,
      about three hours on two cores); its own exact checks must pass;
  (b) the identities are verified again here, in Python with exact integers, from the counts it wrote: at v = 0 the
      ledger's weight fractions (cubic: 3^V w_j / S_G; O(n) x O(2): 3^V w_j m^j / S_G, m = 2, i.e. O(2n)); cubic,
      N = 1: every choice counted once; N = 2: the symmetry (u, v) -> (u + 3v/2, -v) of Carmona, Pelissetto and
      Vicari (eq. 2.18); O(n) x O(2), n = 1: E_v = 0, the weight is u^V times the O(m) weight;
  (c) an independent brute-force contraction (every choice at every vertex, the index strands joined by union-find
      over the half-edges) of every class with at most five vertices (cubic) or four (O(n) x O(2)) gives the same
      counts;
  (d) the sums of the orders recomputed equal, number for number, those stored in groups/generated/<group>-sums.json,
      and the stored run counted every class of every order (as many as the ledger holds) with no failed check.
PASS: (a)-(d).
"""
import itertools, json, os, shutil, sys
from fractions import Fraction

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = "the cubic and O(n) x O(2) tensor weights of every class reduce to the ledger's O(N) weights at v = 0 and obey the exact N = 1, N = 2 and n = 1 identities (groups/)"
QUICK = True
FULL = os.environ.get("REBAR_T1_FULL") == "1"
QUICK_ORDERS = {"cubic": ["b%d" % L for L in range(1, 8)] + ["h%d" % L for L in range(2, 9)] + ["c%d" % L for L in range(1, 9)],
                "onm": ["b%d" % L for L in range(1, 7)] + ["h%d" % L for L in range(2, 9)] + ["c%d" % L for L in range(1, 9)]}
M = 2
PAIRINGS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))


def binom(n, k):
    if k < 0 or k > n:
        return 0
    r = 1
    for i in range(1, k + 1):
        r = r * (n - k + i) // i
    return r


def read_counts(path):
    """[(nickel, V, E, {(t, k, j): count})] from groupweights --counts"""
    out = []
    with open(path) as fh:
        for line in fh:
            nk, V, E, blocks = line.rstrip("\n").split("\t")
            c = {}
            for b in blocks.split(";") if blocks else []:
                t, k, xs = b.split(":")
                for j, x in enumerate(xs.split(",")):
                    if int(x):
                        c[(int(t), int(k), j)] = int(x)
            out.append((nk, int(V), int(E), c))
    return out


def read_classes(path):
    """[(nickel, [Fraction weights])] from a class table of groups/classes.py"""
    with open(path) as fh:
        return [(f[0], [Fraction(x) for x in f[1].split(",")]) for f in (l.rstrip("\n").split("\t") for l in fh if not l.startswith("#"))]


BINOM = [[binom(n, k) for k in range(n + 1)] for n in range(16)]


def arrays(V, c):
    """per (t, k): the counts by j"""
    J = 1 + max(j for (t, k, j) in c)
    a = [[[0] * J for k in range(V + 1)] for t in range(2)]
    for (t, k, j), x in c.items():
        a[t][k][j] = x
    return a, J


def v0_ok(V, a, J, wp, m):
    """cnt(0, 0, j) = 3^V wp_j m^j / S_G and cnt(1, 0, j) = 0, in integers"""
    S = sum(wp)
    for j in range(max(J, len(wp))):
        x = a[0][0][j] if j < J else 0
        w = wp[j] if j < len(wp) else Fraction(0)
        if x * S.numerator * w.denominator != 3 ** V * m ** j * w.numerator * S.denominator or (j < J and a[1][0][j]):
            return False
    return True


def cubic_identities(V, c, wp):
    """failed identities of one class: 'v0', 'N1', 'N2'"""
    a, J = arrays(V, c)
    bad = [] if v0_ok(V, a, J, wp, 1) else ["v0"]
    if any(sum(a[0][k]) + sum(a[1][k]) != BINOM[V][k] * 3 ** (V - k) for k in range(V + 1)):
        bad.append("N1")
    al = [3 ** k * sum(x << j for j, x in enumerate(a[0][k])) for k in range(V + 1)]
    be = [3 ** k * sum(x << j for j, x in enumerate(a[1][k])) for k in range(V + 1)]
    for m in range(V + 1):
        f = [(-1) ** k * BINOM[V - k][m - k] * 3 ** (m - k) * 2 ** (V - m + k) for k in range(m + 1)]
        la = sum(al[k] * f[k] for k in range(m + 1))
        lb = sum(be[k] * f[k] for k in range(m + 1))
        if la != al[m] * 2 ** V + 3 * be[m] * 2 ** (V - 1) or lb != -be[m] * 2 ** V:
            bad.append("N2")
            break
    return bad


def onm_identities(V, c, wp):
    """failed identities of one class: 'v0', 'n1'"""
    a, J = arrays(V, c)
    bad = [] if v0_ok(V, a, J, wp, M) else ["v0"]
    Tm = sum(w * M ** j for j, w in enumerate(wp)) / sum(wp)
    Co = [sum(a[0][o]) + sum(a[1][o]) for o in range(V + 1)]
    for r in range(V + 1):
        lhs = sum(Co[o] * 2 ** (V - o) * BINOM[V - o][r - o] * (-1) ** (r - o) for o in range(r + 1))
        if lhs != (6 ** V * Tm if r == 0 else 0):
            bad.append("n1")
            break
    return bad


def half_edges(nickel):
    """(V, lines [(h, h')], legs [h], per vertex its four half-edges) of a Nickel index, independently of the C++"""
    parts = nickel.split("|")
    if parts and parts[-1] == "":
        parts.pop()
    V = len(parts)
    at = [[] for _ in range(V)]
    lines, legs, h = [], [], 0
    for i, p in enumerate(parts):
        for ch in p:
            if ch == "e":
                at[i].append(h)
                legs.append(h)
                h += 1
            else:
                j = int(ch, 36)
                at[i].append(h)
                at[j].append(h + 1)
                lines.append((h, h + 1))
                h += 2
    assert all(len(x) == 4 for x in at), nickel
    return V, lines, legs, at, h


def brute(nickel, group):
    """counts {(t, k, j): n} by summing over every choice at every vertex"""
    V, lines, legs, at, H = half_edges(nickel)

    def components(choice):
        par = list(range(H))

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        def join(a, b):
            a, b = find(a), find(b)
            if a != b:
                par[a] = b
        for a, b in lines:
            join(a, b)
        for v, ch in enumerate(choice):
            hs = at[v]
            if ch == 3:
                join(hs[0], hs[1]); join(hs[0], hs[2]); join(hs[0], hs[3])
            else:
                p = PAIRINGS[ch]
                join(hs[p[0]], hs[p[1]]); join(hs[p[2]], hs[p[3]])
        roots = set(find(x) for x in range(H))
        lr = [find(x) for x in legs]
        return len(roots - set(lr)), lr
    out = {}
    if group == "cubic":
        for choice in itertools.product(range(4), repeat=V):
            j, lr = components(choice)
            t = 1 if len(legs) == 4 and len(set(lr)) == 1 else 0
            key = (t, sum(1 for x in choice if x == 3), j)
            out[key] = out.get(key, 0) + 1
        return out
    spin = {}
    for P in itertools.product(range(3), repeat=V):
        spin[P] = components(P)
    for P in itertools.product(range(3), repeat=V):
        js, ls = spin[P]
        for Q in itertools.product(range(3), repeat=V):
            jf, lf = spin[Q]
            t = 0
            if len(legs) == 4:
                t = 0 if [x == ls[0] for x in ls] == [x == lf[0] for x in lf] else 1
            key = (t, sum(1 for a, b in zip(P, Q) if a != b), js)
            out[key] = out.get(key, 0) + M ** jf
    return out


def main():
    RL = C.series_module("rebar_ledger")
    rg = C.groups_module("rg")
    exe = C.groupweights()
    if not exe:
        C.verdict("T1", False, "groupweights could not be built (g++ with C++17 and OpenMP)")
    work = os.path.join(C.BUILD, "T1")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.join(work, "classes"))
    stored = {g: rg.load_sums(os.path.join(C.GROUPS, "generated", "%s-sums.json" % g)) for g in ("cubic", "onm")}
    od = {g: os.path.join(C.RESULTS, "groups", "orders", g) for g in ("cubic", "onm")}
    cluster = {g: set(n.split(".")[0] for n in os.listdir(od[g]) if n.endswith(".json.xz")) if os.path.isdir(od[g])
               else set() for g in ("cubic", "onm")}
    want = {g: ([o for o in stored[g]["orders"] if o not in cluster[g]] if FULL else QUICK_ORDERS[g])
            for g in ("cubic", "onm")}
    allo = sorted(set(want["cubic"]) | set(want["onm"]), key=lambda o: ("bhc".index(o[0]), int(o[1:])))
    st, so, se = C.python(os.path.join(C.GROUPS, "classes.py"), "--out", os.path.join(work, "classes"), *allo)
    if st:
        print(se)
        C.verdict("T1", False, "groups/classes.py failed")
    ok, nclass, nbrute, problems = True, {}, {}, []
    for g in ("cubic", "onm"):
        os.makedirs(os.path.join(work, g))
        nclass[g] = nbrute[g] = 0
        ident_bad = {}
        for o in want[g]:
            tab = os.path.join(work, "classes", o + ".tsv")
            cnt = os.path.join(work, g, o + ".counts")
            st, so, se = C.run([exe, g, o[0], o[1:], tab, "--m", str(M), "--counts", cnt, "--sums",
                                os.path.join(work, g, o + ".json")])
            line = se.strip().splitlines()[-1] if se.strip() else ""
            if st:
                problems.append("%s %s: groupweights exit status %d: %s" % (g, o, st, line))
                ok = False
                continue
            counts, classes = read_counts(cnt), read_classes(tab)
            if [x[0] for x in counts] != [x[0] for x in classes]:
                problems.append("%s %s: the counts are not the classes of the table" % (g, o))
                ok = False
                continue
            for (nk, V, E, c), (nk2, wp) in zip(counts, classes):
                for b in (cubic_identities if g == "cubic" else onm_identities)(V, c, wp):
                    ident_bad[b] = ident_bad.get(b, 0) + 1
                if V <= (5 if g == "cubic" else 4):
                    nbrute[g] += 1
                    if brute(nk, g) != c:
                        problems.append("%s %s: brute force differs for %s" % (g, o, nk))
                        ok = False
            nclass[g] += len(counts)
        print("  %s: %d classes of %d orders (%s-%s): groupweights' exact checks pass; Python identities: %s; brute force "
              "on %d classes: %s" % (g, nclass[g], len(want[g]), want[g][0], want[g][-1],
                                     ", ".join("%s %d failed" % kv for kv in sorted(ident_bad.items())) or "all hold",
                                     nbrute[g], "equal" if not any(p.startswith(g + " ") and "brute" in p for p in problems) else "DIFFERENT"))
        if ident_bad:
            ok = False
        # (d) the sums of these orders against the stored ones
        new = rg.make_sums(work, g, stored[g]["N"])
        diff = [o for o in want[g] if new["orders"].get(o) != stored[g]["orders"].get(o)]
        print("  %s: sums of the %d orders recomputed %s the stored groups/generated/%s-sums.json%s"
              % (g, len(want[g]), "EQUAL to" if not diff else "DIFFER from", g, (" (" + " ".join(diff) + ")") if diff else ""))
        if diff:
            ok = False
    # (d) the stored run: every order complete, no failed class
    orders = RL.load_orders(C.LEDGER)["orders"]
    tot = {}
    for g in ("cubic", "onm"):
        n = bad = 0
        for o, e in stored[g]["orders"].items():
            expect = orders[o].get("classes") if o in orders and orders[o].get("classes") else 1
            if e["classes"] != expect:
                problems.append("%s %s: stored run counted %d classes, the ledger holds %s" % (g, o, e["classes"], expect))
                ok = False
            n += e["classes"]
            bad += sum(v[1] for v in e["checks"].values())
            if any(v[0] + v[1] != e["classes"] for v in e["checks"].values()):
                problems.append("%s %s: the stored checks do not cover every class" % (g, o))
                ok = False
        tot[g] = (n, bad, len(stored[g]["orders"]))
        print("  stored %s run: %d orders, %d classes, %d failed exact checks" % (g, tot[g][2], n, bad))
        if bad:
            ok = False
    for p in problems:
        print("  " + p)
    C.verdict("T1", ok, "cubic %d classes and O(n)xO(2) %d recomputed%s: exact identities hold (brute force on %d + %d); "
              "sums equal the stored ones; stored runs: cubic %d classes of %d orders, O(n)xO(2) %d of %d, 0 failed"
              % (nclass["cubic"], nclass["onm"], " (full)" if FULL else "", nbrute["cubic"], nbrute["onm"], tot["cubic"][0],
                 tot["cubic"][2], tot["onm"][0], tot["onm"][2]) if ok else "%d problems (%s)" % (len(problems), "; ".join(problems[:3])))


if __name__ == "__main__":
    main()

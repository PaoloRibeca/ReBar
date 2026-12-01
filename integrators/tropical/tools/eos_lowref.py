#!/usr/bin/env python3
"""
    eos_lowref.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Exact one- and two-loop order sums of the zero-momentum six-, eight- and ten-point functions (the kinds s, o
    and x of the integrator: G6_L, G8_L, G10_L of doc/EOS-CONVENTIONS.md), computed analytically from the graph
    lists, independently of the integrator's parametric construction, as references for src/refs.h and for the
    ledger (series/rebar_ledger.py exact_low).

    The sum of an order is Sum_G S_G on_G(N) Rbar_G with S_G = E!/|Aut G| and on_G the O(N) weight (both
    recomputed here from the Nickel index: vertex permutations, and the sum over the 3^V pairings of the vertex
    tensors), and Rbar_G the subtracted integral at zero momentum with the measure d^3k/pi^2 per loop and unit
    mass, exactly what Gamma(pw) pi^(-L/2) Int_Delta Rbar[U^(-3/2)] is.  Through two loops the only
    renormalization parts are the one-loop four-point bubbles (a double line; a one-loop cycle of n lines has
    2n legs, and the two-point parts need two loops), subtracted at zero momentum, where the bubble is
    I1(2) = 1, so that Rbar_G = Sum over the sets F of vertex-disjoint bubbles of (-1)^|F| I(G/F).  Every graph
    at zero momentum with at most two loops reduces, by merging the lines in series (a vertex with two internal
    half-edges passes its momentum on, since its external legs inject none), to a one-loop cycle, I1(a); a
    bouquet of two loops at one vertex, I1(a) I1(b); or the theta graph with the propagator powers a, b, c on its
    three paths, I(a, b, c):
      I1(a) = Int d^3k/pi^2 (k^2+1)^(-a) = Gamma(a - 3/2) / (sqrt(pi) Gamma(a)) = (2a-5)!! / (2^(a-2) (a-1)!),
      I(a, b, c) = Int d^3k d^3q/pi^4 (k^2+m1^2)^(-a) (q^2+m2^2)^(-b) ((k+q)^2+m3^2)^(-c) at m = 1
        = 64 pi^2 (-1)^(a+b+c-3) / ((a-1)! (b-1)! (c-1)!) d^(a-1)/d(m1^2) d^(b-1)/d(m2^2) d^(c-1)/d(m3^2) J,
      J(m1, m2, m3) = Int d^3k d^3q/(2 pi)^6 [...]^(-1) = -ln(m1 + m2 + m3) / (16 pi^2) + constant
    (the three-dimensional sunset with three masses: the bubble Int d^3k/(2 pi)^3 of two propagators is
    arctan(q/(m1+m3))/(4 pi q), and d/d(m2^2) of its integral against (q^2+m2^2)^(-1) is -1/(96 pi^2) at m = 1,
    checked numerically; the derivatives are taken exactly on monomials m^p (m1+m2+m3)^(-q)).  Hence, e.g.,
    I1(2) = 1, I1(3) = 1/4, I1(4) = 1/8, I1(5) = 5/64 and I(2, 1, 1) = 2/3.  Every sum is a polynomial in N with
    rational coefficients.

    usage: eos_lowref.py [--lists DIR] [--cpp] [--bare]
    prints G6_1, G6_2, G8_1, G8_2, G10_1, G10_2 as polynomials in N (and, with --cpp, the rows of src/refs.h at
    N = 0..4), from the lists gamma{6,8,10}_L{1,2}.txt of DIR (default ../data/lists); --bare prints the
    unsubtracted sums instead (the kinds int6, int8, int10 of route B, series/routeb.py).
    Python >= 3.6, standard library only.

    This program was designed and developed by the author(s),
    with the assistance of the following AI tool(s):
      2026 Claude (Anthropic).
    The final logic and implementation were reviewed and verified in
    their entirety by the author(s).

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
import itertools
import math
import os
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = (("s", 6), ("o", 8), ("x", 10))


def nickel(s):
    """(external legs per vertex, lines as pairs) of a Nickel index 'ee12|ee3|e33|e|'"""
    blocks = s[:-1].split("|") if s.endswith("|") else s.split("|")
    ext, lines = [0] * len(blocks), []
    for i, b in enumerate(blocks):
        for ch in b:
            if ch == "e":
                ext[i] += 1
            else:
                lines.append((i, int(ch) if ch.isdigit() else 10 + ord(ch) - ord("A")))
    return ext, lines


def sym_factor(ext, lines):
    """E!/|Aut G|: the vertex permutations preserving the external legs and the line multiplicities, times the
    permutations of parallel lines and of the external legs of each vertex (no self-loops in the lists)"""
    V = len(ext)
    m = [[0] * V for _ in range(V)]
    for u, v in lines:
        m[u][v] += 1; m[v][u] += 1
    naut = 0
    for p in itertools.permutations(range(V)):
        if all(ext[p[i]] == ext[i] for i in range(V)) and all(m[p[i]][p[j]] == m[i][j] for i in range(V) for j in range(V)):
            naut += 1
    for i in range(V):
        for j in range(i + 1, V):
            naut *= math.factorial(m[i][j])
    for x in ext:
        naut *= math.factorial(x)
    return Fr(math.factorial(sum(ext)), naut)


def on_factor(ext, lines):
    """The O(N) weight as the coefficients of its polynomial in N: each vertex carries (dd + dd + dd)/3, the 3^V
    pairings are summed with N per closed index loop; the open strands (the external tensor projected on the
    symmetric structure) count 1 (integrators/tropical/src/graph.cpp on_factor)"""
    V, l = len(ext), len(lines)
    slots = [[] for _ in range(V)]
    for i, (u, v) in enumerate(lines):
        slots[u].append(2 * i); slots[v].append(2 * i + 1)
    k = 2 * l
    for v in range(V):
        for _ in range(ext[v]):
            slots[v].append(k); k += 1
    H = k
    pairs = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))
    coef = [Fr(0)] * (l + 2)
    w = Fr(1, 3 ** V)
    for choice in itertools.product(range(3), repeat=V):
        parent = list(range(H))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x

        def union(a, b):
            a, b = find(a), find(b)
            if a != b:
                parent[a] = b
        for i in range(l):
            union(2 * i, 2 * i + 1)
        for v in range(V):
            s, pr = slots[v], pairs[choice[v]]
            union(s[pr[0]], s[pr[1]]); union(s[pr[2]], s[pr[3]])
        is_open = set(find(h) for h in range(2 * l, H))
        closed = sum(1 for h in range(H) if find(h) == h and h not in is_open)
        coef[closed] += w
    while len(coef) > 1 and coef[-1] == 0:
        coef.pop()
    return coef


def dfact(n):
    """n!! for odd n >= -1"""
    return 1 if n <= 0 else n * dfact(n - 2)


def I1(a):
    """Int d^3k/pi^2 (k^2+1)^(-a), a >= 2"""
    return Fr(dfact(2 * a - 5), 2 ** (a - 2) * math.factorial(a - 1))


def theta(a, b, c):
    """I(a, b, c) of the module docstring, a + b + c >= 4"""
    if a == b == c == 1:
        raise ValueError("the sunset at zero momentum diverges")
    # The first derivative acts on the logarithm: d/d(mi^2) ln s = s^(-1) / (2 mi); the function is then a sum
    # of monomials m1^p1 m2^p2 m3^p3 s^(-q), {(p1, p2, p3, q): coefficient}
    ns = (a - 1, b - 1, c - 1)
    i0 = next(i for i in range(3) if ns[i] > 0)
    p = [0, 0, 0]; p[i0] = -1
    f = {(p[0], p[1], p[2], 1): Fr(1, 2)}
    left = list(ns); left[i0] -= 1
    for i in range(3):
        for _ in range(left[i]):
            g = {}
            for (p1, p2, p3, q), cf in f.items():
                pp = [p1, p2, p3]
                if pp[i]:
                    key = list(pp); key[i] -= 2
                    g[(key[0], key[1], key[2], q)] = g.get((key[0], key[1], key[2], q), Fr(0)) + cf * Fr(pp[i], 2)
                key = list(pp); key[i] -= 1
                g[(key[0], key[1], key[2], q + 1)] = g.get((key[0], key[1], key[2], q + 1), Fr(0)) - cf * Fr(q, 2)
            f = g
    D = sum(cf * Fr(1, 3 ** q) for (p1, p2, p3, q), cf in f.items())
    sign = -1 if (a + b + c - 3) % 2 else 1
    # 64 pi^2 times -1/(16 pi^2)
    return Fr(-4 * sign, math.factorial(a - 1) * math.factorial(b - 1) * math.factorial(c - 1)) * D


def integral(V, lines):
    """The zero-momentum integral of a graph with at most two loops (lines as (u, v, power)), after merging the
    lines in series"""
    lines = [list(e) for e in lines]
    while True:
        deg = [0] * V
        for u, v, _ in lines:
            deg[u] += 1; deg[v] += 1
        done = True
        for w in range(V):
            at = [e for e in lines if w in e[:2]]
            if deg[w] == 2 and len(at) == 2:
                e1, e2 = at
                x = e1[1] if e1[0] == w else e1[0]
                y = e2[1] if e2[0] == w else e2[0]
                lines = [e for e in lines if e is not e1 and e is not e2] + [[x, y, e1[2] + e2[2]]]
                done = False
                break
        if done:
            break
    verts = sorted(set(v for e in lines for v in e[:2]))
    if len(verts) == 1:
        r = Fr(1)
        for e in lines:
            r *= I1(e[2])
        return r
    if len(verts) == 2 and len(lines) == 3 and all(e[0] != e[1] for e in lines):
        return theta(lines[0][2], lines[1][2], lines[2][2])
    raise ValueError("not a graph of at most two loops at zero momentum: %r" % (lines,))


def rbar(ext, lines):
    """Sum over the sets of vertex-disjoint bubbles (one-loop four-point parts, the only parts through two
    loops) of (-1)^|F| I(G/F), each bubble subtracted at zero momentum (value I1(2) = 1)"""
    V = len(ext)
    bubbles = []
    for u in range(V):
        for v in range(u + 1, V):
            idx = [i for i, e in enumerate(lines) if set(e) == {u, v}]
            if len(idx) == 2:
                bubbles.append((u, v, tuple(idx)))
            elif len(idx) > 2:
                raise ValueError("a sunset inside a graph of at most two loops")
    total = Fr(0)
    for r in range(len(bubbles) + 1):
        for F in itertools.combinations(bubbles, r):
            vs = [x for b in F for x in b[:2]]
            if len(set(vs)) < len(vs):
                continue
            # Contract every bubble of F to one vertex
            rep = list(range(V))
            for u, v, _ in F:
                rep[v] = u
            gone = set(i for b in F for i in b[2])
            red = [(rep[u], rep[v], 1) for i, (u, v) in enumerate(lines) if i not in gone]
            total += (-1) ** r * integral(V, red)
    return total


def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0) for i in range(n)]


def bare(ext, lines):
    """The unsubtracted integral (the intermediate scheme through two loops: no sunset, no tadpole in these graphs)"""
    V = len(ext)
    return integral(V, [(u, v, 1) for u, v in lines])


def order_sum(path, subtract=True):
    """The order sum of a list as the coefficients of its polynomial in N (Fractions), checking the S column;
    subtract=False gives the bare (intermediate-scheme) sum of the kinds int6, int8, int10 instead"""
    tot = [Fr(0)]
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            nick = next(x.strip() for x in f if "|" in x)
            ext, lines = nickel(nick)
            S = sym_factor(ext, lines)
            if abs(float(S) - float(f[2])) > 1e-9 * float(S):
                raise SystemExit("%s: S = %s, the list says %s" % (nick, S, f[2]))
            w = S * (rbar(ext, lines) if subtract else bare(ext, lines))
            tot = padd(tot, [w * c for c in on_factor(ext, lines)])
    while len(tot) > 1 and tot[-1] == 0:
        tot.pop()
    return tot


def polys(lists=None, subtract=True):
    """{(kind, L): polynomial coefficients} for the kinds s, o, x at L = 1, 2 (subtract=False: the bare sums of
    int6, int8, int10, the one- and two-loop inputs of route B); an order whose list is not in this copy of the
    tree is left out"""
    lists = lists or os.path.join(HERE, "..", "data", "lists")
    out = {}
    for kind, E in KINDS:
        for L in (1, 2):
            path = os.path.join(lists, "gamma%d_L%d.txt" % (E, L))
            if os.path.exists(path):
                out[(kind, L)] = order_sum(path, subtract)
    return out


def value(poly, N):
    return sum(c * Fr(N) ** j for j, c in enumerate(poly))


def main(argv):
    lists, cpp, subtract = None, False, True
    it = iter(argv)
    for a in it:
        if a == "--lists": lists = next(it)
        elif a == "--cpp": cpp = True
        elif a == "--bare": subtract = False
        else: raise SystemExit(__doc__)
    P = polys(lists, subtract)
    for (kind, L), p in sorted(P.items()):
        print("%s%d = %s" % (kind, L, " + ".join("%s N^%d" % (c, j) if j else str(c) for j, c in enumerate(p))))
    if cpp:
        for N in range(5):
            print("  // N = %d" % N)
            print("  " + " ".join('{"%s", %d, %d, %.12g, 0},' % (kind, N, L, float(value(P[(kind, L)], N)))
                                  for (kind, L) in sorted(P)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

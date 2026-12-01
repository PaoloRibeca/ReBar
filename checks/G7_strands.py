#!/usr/bin/env python3
# G7_strands.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check G7: the data-driven group factor of theories/strands.py, with the group files of theories/groups, reproduces the
# O(N) weights of the ledger's classes, the cubic and O(n) x O(2) weights of groups/src, known colour factors, and the
# U(n) x U(m) weights of a complex field summed over its arrangements as those of its real components.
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
"""G7 -- the group factor engine theories/strands.py and the group files theories/groups/*.json.

Claim (theories/groups/README.md): the transfer of theories/strands.py over a graph, with the vertex and propagator tensors
of a group file written as sums of strand patterns, gives the group factor of the graph exactly, as a polynomial in
the dimensions and the couplings: the O(N) weight polynomial of every class of the ledger, the weights of the cubic
and O(n) x O(2) models counted by groups/src (groupweights), the colour factors of SU(N) and QED, and, summed over the
arrangements of a complex field on Nickel graphs, the U(n) x U(m) weights of its real components.

Inputs: theories/strands.py; theories/groups/{ON,cubic,OnxOm,QCD,QED,UnxUm,UnxUm-real}.json; the class tables
groups/build/classes/<o>.tsv
(made by groups/classes.py from the ledger if missing); groups/build/groupweights (built into checks/build if
missing); graphs/tools/gaugraph.py (the symmetry factor S_G = E!/|Aut G| of a Nickel index).
What runs:
  (a) O(N): every class of b1-b6, h2-h6, c1-c6 (the c graphs are the two-point graphs with self-loops, the phi^2
      insertion carrying no index); the coefficient of u^V on S (four-point, symmetrized over the legs) or on delta
      (two-point) times S_G equals the class table's weight polynomial S_G T_G(N), and S_G is the sum of its
      coefficients;
  (b) the same classes with cubic.json and OnxOm.json (m = 2): the polynomials on S and d (cubic) and on E_u and E_v
      (O(n) x O(2)) equal sum w(t, k, j) u^(V-k) v^k N^j with the weights w of groups/src/cubic.cpp and onm.cpp
      computed from the counts that groupweights --counts writes for the same tables; and OnxOm.json at v = 0 with m
      symbolic equals ON.json at N = n m (the O(nm) model as two strands);
  (c) SU(N) (QCD.json, T_F = 1/2): quark self-energy C_F = (N^2-1)/(2N); gluon self-energy by a gluon loop C_A = N,
      by a quark loop T_F, by a ghost loop -C_A (the orientation of f); two-loop quark self-energy, rainbow C_F^2 and
      crossed C_F (C_F - C_A/2); the quark-gluon vertex at one loop, abelian (C_F - C_A/2) T^a and non-abelian
      -(i/2) C_A T^a (the orientation of the legs of f stated in the graph); f^abc f^abc = N (N^2-1), d^abc d^abc =
      (N^2-4)(N^2-1)/N; d_F^abcd d_F^abcd / N_A = (N^4 - 6 N^2 + 18)/(96 N^2), d_F^abcd d_A^abcd / N_A = N (N^2+6)/48,
      d_A^abcd d_A^abcd / N_A = N^2 (N^2+36)/24 (d^abcd the symmetrized trace of four generators, each contraction
      the mean of six graphs: two traces joined by four gluon lines); the f f tensors of the four-gluon vertex equal
      the graph of two f vertices joined by a gluon line, obey the Jacobi identity, and the gluon tadpole of the
      four-gluon vertex is N (K_t + K_u) delta^ab;
  (d) QED (QED.json): every closed fermion loop a factor n_f, every vertex e: one-loop vacuum polarization e^2 n_f,
      fermion self-energy e^2, light-by-light e^4 n_f, three-loop vacuum polarization with a fermion bubble on the
      internal photon e^6 n_f^2, the vacuum graph of two fermion loops joined by two photons e^4 n_f^2;
  (e) U(n) x U(m): with UnxUm.json (the complex field Phi, Phibar: a Nickel graph summed over the arrangements of the
      two fields, read as the mean over those of its external legs), every class of b1-b4, h2-h5, c1-c5 gives the
      coefficients on E_u and E_v (delta) of UnxUm-real.json (the same theory in real components, three strands, too
      slow in Python for b5), symbolic in n, m, u, v; at m = 1 their sum is the O(N) coefficient at N = 2n with the
      coupling u + v; they are symmetric under n <-> m.
PASS: every polynomial equal as exact fractions.
"""
import os
import shutil
import sys
import tempfile
import time
from fractions import Fraction

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the transfer of theories/strands.py with the group files of theories/groups gives the O(N) weights of the ledger's "
         "classes, the cubic and O(n) x O(2) weights of groups/src, the known colour factors of SU(N) and QED, and the "
         "U(n) x U(m) weights of the complex field as those of its real components")
QUICK = False
ORDERS = ["b%d" % L for L in range(1, 7)] + ["h%d" % L for L in range(2, 7)] + ["c%d" % L for L in range(1, 7)]
ONM_ORDERS = ORDERS
# U(n) x U(m): the real components are slow in Python (three strands: b4 3 min, b5 hours); the complex field at five
# loops is checked against the C++ engine by T7.
UNM_ORDERS = ["b%d" % L for L in range(1, 5)] + ["h%d" % L for L in range(2, 6)] + ["c%d" % L for L in range(1, 6)]
M = 2
RULES = os.path.join(C.ROOT, "theories")
GROUPS = os.path.join(RULES, "groups")


def strands():
    return C.load("strands", os.path.join(RULES, "strands.py"))


def class_table(order, work):
    """[(nickel, [Fraction])] of an order, from groups/build/classes or made by groups/classes.py"""
    path = os.path.join(C.GROUPS, "build", "classes", order + ".tsv")
    if not os.path.exists(path):
        path = os.path.join(work, order + ".tsv")
        if not os.path.exists(path):
            st, so, se = C.python(os.path.join(C.GROUPS, "classes.py"), "--out", work, order)
            if st:
                raise RuntimeError("groups/classes.py %s: %s" % (order, se[-300:]))
    with open(path) as fh:
        rows = [l.rstrip("\n").split("\t") for l in fh if not l.startswith("#")]
    return path, [(r[0], [Fraction(x) for x in r[1].split(",")]) for r in rows]


def read_counts(path):
    """{nickel: (V, {(t, k, j): count})} from groupweights --counts"""
    out = {}
    with open(path) as fh:
        for line in fh:
            nk, V, E, blocks = line.rstrip("\n").split("\t")
            c = {}
            for b in blocks.split(";") if blocks else []:
                t, k, xs = b.split(":")
                for j, x in enumerate(xs.split(",")):
                    if int(x):
                        c[(int(t), int(k), j)] = int(x)
            out[nk] = (int(V), c)
    return out


def binom(n, k):
    if k < 0 or k > n:
        return 0
    r = 1
    for i in range(1, k + 1):
        r = r * (n - k + i) // i
    return r


class Stats(object):
    def __init__(self):
        self.frontier = self.states = self.graphs = 0

    def add(self, res):
        self.frontier = max(self.frontier, res.stats["frontier"])
        self.states = max(self.states, res.stats["states"])
        self.graphs += 1


def coefficients(S, G, nk, st):
    """{structure: Poly} of the graph of a Nickel index"""
    res = S.contract(G, S.nickel_graph(G, nk))
    st.add(res)
    return dict(S.project(G, res.legs, res.tensor)[1])


def part_a(S, gg, work, problems):
    """O(N) against the class tables"""
    G = S.Group(os.path.join(GROUPS, "ON.json"))
    st, n, t0 = Stats(), 0, time.time()
    u, N = S.Poly.symbol("u"), S.Poly.symbol("N")
    for o in ORDERS:
        _, rows = class_table(o, work)
        for nk, wp in rows:
            co = coefficients(S, G, nk, st)
            c = co["S" if o[0] == "b" else "delta"]
            SG = gg.from_nickel(nk).weight()
            V = len(S.nickel_graph(G, nk).vertices)
            want = sum((x * N ** j for j, x in enumerate(wp)), S.Poly()) * u ** V
            if SG != sum(wp) or c * SG != want:
                problems.append("O(N) %s %s: engine %s, S_G %s, table %s" % (o, nk, c, SG, want))
            n += 1
    print("  (a) O(N): %d classes of %s-%s, h, c: S_G T_G(N) as in the class tables; %.1f s, largest frontier %d "
          "strand ends, %d states" % (n, ORDERS[0], ORDERS[5], time.time() - t0, st.frontier, st.states))
    return n


def counted(exe, group, o, table, work):
    cnt = os.path.join(work, "%s-%s.counts" % (group, o))
    stt, so, se = C.run([exe, group, o[0], o[1:], table, "--m", str(M), "--counts", cnt])
    if stt:
        raise RuntimeError("groupweights %s %s: exit status %d: %s" % (group, o, stt, (se or so)[-300:]))
    return read_counts(cnt)


def part_b(S, exe, work, problems):
    """cubic and O(n) x O(2) against groupweights --counts; O(n) x O(m) at v = 0 against O(nm)"""
    P = S.Poly
    u, v, N, n = P.symbol("u"), P.symbol("v"), P.symbol("N"), P.symbol("n")
    # cubic: w(t, k, j) = 3^-(V-k) cnt(t, k, j), t = 0 on S (delta), 1 on d
    G = S.Group(os.path.join(GROUPS, "cubic.json"))
    st, nc, t0 = Stats(), 0, time.time()
    for o in ORDERS:
        table, rows = class_table(o, work)
        counts = counted(exe, "cubic", o, table, work)
        for nk, _ in rows:
            V, c = counts[nk]
            want = [P(), P()]
            for (t, k, j), x in c.items():
                want[t] = want[t] + Fraction(x, 3 ** (V - k)) * u ** (V - k) * v ** k * N ** j
            co = coefficients(S, G, nk, st)
            got = [co["S"], co["d"]] if o[0] == "b" else [co["delta"], P()]
            if got != want:
                problems.append("cubic %s %s: engine %s, groupweights %s" % (o, nk, got, want))
            nc += 1
    print("  (b) cubic: %d classes of %s: the weights of groupweights --counts; %.1f s, largest frontier %d strand "
          "ends, %d states" % (nc, ", ".join(ORDERS), time.time() - t0, st.frontier, st.states))
    # O(n) x O(2): w(t', r, j) = sum_(o<=r) X(t', o, j) 2^(V-o) binom(V-o, r-o) (-1)^(r-o) / 6^V
    G = S.Group(os.path.join(GROUPS, "OnxOm.json"), {"m": str(M)})
    st, no, t0 = Stats(), 0, time.time()
    for o in ONM_ORDERS:
        table, rows = class_table(o, work)
        counts = counted(exe, "onm", o, table, work)
        for nk, _ in rows:
            V, c = counts[nk]
            X = [{}, {}]
            for (t, k, j), x in c.items():
                X[0][(k, j)] = X[0].get((k, j), 0) + x
                if t == 1:
                    X[1][(k, j)] = X[1].get((k, j), 0) + x
            want = [P(), P()]
            for tp in (0, 1):
                for r in range(V + 1):
                    for (k, j), x in X[tp].items():
                        if k <= r:
                            w = Fraction(x * 2 ** (V - k) * binom(V - k, r - k) * (-1) ** (r - k), 6 ** V)
                            want[tp] = want[tp] + w * u ** (V - r) * v ** r * n ** j
            co = coefficients(S, G, nk, st)
            got = [co["E_u"], co["E_v"]] if o[0] == "b" else [co["delta"], P()]
            if got != want:
                problems.append("O(n)xO(2) %s %s: engine %s, groupweights %s" % (o, nk, got, want))
            no += 1
    print("      O(n) x O(2): %d classes of %s: the weights of groupweights --counts; %.1f s, largest frontier %d "
          "strand ends, %d states" % (no, ", ".join(ONM_ORDERS), time.time() - t0, st.frontier, st.states))
    # O(n) x O(m) at v = 0, m symbolic, against O(N) at N = n m
    G = S.Group(os.path.join(GROUPS, "OnxOm.json"), {"v": "0"})
    G1 = S.Group(os.path.join(GROUPS, "ON.json"))
    m = P.symbol("m")
    st, ns, t0 = Stats(), 0, time.time()
    for o in ORDERS:
        for nk, _ in class_table(o, work)[1]:
            a = coefficients(S, G, nk, st)
            b = coefficients(S, G1, nk, Stats())
            key = ("E_u", "S") if o[0] == "b" else ("delta", "delta")
            if a[key[0]] != b[key[1]].subs({"N": n * m}) or (o[0] == "b" and a["E_v"]):
                problems.append("O(n)xO(m) at v = 0 %s %s: %s, O(nm) %s" % (o, nk, a[key[0]], b[key[1]]))
            ns += 1
    print("      O(n) x O(m) at v = 0, m symbolic: %d classes equal to O(N) at N = n m; %.1f s, largest frontier %d "
          "strand ends, %d states" % (ns, time.time() - t0, st.frontier, st.states))
    return nc, no, ns


def part_e(S, work, problems):
    """U(n) x U(m): the complex field (UnxUm.json, the arrangements of Phi and Phibar) against its real components
    (UnxUm-real.json); at m = 1 the O(2n) model with the coupling u + v; symmetric under n <-> m"""
    P = S.Poly
    u, v, n, m = P.symbol("u"), P.symbol("v"), P.symbol("n"), P.symbol("m")
    G = S.Group(os.path.join(GROUPS, "UnxUm.json"))
    R = S.Group(os.path.join(GROUPS, "UnxUm-real.json"))
    G1 = S.Group(os.path.join(GROUPS, "UnxUm.json"), {"m": "1"})
    ON = S.Group(os.path.join(GROUPS, "ON.json"))
    st, sr, n0, t0 = Stats(), Stats(), 0, time.time()
    for o in UNM_ORDERS:
        for nk, _ in class_table(o, work)[1]:
            a, b = coefficients(S, G, nk, st), coefficients(S, R, nk, sr)
            if a != b:
                problems.append("U(n)xU(m) %s %s: complex %s, real components %s" % (o, nk, a, b))
            c = coefficients(S, G1, nk, Stats())
            want = coefficients(S, ON, nk, Stats())["S" if o[0] == "b" else "delta"].subs({"N": 2 * n, "u": u + v})
            if sum(c.values(), P()) != want:
                problems.append("U(n)xU(1) %s %s: %s, O(2n) with u + v %s" % (o, nk, sum(c.values(), P()), want))
            if {k: x.subs({"n": m, "m": n}) for k, x in a.items()} != a:
                problems.append("U(n)xU(m) %s %s: not symmetric under n <-> m" % (o, nk))
            n0 += 1
    print("  (e) U(n) x U(m): %d classes of %s: the complex field as its real components (largest frontier %d and %d "
          "strand ends, %d and %d states), at m = 1 as O(2n) with u + v, symmetric under n <-> m; %.1f s" % (
              n0, ", ".join(UNM_ORDERS), st.frontier, sr.frontier, st.states, sr.states, time.time() - t0))
    return n0


def qcd_graphs():
    """[(what, graph, structure, expected)]"""
    def casimir(a, b):
        """the mean over the six orders of the second trace of the graphs Tr_a(T T T T) Tr_b(T T T T)"""
        import itertools
        out = []
        for perm in itertools.permutations((1, 2, 3)):
            pos = (0,) + perm
            vert, lines, ext = [], [], []
            for side, rep in enumerate((a, b)):
                base = 4 * side
                if rep == "F":
                    vert += ["qqg"] * 4
                    lines += ["%d.1-%d.0" % (base + k, base + (k + 1) % 4) for k in range(4)]
                else:
                    vert += ["ggg"] * 4
                    lines += ["%d.2-%d.1" % (base + k, base + (k + 1) % 4) for k in range(4)]
            ga = 2 if a == "F" else 0
            gb = 2 if b == "F" else 0
            lines += ["%d.%d-%d.%d" % (k, ga, 4 + pos[k], gb) for k in range(4)]
            out.append(" ".join(vert) + " : " + " ".join(lines))
        return out
    NA = "(N^2 - 1)"
    return [
        ("quark self-energy, one loop: C_F", "qqg qqg : 0.1-1.0 0.2-1.2", "delta_q", "(N^2 - 1)/(2*N)"),
        ("gluon self-energy, gluon loop: C_A", "ggg ggg : 0.1-1.1 0.2-1.2", "delta_g", "N"),
        ("gluon self-energy, quark loop: T_F", "qqg qqg : 0.1-1.0 1.1-0.0", "delta_g", "1/2"),
        ("gluon self-energy, ghost loop: -C_A", "ghost ghost : 0.1-1.0 1.1-0.0", "delta_g", "-N"),
        ("quark self-energy, two-loop rainbow: C_F^2", "qqg qqg qqg qqg : 0.1-1.0 1.1-2.0 2.1-3.0 0.2-3.2 1.2-2.2",
         "delta_q", "(N^2 - 1)^2/(4*N^2)"),
        ("quark self-energy, two-loop crossed: C_F (C_F - C_A/2)",
         "qqg qqg qqg qqg : 0.1-1.0 1.1-2.0 2.1-3.0 0.2-2.2 1.2-3.2", "delta_q", "-(N^2 - 1)/(4*N^2)"),
        ("quark-gluon vertex, abelian: C_F - C_A/2", "qqg qqg qqg : 0.1-1.0 1.1-2.0 0.2-2.2", "T", "-1/(2*N)"),
        ("quark-gluon vertex, non-abelian: -(i/2) C_A", "qqg qqg ggg : 0.1-1.0 0.2-2.1 1.2-2.2", "T", "-i*N/2"),
        ("gluon tadpole of the four-gluon vertex: N (K_t + K_u)", "gggg : 0.2-0.3", "delta_g", "N*K_t + N*K_u"),
        ("f^abc f^abc = N (N^2-1)", "f f : 0.0-1.0 0.1-1.1 0.2-1.2", "one", "N*(N^2 - 1)"),
        ("d^abc d^abc = (N^2-4)(N^2-1)/N", "d d : 0.0-1.0 0.1-1.1 0.2-1.2", "one", "(N^2 - 4)*(N^2 - 1)/N"),
        ("d_F d_F = N_A (N^4 - 6 N^2 + 18)/(96 N^2)", casimir("F", "F"), "one",
         NA + "*(N^4 - 6*N^2 + 18)/(96*N^2)"),
        ("d_F d_A = N_A N (N^2+6)/48", casimir("F", "A"), "one", NA + "*N*(N^2 + 6)/48"),
        ("d_A d_A = N_A N^2 (N^2+36)/24", casimir("A", "A"), "one", NA + "*N^2*(N^2 + 36)/24"),
    ]


def qed_graphs():
    return [
        ("vacuum polarization, one loop: e^2 n_f", "vertex vertex : 0.1-1.0 1.1-0.0", "photon", "e^2*n_f"),
        ("fermion self-energy, one loop: e^2", "vertex vertex : 0.1-1.0 0.2-1.2", "delta_psi", "e^2"),
        ("light-by-light: e^4 n_f", "vertex vertex vertex vertex : 0.1-1.0 1.1-2.0 2.1-3.0 3.1-0.0", "one4",
         "e^4*n_f"),
        ("vacuum polarization, three loops, a bubble on the internal photon: e^6 n_f^2",
         "vertex vertex vertex vertex vertex vertex : 0.1-1.0 1.1-2.0 2.1-3.0 3.1-0.0 1.2-4.2 5.2-3.2 4.1-5.0 5.1-4.0 "
         ": 0.2 2.2", "photon", "e^6*n_f^2"),
        ("two fermion loops joined by two photons: e^4 n_f^2",
         "vertex vertex vertex vertex : 0.1-1.0 1.1-0.0 2.1-3.0 3.1-2.0 0.2-2.2 1.2-3.2", "one", "e^4*n_f^2"),
    ]


def run_list(S, G, items, label, problems):
    st, n, t0 = Stats(), 0, time.time()
    for what, graphs, structure, expected in items:
        graphs = graphs if isinstance(graphs, list) else [graphs]
        total = S.Poly()
        for text in graphs:
            res = S.contract(G, S.parse_graph(G, text))
            st.add(res)
            total = total + dict(S.project(G, res.legs, res.tensor)[1])[structure]
        total = total * Fraction(1, len(graphs))
        want = G.poly(expected)
        ok = total == want
        if not ok:
            problems.append("%s %s: %s, expected %s" % (label, what, total, want))
        print("      %-62s %s%s" % (what, total, "" if ok else "   EXPECTED %s" % want))
        n += 1
    return n, st, time.time() - t0


def four_gluon(S, G, problems):
    """the f f tensors of the four-gluon vertex against the graphs of two f vertices, and the Jacobi identity"""
    legs = ["g"] * 4
    prep = {}
    for name in ("ff_s", "ff_t", "ff_u"):
        prep[name] = S.prepare(G, legs, S.tensor_of(G.tensors[name]))
    n = 0
    for name, ext in (("ff_s", "0.0 0.1 1.0 1.1"), ("ff_t", "0.0 1.0 0.1 1.1"), ("ff_u", "0.0 1.0 1.1 0.1")):
        res = S.contract(G, S.parse_graph(G, "f f : 0.2-1.2 : " + ext))
        if S.prepare(G, legs, res.tensor) != prep[name]:
            problems.append("QCD: %s differs from the graph of two f vertices" % name)
        n += 1
    jac = {}
    for name, c in (("ff_s", 1), ("ff_t", -1), ("ff_u", 1)):
        for p, x in prep[name].items():
            jac[p] = jac.get(p, S.Poly()) + x * c
    if any(jac.values()):
        problems.append("QCD: the Jacobi identity ff_s - ff_t + ff_u = 0 fails")
    print("      the f f tensors of the four-gluon vertex: %d equal to the graphs of two f vertices joined by a gluon "
          "line; Jacobi identity %s" % (n, "holds" if not any(jac.values()) else "FAILS"))
    return n + 1


def main():
    S = strands()
    gg = C.gaugraph()
    problems = []
    work = tempfile.mkdtemp(prefix="G7_")
    try:
        t0 = time.time()
        na = part_a(S, gg, work, problems)
        exe = os.path.join(C.GROUPS, "build", "groupweights")
        if not os.access(exe, os.X_OK):
            exe = C.groupweights()
        if not exe:
            C.verdict("G7", False, "groupweights could not be built (g++ with C++17 and OpenMP)")
        nc, no, ns = part_b(S, exe, work, problems)
        print("  (c) SU(N), T_F = 1/2:")
        G = S.Group(os.path.join(GROUPS, "QCD.json"))
        nq, st, tq = run_list(S, G, qcd_graphs(), "QCD", problems)
        nq += four_gluon(S, G, problems)
        print("      %.1f s, largest frontier %d strand ends, %d states" % (tq, st.frontier, st.states))
        print("  (d) QED:")
        G = S.Group(os.path.join(GROUPS, "QED.json"))
        ne, st, te = run_list(S, G, qed_graphs(), "QED", problems)
        nu = part_e(S, work, problems)
        print("  %.1f s in all" % (time.time() - t0))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for p in problems[:20]:
        print("  " + p)
    C.verdict("G7", not problems, "O(N) %d classes as the ledger; cubic %d and O(n) x O(2) %d classes as groupweights, "
              "O(n) x O(m) at v = 0 as O(nm) on %d; %d SU(N) and %d QED colour factors; U(n) x U(m) on %d classes as "
              "its real components, at m = 1 as O(2n), symmetric in n, m%s" % (
                  na, nc, no, ns, nq, ne, nu, "" if not problems else "; %d DIFFERENCES" % len(problems)))


if __name__ == "__main__":
    main()

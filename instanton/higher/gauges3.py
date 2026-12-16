#!/usr/bin/env python3
# gauges3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The recomputed d3 in d = 3 in four Gaussian gauges of the translations, lambda = 1/kappa^2 = 0 (dd), 1/4, 1/2 and 1
# (gd), on the same samples (data/d3-gauge-replay.txt.xz: the sampled MPFs of degree >= 2 in lambda replayed on the
# production's samples; data/d3-gauge-exact.txt.xz, d3-pieces3.json: the parts known without sampling), and the test of
# its gauge independence: the 45 differences d3(lambda) - d3(dd) with their covariance, built from the per-replica
# values of the four gauges jointly, value by value, jointly and in the precise directions; with the products of
# lower-order pieces in the offset (higher/d3.py) and, for the record, without them.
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
"""gauges3.py -- d3 in the Gaussian translation gauges lambda = 0, 1/4, 1/2, 1 and the test of their differences.

usage: gauges3.py [--json OUT] [--d2 D2JSON] [--d3 D3JSON]   (defaults: generated/d3-gauges.json,
                  generated/d2-d3.json, data/d3-leaf-d3.json)

The Gaussian gauge of the translations of Malatesta, Parisi and Rizzo is the member kappa = 1 of a family, (kappa^2/2 pi)^(d/2)
exp(-kappa^2 sum f_mu^2/2), lambda = 1/kappa^2, in which L = L_perp + lambda sum |chi><chi|/A^2 (lambda = 0 the delta
gauge dd), so that every gauge-dependent ingredient of d3 is a polynomial in lambda.  Per unit (MPF) of the instanton
ledger's part d3: I_dd, I_gd its estimates in the ledger (the sample-weighted means of its replicas), I_lambda = I_dd +
the sample-weighted mean over the replayed replicas S of m_lambda - m_dd (the units of degree <= 1 in lambda: the
line through dd and gd, replica by replica); their 4 x 4 covariance sum_r A_r Sigma A_r^T / W_r (A_r the weights of
replica r in the four estimators, Sigma the covariance per sample), with Sigma over S the joint one of the four
gauges from the replicas of S and over the others that of dd, gd from all the replicas (the ledger's): positive
semi-definite by construction.  The replay is of the production (seed base 1001); the samples of runs merged since,
in dd and gd only, enter I_dd and I_gd, and I_lambda through I_dd, with their own covariance (unit_estimators).  The
units that the assembly of d3 takes from their reduced forms (the ledger's assembly.replace) are taken from them, as d3
is published: dd and gd from their cores, which exist in those two gauges only, I_lambda the line through them plus,
for a unit of degree >= 2 in lambda, the departure from that line of the stored unit replayed (reduced_estimator);
those that it takes from their exact values (assembly.exact) likewise, dd and gd exact, without a correction of the
table, and those that it takes from the registers of a cured part (assembly.cured) likewise, dd and gd from them, with
the correction of the table of the stored unit; the whole is computed once more from the stored registers alone
(registers_only).  d3 per gauge: the deterministic
part per piece and the one-point (radial) integrals,
exact; the units; the correction of the table (dd and gd measured, lambda their line: an approximation); the
coefficients of the twelve third-order pieces in each gauge (higher/d3.py's piece_coefficients with that gauge's
one-point factors), the linear weights of compose3.py and the exact sensitivities of data/d3-leaf-d3.json; the
offset, d3 at the third-order pieces = 0, the engine at each gauge's expansion point (d3.py), the lower-order pieces
of lambda = 1/4, 1/2 from d2's components in those gauges (higher/d2.py's pieces), X2 that of gd.  The 45
differences G(lambda) = d3(lambda) - d3(dd) (lambda = 1/4, 1/2, 1; beta, eta_phi2, eta; N = 0..4): the joint chi^2
(pseudo-inverse, eigenvalues of the covariance below 1e-9 of the largest dropped), the pull of every value, and the
precise directions (the N-polynomial coefficients a1, a2 of eta, a1 of beta - eta_phi2, a1, a2 of the vacuum-free
combinations w4 - w2 and w2p - w2, eta at N = 0, the eigen-directions 5, 7, 10, ascending, of the covariance of the
fifteen gd - dd) at each lambda; the same without the products of lower-order pieces (the offset at w^(3) = 0, the
same in every gauge).
"""
import collections
import json
import lzma
import math
import os
import sys
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import d2 as D2  # noqa: E402
import d3 as D3  # noqa: E402
import inputs as IN  # noqa: E402
import instanton_ledger as IL  # noqa: E402
import ledger_w1 as W1  # noqa: E402
import ledger_exact as EX  # noqa: E402
import ledger_cured as CU  # noqa: E402
import tablecorr as TC  # noqa: E402

GAUGES = ("dd", "gd", "lam0.25", "lam0.5")
LAM = {"dd": 0.0, "gd": 1.0, "lam0.25": 0.25, "lam0.5": 0.5}
FUNCS = ("beta", "eta_phi2", "eta")
WS = ("w2", "w4", "w2p")
DIFF = ("lam0.25", "lam0.5", "gd")          # G(lambda) = d3(lambda) - d3(dd): the 45-vector, block i = DIFF[i]
REPLAY_SEED = 1001                           # the seed base of the run replayed in the new gauges (the production)
A3R, GPR = D3.A3R, D3.GPR
G2R = A3R - GPR


# ------------------------------------------------------------------------------------- small dense linear algebra
def mat(n, m=None):
    return [[0.0] * (n if m is None else m) for _ in range(n)]


def mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def tr(A):
    return [list(r) for r in zip(*A)]


def jacobi(A, sweeps=100):
    """the eigenvalues and eigenvectors (columns) of the symmetric matrix A, ascending (cyclic Jacobi)"""
    n = len(A)
    a = [list(r) for r in A]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(sweeps):
        off = sum(a[i][j] ** 2 for i in range(n) for j in range(i + 1, n))
        scale = sum(a[i][i] ** 2 for i in range(n))
        if off <= 1e-30 * scale or off == 0:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if a[p][q] == 0:
                    continue
                theta = (a[q][q] - a[p][p]) / (2 * a[p][q])
                t = (1 if theta >= 0 else -1) / (abs(theta) + math.sqrt(theta * theta + 1))
                c = 1 / math.sqrt(t * t + 1)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p], a[k][q] = c * akp - s * akq, s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k], a[q][k] = c * apk - s * aqk, s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p], v[k][q] = c * vkp - s * vkq, s * vkp + c * vkq
    order = sorted(range(n), key=lambda i: a[i][i])
    return [a[i][i] for i in order], [[v[k][i] for i in order] for k in range(n)]


def chi2(g, Cm, rel=1e-9):
    """g^T C^+ g over the eigen-directions of C above rel times the largest: (chi2, directions kept, the smallest
    eigenvalue relative to the largest)"""
    ev, vec = jacobi(Cm)
    top = max(ev)
    out, kept = 0.0, 0
    for k, e in enumerate(ev):
        if e > rel * top:
            p = sum(vec[i][k] * g[i] for i in range(len(g)))
            out += p * p / e
            kept += 1
    return out, kept, min(ev) / top


def chi95(n):
    """the 95% point of chi^2 with n degrees of freedom (Wilson-Hilferty)"""
    z = 1.6449
    return n * (1 - 2 / (9 * n) + z * math.sqrt(2 / (9 * n))) ** 3


# ----------------------------------------------------------------------------------------------------- the data
def read_replay():
    """{unit: {'degree', 'C', 'replayed', 'key'}}, {unit: [(r, W, dd, gd, lam0.25, lam0.5), ...]}"""
    units, reps, sec = {}, collections.defaultdict(list), None
    with lzma.open(IN.data_path("d3-gauge-replay.txt.xz"), "rt") as fh:
        for line in fh:
            if line.startswith("## "):
                sec = line.split()[1]
                continue
            if line.startswith("#") or not line.strip():
                continue
            p = line.rstrip("\n").split("\t")
            if sec == "units":
                units[int(p[0])] = dict(degree=int(p[1]), C=int(p[2]), replayed=int(p[3]), key=p[4])
            elif sec == "replicas":
                reps[int(p[0])].append((int(p[1]), int(p[2]), float(p[3]), float(p[4]),
                                        None if p[5] == "-" else float(p[5]), None if p[6] == "-" else float(p[6])))
    return units, reps


def read_exact():
    """{D id: {gauge: value}}, {component: {gauge: (value, error)}} in lambda = 1/4, 1/2"""
    one, d2, sec = {}, {}, None
    with lzma.open(IN.data_path("d3-gauge-exact.txt.xz"), "rt") as fh:
        for line in fh:
            if line.startswith("## "):
                sec = line.split()[1]
                continue
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            if sec == "onept":
                one[int(p[0])] = {"lam0.25": float(p[1]), "lam0.5": float(p[2])}
            elif sec == "d2":
                d2[int(p[0])] = {"lam0.25": (float(p[1]), float(p[2])), "lam0.5": (float(p[3]), float(p[4]))}
    return one, d2


def curvature(rows):
    """the replayed replicas' departure from the line through dd and gd, k_lambda = m_lambda - (1 - lambda) m_dd -
    lambda m_gd at lambda = 1/4, 1/2: its sample-weighted mean over the replicas S replayed and its 2 x 2 covariance
    from their scatter, sum_r W_r (k_r - k)(k_r - k)^T / ((R_S - 1) W_S)"""
    S = [r for r in rows if r[4] is not None]
    W = sum(r[1] for r in S)
    ks = [[r[4] - (1 - LAM["lam0.25"]) * r[2] - LAM["lam0.25"] * r[3],
           r[5] - (1 - LAM["lam0.5"]) * r[2] - LAM["lam0.5"] * r[3]] for r in S]
    k = [sum(r[1] * x[a] for r, x in zip(S, ks)) / W for a in range(2)]
    Ck = [[sum(r[1] * (x[a] - k[a]) * (x[b] - k[b]) for r, x in zip(S, ks)) / ((len(S) - 1) * W) for b in range(2)]
          for a in range(2)]
    return k, Ck


def reduced_estimator(rec, rows, r):
    """(I, Cov) in GAUGES order of a unit that the assembly takes from its reduced form r (ledger_w1.Reduced.estimate:
    its dd and gd from its cores, with their covariance): the reduced forms exist in dd and gd only (the cores are
    sampled, and the one-point integrals of the parts of kind w1 computed, in those two gauges), so that I_lambda is
    the line through them, exact for a unit of degree <= 1 in lambda, plus, for a unit of degree >= 2, the curvature
    of the stored unit replayed in the four gauges (curvature: its samples are not the cores', and the two are
    independent)"""
    T4 = [[1, 0], [0, 1], [1 - LAM["lam0.25"], LAM["lam0.25"]], [1 - LAM["lam0.5"], LAM["lam0.5"]]]
    Id, Ig = r["I"]
    I = [Id, Ig, (1 - LAM["lam0.25"]) * Id + LAM["lam0.25"] * Ig, (1 - LAM["lam0.5"]) * Id + LAM["lam0.5"] * Ig]
    Cv = mul(mul(T4, r["C"]), tr(T4))
    if rec["degree"] >= 2:
        k, Ck = curvature(rows)
        for a in range(2):
            I[2 + a] += k[a]
            for b in range(2):
                Cv[2 + a][2 + b] += Ck[a][b]
    return I, Cv


def unit_estimators(units, reps, est, red=None):
    """{unit: (I, Cov)} in GAUGES order (est: the ledger's estimates {unit: instanton_ledger.estimate}, over every
    run of the part; red: {unit: the estimate of its reduced form}, the units that the assembly takes from their
    reduced forms, reduced_estimator); and the checks of the reduction: the largest relative difference of the
    replicas from the registers of the replayed run (the production, seed base REPLAY_SEED), the largest cubic
    coefficient (relative) of the units of degree 2 through the four gauges, replica by replica (every replayed unit,
    reduced or not).  A unit of degree >= 2 that later runs sampled again (in dd and gd only) has I_dd, I_gd the means
    over all its samples and I_lambda = I_dd + the replayed production's mean of m_lambda - m_dd: with a = W_p / W
    the production's share of the samples and Y_p, Cov_p the production's own four estimators and covariance (below),
    I = M Y_p + sum_j (W_j / W) T0 I_j with M = [[a, 0, 0, 0], [0, a, 0, 0], [a - 1, 0, 1, 0], [a - 1, 0, 0, 1]], T0 =
    [[1, 0], [0, 1], [1, 0], [1, 0]], so that Cov = M Cov_p M^T + sum_j (W_j / W)^2 T0 C_j T0^T, the runs being
    independent"""
    out, dreg, cub = {}, 0.0, 0.0
    red = red or {}
    T4 = [[1, 0], [0, 1], [1 - LAM["lam0.25"], LAM["lam0.25"]], [1 - LAM["lam0.5"], LAM["lam0.5"]]]
    T0 = [[1, 0], [0, 1], [1, 0], [1, 0]]
    for u, rec in units.items():
        e = est[u]
        if u in red:
            out[u] = reduced_estimator(rec, reps.get(u, []), red[u])
        if rec["degree"] <= 1:
            Id, Ig = e["I"]
            I = [Id, Ig, (1 - LAM["lam0.25"]) * Id + LAM["lam0.25"] * Ig, (1 - LAM["lam0.5"]) * Id + LAM["lam0.5"] * Ig]
            if u not in red:
                out[u] = (I, mul(mul(T4, e["C"]), tr(T4)))
            continue
        prod = [x for x in e["runs"] if x["seed"] == REPLAY_SEED]
        later = [x for x in e["runs"] if x["seed"] != REPLAY_SEED]
        if len(prod) != 1:
            raise SystemExit("gauges3: unit %d has no register of the replayed run (seed base %d)" % (u, REPLAY_SEED))
        Id, Ig = prod[0]["I"]
        C2 = prod[0]["C"]
        rows = reps[u]
        W = sum(r[1] for r in rows)
        R = len(rows)
        md = sum(r[1] * r[2] for r in rows) / W
        mg = sum(r[1] * r[3] for r in rows) / W
        cdd = sum(r[1] * (r[2] - md) ** 2 for r in rows) / ((R - 1) * W)
        cgg = sum(r[1] * (r[3] - mg) ** 2 for r in rows) / ((R - 1) * W)
        dreg = max(dreg, abs(md - Id) / max(abs(Id), 1e-300), abs(mg - Ig) / max(abs(Ig), 1e-300),
                   abs(cdd - C2[0][0]) / max(C2[0][0], 1e-300), abs(cgg - C2[1][1]) / max(C2[1][1], 1e-300),
                   abs(W - prod[0]["W"]) / prod[0]["W"])
        S = [r for r in rows if r[4] is not None]
        WS_ = sum(r[1] for r in S)
        Rs = len(S)
        if rec["degree"] == 2:
            for r in S:
                c3 = -8 * r[2] + (64 / 3) * r[4] - 16 * r[5] + (8 / 3) * r[3]
                cub = max(cub, abs(c3) / max(abs(r[2]), abs(r[3]), 1e-300))
        # I = sum_r A_r m_r: A_r = W_r / W on dd, gd, and on the lambda rows also (W_r / W_S)(m_lambda - m_dd) over S
        I = [Id, Ig] + [Id + sum(r[1] * (r[k] - r[2]) for r in S) / WS_ for k in (4, 5)]
        # sum_r A_r Sigma A_r^T / W_r: over S the four gauges' joint covariance per sample from the replicas of S,
        # over the others that of dd, gd from all of them (the ledger's C times W); each term is positive
        # semi-definite, and so is the sum
        z = [[r[2], r[3], r[4], r[5]] for r in S]
        mz = [sum(r[1] * x[k] for r, x in zip(S, z)) / WS_ for k in range(4)]
        Ss = [[sum(r[1] * (x[a] - mz[a]) * (x[b] - mz[b]) for r, x in zip(S, z)) / (Rs - 1) for b in range(4)]
              for a in range(4)]
        S22 = mat(4)
        for a in range(2):
            for b in range(2):
                S22[a][b] = C2[a][b] * W
        Win = [[1 / W, 0, 0, 0], [0, 1 / W, 0, 0], [1 / W - 1 / WS_, 0, 1 / WS_, 0], [1 / W - 1 / WS_, 0, 0, 1 / WS_]]
        Wout = [[1 / W, 0, 0, 0], [0, 1 / W, 0, 0], [1 / W, 0, 0, 0], [1 / W, 0, 0, 0]]
        Cin = mul(mul(Win, Ss), tr(Win))
        Cout = mul(mul(Wout, S22), tr(Wout))
        Cp = [[WS_ * Cin[a][b] + (W - WS_) * Cout[a][b] for b in range(4)] for a in range(4)]
        if u in red:
            continue
        if not later:
            out[u] = (I, Cp)
            continue
        # the runs merged since the replay: the means over all the samples, the lambda rows through I_dd
        Wt = e["N"]
        sh = prod[0]["W"] / Wt
        Mp = [[sh, 0, 0, 0], [0, sh, 0, 0], [sh - 1, 0, 1, 0], [sh - 1, 0, 0, 1]]
        Iall = [sh * I[0] + sum(x["W"] / Wt * x["I"][0] for x in later),
                sh * I[1] + sum(x["W"] / Wt * x["I"][1] for x in later)]
        Cv = mul(mul(Mp, Cp), tr(Mp))
        for x in later:
            Cj = mul(mul(T0, x["C"]), tr(T0))
            f = (x["W"] / Wt) ** 2
            Cv = [[Cv[a][b] + f * Cj[a][b] for b in range(4)] for a in range(4)]
        out[u] = ([Iall[0], Iall[1], Iall[0] + I[2] - I[0], Iall[0] + I[3] - I[0]], Cv)
    return out, dreg, cub


def lower_lambda(d2j, comp, black, sym, vals, N, g):
    """the pieces of orders t, t^2 at N in gauge g = lam0.25 or lam0.5 (d2.py's pieces on d2's components in that
    gauge), X2 that of gd, as in d3.py's lower_pieces"""
    P = D2.pieces(N, 0, {i: [v[g], v[g]] for i, v in vals.items()}, comp, black, sym)
    q = {k: v[0].v for k, v in P.items()}
    q["X2"] = D3.lower_pieces(d2j, N, "gd")[0]["X2"]
    return q


def targets(Cgd):
    """the precise directions: [(name, 15-vector, index 5 f + N)]"""
    n = 5
    A = [[Fr(N) ** k for k in range(n)] + [Fr(int(i == j)) for j in range(n)] for i, N in enumerate(range(n))]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        piv = A[c][c]
        A[c] = [x / piv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    Vi = [[float(x) for x in row[n:]] for row in A]       # a = Vi . values(N = 0..4)
    out = []

    def poly(name, fw, k):
        v = [0.0] * 15
        for f, c in fw.items():
            for N in range(5):
                v[5 * FUNCS.index(f) + N] += c * Vi[k][N]
        out.append(("%s a%d" % (name, k), v))
    for k in (1, 2):
        poly("eta", {"eta": 1.0}, k)
    poly("beta-eta_phi2", {"beta": 1.0, "eta_phi2": -1.0}, 1)
    for k in (1, 2):
        poly("(w4-w2)x1e5", {"beta": 1e5 / A3R, "eta_phi2": -1e5 / A3R}, k)
    for k in (1, 2):
        poly("(w2p-w2)x1e5", {"eta": 1e5 / GPR, "eta_phi2": -1e5 * (G2R / GPR + 1) / A3R}, k)
    ev, vec = jacobi(Cgd)
    for i in (5, 7, 10):
        v = [vec[k][i] for k in range(15)]
        if v[max(range(15), key=lambda k: abs(v[k]))] < 0:
            v = [-x for x in v]
        out.append(("eigen %d" % i, v))
    out.append(("eta N=0", [1.0 if k == 10 else 0.0 for k in range(15)]))
    return out


# ------------------------------------------------------------------------------------------------- the computation
def compute(d2path=None, d3path=None, reduced=True):
    """the four gauges and their tests; reduced: the units that the assembly of d3 takes from their reduced forms
    (the ledger's assembly.replace) are taken from them, as d3 is published; else from their stored registers"""
    units, reps = read_replay()
    one, d2lam = read_exact()
    led = IL.LEDGER
    P = IL.load_orders(led)["parts"]["d3"]
    lunits = IL.read_units(led, "d3", P["files"])
    pos = {u[0]: k for k, u in enumerate(lunits)}
    stats = IL.Stats.read(led, "d3", P["files"], len(lunits))
    est = {u: IL.estimate(stats.regs(pos[u])) for u in units}
    names = P.get("assembly", {}).get("replace", []) if reduced else []
    # the cores that vanish by symmetry are zero where the assembly takes them so (assembly.symmetry_zero); no unit of
    # d3 itself vanishes, which the replay of the units would not handle
    zero = bool(P.get("assembly", {}).get("symmetry_zero"))
    if zero and any(W1.vanishes(rec["key"]) for rec in units.values()):
        raise SystemExit("gauges3: a unit of d3 vanishes by symmetry: not supported")
    cc = bool(P.get("assembly", {}).get("cured")) and reduced
    src = W1.sources(led, "d3", names, zero=zero, cured=cc) if names else {}
    red = {u: src[u].estimate("d3", u) for u in units if u in src}
    # the units that the assembly takes from their exact values (assembly.exact), as the reduced ones: dd and gd
    # exact, lambda = 1/4, 1/2 on the line through them plus the curvature of the stored unit replayed, no
    # correction of the table
    exact = EX.of_part(led, "d3", P, lunits) if reduced else {}
    for u in units:
        if u in exact:
            if u in red:
                raise SystemExit("gauges3: unit %d with an exact value and a reduced form" % u)
            red[u] = dict(I=list(exact[u]["I"]), C=[[0.0, 0.0], [0.0, 0.0]], table="exact")
    # the units that the assembly takes from the registers of a cured part (assembly.cured), as the reduced ones: dd
    # and gd from them, lambda = 1/4, 1/2 on the line through them plus the curvature of the stored unit replayed, the
    # correction of the table of the stored unit
    cur = CU.Cured(led, "d3", P, lunits) if cc else None
    cured = [u for u in units if cur and u in cur.replace]
    for u in cured:
        if u in red:
            raise SystemExit("gauges3: unit %d from a cured part and from a reduced form or an exact value" % u)
        c = cur.replace[u]
        red[u] = dict(I=list(c["I"]), C=[list(c["C"][0]), list(c["C"][1])], table="cured")
    UE, dreg, cub = unit_estimators(units, reps, est, red)
    leaf = IN.load_json(d3path or IN.data_path("d3-leaf-d3.json"))
    pj = D3.pieces3()
    O = {g: pj["onept"][g] for g in GAUGES}
    TAB = TC.read()["integrals"]
    U = IL.load_json(os.path.join(IL.part_dir(led, "d3"), P["inputs"]["units"]["file"]))
    base = U["idbase"]
    led1 = {}
    with IL.openf(os.path.join(IL.part_dir(led, "d3"), P["onept"]["h025"]["file"])) as fh:
        for line in fh:
            p = line.split()
            if p and not p[0].startswith("#"):
                led1[int(p[0])] = (float(p[1]), float(p[2]))
    om = {N: D3.C3.linear(N, leaf["constants"]["I1"], leaf["constants"]["J1"]) for N in range(5)}
    sens = {N: leaf["N"][str(N)]["sensitivity"] for N in range(5)}

    def fvec(cp):
        """the 15 coefficients in the functions (index 5 f + N) of the coefficients cp {piece: [N]} in the pieces"""
        v = [0.0] * 15
        for N in range(5):
            Wv = {w: sum(om[N][w][p] * cp[p][N] for p in D3.PIECES3) for w in WS}
            for fi, f in enumerate(FUNCS):
                v[5 * fi + N] = sum(sens[N][f][w] * Wv[w] for w in WS)
        return v
    F = [0.0] * 60                  # 4 gauges x 15, without the offsets
    V = [[0.0] * 60 for _ in range(60)]
    for gi, g in enumerate(GAUGES):
        dv = fvec({p: pj["det"][g][p]["value"] for p in D3.PIECES3})
        for k in range(15):
            F[15 * gi + k] += dv[k]
    T4 = [[1, 0], [0, 1], [1 - LAM["lam0.25"], LAM["lam0.25"]], [1 - LAM["lam0.5"], LAM["lam0.5"]]]
    nint = collections.Counter()
    for name, key, gcoef in (("multipoint", "integrals", False), ("low", "specs", True)):
        for x in D3.manifest(name)[key]:
            i = x["id"]
            cp = D3.piece_coefficients(x, gcoef, O)
            cv = [fvec(cp[g]) for g in GAUGES]
            r = U["integrals"][str(i)]
            if r["key"] == "det":
                nint["onept"] += 1
                Iv = [led1[base + i][0], led1[base + i][1], one[base + i]["lam0.25"], one[base + i]["lam0.5"]]
                Cv = mat(4)
            else:
                nint["unit"] += 1
                Iv, Cv = UE[r["unit"]]
            # the correction of the table: measured in dd and gd, their line in lambda (the errors of its file are
            # rounded: their covariance is held within |rho| <= 1); for a reduced unit on the table extended to r =
            # 24, its interior and angular parts only, as in the assembly (tablecorr.interior)
            t = TAB[i]
            if r["key"] != "det" and r["unit"] in red and red[r["unit"]].get("table") == "r24":
                t = TC.interior(t)
            elif r["key"] != "det" and r["unit"] in red and red[r["unit"]].get("table") == "exact":
                t = TC.exact(t)
            vd, vg = TC.var(t, 1.0, 0.0), TC.var(t, 0.0, 1.0)
            vdg = max(-math.sqrt(vd * vg), min(math.sqrt(vd * vg), (TC.var(t, 1.0, 1.0) - vd - vg) / 2))
            tc = [t["dd"]["C"][0], t["gd"]["C"][0]]
            Ct = mul(mul(T4, [[vd, vdg], [vdg, vg]]), tr(T4))
            for a in range(4):
                y = Iv[a] + sum(T4[a][b] * tc[b] for b in range(2))
                for k in range(15):
                    F[15 * a + k] += cv[a][k] * y
            nzs = [[(15 * a + k, cv[a][k]) for k in range(15) if cv[a][k]] for a in range(4)]
            for a in range(4):
                for b in range(4):
                    c = Cv[a][b] + Ct[a][b]
                    if c == 0:
                        continue
                    for ia, va in nzs[a]:
                        row = V[ia]
                        for ib, vb in nzs[b]:
                            row[ib] += va * vb * c
    # the offsets: with the products, the engine at each gauge's expansion point
    d2j = IN.load_json(d2path or IN.generated_path("d2-d3.json"))
    sym = d2j["constants"]
    with lzma.open(IN.data_path("d2-terms-d3.json.xz"), "rt") as fh:
        comp = json.load(fh)
    black = set(comp["black_boxes"])
    sym2, _ = D2.constants(D2.read_integrals()["d3-extra-g0"])
    off, w12 = {}, 0.0
    for N in range(5):
        for g in GAUGES:
            q = D3.lower_pieces(d2j, N, g)[0] if g in ("dd", "gd") else lower_lambda(d2j, comp, black, sym2, d2lam, N, g)
            pt = D3.expansion_point(N, q, sym["I1"], sym["J1"])
            w12 = max(w12, max(abs(pt[f][k] - d2j["N"][str(N)]["gd"]["w"][f][k]) for f in WS for k in (1, 2)))
            e = D3.engine(N, pt, sym)
            off[(g, N)] = {f: e[f + "_paper"][2] for f in FUNCS}
    Fp = list(F)
    for gi, g in enumerate(GAUGES):
        for fi, f in enumerate(FUNCS):
            for N in range(5):
                Fp[15 * gi + 5 * fi + N] += off[(g, N)][f]
    # with the reduced units the dd and gd values are the published d3; from the stored registers alone, d3 as the
    # assembly records it beside the published one (d3asm.registers_only)
    reg = leaf.get("d3asm", {}).get("registers_only")
    pub = (lambda N, g, f: reg[str(N)][g][f]) if reg and not red else \
        (lambda N, g, f: leaf["N"][str(N)][g]["d3"][f]["value"])
    dpub = max(abs(Fp[15 * GAUGES.index(g) + 5 * fi + N] - pub(N, g, f))
               for g in ("dd", "gd") for fi, f in enumerate(FUNCS) for N in range(5))
    # the differences: row 15 i + k of the 45 takes +1 at gauge DIFF[i] and -1 at dd
    Mg = [[(15 * GAUGES.index(g) + k, 1.0), (k, -1.0)] for g in DIFF for k in range(15)]
    CG = [[sum(ma * mb * V[i][j] for i, ma in Mg[a] for j, mb in Mg[b]) for b in range(45)] for a in range(45)]
    dirs = targets([[CG[30 + a][30 + b] for b in range(15)] for a in range(15)])
    res = collections.OrderedDict(
        about="d3 in the Gaussian translation gauges lambda = 0 (dd), 1/4, 1/2, 1 (gd) on the same samples, and the "
              "test of their differences (higher/gauges3.py)",
        reduction=dict(units=len(units), replayed=dict(sorted(collections.Counter(
            r["replayed"] for r in units.values() if r["degree"] >= 2).items())),
            registers_max_rel_dev=dreg, degree2_cubic_max=cub),
        reduced_units=dict(sources=names, units=sum(1 for u in red if u not in exact and u not in cured),
                           degree=dict(sorted(collections.Counter(
                               "<= 1" if units[u]["degree"] <= 1 else ">= 2" for u in red
                               if u not in exact and u not in cured).items())),
            about="the units taken from their reduced forms: dd and gd from their cores, lambda = 1/4, 1/2 the line "
                  "through them, plus for those of degree >= 2 the curvature of the stored unit replayed"),
        integrals=dict(nint), d3_dd_gd_minus_published=dpub, w12_minus_gd=w12,
        gauges=list(GAUGES), lambdas=LAM, diff=list(DIFF),
        d3={g: {f: [Fp[15 * gi + 5 * fi + N] for N in range(5)] for fi, f in enumerate(FUNCS)}
            for gi, g in enumerate(GAUGES)},
        offsets={g: {f: [off[(g, N)][f] for N in range(5)] for f in FUNCS} for g in GAUGES},
        directions=[[n, v] for n, v in dirs], tests=collections.OrderedDict())
    if exact:
        xs = [u for u in red if u in exact]
        res["exact_units"] = dict(units=len(xs), degree=dict(sorted(collections.Counter(
            "<= 1" if units[u]["degree"] <= 1 else ">= 2" for u in xs).items())),
            about="the units taken from their exact values: dd and gd exact, lambda = 1/4, 1/2 the line through "
                  "them, plus for those of degree >= 2 the curvature of the stored unit replayed; no correction of "
                  "the table")
    if cured:
        res["cured_units"] = dict(parts=cur.names, units=len(cured), degree=dict(sorted(collections.Counter(
            "<= 1" if units[u]["degree"] <= 1 else ">= 2" for u in cured).items())),
            about="the units taken from the registers of a cured part: dd and gd from them, lambda = 1/4, 1/2 the "
                  "line through them, plus for those of degree >= 2 the curvature of the stored unit replayed; the "
                  "correction of the table of the stored unit")
    for name, Fv in (("products", Fp), ("linear", F)):
        G = [sum(m * Fv[i] for i, m in Mg[a]) for a in range(45)]
        c2, kept, emin = chi2(G, CG)
        err = [math.sqrt(max(CG[a][a], 0.0)) for a in range(45)]
        z = [G[a] / err[a] if err[a] > 0 else (0.0 if abs(G[a]) < 1e-9 else float("inf")) for a in range(45)]
        zd = []
        for dn, v in dirs:
            for i in range(3):
                val = sum(v[k] * G[15 * i + k] for k in range(15))
                var = sum(v[a] * v[b] * CG[15 * i + a][15 * i + b] for a in range(15) for b in range(15))
                e = math.sqrt(max(var, 0.0))
                zd.append([dn, DIFF[i], val, e, val / e if e > 0 else 0.0])
        res["tests"][name] = collections.OrderedDict(
            G=G, error=err, pull=z, chi2=c2, dof=kept, chi2_95=chi95(kept), smallest_eigenvalue=emin,
            max_pull=max(abs(x) for x in z), directions=zd, max_pull_directions=max(abs(x[4]) for x in zd))
    return res


def compute_all(d2path=None, d3path=None):
    """compute() with the reduced units, as d3 is published, and, when the assembly has reduced units, once more from
    the stored registers alone, recorded as registers_only (its tests, values and comparison with the published d3)"""
    res = compute(d2path, d3path)
    if res["reduced_units"]["units"]:
        r0 = compute(d2path, d3path, reduced=False)
        res["registers_only"] = collections.OrderedDict(
            about="the same from the stored registers alone (every unit as sampled, its own replicas replayed)",
            d3_dd_gd_minus_published=r0["d3_dd_gd_minus_published"], d3=r0["d3"], tests=r0["tests"])
    return res


def summary(res):
    r = res["reduction"]
    ru = res["reduced_units"]
    L = ["d3 in the Gaussian translation gauges lambda = 0 (dd), 1/4, 1/2, 1 (gd) on the same samples",
         "the replay: %d units; of degree >= 2 in lambda, replicas replayed %s; their replicas against the ledger's "
         "registers of the replayed run %.1e (relative); the degree-2 units on a parabola through the four gauges: "
         "largest cubic coefficient %.1e (relative)" % (r["units"], r["replayed"], r["registers_max_rel_dev"],
                                                         r["degree2_cubic_max"]),
         "the reduced units (%s): %d, of degree %s in lambda; dd and gd from their cores, lambda = 1/4, 1/2 on the "
         "line through them, with the curvature of the stored unit replayed for those of degree >= 2" % (
             ", ".join(ru["sources"]) or "none", ru["units"], ru["degree"]),
         "from %d one-point integrals and %d units; dd and gd against the published d3: %.1e; the w^(1), w^(2) of the "
         "four expansion points against those of gd: %.1e" % (res["integrals"]["onept"], res["integrals"]["unit"],
                                                              res["d3_dd_gd_minus_published"], res["w12_minus_gd"])]
    if "exact_units" in res:
        L.insert(3, "the exact units: %d, of degree %s in lambda; dd and gd their exact values, lambda = 1/4, 1/2 on "
                    "the line through them, with the curvature of the stored unit replayed for those of degree >= 2"
                 % (res["exact_units"]["units"], res["exact_units"]["degree"]))
    if "cured_units" in res:
        L.insert(4 if "exact_units" in res else 3,
                 "the units of the cured parts (%s): %d, of degree %s in lambda; dd and gd from their cured registers, "
                 "lambda = 1/4, 1/2 on the line through them, with the curvature of the stored unit replayed for those "
                 "of degree >= 2" % (", ".join(res["cured_units"]["parts"]), res["cured_units"]["units"],
                                     res["cured_units"]["degree"]))
    variants = [("", res["tests"])]
    if "registers_only" in res:
        variants.append(("from the stored registers alone, ", res["registers_only"]["tests"]))
    for label, tests in variants:
        if label:
            L.append("")
            L.append("the same %sdd and gd against d3 from the registers alone: %.1e" % (
                label, res["registers_only"]["d3_dd_gd_minus_published"]))
        summary_tests(L, label, tests)
    return "\n".join(L) + "\n"


def summary_tests(L, label, tests):
    for name, t in tests.items():
        L.append("")
        L.append("%s%s: chi^2 %.1f for %d directions (95%% point %.1f; the smallest eigenvalue of the covariance %.1e "
                 "of the largest); largest |pull| of the 45 values %.2f, of the 33 values of the directions %.2f" % (
                     label, "with the products of lower-order pieces" if name == "products" else
                     "without them (the offset at w^(3) = 0)", t["chi2"], t["dof"], t["chi2_95"],
                     t["smallest_eigenvalue"], t["max_pull"], t["max_pull_directions"]))
        for i, g in enumerate(DIFF):
            for fi, f in enumerate(FUNCS):
                L.append("  %-7s - dd %-8s %s" % (g, f, "  ".join("N=%d %+.3f+-%.3f (%+.1f)" % (
                    N, t["G"][15 * i + 5 * fi + N], t["error"][15 * i + 5 * fi + N], t["pull"][15 * i + 5 * fi + N])
                    for N in range(5))))
        L.append("  the precise directions (lambda = 1/4 | 1/2 | 1):")
        zd = t["directions"]
        for k in range(0, len(zd), 3):
            L.append("    %-16s %s" % (zd[k][0], " | ".join("%+.4f+-%.4f (%+.1f)" % tuple(x[2:5]) for x in zd[k:k + 3])))


def main(argv):
    opt = lambda name, default=None: argv[argv.index(name) + 1] if name in argv else default
    res = compute_all(opt("--d2"), opt("--d3"))
    sys.stdout.write(summary(res))
    IN.write_json(opt("--json", IN.generated_path("d3-gauges.json")), res)


if __name__ == "__main__":
    main(sys.argv[1:])

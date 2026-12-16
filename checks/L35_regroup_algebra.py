#!/usr/bin/env python3
# L35_regroup_algebra.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L35: the rules of the d = 3 regrouping that depend on the dimension or on angular integration (the angular
# normal form of the one-point components, the delta chains, close_M's integration by parts, the closed forms of
# reduce.py, the identities of the background) give, at d = 2 and d = 3, what a direct cubature of the integrals they
# rewrite gives; ten altered rules are flagged.  Needs numpy and scipy (else SKIP); the only file of the repository
# that imports them.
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
"""L35 -- the dimension- and angle-dependent algebra of the regrouping against direct cubature, at d = 2 and 3.

Claim (the independent evaluations): before d3 and d4 are evaluated in d = 3, the
regrouping (instanton/higher/regroup3.py, which the regrouping of relative order t^4 imports unchanged) rewrites every
one-point component of a term (a point with no line to another point and no (x - y)^2 weight; self-loops allowed) into
a normal form: products of unit vectors averaged over angles as sums over pairings normalised by d (d+2) ... (d+2m-2),
d_i d_j Phi = (Phi'/r) delta_ij + (Phi - Phi^3 - d Phi'/r) x_i x_j, delta chains closed into factors d or renamed into
the multi-point factors, and radial moments M(a,b,c) = int d^dx Phi^a r^b Phi'^c reduced by parts (close_M, with its
factor d - 1); reduce.py's closed forms (-d I1, -(d+2) J1, -(d/2)(I4 - I2), ...) and the identities of the background
(I4 = 4A, I2 = (4-d)A, I3 = I1, H3 = J1 - 2d I1) depend on d too.  No test in d = 0 or d = 1 can see these rules (no
angles there).  This check holds them to a known answer, the original integrals by direct cubature, at d = 2 and 3.
Inputs: the production list of orders t to t^3 (instanton/higher/generate.py delta: terms3-red.json, in
checks/build/cache/higher-*), replayed by instanton/tools/regroup-skeletons.py into its 790 skeletons (cached in
checks/build/cache/L35-skeletons-t3-*); the stored census of relative order t^4,
instanton/data/regroup-skeletons-t4.json.xz (9695 skeletons, made by the same tool from the twelve reduced lists of
relative order t^4); regroup3.py, reduce.py, gen3.py, poly.py of instanton/higher.
What runs:
  (0) the instanton profile, Lap Phi = Phi'' + (d-1) Phi'/r = Phi - Phi^3, solved by two-sided shooting (scipy's
      DOP853, rtol 1e-13; beyond r = 14 the linear tail C r^-nu K_nu(r)), d = 2 and 3; its exact identities (the
      virial ones, I3 = I1, H3 = J1 - 2d I1) within 1e-11;
  (a) test A, point_tensor: for every distinct one-point pattern of the skeletons and 300 random ones (up to five
      indexed factors), the tensor in its free labels against the cubature, component by component;
  (b) test B, onept_normal: every skeleton (the multi-point points at random positions; random terms with lines or
      (x - y)^2 weights between them, 300; two without a one-point component): the full contraction, with the cycle
      factors d, the renamed delta chains, normalize_point after them, the closures by close_M and the points M:a:b:c
      with their self-loops (smooth radial test functions in place of H(x,x), H_T(x,x));
  (c) test C, close_M: every argument met in (b), recursion included, and a = 0..8, c = 0..6, b = -c..6, against the
      direct radial quadrature of M(a,b,c);
  (d) test D, reduce.one_point_value: every closed form it gives and the forms met by the replay;
  (e) test E, background_identities, with A the action;
  (f) ten altered rules, each on a copy of regroup3.py or reduce.py in a temporary directory (removed at the end),
      run on a subset chosen to contain every feature they touch: each must be flagged.
  The cubature: composite Gauss-Legendre in r on [0, 60] (1968 nodes, panels of 1/8 below r = 2), Gauss-Legendre in
  cos(theta) x trapezoid in phi on S^2 (200 directions), the trapezoid on S^1 (20), exact in the angles to degree 19;
  every factor as its explicit Cartesian tensor (d_i d_j Phi = Phi'' n_i n_j + (Phi'/r)(delta_ij - n_i n_j), the chain
  rule); nothing of regroup3 or reduce.  The relative error is |code - cubature| over the integral of the absolute
  value of the integrand (for B to E, or the sum of the absolute values of the code's terms, if larger).
  By default (b) runs on the 790 skeletons of t^3 and on those of t^4 that carry a rare feature (a one-point point of
  rank 6 or more, two renamed chains, an M:a:b:c point, an odd number of free labels at a point: 1119) plus every
  tenth of the others, 1903 of the 8952 not among those of t^3; REBAR_L35_FULL=1 runs every skeleton.
PASS: tests A to E within 1e-10 at d = 2 and 3 on everything that runs (found 2026-11-24: 2.8e-14 at most for A and B,
4.1e-14 for C, 1.3e-14 for D and E), the profile's identities within 1e-11 (found 7e-15), and the ten alterations
flagged (found: by relative errors of 0.14 to 8).  5 to 10 minutes and 120 MB on one core of a loaded workstation,
two of them the alterations (the term list of generate.py delta, if not cached, a minute or two more, and the replay
30 s); 20 to 25 minutes and 105 MB with REBAR_L35_FULL=1.
"""
import itertools
import json
import math
import os
import random
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
sys.setrecursionlimit(10000)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the regrouping's dimension- and angle-dependent rules (angular normal form, delta chains, close_M, "
         "reduce.py's closed forms, the background identities) equal direct cubature at d = 2 and 3; ten altered "
         "rules are flagged")
QUICK = False
TOL = 1e-10
INDEXED = {"ddPhi": 2, "dPhi": 1, "xPhi": 1, "xxdPhi": 2}
TOOL = os.path.join(C.ROOT, "instanton", "tools", "regroup-skeletons.py")
T4 = os.path.join(C.ROOT, "instanton", "data", "regroup-skeletons-t4.json.xz")
N_T3, N_T4 = 790, 9695
FULL = os.environ.get("REBAR_L35_FULL") == "1"
np = solve_ivp = kv = kvp = None


def need():
    """import numpy and scipy (solve_ivp, kv, kvp); the error message, or None"""
    global np, solve_ivp, kv, kvp
    try:
        import numpy
        from scipy.integrate import solve_ivp as s
        from scipy.special import kv as k, kvp as kp
    except ImportError as e:
        return str(e)
    np, solve_ivp, kv, kvp = numpy, s, k, kp
    return None


# ------------------------------------------------------------------------------------------- the profile and rules
R0, RM, RS = 1e-3, 3.0, 14.0
OPTS = dict(method="DOP853", rtol=1e-13, atol=1e-30, max_step=0.05, dense_output=True)


def omega(d):
    return 2.0 * math.pi ** (d / 2.0) / math.gamma(d / 2.0)


def taylor(p0, d, r):
    """Phi, Phi' near r = 0 (Lap r^2k = 2k(2k+d-2) r^(2k-2))"""
    p2 = (p0 - p0 ** 3) / (2.0 * d)
    p4 = (1 - 3 * p0 ** 2) * p2 / (4.0 * (d + 2))
    p6 = ((1 - 3 * p0 ** 2) * p4 - 3 * p0 * p2 ** 2) / (6.0 * (d + 4))
    return p0 + p2 * r ** 2 + p4 * r ** 4 + p6 * r ** 6, 2 * p2 * r + 4 * p4 * r ** 3 + 6 * p6 * r ** 5


def tail(d, r):
    """r^-nu K_nu(r), nu = (d-2)/2, the decaying solution of Phi'' + (d-1)/r Phi' = Phi, and its derivative"""
    nu = (d - 2) / 2.0
    return r ** (-nu) * kv(nu, r), -nu * r ** (-nu - 1) * kv(nu, r) + r ** (-nu) * kvp(nu, r)


class Profile:
    """the instanton in d dimensions: a Taylor start at R0 integrated to RM, the linear tail from RS integrated back to
    RM, (Phi(0), C) matched by Newton unless given"""

    def __init__(self, d, p0, Cc=None):
        self.d = d

        def f(r, y):
            return [y[1], y[0] - y[0] ** 3 - (d - 1) * y[1] / r]

        def shoot(p0, Cc):
            a = solve_ivp(f, (R0, RM), list(taylor(p0, d, R0)), **OPTS)
            k, dk = tail(d, RS)
            b = solve_ivp(f, (RS, RM), [Cc * k, Cc * dk], **OPTS)
            return a, b, np.array([a.y[0, -1] - b.y[0, -1], a.y[1, -1] - b.y[1, -1]])
        if Cc is None:
            a = solve_ivp(f, (R0, RM), list(taylor(p0, d, R0)), **OPTS)
            Cc = a.y[0, -1] / tail(d, RM)[0]
            a, b, F = shoot(p0, Cc)
            for _ in range(10):
                if np.max(np.abs(F)) < 1e-15:
                    break
                J = np.zeros((2, 2))
                for j, (dp, dc) in enumerate(((1e-7 * p0, 0.0), (0.0, 1e-7 * Cc))):
                    J[:, j] = (shoot(p0 + dp, Cc + dc)[2] - F) / (dp + dc)
                st = np.linalg.solve(J, -F)
                a2, b2, F2 = shoot(p0 + st[0], Cc + st[1])
                if np.max(np.abs(F2)) >= np.max(np.abs(F)):
                    break
                p0, Cc, a, b, F = p0 + st[0], Cc + st[1], a2, b2, F2
        else:
            a, b, F = shoot(p0, Cc)
        self.p0, self.C, self.match = float(p0), float(Cc), float(np.max(np.abs(F)))
        self.fwd, self.bwd = a.sol, b.sol

    def eval(self, r):
        """Phi, Phi', Phi'' (the last from the radial equation) at the radii r"""
        r = np.asarray(r, dtype=float)
        phi, dphi = np.empty_like(r), np.empty_like(r)
        for m, src in (((r < R0), "t"), ((r >= R0) & (r <= RM), self.fwd), ((r > RM) & (r <= RS), self.bwd),
                       ((r > RS), "k")):
            if not m.any():
                continue
            if src == "t":
                phi[m], dphi[m] = taylor(self.p0, self.d, r[m])
            elif src == "k":
                k, dk = tail(self.d, r[m])
                phi[m], dphi[m] = self.C * k, self.C * dk
            else:
                y = src(r[m])
                phi[m], dphi[m] = y[0], y[1]
        rr = np.where(r > 0, r, 1.0)
        ddphi = np.where(r > 0, phi - phi ** 3 - (self.d - 1) * dphi / rr, (self.p0 - self.p0 ** 3) / self.d)
        return phi, dphi, ddphi


def radial_rule():
    """composite Gauss-Legendre on [0, 60]: panels of 1/8 on [0, 2] (Phi^20 ~ exp(-59 r^2) near the origin in d = 3),
    1/2 on [2, 10], 1 on [10, 60], 24 nodes each"""
    edges = np.concatenate([np.arange(0.0, 2.0, 0.125), np.arange(2.0, 10.0, 0.5), np.arange(10.0, 60.0 + 1e-9, 1.0)])
    x, w = np.polynomial.legendre.leggauss(24)
    nodes = np.concatenate([a + (x + 1) * (b - a) / 2 for a, b in zip(edges[:-1], edges[1:])])
    weights = np.concatenate([w * (b - a) / 2 for a, b in zip(edges[:-1], edges[1:])])
    return nodes, weights


def angular_rule(d):
    """unit vectors and weights summing to Omega_d, exact for polynomials in n of degree < 20"""
    ph = 2 * math.pi * np.arange(20) / 20
    if d == 2:
        return np.stack([np.cos(ph), np.sin(ph)], axis=1), np.full(20, 2 * math.pi / 20)
    u, wu = np.polynomial.legendre.leggauss(10)
    U, P = np.meshgrid(u, ph, indexing="ij")
    S = np.sqrt(1 - U ** 2)
    n = np.stack([(S * np.cos(P)).ravel(), (S * np.sin(P)).ravel(), U.ravel()], axis=1)
    return n, (wu[:, None] * np.full(20, 2 * math.pi / 20)[None, :]).ravel()


class Grid:
    """the cubature at dimension d: radial and angular rules, the profile on the radial nodes, the factors"""

    def __init__(self, d, prof):
        self.d, self.P = d, prof
        r, w = radial_rule()
        self.r, self.wr = r, w * r ** (d - 1)
        self.phi, self.dphi, self.ddphi = prof.eval(r)
        self.n, self.wn = angular_rule(d)
        self.Om = omega(d)
        n = self.n
        self.ang = {"n": n, "nn": n[:, :, None] * n[:, None, :]}
        self.ang["I-nn"] = np.eye(d)[None, :, :] - self.ang["nn"]
        r2 = 1 + self.r ** 2 / 2
        self.h = {"H": np.exp(-self.r ** 2 / 6) * (1 + self.r ** 2 / 3), "HT": 1 / (r2 * r2 * r2)}
        self.memo = {}

    def scalar(self, name):
        r, phi, dphi = self.r, self.phi, self.dphi
        if name == "Phi":
            return phi
        if name.startswith("Phi") and name[3:].isdigit():
            return phi ** int(name[3:])
        if name == "x2":
            return r ** 2
        if name == "xdPhi":
            return r * dphi
        if name == "gradPhi2":
            return dphi ** 2
        if name == "LapPhi":
            return self.ddphi + (self.d - 1) * dphi / r
        if name.startswith("M:"):
            a, b, c = (int(x) for x in name[2:].split(":"))
            return phi ** a * r ** b * dphi ** c
        raise KeyError(name)

    def indexed(self, name):
        """[(radial part, angular tensor)]: d_i d_j Phi = Phi'' n n + (Phi'/r)(delta - n n)"""
        r, phi, dphi = self.r, self.phi, self.dphi
        return {"dPhi": [(dphi, "n")], "xPhi": [(r * phi, "n")], "xxdPhi": [(r * dphi, "nn")],
                "ddPhi": [(self.ddphi, "nn"), (dphi / r, "I-nn")]}[name]

    def M(self, a, b, c, extra=None):
        """int d^dx Phi^a r^b Phi'^c (times extra(r)) and the integral of its absolute value"""
        if extra is None and (a, b, c) in self.memo:
            return self.memo[(a, b, c)]
        f = self.phi ** a * self.r ** b * self.dphi ** c
        if extra is not None:
            f = f * extra
        v = self.Om * float(np.sum(self.wr * f)), self.Om * float(np.sum(self.wr * np.abs(f)))
        if extra is None:
            self.memo[(a, b, c)] = v
        return v

    def symval(self, s):
        if ("sym", s) not in self.memo:
            m = re.match(r"^I(\d+)$", s)
            mm = re.match(r"^M_(-?\d+)_(-?\d+)_(-?\d+)$", s)
            if m:
                v = self.M(int(m.group(1)), 0, 0)[0]
            elif s == "J1":
                v = self.M(1, 2, 0)[0]
            elif s == "H3":
                v = self.M(3, 2, 0)[0]
            elif mm:
                v = self.M(*(int(x) for x in mm.groups()))[0]
            elif s == "A":
                v = self.action()
            else:
                raise KeyError("unknown symbol %s" % s)
            self.memo[("sym", s)] = v
        return self.memo[("sym", s)]

    def action(self):
        return self.Om * float(np.sum(self.wr * (0.5 * self.dphi ** 2 + 0.5 * self.phi ** 2 - 0.25 * self.phi ** 4)))

    def poly(self, p):
        """a Poly in the basis symbols (and d): its value, and the sum of the absolute values of its terms"""
        tot, ab = 0.0, 0.0
        for mono, c in p.t.items():
            x = float(c)
            for s, e in mono:
                x *= (float(self.d) if s == "d" else self.symval(s)) ** e
            tot += x
            ab += abs(x)
        return tot, ab

    def point(self, fs, out_labels, loops=()):
        """int d^dx prod(fs) prod(loops), a tensor in out_labels (the other labels summed at the point), by the product
        rule summed in factorised form; and the same with absolute values"""
        key = (tuple(fs), tuple(out_labels), tuple(sorted(loops)))
        if key in self.memo:
            return self.memo[key]
        letters = {}

        def L(l):
            if l not in letters:
                letters[l] = "abcdefghijklmnopqrstuvwxyz"[len(letters)]
            return letters[l]
        for l in out_labels:
            L(l)
        rad0 = np.ones_like(self.r)
        ind = []
        for f in fs:
            if f[0] in INDEXED:
                ind.append(f)
            else:
                rad0 = rad0 * self.scalar(f[0])
        for t in loops:
            rad0 = rad0 * self.h[t]
        shape = (self.d,) * len(out_labels)
        val, ab = np.zeros(shape), np.zeros(shape)
        for combo in itertools.product(*[self.indexed(f[0]) for f in ind]):
            rad = rad0.copy()
            ops, subs = [self.wn], ["Z"]
            for f, (rf, an) in zip(ind, combo):
                rad = rad * rf
                ops.append(self.ang[an])
                subs.append("Z" + "".join(L(l) for l in f[1:]))
            expr = ",".join(subs) + "->" + "".join(L(l) for l in out_labels)
            val = val + float(np.sum(self.wr * rad)) * np.einsum(expr, *ops)
            ab = ab + float(np.sum(self.wr * np.abs(rad))) * np.einsum(expr, *[np.abs(o) for o in ops])
        self.memo[key] = (val, ab)
        return val, ab

    def at(self, name, x):
        """a factor at the point x, as its Cartesian tensor"""
        rr = float(np.sqrt(x @ x))
        n = x / rr
        phi, dphi, ddphi = (float(v[0]) for v in self.P.eval(np.array([rr])))
        nn = np.outer(n, n)
        vals = {"dPhi": dphi * n, "xPhi": rr * phi * n, "xxdPhi": rr * dphi * nn,
                "ddPhi": ddphi * nn + dphi / rr * (np.eye(self.d) - nn), "x2": rr ** 2, "xdPhi": rr * dphi,
                "gradPhi2": dphi ** 2, "LapPhi": ddphi + (self.d - 1) * dphi / rr, "Phi": phi}
        if name in vals:
            return vals[name]
        if name.startswith("Phi") and name[3:].isdigit():
            return phi ** int(name[3:])
        raise KeyError(name)


def contract(items):
    """the full contraction of [(array, labels)], every label twice"""
    letters, subs, ops, scal = {}, [], [], 1.0
    for arr, labs in items:
        if not labs:
            scal *= float(arr)
            continue
        s = ""
        for l in labs:
            if l not in letters:
                letters[l] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"[len(letters)]
            s += letters[l]
        subs.append(s)
        ops.append(np.asarray(arr, dtype=float))
    if not ops:
        return scal
    return scal * float(np.einsum(",".join(subs) + "->", *ops, optimize=True))


# ------------------------------------------------------------------------------------------------------ the tests
class Tests:
    def __init__(self, RG, RD, Poly, profiles):
        self.RG, self.RD, self.Poly = RG, RD, Poly
        self.grids = {d: Grid(d, profiles[d]) for d in (2, 3)}
        self.res = {}                       # (test, d) -> [cases, largest error, worst case, cases above TOL]
        self.cm_args = set()
        orig = RG.close_M

        def rec(a, b, c):                   # the arguments met by close_M, recursion included
            self.cm_args.add((a, b, c))
            return orig(a, b, c)
        RG.close_M = rec

    def note(self, test, d, err, desc):
        e = self.res.setdefault((test, d), [0, 0.0, "", 0])
        e[0] += 1
        if not err <= TOL:
            e[3] += 1
        if not err <= e[1]:
            e[1], e[2] = err, desc

    def test_A(self, fs, free, tag):
        for d, g in self.grids.items():
            self.RG.DIM[0] = d
            fr = sorted(free)
            out = self.RG.point_tensor([tuple(f) for f in fs], set(free))
            lhs, ab = g.point(tuple(tuple(f) for f in fs), fr)
            rhs = np.zeros((d,) * len(fr))
            for c, m, dl in out:
                if fr:
                    lt = {l: "abcdefghijklmnopqrstuvwxyz"[k] for k, l in enumerate(fr)}
                    t = np.einsum(",".join(lt[a] + lt[b] for a, b in dl) + "->" + "".join(lt[l] for l in fr),
                                  *[np.eye(d)] * len(dl))
                else:
                    t = 1.0
                rhs = rhs + float(c) * g.M(*m)[0] * t
            err = float(np.max(np.abs(lhs - rhs))) / max(float(np.max(ab)), 1e-300)
            self.note("A", d, err, "%s %s free %s" % (tag, [list(f) for f in fs], fr))

    def test_B(self, pts, edges, tag, rng, r2=()):
        pts = [[tuple(f) for f in fs] for fs in pts]
        edges = [tuple(e) for e in edges]
        r2 = [tuple(x) for x in r2]
        n = len(pts)
        multi = set()
        for i, j, t in edges:
            if i != j:
                multi.update((i, j))
        for i, j in r2:
            multi.update((i, j))
        one = [p for p in range(n) if p not in multi]
        keep = [p for p in range(n) if p in multi]
        owner = {}
        for p in range(n):
            for f in pts[p]:
                if f[0] in INDEXED:
                    for l in f[1:]:
                        owner.setdefault(l, []).append(p)
        for d, g in self.grids.items():
            self.RG.DIM[0] = d
            xs = {}
            for q in keep:
                v = rng.normal(size=d)
                xs[q] = v / np.sqrt(v @ v) * rng.uniform(0.4, 2.5)
            items, items_abs = [], []
            for p in one:
                free = sorted(set(l for f in pts[p] if f[0] in INDEXED for l in f[1:]
                                  if any(q != p for q in owner[l])))
                T, Ta = g.point(tuple(pts[p]), free, [t for i, j, t in edges if i == p and j == p])
                items.append((T, free))
                items_abs.append((Ta, free))
            for q in keep:
                for f in pts[q]:
                    a = g.at(f[0], xs[q])
                    items.append((a, list(f[1:])))
                    items_abs.append((np.abs(a), list(f[1:])))
            lhs, scale = contract(items), contract(items_abs)
            outs = self.RG.onept_normal([list(fs) for fs in pts], list(edges), list(r2), self.Poly(1))
            rhs, rabs, k = 0.0, 0.0, len(keep)
            ein = sorted((keep.index(i), keep.index(j), t) for i, j, t in edges if i in multi)
            rin = sorted((keep.index(i), keep.index(j)) for i, j in r2)
            cache_multi, cache_M, bad = {}, {}, ""
            for npts, nedges, nr, cc in outs:
                if sorted((i, j, t) for i, j, t in nedges if i < k) != ein:
                    bad = "the lines among the multi-point points changed"
                if sorted(tuple(x) for x in nr) != rin:
                    bad = "the (x - y)^2 weights changed"
                cv = g.poly(cc)[0]
                km = repr(npts[:k])
                if km not in cache_multi:
                    cache_multi[km] = contract([(g.at(f[0], xs[q]), list(f[1:])) for idx, q in enumerate(keep)
                                                for f in npts[idx]])
                mv = cache_multi[km]
                for idx in range(k, len(npts)):
                    (f,) = npts[idx]
                    lo = tuple(sorted(t for i, j, t in nedges if i == idx))
                    if not f[0].startswith("M:") or not lo or any(j != idx for i, j, t in nedges if i == idx):
                        bad = "a point appended by onept_normal is not an M:a:b:c point with self-loops"
                        continue
                    if (f[0], lo) not in cache_M:
                        a_, b_, c_ = (int(x) for x in f[0][2:].split(":"))
                        ex = np.ones_like(g.r)
                        for t in lo:
                            ex = ex * g.h[t]
                        cache_M[(f[0], lo)] = g.M(a_, b_, c_, ex)[0]
                    mv *= cache_M[(f[0], lo)]
                rhs += cv * mv
                rabs += abs(cv * mv)
            err = float("inf") if bad else abs(lhs - rhs) / max(scale, rabs, 1e-300)
            self.note("B", d, err, "%s%s %s %s %s" % (bad + ": " if bad else "", tag, [[list(f) for f in fs]
                                                                                     for fs in pts], edges, r2))

    def test_C(self, a, b, c, tag):
        for d, g in self.grids.items():
            self.RG.DIM[0] = d
            p = self.RG.close_M(a, b, c)
            rhs, rab = g.poly(p)
            lhs, lab = g.M(a, b, c)
            self.note("C", d, abs(lhs - rhs) / max(lab, rab, 1e-300), "%s close_M(%d,%d,%d) = %s" % (tag, a, b, c, p))

    def test_D(self, fs, tag):
        for d, g in self.grids.items():
            self.RG.DIM[0] = d
            v = self.RD.one_point_value([tuple(f) for f in fs])
            if v is None:
                self.note("D", d, float("inf"), "%s %s: no closed form" % (tag, fs))
                continue
            rhs, rab = g.poly(v.subs({"d": d}))
            lhs, lab = g.point(tuple(tuple(f) for f in fs), [])
            self.note("D", d, abs(float(lhs) - rhs) / max(float(lab), rab, 1e-300), "%s %s = %s" % (tag, fs, v))

    def test_E(self):
        for d, g in self.grids.items():
            self.RG.DIM[0] = d
            for s, abc in (("I4", (4, 0, 0)), ("I2", (2, 0, 0)), ("I3", (3, 0, 0)), ("H3", (3, 2, 0))):
                rhs, rab = g.poly(self.RG.background_identities(self.Poly.sym(s)))
                lhs, lab = g.M(*abc)
                self.note("E", d, abs(lhs - rhs) / max(lab, rab), s)


# ------------------------------------------------------------------------------------------------------ the inputs
def synthetic_point(rng, nind):
    """a random one-point pattern: nind indexed factors, 0-2 scalar ones, slots paired inside or left free"""
    names = ["dPhi", "xPhi", "xxdPhi", "ddPhi"]
    fs, slots = [], []
    for k in range(nind):
        nm = names[rng.randint(0, 3)]
        fs.append(nm)
        slots += [(k, s) for s in range(INDEXED[nm])]
    rng.shuffle(slots)
    nint = rng.randint(0, len(slots) // 2)
    lab, free, c = {}, [], 0
    for t in range(nint):
        lab[slots[2 * t]] = lab[slots[2 * t + 1]] = "u%d" % c
        c += 1
    for s in slots[2 * nint:]:
        lab[s] = "f%d" % c
        free.append("f%d" % c)
        c += 1
    out = [tuple([nm] + [lab[(k, s)] for s in range(INDEXED[nm])]) for k, nm in enumerate(fs)]
    sc = ["Phi", "Phi2", "Phi3", "x2", "xdPhi", "gradPhi2", "LapPhi", "M:1:-1:1", "M:2:1:0"]
    for _ in range(rng.randint(0, 2)):
        out.append((sc[rng.randint(0, len(sc) - 1)],))
    if not any(f[0] in ("Phi", "Phi2", "Phi3", "LapPhi", "M:2:1:0") for f in out):
        out.append(("Phi2",))
    return out, free


def synthetic_term(rng):
    """a random term: 1-3 one-point points, 1-3 multi-point points (L lines or (x - y)^2 weights), random labels"""
    names = ["dPhi", "xPhi", "xxdPhi", "ddPhi"]
    n1, nm = rng.randint(1, 3), rng.randint(1, 3)
    pts = [[] for _ in range(n1 + nm)]
    slots = []
    for p in range(n1 + nm):
        for _ in range(rng.randint(0 if p >= n1 else 1, 3 if p < n1 else 2)):
            nmf = names[rng.randint(0, 3)]
            pts[p].append(nmf)
            slots += [(p, len(pts[p]) - 1, s) for s in range(INDEXED[nmf])]
    if len(slots) % 2:
        pts[n1 + nm - 1].append("dPhi")
        slots.append((n1 + nm - 1, len(pts[n1 + nm - 1]) - 1, 0))
    rng.shuffle(slots)
    lab = {}
    for t in range(len(slots) // 2):
        lab[slots[2 * t]] = lab[slots[2 * t + 1]] = "l%d" % t
    out = []
    for p in range(n1 + nm):
        fs = [tuple([nmf] + [lab[(p, k, s)] for s in range(INDEXED[nmf])]) for k, nmf in enumerate(pts[p])]
        if p < n1:
            fs.append(("Phi%d" % rng.randint(2, 4),))
        out.append(fs)
    edges, r2 = [], []
    mk = list(range(n1, n1 + nm))
    if nm == 1:
        out.append([])
        mk.append(len(out) - 1)
    for a, b in zip(mk, mk[1:]):
        if rng.randint(0, 3) == 0:
            r2.append((a, b))
        else:
            edges.append((a, b, "L"))
    for p in range(n1):
        for _ in range(rng.randint(0, 2)):
            edges.append((p, p, ["H", "HT"][rng.randint(0, 1)]))
    return out, edges, r2


def one_points(pts, edges):
    """the one-point points of a skeleton as (factors, free labels), and the term's external labels"""
    multi = set()
    for i, j, t in edges:
        if i != j:
            multi.update((i, j))
    owner = {}
    for p in range(len(pts)):
        for f in pts[p]:
            if f[0] in INDEXED:
                for l in f[1:]:
                    owner.setdefault(l, []).append(p)
    out = []
    for p in range(len(pts)):
        if p not in multi:
            free = sorted(set(l for f in pts[p] if f[0] in INDEXED for l in f[1:] if any(q != p for q in owner[l])))
            out.append(([tuple(f) for f in pts[p]], free))
    ext = [l for l, o in owner.items() if any(q in multi for q in o) and any(q not in multi for q in o)]
    return out, ext, multi, owner


def features(pts, edges):
    """the features of a skeleton that the selection and the alterations care about"""
    ops, ext, multi, owner = one_points(pts, edges)
    tags = set()
    for p in range(len(pts)):
        if p in multi:
            continue
        rank = sum(INDEXED[f[0]] for f in pts[p] if f[0] in INDEXED)
        free = set(l for f in pts[p] if f[0] in INDEXED for l in f[1:] if any(q != p for q in owner[l]))
        if rank >= 4:
            tags.add("rank4")
        if rank >= 6:
            tags.add("rank6")
        if len(free) % 2:
            tags.add("odd")
        if any(f[0].startswith("M:") for f in pts[p]):
            tags.add("M")
        if any(f[0] == "ddPhi" for f in pts[p]):
            tags.add("ddPhi")
        if any(f[0] == "xxdPhi" for f in pts[p]):
            tags.add("xxdPhi")
        loops = any(i == p and j == p for i, j, t in edges)
        tags.add("loops" if loops else "noloops")
        two = [f for f in pts[p] if f[0] in INDEXED and INDEXED[f[0]] == 2]
        inner = [l for f in two for l in f[1:] if owner[l] == [p, p]]
        if inner:
            tags.add("within")
    if len(ext) >= 4:
        tags.add("chains2")
    if any(len(o) == 2 and o[0] != o[1] and o[0] not in multi and o[1] not in multi for o in owner.values()):
        tags.add("across")
    if len(ops) >= 4:
        tags.add("many")
    return tags


RARE = ("rank6", "chains2", "M", "odd")
STRIDE = 10
MUTATION_TAGS = ("rank4", "rank6", "chains2", "M", "odd", "within", "across", "loops", "noloops", "ddPhi", "xxdPhi")

# the alterations: (name, file, text replaced (exactly once), replacement, what is wrong)
MUTATIONS = [
    ("pairing-norm", "regroup3.py", "den *= d + 2 * k", "den *= d + k",
     "the pairing sum normalised by d(d+1)...(d+m-1)"),
    ("drop-pairing", "regroup3.py", "for p in _pairings(list(nx))]",
     "for p in (lambda ps: ps[:-1] if len(ps) > 1 else ps)(list(_pairings(list(nx))))]",
     "the last pairing dropped at rank >= 4"),
    ("closeM-d", "regroup3.py", "k = b - (c - 2) * (d - 1)", "k = b - (c - 2) * d", "close_M's d - 1 made d"),
    ("ddPhi-d", "regroup3.py", "(Fr(-d), (0, -1, 1), [], [i, j])", "(Fr(-(d - 1)), (0, -1, 1), [], [i, j])",
     "d_i d_j Phi with -(d-1) Phi'/r x x"),
    ("cycle-across", "regroup3.py", "            if not ext:\n                c *= d\n",
     "            if not ext:\n                c *= d - 1\n", "a delta cycle across components worth d - 1"),
    ("cycle-within", "regroup3.py", "        fac *= d\n    return fac, nd, nx",
     "        fac *= d - 1\n    return fac, nd, nx", "a delta cycle inside a point worth d - 1"),
    ("wrong-rename", "regroup3.py", "ren_l[ext[1]] = ext[0]", "ren_l[ext[1]] = sorted(external)[0]",
     "a delta chain renamed to the term's first external label"),
    ("closeM-sign", "regroup3.py", "(close_M(a + 2, b, c - 2) - close_M(a + 4, b, c - 2))",
     "(close_M(a + 2, b, c - 2) + close_M(a + 4, b, c - 2))", "close_M with the sign of Phi^3 reversed"),
    ("opv-d2", "reduce.py", 'Poly.sym("d") * Poly.sym("J1") * (-1) - Poly.sym("J1") * 2',
     'Poly.sym("d") * Poly.sym("J1") * (-1) - Poly.sym("J1") * 1', "int x^2 x.grad Phi = -(d+1) J1"),
    ("xxdPhi-slot", "regroup3.py", "return [(Fr(1), (0, 1, 1), [], [labs[0], labs[1]])]",
     "return [(Fr(1), (0, 1, 1), [(labs[0], labs[1])], [])]", "x_i d_j Phi as r Phi' delta_ij"),
]
D_FORMS = [[("ddPhi", "i", "j"), ("xxdPhi", "i", "j")], [("ddPhi", "i", "j"), ("xxdPhi", "j", "i")],
           [("LapPhi",), ("Phi",)], [("LapPhi",), ("Phi2",), ("xdPhi",)], [("LapPhi",), ("x2",)],
           [("x2",), ("xdPhi",)], [("xdPhi",)], [("gradPhi2",)], [("gradPhi2",), ("Phi",)], [("gradPhi2",), ("Phi3",)],
           [("Phi",)], [("Phi5",)], [("Phi",), ("xdPhi",)], [("Phi4",), ("xdPhi",)], [("Phi",), ("x2",)],
           [("Phi3",), ("x2",)]]
C_GRID = sorted((a, b, c) for c in range(0, 7) for b in range(-c, 7) for a in range(0, 9) if a + c >= 1)


def run_tests(T, inp, log=None):
    """tests E, B (with A on the one-point points met), the synthetic inputs, C, D on the input dictionary"""
    T.test_E()
    pointsA = {}
    for i, (pts, edges, tag) in enumerate(inp["skeletons"]):
        T.test_B(pts, edges, tag, np.random.RandomState(i + 7))
        for fs, free in one_points(pts, edges)[0]:
            labs = {}
            sig = repr(sorted(tuple([f[0]] + [labs.setdefault(l, ("F" if l in free else "i") + str(len(labs)))
                                             for l in f[1:]]) for f in sorted(fs, key=lambda x: (x[0], x[1:]))))
            pointsA.setdefault(sig, (fs, free, tag))
        if log and (i + 1) % 1000 == 0:
            log("  test B: %d of %d skeletons" % (i + 1, len(inp["skeletons"])))
    for fs, free, tag in pointsA.values():
        T.test_A(fs, free, tag)
    rng = random.Random(20261123)
    nprng = np.random.RandomState(20261123)
    for k in range(inp["synthetic"]):
        fs, free = synthetic_point(rng, 1 + k % 5)
        T.test_A(fs, free, "synthetic %d" % k)
    for k in range(inp["synthetic"]):
        pts, edges, r2 = synthetic_term(rng)
        T.test_B(pts, edges, "synthetic %d" % k, nprng, r2)
    T.test_B([[("dPhi", "a"), ("Phi",)], [("dPhi", "a"), ("ddPhi", "b", "c")], [("xxdPhi", "b", "c")]],
             [(0, 1, "L"), (1, 2, "LT")], "no one-point component", nprng)
    T.test_B([[("xPhi", "a"), ("Phi2",)], [("dPhi", "a")]], [(0, 0, "H")], "no one-point component, r2", nprng,
             [(0, 1)])
    met = set(T.cm_args)
    for a, b, c in sorted(met | set(C_GRID)):
        T.test_C(a, b, c, "met in B" if (a, b, c) in met else "grid")
    for fs in inp["opv"] + D_FORMS:
        T.test_D(fs, "form")
    return len(pointsA), len(met)


# ------------------------------------------------------------------------------------------------- the alterations
def mutant(mdir, path):
    """a child process: the tests on the inputs of PATH with the altered module of MDIR; one result line"""
    sys.path.insert(0, C.HIGHER)
    sys.path.insert(0, mdir)
    import reduce as RD
    import regroup3 as RG
    from poly import Poly
    inp = json.load(open(path))
    prof = {int(d): Profile(int(d), v["p0"], v["C"]) for d, v in inp["profiles"].items()}
    T = Tests(RG, RD, Poly, prof)
    run_tests(T, inp)
    print("L35-MUTANT " + json.dumps({"%s:%d" % k: [v[0], v[1], v[3]] for k, v in T.res.items()}))


def alterations(inp, tmp):
    """each altered copy run on inp; [(name, what, flagged, the tests that flag it and their largest errors)]"""
    path = os.path.join(tmp, "inputs.json")
    with open(path, "w") as fh:
        json.dump(inp, fh)
    out = []
    for name, fn, old, new, what in MUTATIONS:
        t1 = time.time()
        src = open(os.path.join(C.HIGHER, fn)).read()
        if src.count(old) != 1:
            out.append((name, what, False, "the text to alter is found %d times" % src.count(old)))
            continue
        md = os.path.join(tmp, name)
        os.makedirs(md)
        with open(os.path.join(md, fn), "w") as fh:
            fh.write(src.replace(old, new))
        r = subprocess.run([sys.executable, "-I", "-B", os.path.abspath(__file__), "--mutant", md, path],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=C.ENV)
        line = [x for x in r.stdout.splitlines() if x.startswith("L35-MUTANT ")]
        if r.returncode or not line:
            out.append((name, what, False, "the run failed: %s" % r.stderr[-500:]))
            continue
        res = json.loads(line[0][len("L35-MUTANT "):])
        hit = sorted((k, v) for k, v in res.items() if v[2] > 0)
        how = "; ".join("%s %d/%d (%.1e)" % (k.replace(":", " d="), v[2], v[0], v[1]) for k, v in hit)
        out.append((name, what, bool(hit), "%s; %.0f s" % (how or "nothing above %.0e" % TOL, time.time() - t1)))
        shutil.rmtree(md)
    return out


# ------------------------------------------------------------------------------------------------------------ main
def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--mutant":
        if need():
            sys.exit("L35 --mutant: %s" % need())
        mutant(sys.argv[2], sys.argv[3])
        return
    err = need()
    if err:
        C.verdict("L35", True, "%s; nothing ran" % err, skip="numpy and scipy")
    t0 = time.time()
    G3 = C.load("gen3", os.path.join(C.HIGHER, "gen3.py"))
    RD = C.load("reduce", os.path.join(C.HIGHER, "reduce.py"))
    RG = C.load("regroup3", os.path.join(C.HIGHER, "regroup3.py"))
    Poly = sys.modules["poly"].Poly
    SK = C.load("regroup_skeletons", TOOL)
    ok = True
    # the inputs: the skeletons of t^3 (the replay of the production list, cached) and of t^4 (stored)
    red = os.path.join(C.higher_terms("delta"), "terms3-red.json")

    def replay():
        cen = SK.Census()
        cen.run(red)
        return json.dumps(cen.result([{"name": "terms3-red.json", "sha256": C.sha256(red), "terms": cen.terms}]))
    srcs = [red, TOOL] + [os.path.join(C.HIGHER, f) for f in ("regroup3.py", "reduce.py", "gen3.py", "gen.py",
                                                               "poly.py")]
    t3 = json.loads(C.cached("L35-skeletons-t3", srcs, replay))
    t4 = SK.load(T4)
    RG.DIM[0] = 3
    n3, n4 = len(t3["skeletons"]), len(t4["skeletons"])
    good = n3 == N_T3 and n4 == N_T4
    ok = ok and good
    print("inputs: %d skeletons of orders t to t^3 (the replay of %s, %d terms; expected %d), %d of relative order t^4 "
          "(%s, from %d terms; expected %d)" % (n3, C.rel(red), t3["terms"], N_T3, n4, C.rel(T4), t4["terms"], N_T4))
    seen, skel, t4sel = set(), [], 0
    for e in t3["skeletons"]:
        seen.add(e["key"])
        skel.append((e["pts"], e["edges"], "t3 " + e["first"]))
    nrest = 0
    for e in t4["skeletons"]:
        if e["key"] in seen:
            continue
        seen.add(e["key"])
        rare = bool(features(e["pts"], e["edges"]) & set(RARE))
        if FULL or rare or nrest % STRIDE == 0:
            skel.append((e["pts"], e["edges"], "t4 " + e["first"]))
            t4sel += 1
        if not rare:
            nrest += 1
    opv = {repr(f): f for f in t3["one_point_value"] + t4["one_point_value"]}
    print("  tested: all those of t^3; of t^4 not among them, %d (%s); %.0f s" % (
        t4sel, "all: REBAR_L35_FULL=1" if FULL else "those with a point of rank 6 or more, two renamed chains, an "
        "M:a:b:c point or an odd number of free labels at a point, and every %dth of the others" % STRIDE,
        time.time() - t0))
    # (0) the profiles
    prof = {}
    for d in (2, 3):
        prof[d] = Profile(d, {2: 2.2062, 3: 4.3374}[d])
        g = Grid(d, prof[d])
        I = {k: g.M(k, 0, 0)[0] for k in (1, 2, 3, 4)}
        Gr, J1, H3, A = g.M(0, 0, 2)[0], g.M(1, 2, 0)[0], g.M(3, 2, 0)[0], g.action()
        ids = {"I3 = I1": I[3] / I[1] - 1, "(grad Phi)^2 = I4 - I2": Gr / (I[4] - I[2]) - 1,
               "I2 = (4-d) A": I[2] / ((4 - d) * A) - 1, "I4 = 4A": I[4] / (4 * A) - 1,
               "H3 = J1 - 2d I1": (H3 - (J1 - 2 * d * I[1])) / J1}
        good = prof[d].match < 1e-13 and all(abs(v) < 1e-11 for v in ids.values())
        ok = ok and good
        print("(0) d = %d: Phi(0) = %.15f, the action %.13f, matching residual %.0e; the identities, relative: %s: %s"
              % (d, prof[d].p0, A, prof[d].match, ", ".join("%s %.0e" % kv_ for kv_ in ids.items()),
                 "PASS" if good else "FAIL"))
    # (a)-(e)
    T = Tests(RG, RD, Poly, prof)
    inp = {"skeletons": skel, "synthetic": 300, "opv": list(opv.values())}
    nA, nmet = run_tests(T, inp, log=lambda s: (print(s), sys.stdout.flush()))
    best = {}
    for (t, d), (n, mx, worst, nf) in sorted(T.res.items()):
        ok = ok and nf == 0
        best[t] = max(best.get(t, 0.0), mx)
        print("(%s) test %s d = %d: %5d cases, %d above %.0e, largest relative error %.1e  (%s)" % (
            "abcde"["ABCDE".index(t)], t, d, n, nf, TOL, mx, worst[:200]))
    print("  test A on %d distinct one-point patterns of the skeletons and 300 random ones; test C on %d arguments "
          "met in test B and the grid (%d in all); %.0f s" % (nA, nmet, len(set(T.cm_args) | set(C_GRID)),
                                                             time.time() - t0))
    # (f) the alterations, on a subset with every feature they touch
    sub, per = [], {}
    for pts, edges, tag in skel:
        ft = features(pts, edges)
        if any(per.get(x, 0) < 15 for x in ft & set(MUTATION_TAGS)):
            sub.append((pts, edges, tag))
            for x in ft:
                per[x] = per.get(x, 0) + 1
    minp = {"skeletons": sub, "synthetic": 60, "opv": [],
            "profiles": {str(d): {"p0": prof[d].p0, "C": prof[d].C} for d in (2, 3)}}
    with tempfile.TemporaryDirectory(prefix="L35-") as tmp:
        alt = alterations(minp, tmp)
    nflag = sum(1 for x in alt if x[2])
    ok = ok and nflag == len(MUTATIONS)
    print("(f) the alterations, each on a copy in a temporary directory, on %d skeletons (at least 15 with each of "
          "%s), 60 random patterns and terms, tests C, D, E:" % (len(sub), ", ".join(MUTATION_TAGS)))
    for name, what, fl, how in alt:
        print("  %-13s %-11s %s: %s" % (name, "flagged" if fl else "NOT FLAGGED", what, how))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
    rssc = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024
    C.verdict("L35", ok,
              "tests A-E at d = 2 and 3 on %d skeletons (t^3 %d, t^4 %d of %d%s) and 600 random inputs: largest "
              "relative errors A %.1e, B %.1e, C %.1e, D %.1e, E %.1e (tolerance %.0e); %d of %d alterations flagged; "
              "%.0f s, peak %d MB (alterations %d MB)" % (
                  len(skel), n3, t4sel, n4, ", all" if FULL else "", best.get("A", 0), best.get("B", 0),
                  best.get("C", 0), best.get("D", 0), best.get("E", 0), TOL, nflag, len(MUTATIONS), time.time() - t0,
                  rss, rssc))


if __name__ == "__main__":
    main()

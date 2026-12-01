#!/usr/bin/env python3
# fixedpoints.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The fixed points of the U(n) x U(m) and O(n) x O(m) models in fixed dimension, resummed with the method of
# resummation.py (the cubic model) at points of the whole plane of the couplings, with the Borel singularity of each
# family; the share of the resummation parameters at which a fixed point is found; n^+(2, 3) from the pseudo-epsilon
# series of unum.py; the controls (generated/fixedpoints.{json,txt}).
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
"""fixedpoints.py -- the fixed points of the models with two couplings, resummed.

usage: fixedpoints.py run [--generated DIR] [--build DIR] [--json FILE] [--jobs J]   (the report on stdout)
       fixedpoints.py report [--json FILE]                                         (the report of a stored run)
       fixedpoints.py extra [--generated DIR] [--json FILE] [--jobs J]   (the blocks grid25 and apart, made from the
                                       series of a stored run and added to it, every other block as it was; the report)
       fixedpoints.py exponents [--generated DIR] [--json FILE] [--jobs J]   (eta and nu added at every selected
                                       order of a stored run that lacks them, nothing else changed; the report)

Defaults: the sums of DIR = generated/ (<model>-sums.json), the order files of --build build/ (for the statistical
error of n^+ only), --json generated/fixedpoints.json, one process (multiprocessing with J > 1; the output does not
depend on J).  About 410 CPU-minutes (6.8 CPU-hours; with two processes about 3.7 hours beside other jobs); on the
earlier run with O(n) x O(m) to nine loops, 33 of its 380 were for extra and about 50 for eta and nu at every
selected point.

The models (SERIES; Fig. fig:groupsfp): O(n) x O(2), the chiral fixed points for n = 2 .. 8 and those with vbar < 0
for n = 2 .. 7; O(n) x O(3), the fixed points with vbar < 0 for n = 3, 4, 5, 6, 8 (n = 2 is O(3) x O(2), the same
series: control (4)) and the zeros with vbar > 0 of n = 6, 8; U(n) x U(m), U(2) x U(2) on both sides (vbar > 0: the
fixed point of Pelissetto and Vicari 2013), U(4) x U(2), U(6) x U(2), U(8) x U(2), U(3) x U(3) with vbar < 0, U(4) x
U(3), U(6) x U(3), U(8) x U(3).

Series.  rg.series of the sums of a model file at a value of its variable, in the couplings of the model file,
ubar = k u, vbar = kv v (beta_ubar = k beta_u, beta_vbar = kv beta_v), as resummation.bar for the cubic model;
'L loops' means beta to total degree L + 1 and eta, 1/nu, nu to degree L.

Resummation at a point.  A function F(ubar, vbar) is resummed at a point as the value at g = 1 of the series in g of
F(g ubar, g vbar), with the Borel-Leroy transform and conformal mapping of resummation.py (the same d_k, quadrature and
grid), the singularity of the Borel transform at g = -1/A(ubar, vbar).  For a quartic vertex u E_u + v E_v the
instanton along a direction of the field has an action proportional to 1/q, q the effective quartic coupling there;
the extremes q1, q2 over the directions give
    A(ubar, vbar) = C max(q1, q2),      C = 8 pi / A_inst (A_inst the instanton action of series/resum.py),
with q1, q2 linear in the couplings u, v of rg.py (FAMILIES):
    cubic          q1 = u + v, q2 = u + v/N (Carmona, Pelissetto and Vicari 2000, Sec. II C: a(z) = a (R_N + z),
                   a (R_N + z/N), the same function; for ubar > 0 this resummation is that of resummation.py, with
                   the coefficients of the ray multiplied out);
    U(n) x U(m)    q1 = u + v, q2 = u + v/k, k = min(n, m): the eigenvalues of Phi^+ Phi normalised to sum 1 have a sum
                   of squares in [1/k, 1] (Butti, Pelissetto and Vicari 2003, Eqs. (3.12)-(3.14), at n = m = N);
    O(n) x O(m)    q1 = u, q2 = u + v (1/k - 1), k = min(n, m): E_v phi^4 = Tr M^2 - (Tr M)^2 lies in [(1/k - 1)
                   (Tr M)^2, 0], M = phi^T phi (Pelissetto, Rossi and Vicari 2001 at m = 2; Parruccini 2003,
                   Eq. (12), for n >= m).
The series are Borel summable where q1, q2 >= 0 (region B; rho = min(q1, q2)/max(q1, q2) >= 0).  Where the smaller is
negative a singularity lies on the positive axis, at |1/rho| times the distance of the leading one; while it is the
farther one (rho > -1, region L) the leading singularity is still mapped, as Pelissetto, Rossi and Vicari and Pelissetto
and Vicari do; beyond (rho < -1) nothing is resummed (Field.eval raises ValueError).

Fixed points (as resummation.analyse_cubic): on the grid b = 0 .. 12, alpha = -2 .. 10 (steps 1/2), the common zero of
(beta_ubar/ubar, beta_vbar/vbar) at the last three truncations by Newton's method from a start x0 (resummation.Field.fp:
steps of at most 0.1, abandoned beyond 0.6 of x0 in either coupling); the selection of resummation.select (delta +
sigma of both couplings; the region R; the error); the eigenvalues omega1 >= omega2 of the stability matrix, eta and nu
(from 1/nu, the series of nu as a second determination) at every selected point, the error of the fixed point added
as there.  x0: the fixed point selected at the closest lower order; where there is none (at six loops, or for a fixed
point not yet selected), the published six-loop point where there is one (Pelissetto and Vicari 2013; Pelissetto,
Rossi and Vicari 2001: LITERATURE), otherwise the centre of the window of the share (below).  No point is selected
where no 5 x 5
neighbourhood of the grid has all three truncations ("selected": false).  No statistical draws: the errors are those
of the resummation.

The share.  For a fixed point, its window W (a rectangle of the couplings that holds it at every order, SERIES), at
every one of the 169 pairs (b, alpha) with integer b = 0 .. 12 and alpha = -2 .. 10: the Newton method of the fixed
points at the full truncation (degree L + 1), abandoned when it leaves W enlarged by a quarter of its size on each side
(in place of 0.6 from its start), or the domain rho >= -1, or after 25 steps, and converged when a step is below 1e-11
or, after a step, both functions are below 1e-9 (near rho = -1 the resummed functions are noisy at 1e-10, and the
steps stall there on a zero); the pair counts if a zero in W is stable (both eigenvalues of the resummed stability
matrix, at that truncation, with positive real part).  The starts, tried in this order until one gives such a zero,
so that a stable zero in W is not missed for want of a start: (i) x0 of the order (above); (ii) the stable zero found
last at a pair with the same alpha and a smaller b (continuation in the parameters: the columns of alpha are done
independently, b ascending, so that the result does not depend on the number of processes); (iii) the mean of the
stable zeros of the previous order; (iv) the centre of every cell of a K_GRID x K_GRID grid over W (12 x 12) in which
both beta_ubar/ubar and beta_vbar/vbar change sign at the corners, nearest to x0 first (the scan brackets every common
zero whose nullclines cross the sides of its cell: one is missed only if a nullcline enters and leaves a cell through
one side; at the edge of the domain, the corners inside it); (v) when every pair has been tried, the closure: a pair
still without a zero is tried from the stable zeros found at its four neighbouring pairs in the last round, round
after round until one adds none (continuation in b and alpha both ways; each round sees only the zeros of the round
before, so that the result does not depend on the order or the number of processes).  The share is the number of such
pairs over 169; the pairs found by each kind of start are counted; the zeros are grouped by single linkage at a tenth
of the diagonal of W, and where there are several groups each pair outside the largest is tried again from the mean of
the largest ("coexisting": the pairs with a second stable zero there, two fixed points at the same parameters; none:
one fixed point whose position moves with the parameters); their mean is kept, and for the fixed point of
Pelissetto and Vicari (PLANE) the zeros themselves (Fig. fig:groupsfp, panel f).  The selection at an order (above)
starts from x0; where it selects nothing and the share found zeros, it is repeated from their mean ("selected_from":
"lower" or "zeros").  Tests (TESTS, at every order): the count with scans of 18 x 18 and 24 x 24 cells (convergence in
the starts), and with W enlarged by half about its centre, with the groups of its zeros.

n^+(2, 3).  The pseudo-epsilon series of unum.py (generated/unum-pseudoeps.json, c_0 .. c_9) at tau = 1 by the
recipe of Calabrese and Parruccini 2004 (Sec. IV): at order K the mean of the [N/M] Pade approximants with N + M =
K, N >= 1, that have no pole in 0 < tau < 2 (counted by a Sturm sequence); its error the largest deviation from that
mean of the approximants of orders K - 1 and K - 2.  Statistical error: the estimate at K = 9 for every draw of the
sums made as by unum.pseudo (200 draws, seed 2026: the same draws, so that the standard deviations of their c_k are
those of unum-pseudoeps.json), their standard deviation; the total error adds the two in quadrature.

Controls: (1) vbar = 0: U(n) x U(2) at n = 1/2, 3/4, 1 is O(2), O(3), O(4) (O(4n)), O(n) x O(2) at n = 1, 3/2, 2 is
O(2), O(3), O(4) (O(2n)); the zero of beta(ubar, 0) by resummation.analyse_on's procedure against the stored O(N)
points of the cubic run; (2) U(2) x U(2) = O(4) x O(2): the resummed beta functions at mapped points with the same
(b, alpha) obey the linear map of the couplings, and the singularities are equal; (3) the engine against the stored
cubic run: at N = 3, L = 10 the fixed point found at the stored central parameters from the stored point, omega1,
omega2, nu and eta at theirs; (4) O(2) x O(3) = O(3) x O(2): the series of onm3 at n = 2 and of onm at n = 3, in the
couplings of their model files, coefficient by coefficient, and their effective quartic couplings.

Output: one JSON file and a readable report (stdout); the same inputs give the same output, byte for byte.
    series/<key>: model, n, side, published (the key of LITERATURE or null), start, window, orders/<L>: {x0,
    selected, found (pairs of the 25 x 25 grid with all three truncations), ustar, vstar, omega1, omega2, eta, nu
    (records of resummation.record), rho, region, selected_from; share, count, by_start (the pairs found by each kind
    of start), starts_tried (the starts tried by the pairs counted, together), clusters (the sizes of the groups of
    zeros), mean (of the zeros counted, with its rho), zeros ([b, alpha, ubar, vbar] of each pair counted; PLANE
    only), tests (TESTS only: k, the count by scan; window15: the enlarged window, its count and groups)}
    nplus: series, orders/<K>: [estimate, error, approximants], value, err_recipe, err_stat, err, draws
    controls: axis (vbar = 0, with nu at ten loops), u2o4, cubic, o23;  method (grids, C, the literature)
    grid25: pairs (625), series/<key>/<L>: {count, share, clusters, by_start, count169, share169}: the control of the
    grid of the resummation parameters (GRID25 at every order: the share on the 625 pairs of the half-integer grid of
    the selection, by the same rule from the same starts in the same window)
    apart: <key>/<L>: {count, clusters, pairs_in_two}: every order whose zeros fall into separate groups in the window
    (by single linkage at a tenth of its diagonal), the share made again, and the pairs with stable zeros in two groups
    (at each pair with a zero, the Newton method of the share from the mean of every other group); none: the groups
    are one fixed point whose position moves with the parameters, and the share counts one fixed point.  Both blocks
    are made from the series alone (extra), so that "fixedpoints.py extra" adds them to a stored run unchanged.
"""
import json, math, multiprocessing, os, random, sys
from fractions import Fraction

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "series"))
sys.path.insert(0, HERE)
import resum as RS  # noqa: E402
import rg as RG  # noqa: E402
import resummation as GR  # noqa: E402
import unum as UN  # noqa: E402

C8 = 8 * math.pi / RS.AA                 # A per unit of the larger effective quartic coupling, in u, v of rg.py
FAMILIES = {"cubic.json": "cubic", "UnxUm.json": "unum", "OnxOm.json": "onm"}
LITERATURE = {
    # Pelissetto and Vicari, PRD 88 (2013) 105018, arXiv:1309.5446 (LaTeX source): U(2) x U(2), the stable fixed point
    # in the couplings of Butti, Pelissetto and Vicari, six loops, massive zero-momentum scheme (their Eq. (MZMFP)),
    # and five loops, minimal subtraction (Eq. (MSFP)); stability of the potential u_0 + v_0 > 0, u_0 + v_0/2 > 0
    # (their Eq. (stabcond)).  Basile, Pelissetto and Vicari, JHEP 02 (2005) 044, arXiv:hep-th/0412026, Eq. (brr): the
    # MS-bar and MZM expansions of their model Borel summable for u + v >= 0, N u + v >= 0 (semiclassical analysis)
    "PV13": {"mzm": (GR.quoted("-3.4(3)"), GR.quoted("5.3(3)")), "ms": (GR.quoted("-0.55(6)"), GR.quoted("1.22(9)"))},
    # Pelissetto, Rossi and Vicari, PRB 63 (2001) 140414(R), arXiv:cond-mat/0007389: the chiral fixed points of
    # O(n) x O(2), six loops, in their couplings
    "PRV": {2: (GR.quoted("1.9(1)"), GR.quoted("4.10(15)")), 3: (GR.quoted("1.8(1)"), GR.quoted("3.00(15)"))},
    # Calabrese and Parruccini, JHEP 05 (2004) 018, arXiv:hep-ph/0403140, Sec. IV: n^+(2, 3) from their tau^5 series
    "CP04": {"nplus2": GR.quoted("4.52(7)")},
}
# The fixed points: key: (model, n, side, published six-loop point (LITERATURE[a][b]) or None, window (umin, umax,
# vmin, vmax), last loop order).  The window holds the point at every order (the share); where there is no published
# point it is centred on the point at the first order where it appears (to 0.05), and that order starts from its centre
SERIES = {
    # U(n) x U(m)
    "u2u2pv": ("unum2", 2, "vbar > 0", ("PV13", "mzm"), (-6.0, -1.5, 3.5, 8.5), 10),
    "u2u2ch": ("unum2", 2, "vbar < 0", None, (2.4, 4.6, -5.6, -2.2), 10),
    "u4u2": ("unum2", 4, "vbar > 0", None, (-3.4, -0.1, 1.1, 3.4), 10),
    "u6u2": ("unum2", 6, "vbar > 0", None, (-1.3, -0.36, 1.0, 1.64), 10),
    "u8u2": ("unum2", 8, "vbar > 0", None, (-0.9, -0.16, 0.75, 1.19), 10),
    "u3u3": ("unum3", 3, "vbar < 0", None, (3.2, 7.0, -8.5, -3.9), 10),
    "u4u3": ("unum3", 4, "vbar > 0", None, (-4.0, -1.0, 1.9, 5.0), 10),
    "u6u3": ("unum3", 6, "vbar > 0", None, (-4.1, -1.0, 0.7, 4.0), 10),
    "u8u3": ("unum3", 8, "vbar > 0", None, (-1.5, -0.5, 1.3, 1.8), 10),
    # O(n) x O(2): the chiral fixed points, and those with vbar < 0
    "o2o2ch": ("onm", 2, "chiral", ("PRV", 2), (1.3, 2.5, 2.5, 6.5), 10),
    "o3o2ch": ("onm", 3, "chiral", ("PRV", 3), (1.2, 2.2, 2.0, 4.0), 10),
    "o4o2ch": ("onm", 4, "chiral", None, (1.0, 2.1, 1.5, 2.9), 10),
    "o5o2ch": ("onm", 5, "chiral", None, (0.9, 2.0, 1.3, 2.3), 10),
    "o6o2ch": ("onm", 6, "chiral", None, (0.7, 2.0, 1.1, 1.9), 10),
    "o7o2ch": ("onm", 7, "chiral", None, (1.45, 2.05, 0.9, 1.28), 10),
    "o8o2ch": ("onm", 8, "chiral", None, (1.4, 2.24, 0.73, 1.15), 10),
    "o2o2col": ("onm", 2, "vbar < 0", None, (-1.6, 0.2, -4.2, -1.8), 10),
    "o3o2col": ("onm", 3, "vbar < 0", None, (-1.6, 0.5, -4.0, -1.7), 10),
    "o4o2col": ("onm", 4, "vbar < 0", None, (-2.2, 1.0, -4.8, -1.0), 10),
    "o5o2col": ("onm", 5, "vbar < 0", None, (-2.4, 0.9, -4.6, -1.4), 10),
    "o6o2col": ("onm", 6, "vbar < 0", None, (-2.6, 0.8, -4.6, -1.7), 10),
    "o7o2col": ("onm", 7, "vbar < 0", None, (-2.6, -0.3, -4.4, -2.8), 10),
    # O(n) x O(3): vbar < 0 (n = 2 is o3o2col), and the zeros with vbar > 0 of n = 6, 8
    "o3o3col": ("onm3", 3, "vbar < 0", None, (-2.4, 0.9, -4.4, -0.9), 10),
    "o4o3col": ("onm3", 4, "vbar < 0", None, (-2.8, 0.8, -4.0, -1.1), 10),
    "o5o3col": ("onm3", 5, "vbar < 0", None, (-3.0, 0.3, -3.4, -1.6), 10),
    "o6o3col": ("onm3", 6, "vbar < 0", None, (-3.2, -0.3, -3.3, -1.5), 10),
    "o8o3col": ("onm3", 8, "vbar < 0", None, (-3.4, -1.1, -3.0, -1.5), 10),
    "o6o3ch": ("onm3", 6, "vbar > 0", None, (0.4, 3.0, 0.1, 2.7), 10),
    "o8o3ch": ("onm3", 8, "vbar > 0", None, (0.0, 3.0, 0.1, 2.2), 10),
}
PLANE = "u2u2pv"                                     # the series whose zeros are kept (panel f)
K_GRID = 12                                          # the scan of the share for brackets, K_GRID x K_GRID cells
TEST_K = (18, 24)                                    # the finer scans of the test of convergence in the starts
TESTS = ("u2u2pv", "u2u2ch", "o2o2ch", "o3o2ch", "o2o2col", "o6o2ch", "o8o2ch")   # the series of the tests
GRID25 = ("u2u2pv", "o2o2ch", "o8o2ch")   # the control of the grid: the share on the 625 pairs of the half-integer grid
EXPONENTS = ("u6u2", "u8u2", "o7o2ch", "o8o2ch")     # the points whose nu the text quotes (method)


def start_of(key):
    """the start of the first order: the published six-loop point, else the centre of the window"""
    model, n, side, pub, win, lmax = SERIES[key]
    if pub:
        (u, _, _), (v, _, _) = LITERATURE[pub[0]][pub[1]]
        return (u, v)
    return ((win[0] + win[1]) / 2, (win[2] + win[3]) / 2)
LS = (6, 7, 8, 9, 10)
SUB = [(i, j) for i in range(0, len(RS.B_GRID), 2) for j in range(0, len(RS.ALPHA_GRID), 2)]   # the 13 x 13 pairs
NPLUS_DRAWS, NPLUS_SEED = 200, 2026


# ------------------------------------------------------------------------------------------------- models
class Model:
    """a model file at a value of its variable: the series in its couplings, the effective quartic couplings and the
    Borel singularity"""

    def __init__(self, name, x, generated):
        self.name, self.x = name, x
        m = RG.load_model(name)
        env = dict(m["fixed_values"])
        env[m["variable"]] = Fraction(str(x))
        self.k = float(RG.rational(m["normalisation"]["k"], env))
        self.kv = float(m["kv"])
        self.family = FAMILIES[m["group"]]
        kk = float(x) if self.family == "cubic" else min(float(x), float(m["fixed_values"]["m"]))
        self.forms = ((1.0, 0.0), (1.0, 1.0 / kk - 1.0)) if self.family == "onm" else ((1.0, 1.0), (1.0, 1.0 / kk))
        self.sums = os.path.join(generated, name + "-sums.json")

    def series(self):
        poly = RG.poly_inputs(RG.load_sums(self.sums))
        inp = {o: (kd, L, V, {tk: p.at(self.x) for tk, p in s.items()}) for o, (kd, L, V, s) in poly.items()}
        return bar(RG.series(inp), self.k, self.kv)

    def q(self, u, v):
        x, y = u / self.k, v / self.kv
        (a1, b1), (a2, b2) = self.forms
        q1, q2 = a1 * x + b1 * y, a2 * x + b2 * y
        return max(q1, q2), min(q1, q2)

    def A(self, u, v):
        hi, lo = self.q(u, v)
        if hi <= 0 or hi + lo < 0:
            raise ValueError("outside the domain of the leading singularity")
        return C8 * hi

    def rho(self, u, v):
        hi, lo = self.q(u, v)
        return lo / hi

    def region(self, u, v):
        hi, lo = self.q(u, v)
        return "B" if lo >= 0 else ("L" if hi > 0 and hi + lo >= 0 else "X")


def bar(f, k, kv):
    """the series of rg.series (u, v) in the couplings ubar = k u, vbar = kv v: beta_u, beta_v (of ubar, vbar), eta,
    etat (eta_phi2), inu (1/nu = 2 - eta + eta_phi2), nu (resummation.bar with any k, kv)"""
    K = RG.K

    def sc(X, c=1.0, s=0):
        return [[c * X[a][b] * k ** (s - a) * kv ** (-b) for b in range(K + 1 - a)] for a in range(K + 1)]
    inu = RG.add(RG.add(GR.const(2.0), f["eta"], -1.0), f["eta_phi2"])
    return {"beta_u": sc(f["beta_u"], 1.0, 1), "beta_v": sc(f["beta_v"], kv), "eta": sc(f["eta"]),
            "etat": sc(f["eta_phi2"]), "inu": sc(inu), "nu": sc(f["nu"])}


# ------------------------------------------------------------------------------------------------- the engine
def gseries(X, u, v, K):
    """the coefficients of X(g u, g v) in g, to degree K"""
    pu, pv = [1.0], [1.0]
    for _ in range(K):
        pu.append(pu[-1] * u)
        pv.append(pv[-1] * v)
    return [sum(X[i][k - i] * pu[i] * pv[k - i] for i in range(k + 1)) for k in range(K + 1)]


def resum_at(M, X, u, v, b, alpha, K):
    """all the truncations (0 .. K) of X resummed at (u, v)"""
    A = M.A(u, v)
    return GR.resum(gseries(X, u, v, K), A, b, alpha, 1.0)


class Field(GR.Field):
    """the resummed beta functions of a model at L loops at any point of the domain (resummation.Field, with the
    singularity of the model)"""

    def __init__(self, M, f, L):
        self.M, self.N, self.L, self.K = M, None, L, L + 1
        self.BU, self.BV = f["beta_u"], f["beta_v"]

    def eval(self, u, v, b, alpha):
        A = self.M.A(u, v)
        Mo = GR.moments(A, b, alpha, self.K)
        return (GR.truncations(GR.borel(gseries(self.BU, u, v, self.K), A, b, alpha), Mo),
                GR.truncations(GR.borel(gseries(self.BV, u, v, self.K), A, b, alpha), Mo))

    def fp(self, b, alpha, k, x0, tol=1e-11, maxit=50):
        """resummation.Field.fp anywhere in the domain (not only at ubar > 0)"""
        u, v = x0
        h = 1e-7
        for _ in range(maxit):
            try:
                ru, rv = self.eval(u, v, b, alpha)
                f0 = (ru[k] / u, rv[k] / v)
                ru, rv = self.eval(u + h, v, b, alpha)
                fu = (ru[k] / (u + h), rv[k] / v)
                ru, rv = self.eval(u, v + h, b, alpha)
                fv = (ru[k] / u, rv[k] / (v + h))
            except (ValueError, ZeroDivisionError, OverflowError):
                return None
            J = [[(fu[0] - f0[0]) / h, (fv[0] - f0[0]) / h], [(fu[1] - f0[1]) / h, (fv[1] - f0[1]) / h]]
            det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
            if det == 0 or not math.isfinite(det):
                return None
            du = -(J[1][1] * f0[0] - J[0][1] * f0[1]) / det
            dv = -(-J[1][0] * f0[0] + J[0][0] * f0[1]) / det
            s = math.hypot(du, dv)
            if s > 0.1:
                du, dv = 0.1 * du / s, 0.1 * dv / s
            u, v = u + du, v + dv
            if abs(u - x0[0]) > 0.6 or abs(v - x0[1]) > 0.6:
                return None
            if s < tol:
                return (u, v)
        return None

    def zero_in(self, b, alpha, x0, win, tol=1e-11, maxit=25, ftol=1e-9):
        """the zero of (beta_ubar/ubar, beta_vbar/vbar) at the full truncation by the Newton method of fp from x0,
        abandoned when it leaves the window win enlarged by a quarter on each side (in place of 0.6 from x0) or after
        25 steps (50 for fp: one start among several here), or None (the share).  Converged when a step is below tol
        (as fp) or, after a step, when both functions are below ftol: near the edge rho = -1 the resummed functions are
        noisy at 1e-11 to 1e-10, so that the steps stall at 1e-10 to 1e-9 on a zero that Newton reached"""
        u0, u1, v0, v1 = win
        lo = (u0 - (u1 - u0) / 4, v0 - (v1 - v0) / 4)
        hi = (u1 + (u1 - u0) / 4, v1 + (v1 - v0) / 4)
        k, h = self.K, 1e-7
        u, v = x0
        for n in range(maxit):
            try:
                ru, rv = self.eval(u, v, b, alpha)
                f0 = (ru[k] / u, rv[k] / v)
                if n > 0 and abs(f0[0]) < ftol and abs(f0[1]) < ftol:
                    return (u, v)
                ru, rv = self.eval(u + h, v, b, alpha)
                fu = (ru[k] / (u + h), rv[k] / v)
                ru, rv = self.eval(u, v + h, b, alpha)
                fv = (ru[k] / u, rv[k] / (v + h))
            except (ValueError, ZeroDivisionError, OverflowError):
                return None
            J = [[(fu[0] - f0[0]) / h, (fv[0] - f0[0]) / h], [(fu[1] - f0[1]) / h, (fv[1] - f0[1]) / h]]
            det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
            if det == 0 or not math.isfinite(det):
                return None
            du = -(J[1][1] * f0[0] - J[0][1] * f0[1]) / det
            dv = -(-J[1][0] * f0[0] + J[0][0] * f0[1]) / det
            s = math.hypot(du, dv)
            if s > 0.1:
                du, dv = 0.1 * du / s, 0.1 * dv / s
            u, v = u + du, v + dv
            if not (lo[0] <= u <= hi[0] and lo[1] <= v <= hi[1]):
                return None
            if s < tol:
                return (u, v)
        return None


# ------------------------------------------------------------------------------------------------- scans
def _fp_row(task):
    M, f, L, j, x0 = task
    F = Field(M, f, L)
    alpha = RS.ALPHA_GRID[j]
    out = {}
    for i, b in enumerate(RS.B_GRID):
        sol, x = [], x0
        for k in (F.K, F.K - 1, F.K - 2):
            r = F.fp(b, alpha, k, x)
            if r is None:
                break
            sol.append(r)
            x = r
        if len(sol) == 3:
            out[(i, j)] = sol[::-1]
    return out


def _om_row(task):
    M, f, L, j, u, v = task
    F = Field(M, f, L)
    alpha = RS.ALPHA_GRID[j]
    out = {}
    for i, b in enumerate(RS.B_GRID):
        try:
            last = F.omega(u, v, b, alpha)[-3:]
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        if all(math.isfinite(x) for t in last for x in t):
            out[(i, j)] = last
    return out


def _val_row(task):
    X, M, K, j, u, v = task
    alpha = RS.ALPHA_GRID[j]
    out = {}
    for i, b in enumerate(RS.B_GRID):
        try:
            t = resum_at(M, X, u, v, b, alpha, K)
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        last = [(x,) for x in t[-3:]]
        if all(math.isfinite(x[0]) for x in last):
            out[(i, j)] = last
    return out


def brackets(F, b, alpha, win, k, x0):
    """the cells of a k x k grid over the window in which both resummed beta functions (beta_ubar/ubar,
    beta_vbar/vbar at the full truncation) change sign at the corners (a common zero there is bracketed, unless a
    nullcline enters and leaves through one side), their centres sorted by the distance from x0"""
    u0, u1, v0, v1 = win
    us = [u0 + (u1 - u0) * a / k for a in range(k + 1)]
    vs = [v0 + (v1 - v0) * c / k for c in range(k + 1)]
    val = {}
    for a, u in enumerate(us):
        for c, v in enumerate(vs):
            try:
                ru, rv = F.eval(u, v, b, alpha)
                val[(a, c)] = (ru[F.K] / u, rv[F.K] / v)
            except (ValueError, ZeroDivisionError, OverflowError):
                val[(a, c)] = None
            if val[(a, c)] and not all(math.isfinite(x) for x in val[(a, c)]):
                val[(a, c)] = None
    cells = []
    for a in range(k):
        for c in range(k):
            pts = [((us[a + da], vs[c + dc]), val[(a + da, c + dc)]) for da in (0, 1) for dc in (0, 1)]
            pts = [(p, w) for p, w in pts if w is not None]     # at the edge of the domain: the corners inside it
            if len(pts) < 2:
                continue
            if all(min(w[n] for p, w in pts) <= 0 <= max(w[n] for p, w in pts) for n in (0, 1)):
                cells.append((sum(p[0] for p, w in pts) / len(pts), sum(p[1] for p, w in pts) / len(pts)))
    return sorted(cells, key=lambda s: (math.hypot(s[0] - x0[0], s[1] - x0[1]), s))


START_KINDS = ("lower", "continuation", "previous", "bracket", "neighbours")


def _cont_row(task):
    """one column of the closure: each pair (i, j) of the column with its starts (the stable zeros of its neighbouring
    pairs found in the last round), the first that converges to a stable zero in the window"""
    M, f, L, j, todo, win = task
    F = Field(M, f, L)
    alpha = RS.ALPHA_GRID[j]
    u0, u1, v0, v1 = win
    out = {}
    for i, starts in todo:
        b = RS.B_GRID[i]
        for n, s in enumerate(starts):
            z = F.zero_in(b, alpha, s, win)
            if z is None or not (u0 <= z[0] <= u1 and v0 <= z[1] <= v1):
                continue
            try:
                om = F.omega(z[0], z[1], b, alpha)[F.K]
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
            if om[1] > 0:
                out[(i, j)] = (z[0], z[1], 4, n + 1)
                break
    return out


def _share_row(task):
    """one column (alpha) of the 13 x 13 pairs, b ascending: at each pair the starts in order (the point of the closest
    lower order; the stable zero found last in this column, b below; the mean of the stable zeros of the previous
    order; the centre of every cell of a k x k grid over the window that brackets a common zero, nearest first), the
    first that converges to a stable zero in the window ends the pair"""
    M, f, L, j, x0, prev, win, k, step = task
    F = Field(M, f, L)
    alpha = RS.ALPHA_GRID[j]
    u0, u1, v0, v1 = win
    out, last = {}, None
    for i in range(0, len(RS.B_GRID), step):
        b = RS.B_GRID[i]
        tried = []
        for kind, starts in ((0, [x0]), (1, [last] if last else []), (2, [prev] if prev else []),
                             (3, None)):
            if starts is None:                  # the scan only where the cheaper starts failed
                starts = brackets(F, b, alpha, win, k, x0)
            for s in starts:
                if any(abs(s[0] - t[0]) < 1e-12 and abs(s[1] - t[1]) < 1e-12 for t in tried):
                    continue
                tried.append(s)
                z = F.zero_in(b, alpha, s, win)
                if z is None or not (u0 <= z[0] <= u1 and v0 <= z[1] <= v1):
                    continue
                try:
                    om = F.omega(z[0], z[1], b, alpha)[F.K]
                except (ValueError, ZeroDivisionError, OverflowError):
                    continue
                if om[1] > 0:
                    out[(i, j)] = (z[0], z[1], kind, len(tried))
                    last = z
                    break
            if (i, j) in out:
                break
    return out


def scan(row, args, js=None):
    grid = {}
    for r in GR.pmap(row, [args[:3] + (j,) + args[3:] for j in (js or range(len(RS.ALPHA_GRID)))]):
        grid.update(r)
    return grid


# ------------------------------------------------------------------------------------------------- analyses
def at_point(X, M, K, u, v, pts):
    """resummation.at_point at a point of the plane (no slope)"""
    s = GR.select(scan(_val_row, (X, M, K, u, v)))
    b, al = s["b"], s["alpha"]
    dfp = 0.0
    for (uu, vv) in pts:
        try:
            x = resum_at(M, X, uu, vv, b, al, K)[-1]
        except (ValueError, ZeroDivisionError):
            continue
        dfp = max(dfp, abs(x - s["value"][0]))
    return GR.record(s, 0, dfp)


def exponents(f, M, L, u, v, pts):
    """resummation.exponents at a point of the plane"""
    nu = GR.invert(at_point(f["inu"], M, L, u, v, pts))
    nd = at_point(f["nu"], M, L, u, v, pts)
    d = abs(nu["value"] - nd["value"])
    nu["direct"] = nd["value"]
    if d > nu["err"] - nu["dfp"]:
        nu["err"] = d + nu["dfp"]
    return {"eta": at_point(f["eta"], M, L, u, v, pts), "nu": nu}


def rho_err(M, u, du, v, dv, h=1e-6):
    """the error of rho from those of ubar and vbar taken as independent (linear propagation)"""
    gu = (M.rho(u + h, v) - M.rho(u - h, v)) / (2 * h)
    gv = (M.rho(u, v + h) - M.rho(u, v - h)) / (2 * h)
    return math.hypot(gu * du, gv * dv)


def analyse(M, f, L, x0, exps):
    """the fixed point at L loops from x0 (resummation.analyse_cubic), or {"selected": False}"""
    f = GR.cut(f, L)
    grid = scan(_fp_row, (M, f, L, x0))
    try:
        sel = GR.select(grid)
    except (ValueError, StopIteration):
        return {"selected": False, "found": len(grid)}
    u, v = sel["value"]
    pts = GR.fp_set(grid, sel)
    res = {"selected": True, "found": len(grid), "ustar": GR.record(sel, 0), "vstar": GR.record(sel, 1)}
    og = scan(_om_row, (M, f, L, u, v))
    F = Field(M, f, L)
    for c, name in ((0, "omega1"), (1, "omega2")):
        s = GR.select(og, comps=[c])
        dfp = 0.0
        for (uu, vv) in pts:
            try:
                dfp = max(dfp, abs(F.omega(uu, vv, s["b"], s["alpha"])[-1][c] - s["value"][c]))
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
        res[name] = GR.record(s, c, dfp)
    if exps:
        res.update(exponents(f, M, L, u, v, pts))
    res["rho"] = {"value": M.rho(u, v), "err": rho_err(M, u, res["ustar"]["err"], v, res["vstar"]["err"])}
    res["region"] = M.region(u, v)
    return res


def clusters(zeros, win):
    """the stable zeros of an order grouped by single linkage at a tenth of the diagonal of the window: the sizes of the
    groups, largest first (one group: one fixed point in the window)"""
    d = 0.1 * math.hypot(win[1] - win[0], win[3] - win[2])
    pts = [(z[2], z[3]) for z in zeros]
    label = list(range(len(pts)))

    def root(a):
        while label[a] != a:
            label[a] = label[label[a]]
            a = label[a]
        return a
    for a in range(len(pts)):
        for c in range(a):
            if math.hypot(pts[a][0] - pts[c][0], pts[a][1] - pts[c][1]) < d:
                label[root(a)] = root(c)
    sizes = {}
    for a in range(len(pts)):
        sizes[root(a)] = sizes.get(root(a), 0) + 1
    return sorted(sizes.values(), reverse=True), [root(a) for a in range(len(pts))]


def coexisting(M, f, L, zeros, labels, win):
    """for the zeros outside the largest group: is there, at the same pair (b, alpha), a second stable zero in the
    window, in the largest group (Newton from its mean)?  The number of such pairs: two fixed points at the same
    parameters; none means one fixed point whose position moves with the parameters"""
    big = max(set(labels), key=lambda g: (labels.count(g), -g))
    main = [z for z, g in zip(zeros, labels) if g == big]
    mu = (sum(z[2] for z in main) / len(main), sum(z[3] for z in main) / len(main))
    d = 0.1 * math.hypot(win[1] - win[0], win[3] - win[2])
    F = Field(M, f, L)
    n = 0
    for z, g in zip(zeros, labels):
        if g == big:
            continue
        w = F.zero_in(z[0], z[1], mu, win)
        if w is None or not (win[0] <= w[0] <= win[1] and win[2] <= w[1] <= win[3]):
            continue
        if math.hypot(w[0] - z[2], w[1] - z[3]) < 1e-6 or min(math.hypot(w[0] - y[2], w[1] - y[3]) for y in main) > d:
            continue
        try:
            if F.omega(w[0], w[1], z[0], z[1])[F.K][1] > 0:
                n += 1
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
    return n


def share(M, f, L, x0, win, prev=None, k=None, step=2):
    """the share of the 169 pairs (b, alpha) with a stable zero in the window (the starts of _share_row, the grid k x k,
    K_GRID by default), the zeros, how many pairs each kind of start found, and the groups of the zeros; with step 1
    the same on the 625 pairs of the half-integer grid of the selection (b = 0, 1/2 .. 12, alpha = -2, -3/2 .. 10)"""
    f = GR.cut(f, L)
    k = k or K_GRID
    z = scan(_share_row, (M, f, L, tuple(x0), tuple(prev) if prev else None, tuple(win), k, step),
             js=range(0, len(RS.ALPHA_GRID), step))
    pairs = [(i, j) for i in range(0, len(RS.B_GRID), step) for j in range(0, len(RS.ALPHA_GRID), step)]
    # the closure: a missing pair is tried from the zeros found at its neighbouring pairs in the last round, until a
    # round adds none (continuation in b and alpha both ways; each round sees only the zeros of the round before)
    new, rounds = set(z), 0
    while new:
        todo = {}
        for (i, j) in pairs:
            if (i, j) in z:
                continue
            nb = [(i - step, j), (i + step, j), (i, j - step), (i, j + step)]
            starts = [z[p][:2] for p in nb if p in new]
            if starts:
                todo.setdefault(j, []).append((i, starts))
        if not todo:
            break
        found = {}
        for r in GR.pmap(_cont_row, [(M, f, L, j, todo[j], tuple(win)) for j in sorted(todo)]):
            found.update(r)
        z.update(found)
        new, rounds = set(found), rounds + 1
    zeros = [[RS.B_GRID[i], RS.ALPHA_GRID[j], z[(i, j)][0], z[(i, j)][1]] for (i, j) in sorted(z)]
    by = {kind: sum(1 for w in z.values() if w[2] == n) for n, kind in enumerate(START_KINDS)}
    sizes, labels = clusters(zeros, win)
    return {"share": len(zeros) / float(len(pairs)), "count": len(zeros), "zeros": zeros, "by_start": by,
            "starts_tried": sum(w[3] for w in z.values()), "rounds": rounds, "clusters": sizes,
            "coexisting": coexisting(M, f, L, zeros, labels, win) if len(sizes) > 1 else 0}


def run_series(key, generated, log):
    model, n, side, pub, win, lmax = SERIES[key]
    start = start_of(key)
    M = Model(model, n, generated)
    f = M.series()
    out = {"model": model, "n": n, "side": side, "published": list(pub) if pub else None, "start": list(start),
           "window": list(win), "orders": {}}
    x0, prev = start, None
    for L in [x for x in LS if x <= lmax]:
        sh = share(M, f, L, x0, win, prev)
        mean = None
        if sh["zeros"]:
            zs = sh["zeros"]
            mean = (sum(z[2] for z in zs) / len(zs), sum(z[3] for z in zs) / len(zs))
        r = analyse(M, f, L, x0, True)
        r["selected_from"] = "lower" if r["selected"] else None
        if not r["selected"] and mean:          # the selection again, from the mean of the zeros of this order
            r2 = analyse(M, f, L, mean, True)
            if r2["selected"]:
                r, r["selected_from"] = r2, "zeros"
        r["x0"] = list(x0)
        r.update(sh)
        if mean:
            r["mean"] = {"u": mean[0], "v": mean[1], "rho": M.rho(*mean)}
        if key in TESTS:                        # convergence in the starts, and the window enlarged by half
            t = {"k": {str(K_GRID): sh["count"]}}
            for k in TEST_K:
                t["k"][str(k)] = share(M, f, L, x0, win, prev, k)["count"]
            cu, cv, hu, hv = (win[0] + win[1]) / 2, (win[2] + win[3]) / 2, (win[1] - win[0]) / 2, (win[3] - win[2]) / 2
            big = (cu - 1.5 * hu, cu + 1.5 * hu, cv - 1.5 * hv, cv + 1.5 * hv)
            s15 = share(M, f, L, x0, big, prev)
            t["window15"] = {"window": list(big), "count": s15["count"], "clusters": s15["clusters"],
                             "coexisting": s15["coexisting"]}
            r["tests"] = t
        if key != PLANE:
            del r["zeros"]
        if r["selected"]:
            x0 = (r["ustar"]["value"], r["vstar"]["value"])
        prev = mean
        out["orders"][str(L)] = r
        log("%s L=%d: %s; share %d/169" % (key, L, ("(%s, %s), rho %s" % (
            RL_fmt(r["ustar"]), RL_fmt(r["vstar"]), RL_fmt(r["rho"]))) if r["selected"] else "not selected",
            r["count"]))
    return out


def RL_fmt(r):
    return GR.RL.fmt_ve(r["value"], r["err"])


# ------------------------------------------------------------------------------------------------- n^+(2, 3)
def _sturm_count(q, lo, hi):
    """the number of distinct real roots of the polynomial q (coefficients, q[0] constant) in (lo, hi)"""
    while len(q) > 1 and q[-1] == 0:
        q = q[:-1]
    if len(q) <= 1:
        return 0

    def ev(p, x):
        r = 0.0
        for c in reversed(p):
            r = r * x + c
        return r

    def rem(a, b):
        a = list(a)
        while len(a) >= len(b):
            c = a[-1] / b[-1]
            for i in range(len(b)):
                a[len(a) - len(b) + i] -= c * b[i]
            a.pop()
        while len(a) > 1 and abs(a[-1]) < 1e-14 * max(abs(x) for x in a):
            a.pop()
        return a
    seq = [list(q), [i * q[i] for i in range(1, len(q))]]
    while len(seq[-1]) > 1:
        r = rem(seq[-2], seq[-1])
        if not any(r):
            break
        seq.append([-x for x in r])

    def changes(x):
        s = [ev(p, x) for p in seq]
        s = [y for y in s if y != 0]
        return sum(1 for a, b in zip(s, s[1:]) if a * b < 0)
    return changes(lo) - changes(hi)


def _solve(A, y):
    """A x = y by Gaussian elimination with partial pivoting, or None if singular"""
    n = len(y)
    A = [list(r) + [y[i]] for i, r in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c]))
        if A[p][c] == 0:
            return None
        A[c], A[p] = A[p], A[c]
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            for k in range(c, n + 1):
                A[r][k] -= f * A[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (A[r][n] - sum(A[r][k] * x[k] for k in range(r + 1, n))) / A[r][r]
    return x


def pade(c, N, Mm):
    """[N/M] of the series c: (numerator, denominator with q_0 = 1), or None"""
    if Mm == 0:
        return list(c[:N + 1]), [1.0]
    A = [[c[N + i - j] if N + i - j >= 0 else 0.0 for j in range(1, Mm + 1)] for i in range(1, Mm + 1)]
    qq = _solve(A, [-c[N + i] for i in range(1, Mm + 1)])
    if qq is None:
        return None
    q = [1.0] + qq
    p = [sum(c[k - j] * q[j] for j in range(0, min(k, Mm) + 1)) for k in range(N + 1)]
    return p, q


def pade_values(c, K, hi=2.0):
    out = []
    for N in range(1, K + 1):
        pq = pade(c, N, K - N)
        if pq is None:
            continue
        p, q = pq
        if _sturm_count(q, 0.0, hi):
            continue
        out.append(sum(p) / sum(q))
    return out


def cp04(c, K):
    """Calabrese and Parruccini's estimate at order K: (mean, error, number of approximants)"""
    v = pade_values(c, K)
    if not v:
        return None
    avg = math.fsum(v) / len(v)
    dev = [abs(x - avg) for k in (K - 1, K - 2) for x in pade_values(c, k)]
    return [avg, max(dev) if dev else 0.0, len(v)]


def nplus(generated, build, log):
    """n^+(2, 3): the estimates at every order from the stored series, and the statistical error from the draws of
    unum.pseudo (None where the order files of build/ are missing)"""
    with open(os.path.join(generated, "unum-pseudoeps.json")) as fh:
        pe = json.load(fh)
    c = [x[0] for x in pe["models"]["unum2"]["tau"]]
    out = {"series": c, "orders": {str(K): cp04(c, K) for K in range(4, len(c))}}
    K = len(c) - 1
    stat = None
    try:
        samples = draws("unum2", build, NPLUS_DRAWS, NPLUS_SEED)
    except (OSError, SystemExit):
        samples = None
    if samples:
        est = [cp04(s, K) for s in samples]
        est = [e[0] for e in est if e]
        mu = math.fsum(est) / len(est)
        stat = math.sqrt(math.fsum((x - mu) ** 2 for x in est) / (len(est) - 1))
        sd_c = []
        for k in range(len(c)):
            xs = [s[k] for s in samples]
            if max(xs) == min(xs):
                sd_c.append(0.0)
                continue
            m = math.fsum(xs) / len(xs)
            sd_c.append(math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1)))
        out["draws"] = {"n": len(est), "seed": NPLUS_SEED, "sd_estimate": stat, "sd_coefficients": sd_c}
    v, e = out["orders"][str(K)][:2]
    out["value"] = v
    out["err_recipe"] = e
    out["err_stat"] = stat
    out["err"] = math.hypot(e, stat) if stat is not None else None
    log("n^+(2, 3) = %.4f, recipe %.4f, statistical %s" % (v, e, "%.4f" % stat if stat is not None else "-"))
    return out


def draws(name, build, n, seed):
    """the c_k of n^+ for the draws of unum.pseudo (the same random sequence: the first model of its list)"""
    rnd = random.Random(seed)
    model = RG.load_model(name)
    data = RG.load_build(build, model)
    if not data:
        return None
    deg = RG.degrees(data)["bu"]
    orders = []
    for o, d in data.items():
        idx = [tuple(x) for x in d["index"]]
        k = len(idx)
        C = [d["cov"][a * k:(a + 1) * k] for a in range(k)]
        orders.append((o, d["kind"], d["L"], d["V"], idx, d["sum"], UN._factor(C)))

    def inputs(z):
        inp = {}
        for (o, kd, L, V, idx, s, Lm), zz in zip(orders, z):
            x = [s[i] + (sum(Lm[i][k] * zz[k] for k in range(i + 1)) if zz else 0.0) for i in range(len(idx))]
            p = {}
            for (t, k, j), y in zip(idx, x):
                q = p.setdefault((t, k), RG.Poly([0.0] * (j + 1)))
                if len(q.c) <= j:
                    q.c += [0.0] * (j + 1 - len(q.c))
                q.c[j] += y
            inp[o] = (kd, L, V, p)
        return inp
    m = int(model["fixed"]["m"])
    out = []
    for _ in range(n):
        z = [[rnd.gauss(0.0, 1.0) for _ in idx] for (o, kd, L, V, idx, s, Lm) in orders]
        out.append(UN.n_plus(*UN.beta_polys(inputs(z), deg), m))
    return out


# ------------------------------------------------------------------------------------------------- controls
def controls(generated, log):
    out = {}
    with open(os.path.join(generated, "cubic-resummation.json")) as fh:
        cub = json.load(fh)
    # (1) vbar = 0: the O(N) fixed point, by resummation.analyse_on's procedure, against the stored cubic run
    axis = {}
    for name, x, N in (("unum2", 0.5, 2), ("unum2", 0.75, 3), ("unum2", 1, 4), ("onm", 1, 2), ("onm", 1.5, 3),
                       ("onm", 2, 4)):
        M = Model(name, x, generated)
        f = M.series()
        row = {}
        for L in (6, 10):
            g = GR.cut(f, L)
            beta = [g["beta_u"][k][0] for k in range(L + 2)]
            sel = GR.select(GR.scan(GR._zero_row, (beta, M.A(1.0, 0.0), 1.38)))
            ref = cub["on"][str(N)][str(L)]["ustar"]
            row[str(L)] = {"ustar": sel["value"][0], "err": sel["err"][0], "stored": ref["value"],
                           "dev": abs(sel["value"][0] - ref["value"])}
            if L == 10:          # nu on the axis, as at the fixed points (the paper's O(N) values, Table exponents)
                u, du = sel["value"][0], sel["err"][0]
                row[str(L)]["nu"] = exponents(g, M, L, u, 0.0, [(u + du, 0.0), (u - du, 0.0)])["nu"]
        axis["%s/%s" % (name, x)] = {"N": N, "orders": row}
    out["axis"] = axis
    worst = max(r["dev"] for a in axis.values() for r in a["orders"].values())
    log("control vbar = 0 (O(N) from U(n) x U(2), O(n) x O(2)): largest |ubar* - stored| %.1e" % worst)
    # (2) U(2) x U(2) = O(4) x O(2): ubar_O = ubar + vbar/2, vbar_O = -9 vbar/16; beta_ubar_O = beta_ubar +
    # beta_vbar/2, beta_vbar_O = -9 beta_vbar/16
    MU, MO = Model("unum2", 2, generated), Model("onm", 4, generated)
    fu, fo = MU.series(), MO.series()
    dev, dA = 0.0, 0.0
    for L in (6, 10):
        FU, FO = Field(MU, GR.cut(fu, L), L), Field(MO, GR.cut(fo, L), L)
        for (u, v) in ((-3.4, 5.3), (-0.8, 1.3), (3.5, -3.9), (1.0, 0.2)):
            uo, vo = u + v / 2, -9.0 * v / 16
            dA = max(dA, abs(MU.A(u, v) / MO.A(uo, vo) - 1))
            for (b, al) in ((2.0, 1.0), (6.0, 4.0), (10.0, 8.0)):
                bu, bv = FU.eval(u, v, b, al)
                bo, bw = FO.eval(uo, vo, b, al)
                k = min(FU.K, FO.K)
                for x, y in ((bu[k] + bv[k] / 2, bo[k]), (-9.0 * bv[k] / 16, bw[k])):
                    dev = max(dev, abs(x - y) / max(abs(y), 1e-3))
    out["u2o4"] = {"dev": dev, "dA": dA}
    log("control U(2) x U(2) = O(4) x O(2): resummed beta at mapped points %.1e, singularity %.1e" % (dev, dA))
    # (3) the engine against the stored cubic run, N = 3, L = 10
    M = Model("cubic", 3, generated)
    f = GR.cut(M.series(), 10)
    st = cub["cubic"]["3"]["10"]
    F = Field(M, f, 10)
    u, v = st["ustar"]["value"], st["vstar"]["value"]
    z = F.fp(st["ustar"]["b"], st["ustar"]["alpha"], F.K, (u, v))
    o1 = F.omega(u, v, st["omega1"]["b"], st["omega1"]["alpha"])[-1][0]
    o2 = F.omega(u, v, st["omega2"]["b"], st["omega2"]["alpha"])[-1][1]
    inu = resum_at(M, f["inu"], u, v, st["nu"]["b"], st["nu"]["alpha"], 10)[-1]
    eta = resum_at(M, f["eta"], u, v, st["eta"]["b"], st["eta"]["alpha"], 10)[-1]
    out["cubic"] = {"ustar": [z[0], u], "vstar": [z[1], v], "omega1": [o1, st["omega1"]["value"]],
                    "omega2": [o2, st["omega2"]["value"]], "nu": [1 / inu, st["nu"]["value"]],
                    "eta": [eta, st["eta"]["value"]]}
    worst = max(abs(a - b) for a, b in out["cubic"].values())
    out["cubic"]["dev"] = worst
    log("control: the engine at the stored cubic point (N = 3, ten loops): largest deviation %.1e" % worst)
    # (4) O(2) x O(3) = O(3) x O(2): the series of onm3 at n = 2 and of onm at n = 3 in the couplings of their model
    # files, every coefficient (relative to the largest of its series), and the effective quartic couplings
    A3, A2 = Model("onm3", 2, generated), Model("onm", 3, generated)
    s3, s2 = A3.series(), A2.series()
    dev = 0.0
    for name in ("beta_u", "beta_v", "eta", "etat", "nu"):
        big = max(abs(x) for row in s2[name] for x in row) or 1.0
        dev = max(dev, max(abs(x - y) for r3, r2 in zip(s3[name], s2[name]) for x, y in zip(r3, r2)) / big)
    dq = max(abs(a - b) for (u, v) in ((-0.8, -3.1), (1.7, 2.9), (0.5, 0.3)) for a, b in zip(A3.q(u, v), A2.q(u, v)))
    out["o23"] = {"dev": dev, "dq": dq}
    log("control O(2) x O(3) = O(3) x O(2): series %.1e, effective couplings %.1e" % (dev, dq))
    return out


# ------------------------------------------------------------------------------------------------- run and report
def run(generated, build, log=print):
    res = {"method": {"loops": list(LS), "b": [RS.B_GRID[0], RS.B_GRID[-1]],
                      "alpha": [RS.ALPHA_GRID[0], RS.ALPHA_GRID[-1]], "C": C8, "pairs": len(SUB),
                      "exponents": list(EXPONENTS), "literature": LITERATURE, "scan": K_GRID,
                      "scan_tests": list(TEST_K),
                      "tests": list(TESTS), "starts": list(START_KINDS)}, "series": {}}
    for key in SERIES:
        res["series"][key] = run_series(key, generated, log)
    res["nplus"] = nplus(generated, build, log)
    res["controls"] = controls(generated, log)
    res.update(extra(res, generated, log))
    return res


def _starts(s, L):
    """the starts of the share of a stored order: its x0, and the mean of the zeros of the order below (or None)"""
    below = s["orders"].get(str(int(L) - 1), {})
    return tuple(s["orders"][L]["x0"]), ((below["mean"]["u"], below["mean"]["v"]) if "mean" in below else None)


def grid25(res, generated, log):
    """the control of the grid of the resummation parameters: the share of the series of GRID25 at every order on the
    625 pairs of the half-integer grid of the selection, by the same rule from the same starts, in the same window,
    beside the share on the 169 pairs of the stored run"""
    out = {"pairs": len(RS.B_GRID) * len(RS.ALPHA_GRID), "series": {}}
    for key in GRID25:
        s = res["series"][key]
        M = Model(s["model"], s["n"], generated)
        f = M.series()
        rows = {}
        for L in sorted(s["orders"], key=int):
            x0, prev = _starts(s, L)
            sh = share(M, f, int(L), x0, tuple(s["window"]), prev, step=1)
            rows[L] = {"count": sh["count"], "share": sh["share"], "clusters": sh["clusters"],
                       "by_start": sh["by_start"], "count169": s["orders"][L]["count"],
                       "share169": s["orders"][L]["share"]}
            log("%s L=%s: %d/625 (%.1f%%) against %d/169 (%.1f%%)" % (key, L, sh["count"], 100 * sh["share"],
                                                                     s["orders"][L]["count"],
                                                                     100 * s["orders"][L]["share"]))
        out["series"][key] = rows
    return out


def pairs_in_two(M, f, L, zeros, labels, win):
    """the pairs (b, alpha) with stable zeros in two of the groups of the zeros of a share: at each pair with a zero,
    the Newton method of the share from the mean of every other group, a stable zero in the window within a tenth of
    the diagonal of a member of that group, other than the pair's own"""
    d = 0.1 * math.hypot(win[1] - win[0], win[3] - win[2])
    groups = sorted(set(labels))
    members = {g: [z for z, h in zip(zeros, labels) if h == g] for g in groups}
    mean = {g: (sum(z[2] for z in m) / len(m), sum(z[3] for z in m) / len(m)) for g, m in members.items()}
    F = Field(M, f, L)
    two = []
    for z, g in zip(zeros, labels):
        for h in groups:
            if h == g:
                continue
            w = F.zero_in(z[0], z[1], mean[h], win)
            if w is None or not (win[0] <= w[0] <= win[1] and win[2] <= w[1] <= win[3]):
                continue
            if math.hypot(w[0] - z[2], w[1] - z[3]) < 1e-6 or \
                    min(math.hypot(w[0] - y[2], w[1] - y[3]) for y in members[h]) > d:
                continue
            try:
                if F.omega(w[0], w[1], z[0], z[1])[F.K][1] > 0:
                    two.append([z[0], z[1]])
                    break
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
    return two


def apart(res, generated, log):
    """every order of the stored run whose zeros fall into separate groups in the window: the share made again (the
    same zeros), its groups, and the pairs with stable zeros in two groups (none: the groups are one fixed point whose
    position moves with the parameters, and the share counts one fixed point)"""
    out = {}
    for key, s in res["series"].items():
        M = f = None
        for L in sorted(s["orders"], key=int):
            if len(s["orders"][L]["clusters"]) <= 1:
                continue
            if M is None:
                M = Model(s["model"], s["n"], generated)
                f = M.series()
            x0, prev = _starts(s, L)
            sh = share(M, f, int(L), x0, tuple(s["window"]), prev)
            sizes, labels = clusters(sh["zeros"], s["window"])
            two = pairs_in_two(M, GR.cut(f, int(L)), int(L), sh["zeros"], labels, tuple(s["window"]))
            out.setdefault(key, {})[L] = {"count": sh["count"], "clusters": sizes, "pairs_in_two": two}
            log("%s L=%s: groups %s, pairs with zeros in two groups %d" % (key, L, sizes, len(two)))
    return out


def exponents_all(res, generated, log):
    """eta and nu at every selected order of a stored run that lacks them, as analyse gives them: the selection
    made again from the start it was made from (x0, or the mean of the zeros where "selected_from" is "zeros"), the
    point checked against the stored one to the last bit, the exponents at it with the fixed points of its
    uncertainty (resummation.fp_set); the shares and the stability matrices are not recomputed"""
    n = 0
    for key in [k for k in SERIES if k in res["series"]]:
        s = res["series"][key]
        M = f = None
        for L in sorted(s["orders"], key=int):
            r = s["orders"][L]
            if not r["selected"] or "nu" in r:
                continue
            if M is None:
                M = Model(s["model"], s["n"], generated)
                f = M.series()
            start = tuple(r["x0"]) if r["selected_from"] == "lower" else (r["mean"]["u"], r["mean"]["v"])
            fc = GR.cut(f, int(L))
            grid = scan(_fp_row, (M, fc, int(L), start))
            sel = GR.select(grid)
            u, v = sel["value"]
            if (u, v) != (r["ustar"]["value"], r["vstar"]["value"]):
                raise SystemExit("fixedpoints.py: %s at %s loops: the selection made again is not the stored "
                                 "point" % (key, L))
            r.update(exponents(fc, M, int(L), u, v, GR.fp_set(grid, sel)))
            n += 1
            log("%s L=%s: eta %s nu %s" % (key, L, RL_fmt(r["eta"]), RL_fmt(r["nu"])))
    return n


def extra(res, generated, log):
    """the blocks made from the series of a run: grid25 (the control of the grid) and apart (the test of the groups)"""
    return {"grid25": grid25(res, generated, log), "apart": apart(res, generated, log)}


def fmt(r):
    return GR.RL.fmt_ve(r["value"], r["err"]) if r else "-"


def fpn(x):
    return ("%.4f" % x).rstrip("0").rstrip(".")


def report(res):
    P = ["# the fixed points of the models with two couplings, resummed (fixedpoints.py run)",
         "# per series and order: the selected fixed point (ubar*, vbar*) in the couplings of the model file, rho, the "
         "region, omega1, omega2, eta, nu; the share of the 169 pairs (b, alpha) with a stable zero in the window",
         "# eta and nu at every selected point: outside the summable region (L) given for completeness, with their "
         "errors"]
    for key in [k for k in SERIES if k in res["series"]]:
        s = res["series"][key]
        P.append("\n%s: %s at n = %s, %s; start (%s, %s), %s; window ubar %s .. %s, vbar %s .. %s" % (
            key, s["model"], s["n"], s["side"], fpn(s["start"][0]), fpn(s["start"][1]),
            "the published point (%s)" % s["published"][0] if s["published"] else "the centre of the window",
            *s["window"]))
        for L, r in sorted(s["orders"].items(), key=lambda t: int(t[0])):
            line = "  L=%-2s share %3d/169 (%3.0f%%) [%s]%s  " % (
                L, r["count"], 100 * r["share"], " ".join("%d" % r["by_start"][k] for k in START_KINDS),
                "" if len(r["clusters"]) <= 1 else " groups %s (coexisting at %d pairs)" % (
                    r["clusters"], r["coexisting"]))
            if r["selected"]:
                line += "(%s, %s) rho %s %s  omega1 %s omega2 %s%s" % (
                    fmt(r["ustar"]), fmt(r["vstar"]), fmt(r["rho"]), r["region"], fmt(r["omega1"]),
                    fmt(r["omega2"]),
                    "" if r["selected_from"] == "lower" else "  (selected from the mean of the zeros)")
                if "nu" in r:
                    line += "  eta %s nu %s" % (fmt(r["eta"]), fmt(r["nu"]))
            else:
                line += "not selected"
                if "mean" in r:
                    line += "; mean of the zeros (%.3f, %.3f), rho %.3f" % (r["mean"]["u"], r["mean"]["v"],
                                                                         r["mean"]["rho"])
            P.append(line)
    P.append("\nthe share against the starts and the window (%s): the count with the scan of %s cells, with the "
             "window enlarged by half (its groups of zeros)" % (", ".join(res["method"]["tests"]), ", ".join(
                 "%dx%d" % (k, k) for k in [res["method"]["scan"]] + res["method"]["scan_tests"])))
    for key in res["method"]["tests"]:
        for L, r in sorted(res["series"][key]["orders"].items(), key=lambda t: int(t[0])):
            t = r["tests"]
            P.append("  %-8s L=%-2s %s; window x 1.5: %3d, groups %s, coexisting at %d pairs" % (key, L, " ".join(
                "%3d" % t["k"][str(k)] for k in [res["method"]["scan"]] + res["method"]["scan_tests"]),
                t["window15"]["count"], t["window15"]["clusters"], t["window15"]["coexisting"]))
    if "grid25" in res:
        g = res["grid25"]
        P.append("\nthe control of the grid: the share on the %d pairs of the half-integer grid, against the 169 "
                 "(%s)" % (
            g["pairs"], ", ".join(k for k in GRID25 if k in g["series"])))
        for key in [k for k in GRID25 if k in g["series"]]:
            rows = g["series"][key]
            for L, r in sorted(rows.items(), key=lambda t: int(t[0])):
                P.append("  %-8s L=%-2s %3d/%d (%5.1f%%) against %3d/169 (%5.1f%%)%s" % (
                    key, L, r["count"], g["pairs"], 100 * r["share"], r["count169"], 100 * r["share169"],
                    "" if len(r["clusters"]) <= 1 else "; groups %s" % r["clusters"]))
    if "apart" in res:
        P.append("\nthe orders whose zeros fall into separate groups in the window: the pairs with stable zeros in two "
                 "groups")
        for key in [k for k in SERIES if k in res["apart"]]:
            rows = res["apart"][key]
            for L, r in sorted(rows.items(), key=lambda t: int(t[0])):
                P.append("  %-8s L=%-2s %3d zeros in groups %s: %d pairs" % (key, L, r["count"], r["clusters"],
                                                                           len(r["pairs_in_two"])))
    n = res["nplus"]
    P.append("\nn^+(2, 3), Calabrese and Parruccini's recipe on the pseudo-epsilon series (tau^K):")
    for K, e in sorted(n["orders"].items(), key=lambda t: int(t[0])):
        P.append("  K=%s  %s (%d approximants)" % (K, GR.RL.fmt_ve(e[0], e[1]), e[2]) if e else "  K=%s  -" % K)
    P.append("  final %.5f, recipe error %.5f, statistical %s, total %s" % (
        n["value"], n["err_recipe"], "%.5f" % n["err_stat"] if n["err_stat"] is not None else "-",
        GR.RL.fmt_ve(n["value"], n["err"]) if n["err"] is not None else "-"))
    c = res["controls"]
    P.append("\ncontrols:")
    P.append("  vbar = 0: largest |ubar* - stored O(N)| %.1e" % max(
        r["dev"] for a in c["axis"].values() for r in a["orders"].values()))
    P.append("  U(2) x U(2) = O(4) x O(2): resummed beta %.1e, singularity %.1e" % (c["u2o4"]["dev"], c["u2o4"]["dA"]))
    P.append("  the engine at the stored cubic point: %.1e" % c["cubic"]["dev"])
    P.append("  O(2) x O(3) = O(3) x O(2): series %.1e, effective couplings %.1e" % (c["o23"]["dev"], c["o23"]["dq"]))
    return "\n".join(P) + "\n"


def jsonable(x):
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else ",".join(map(str, k)) if isinstance(k, tuple) else str(k)): jsonable(v)
                for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def write(res, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def main(argv):
    if not argv or argv[0] not in ("run", "report", "extra", "exponents"):
        print(__doc__)
        return 2
    opts = {"--generated": os.path.join(HERE, "generated"), "--build": os.path.join(HERE, "build"),
            "--json": os.path.join(HERE, "generated", "fixedpoints.json"), "--jobs": "1"}
    it = iter(argv[1:])
    for a in it:
        if a not in opts:
            print(__doc__)
            return 2
        opts[a] = next(it)
    if argv[0] == "report":
        with open(opts["--json"]) as fh:
            sys.stdout.write(report(json.load(fh)))
        return 0
    jobs = int(opts["--jobs"])
    if jobs > 1:
        GR.POOL = multiprocessing.Pool(jobs)
    log = lambda s: (sys.stderr.write(s + "\n"), sys.stderr.flush())
    try:
        if argv[0] == "exponents":          # eta and nu added at the selected orders that lack them (the rest as is)
            with open(opts["--json"]) as fh:
                res = json.load(fh)
            log("eta and nu added at %d selected orders" % exponents_all(res, opts["--generated"], log))
            res = jsonable(res)
        elif argv[0] == "extra":            # the blocks made from the series, added to the stored run (the rest as is)
            with open(opts["--json"]) as fh:
                res = json.load(fh)
            res.update(jsonable(extra(res, opts["--generated"], log)))
        else:
            res = jsonable(run(opts["--generated"], opts["--build"], log=log))
    finally:
        if GR.POOL is not None:
            GR.POOL.close()
            GR.POOL.join()
    write(res, opts["--json"])
    sys.stdout.write(report(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
# resummation.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The resummation of the cubic model in fixed dimension: the cubic, O(N) and Ising fixed points, their stability
# matrices, the exponents, the marginal N_c and the exact controls, from the series of rg.py, with the method of
# series/resum.py extended to two couplings; the procedure of Carmona, Pelissetto and Vicari as a cross-check
# (generated/cubic-resummation.{json,txt}).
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
"""resummation.py -- the resummation of the cubic model in fixed dimension.

usage: resummation.py run [--sums FILE] [--json FILE] [--draws D] [--seed S] [--jobs J]   (the report on stdout)
       resummation.py report [--json FILE]                                                (the report of a stored run)

Defaults: --sums generated/cubic-sums.json, --json generated/cubic-resummation.json, 200 draws, seed 20261103, four
worker processes (multiprocessing; the output does not depend on their number).  About 20 minutes on four cores.

Series.  rg.series gives beta_u, beta_v, eta, eta_phi2 and nu as series in (u, v) to total degree 11 from the sums of
cubic-sums.json; in the couplings of Carmona, Pelissetto and Vicari (CPV, PRB 61 (2000) 15136), ubar = (N+8)u/6 and
vbar = 3v/2, beta_ubar = (N+8) beta_u/6, beta_vbar = 3 beta_v/2.  1/nu = 2 - eta + eta_phi2 is resummed as one series,
as in series/resum.py.  'L loops' means beta to total degree L + 1 and eta, 1/nu to degree L (L = 10: the tenth order
of the paper).  The central series at any N come from the sums as polynomials in N (exact, so non-integer N and the
limit N -> infinity need no interpolation); the statistical draws (N = 2, 3, 4) from the sums at that N with their
covariance (rg.draw).

Resummation along rays.  A function F(ubar, vbar) is resummed at a point as the series in ubar of F(ubar, z ubar),
z = vbar/ubar, with the Borel-Leroy transform and conformal mapping of series/resum.py (same quadrature, the same
matching of the d_k), with the singularity of CPV (their Sec. II C): w(x) = w(a(z) x),
    a(z) = a (R_N + z)  for z >= 0,      a(z) = a (R_N + z/N)  for 0 > z > -2 N R_N/(N+1),
R_N = 9/(N+8), a = 48 pi/(9 A) (A the instanton action of series/resum.py); on the axis ubar = 0 the series is in vbar,
with a.  a(z) is covariant under the map (ubar, vbar) -> (ubar + 5 vbar/3, -vbar) that relates the cubic model at N = 2
to two decoupled Ising models (CPV eq. 2.18), so with the same (b, alpha) for beta_ubar and beta_vbar the resummed
cubic fixed point at N = 2 is the Ising one, mapped: an exact control of the code, not of the convergence.

Method (series/resum.py, generalised).  The grid b = 0 .. 12, alpha = -2 .. 10 in steps of 1/2, and, at every grid
point, the last three truncations; delta (the largest change between successive truncations) and sigma (half the
range of the last one) over the neighbourhood |b' - b| <= 1, |alpha' - alpha| <= 1; the central point minimises
delta + sigma; the region R holds the points where it is at most twice the minimum; the error is the largest of delta,
sigma and the spread over R.
  * Cubic fixed point: the common zero of the resummed beta_ubar and beta_vbar (one (b, alpha) for both), by Newton
    on (beta_ubar/ubar, beta_vbar/vbar), for each of the last three truncations; delta + sigma summed over the two
    coordinates.
  * Stability matrix: the Jacobian of the resummed (beta_ubar, beta_vbar) at the central fixed point (central
    differences), one (b, alpha) for the whole matrix; its eigenvalues omega1 > omega2 are selected separately.
  * eta, and nu from 1/nu (the series of nu as a second determination, whose difference enters the error), each
    resummed along its ray at the central fixed point.
  * The uncertainty of the fixed point enters every quantity as the largest change of it, at its own central
    parameters, over the fixed points of R, of the neighbourhood of the central point and of its two lower
    truncations (the two-dimensional analogue of |F(ubar* +- d ubar*) - F(ubar*)| of series/resum.py); it is added to
    the resummation error.
  * O(N) fixed point (vbar = 0): ubar* as the paper (the zero of beta(ubar, 0), the O(N) beta), and
    omega2 = d beta_vbar / d vbar = G_v(ubar*, 0), G_v = beta_vbar/vbar, resummed as a series in ubar (CPV's
    choice); the series ubar G_v, the slope of the resummed beta_vbar, gives a second determination (shift).
  * Ising fixed point (0, vbar*): vbar* the zero of beta_vbar(0, vbar), omega2 = G_u(0, vbar*), G_u = beta_ubar/ubar,
    whose exact value is -alpha_I/nu_I = 3 - 2/nu_I; also omega1 and the exponents, for the N = 2 control.
  * N_c: omega2 at the O(N) point vanishes; the central omega2 at N = 2.8, 2.85, .., 3, interpolated linearly between
    the two values that bracket the zero; error: the error of omega2 at the nearer of them over the slope.
  * Cubic minus O(N) (N = 3): nu and eta at the two fixed points with the same (b, alpha), scanned and selected as
    one quantity; the uncertainties of both fixed points are added.
  * N -> infinity: the limit of the series (exact, from the leading powers of N); the cubic fixed point there must
    give nu = nu_I/(1 - alpha_I) and omega2 = alpha_I/nu_I (Fisher renormalisation of the Ising model, vbar* =
    vbar_I*).
  * Statistical errors: the sums of every order drawn from their Gaussians (rg.draw), every draw resummed with the
    central parameters (each fixed point found again); the standard deviation over the draws.
CPV's procedure (their Sec. III), as a cross-check, at p loops: every quantity E(...)_p resummed to order p with the
parameters (alpha, b) of a box (alpha0 +- 2, b0 +- 3, integer steps: 35 pairs), the boxes of their Tables VII-VIII;
O(N): E(beta_ubar/ubar)(alpha1, b1) = 0 and omega2 = E(d beta_vbar/d vbar)(alpha2, b2); cubic: the common zero of
E(beta_ubar/ubar)(alpha1, b1) and E(beta_vbar/vbar)(alpha2, b2), and the stability matrix from the separately resummed
derivatives (their Eqs. 3.7-3.10); N_c from omega2(N) through N = 2.6, 2.75, .., 3.2 (polynomial interpolation); the
mean over the 1225 combinations, and their standard deviation as the error of the order (CPV quote twice it as final).
The parameters of their exponents are not stated, and they are not repeated here.

Output: one JSON file (keys below) and a readable report (stdout); the same sums, draws and seed give the same output,
byte for byte, for any number of worker processes.
    ising/<L>, on/<N>/<L>, cubic/<N>/<L> (N = 2, 3, 4, inf), diff/3/<L>, nc/<L>, controls, cpv/<p>
"""
import json, math, multiprocessing, os, random, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "series"))
sys.path.insert(0, HERE)
import rebar_ledger as RL  # noqa: E402
import resum as RS  # noqa: E402
import rg as RG  # noqa: E402

A1 = 48 * math.pi / (9 * RS.AA)            # a of CPV (their eq. 2.21): a(z) = A1 (R_N + z)
LS = (6, 7, 8, 9, 10)                       # loops of the analyses
NS = (3, 4, 2)                              # N of the cubic and O(N) analyses with draws
NC_GRID = (2.8, 2.85, 2.9, 2.95, 3)         # N of the O(N) analyses that bracket N_c
START = {2: (5.0 / 3.0 * 1.41, -1.41), 3: (1.321, 0.096), 4: (0.881, 0.639), "inf": (0.174, 1.417)}
DRAWS, SEED = 200, 20261103
# Benchmarks of the controls: the Ising exponents of the conformal bootstrap (series/resum.py, Chang et al. 2025)
NU_I = RS.BENCHMARKS["CB"][1]["nu"][0]
ETA_I = RS.BENCHMARKS["CB"][1]["eta"][0]
ALPHA_I = 2 - 3 * NU_I
# CPV's procedure: the centres (alpha0, b0) of their boxes (Table VII; cubic N = 3, 4: comments of their source)
CPV_BOX_ON = {2: (1.5, 8), 3: (1.5, 8), 4: (2.5, 12)}
CPV_BOX_CUBIC = {3: (2.0, 14), 4: (2.5, 11)}
CPV_NC_GRID = (2.6, 2.75, 2.9, 3.05, 3.2)
CPV_P = (6, 10)


def quoted(text):
    """'0.0142(6)' -> (0.0142, 0.0006, '0.0142(6)'): a value as its source prints it (series/resum.py)"""
    return RS.quoted(text)


# Published values, each checked in its source: (value, error, text)
LITERATURE = {
    # Carmona, Pelissetto and Vicari, PRB 61 (2000) 15136, arXiv:cond-mat/9912115 (its LaTeX source): six loops.
    # Final estimates (twice the standard deviation of the six-loop analysis): N_c in the abstract and Sec. III, the
    # O(N) omega2 in Table VII ("final"), the cubic fixed point in Table VIII (p = f), the exponents at the cubic fixed
    # point in Table IX ("final").
    "CPV": {"Nc": quoted("2.89(4)"), "omega2 O(2)": quoted("0.103(8)"), "omega2 O(3)": quoted("-0.013(6)"),
            3: {"ustar": quoted("1.321(18)"), "vstar": quoted("0.096(20)"), "omega1": quoted("0.781(4)"),
                "omega2": quoted("0.010(4)"), "nu": quoted("0.706(6)"), "eta": quoted("0.0333(26)")},
            4: {"ustar": quoted("0.881(14)"), "vstar": quoted("0.639(14)"), "omega1": quoted("0.781(44)"),
                "omega2": quoted("0.076(40)"), "nu": quoted("0.714(8)"), "eta": quoted("0.0316(22)")}},
    # The same at p = 6 loops, one standard deviation over their boxes (Tables VII and VIII; N_c in Sec. III): what
    # their procedure gives on our six-loop series must agree with these
    "CPV6": {"Nc": quoted("2.89(2)"),
             "on": {2: {"ustar": quoted("1.408(2)"), "omega2": quoted("0.103(4)")},
                    3: {"ustar": quoted("1.393(2)"), "omega2": quoted("-0.013(3)")},
                    4: {"ustar": quoted("1.375(1)"), "omega2": quoted("-0.111(2)")}},
             "cubic": {3: {"ustar": quoted("1.321(9)"), "vstar": quoted("0.096(10)"), "omega1": quoted("0.781(2)"),
                           "omega2": quoted("0.010(2)")},
                       4: {"ustar": quoted("0.881(7)"), "vstar": quoted("0.639(7)"), "omega1": quoted("0.781(22)"),
                           "omega2": quoted("0.076(20)")}}},
    # Adzhemyan, Ivanova, Kompaniets, Kudlis and Sokolov, NPB 940 (2019) 332, arXiv:1901.02754: six-loop epsilon
    # expansion, n_c = 2.915(3) (their Eq. 33 and Table 10)
    "eps": {"Nc": quoted("2.915(3)")},
    # Chester et al., PRD 104 (2021) 105013, arXiv:2011.14647 (abstract): Delta_t4 < 2.99056 at the O(3) fixed point,
    # so that omega2 = Delta_t4 - 3 < -0.00944 there and N_c < 3
    "CB": {"omega2 O(3) bound": 2.99056 - 3},
    # Hasenbusch, PRB 107 (2023) 024409, arXiv:2211.16170 (abstract): N = 3, Y4 = 0.0142(6) at the O(3) fixed point
    # (omega2 = -Y4), omega2 = 0.0133(8) at the cubic one, nu_cubic - nu_O(3) = -0.00061(10) and -0.00001 <~
    # eta_cubic - eta_O(3) <~ 0.00007; N = 4, omega1 = 0.763(24), omega2 = 0.082(5), nu = 0.7202(7), eta = 0.0371(2)
    "MC": {"omega2 O(3)": quoted("-0.0142(6)"), "dnu": quoted("-0.00061(10)"), "deta": (-0.00001, 0.00007),
           3: {"omega2": quoted("0.0133(8)")},
           4: {"omega1": quoted("0.763(24)"), "omega2": quoted("0.082(5)"), "nu": quoted("0.7202(7)"),
               "eta": quoted("0.0371(2)")}},
}


# ------------------------------------------------------------------------------------------------- the series
def const(c):
    x = RG.zero()
    x[0][0] = c
    return x


def bar(f, N):
    """the series of rg.series (couplings u, v) in the couplings of CPV: beta_u, beta_v (beta_ubar, beta_vbar), Gu =
    beta_ubar/ubar, Gv = beta_vbar/vbar, eta, etat (eta_phi2), inu (1/nu = 2 - eta + eta_phi2), nu"""
    K, k = RG.K, (N + 8) / 6.0

    def sc(X, c=1.0, s=0):
        return [[c * X[a][b] * k ** (s - a) * (2.0 / 3.0) ** b for b in range(K + 1 - a)] for a in range(K + 1)]
    inu = RG.add(RG.add(const(2.0), f["eta"], -1.0), f["eta_phi2"])
    out = {"beta_u": sc(f["beta_u"], 1.0, 1), "beta_v": sc(f["beta_v"], 1.5), "eta": sc(f["eta"]),
           "etat": sc(f["eta_phi2"]), "inu": sc(inu), "nu": sc(f["nu"])}
    return shifted(out)


def shifted(out):
    K = RG.K
    BU, BV = out["beta_u"], out["beta_v"]
    out["Gu"] = [[BU[a + 1][b] if a + 1 + b <= K else 0.0 for b in range(K + 1 - a)] for a in range(K + 1)]
    out["Gv"] = [[BV[a][b + 1] if a + b + 1 <= K else 0.0 for b in range(K + 1 - a)] for a in range(K + 1)]
    return out


class Series:
    """the series of the cubic model from a sums file (rg.py): central at any N, drawn at the N of the file, and the
    limit N -> infinity"""

    def __init__(self, sums):
        self.sums = sums
        self.poly = RG.poly_inputs(sums)

    def central(self, N):
        inp = {o: (kd, L, V, {tk: p.at(N) for tk, p in s.items()}) for o, (kd, L, V, s) in self.poly.items()}
        return bar(RG.series(inp), N)

    def draws(self, N, n, seed):
        inp = RG.sums_at(self.sums, N)
        rnd = random.Random(seed + int(round(100 * N)))
        return [bar(RG.series(RG.draw(inp, rnd)), N) for _ in range(n)]

    def limit(self):
        """the series at N -> infinity in the couplings of CPV: [ubar^i vbar^j] beta_ubar = k^(1-i) (2/3)^j c(N), k =
        (N+8)/6, tends to 6^(i-1) (2/3)^j times the coefficient of N^(i-1) of the polynomial c(N), and the others
        likewise with N^i (beta_vbar with a factor 3/2); also the largest relative size of the higher powers of N,
        which must vanish (scale: N = 10)"""
        K = RG.K
        f = RG.series(self.poly, Poly0())
        inu = RG.add(RG.add(const(2.0), f["eta"], -1.0), f["eta_phi2"])
        src = {"beta_u": (f["beta_u"], 1, 1.0), "beta_v": (f["beta_v"], 0, 1.5), "eta": (f["eta"], 0, 1.0),
               "etat": (f["eta_phi2"], 0, 1.0), "inu": (inu, 0, 1.0)}
        out, worst = {}, 0.0
        for name, (X, s, c) in src.items():
            Y = RG.zero()
            for i in range(K + 1):
                for j in range(K + 1 - i):
                    x = X[i][j]
                    p = x.c if isinstance(x, RG.Poly) else [x]
                    m = i - s
                    if m < 0:
                        continue
                    Y[i][j] = c * 6.0 ** m * (2.0 / 3.0) ** j * (p[m] if m < len(p) else 0.0)
                    hi = max([abs(y) * 10.0 ** q for q, y in enumerate(p) if q > m] + [0.0])
                    sc = max([abs(y) * 10.0 ** q for q, y in enumerate(p)] + [0.0])
                    if sc > 0:
                        worst = max(worst, hi / sc)
            out[name] = Y
        out["nu"] = RG.inv(out["inu"])
        return shifted(out), worst


def Poly0():
    return RG.Poly([0.0])


def truncate(X, K):
    return [[X[i][j] if i + j <= K else 0.0 for j in range(len(X[i]))] for i in range(len(X))]


def cut(f, L):
    """the series at L loops: beta to total degree L + 1, the other functions (and G_u, G_v) to L"""
    return {k: truncate(X, L + 1 if k in ("beta_u", "beta_v") else L) for k, X in f.items()}


# ------------------------------------------------------------------------------------------------- the engine
_GAMMA = {}


def gammas(b, n):
    if (b, n) not in _GAMMA:
        _GAMMA[(b, n)] = [math.gamma(k + b + 1) for k in range(n + 1)]
    return _GAMMA[(b, n)]


def borel(F, a, b, alpha):
    """the d_k of series/resum.py for the series F with parameters (a, b, alpha), computed as those of F_k a^-k with
    a = 1 (the resummation of F at u equals that of F_k a^-k at a u), so that the matrices depend on alpha only"""
    n = len(F) - 1
    P, G = RS.pmatrix(1.0, alpha, n), gammas(b, n)
    d, ak = [], 1.0
    for k in range(n + 1):
        d.append((F[k] / ak / G[k] - sum(d[j] * P[j][k] for j in range(k))) / P[k][k])
        ak *= a
    return d


def moments(x, b, alpha, n):
    """int_0^inf t^b e^-t w(x t)^k (1 - w(x t))^-alpha dt, k = 0 .. n, with w(x) = (sqrt(1+x)-1)/(sqrt(1+x)+1)"""
    M = [0.0] * (n + 1)
    for t, wq in zip(RS.QUAD.t, RS.QUAD.weights(b)):
        r = math.sqrt(1 + x * t)
        w = (r - 1) / (r + 1)
        c = wq * (1 - w) ** (-alpha)
        for k in range(n + 1):
            M[k] += c
            c *= w
    return M


def truncations(d, M):
    out, acc = [], 0.0
    for dk, mk in zip(d, M):
        acc += dk * mk
        out.append(acc)
    return out


def resum(F, a, b, alpha, u):
    """[F resummed and truncated at 0 .. len(F) - 1] at u (a u >= 0)"""
    return truncations(borel(F, a, b, alpha), moments(a * u, b, alpha, len(F) - 1))


def RN(N):
    return 0.0 if N == "inf" else 9.0 / (N + 8)


def a_ray(N, z):
    """CPV's singularity along the ray vbar = z ubar"""
    if z >= 0:
        return A1 * (RN(N) + z)
    if N != "inf" and N > 0 and z > -2 * N * RN(N) / (N + 1):
        return A1 * (RN(N) + z / N)
    raise ValueError("ray outside the domain of CPV's formula for a(z)")


def ray(X, z, K):
    """the coefficients of X(ubar, z ubar) in ubar, to degree K"""
    return [sum(X[i][k - i] * z ** (k - i) for i in range(k + 1)) for k in range(K + 1)]


def resum_at(X, N, u, v, b, alpha, K):
    """all the truncations (0 .. K) of the series X resummed along the ray through (u, v)"""
    if u == 0:
        return resum([X[0][k] for k in range(K + 1)], A1, b, alpha, v)
    z = v / u
    return resum(ray(X, z, K), a_ray(N, z), b, alpha, u)


class Field:
    """the resummed beta functions at L loops (beta to total degree L + 1), with one (b, alpha) for both"""

    def __init__(self, f, N, L):
        self.N, self.L, self.K = N, L, L + 1
        self.BU, self.BV = f["beta_u"], f["beta_v"]

    def eval(self, u, v, b, alpha):
        z = v / u
        a = a_ray(self.N, z)
        M = moments(a * u, b, alpha, self.K)
        return (truncations(borel(ray(self.BU, z, self.K), a, b, alpha), M),
                truncations(borel(ray(self.BV, z, self.K), a, b, alpha), M))

    def fp(self, b, alpha, k, x0, tol=1e-11, maxit=50):
        """the zero of (beta_ubar/ubar, beta_vbar/vbar) truncated at order k near x0 (Newton, forward differences),
        or None"""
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
            if abs(u - x0[0]) > 0.6 or abs(v - x0[1]) > 0.6 or u <= 0:
                return None
            if s < tol:
                return (u, v)
        return None

    def omega(self, u, v, b, alpha, h=1e-5):
        """the eigenvalues (omega1 >= omega2) of the Jacobian of the resummed (beta_ubar, beta_vbar) at every
        truncation (the real part if they are complex)"""
        p_u, p_v = self.eval(u + h, v, b, alpha)
        m_u, m_v = self.eval(u - h, v, b, alpha)
        q_u, q_v = self.eval(u, v + h, b, alpha)
        n_u, n_v = self.eval(u, v - h, b, alpha)
        out = []
        for k in range(self.K + 1):
            J11, J21 = (p_u[k] - m_u[k]) / (2 * h), (p_v[k] - m_v[k]) / (2 * h)
            J12, J22 = (q_u[k] - n_u[k]) / (2 * h), (q_v[k] - n_v[k]) / (2 * h)
            tr, det = J11 + J22, J11 * J22 - J12 * J21
            disc = tr * tr / 4 - det
            r = math.sqrt(disc) if disc >= 0 else 0.0
            out.append((tr / 2 + r, tr / 2 - r))
        return out


def zero1(F, a, b, alpha, k, x0, x1, tol=1e-12):
    """the zero of the truncation k of the single series F (secant), as series/resum.py"""
    f0, f1 = resum(F, a, b, alpha, x0)[k], resum(F, a, b, alpha, x1)[k]
    for _ in range(60):
        if f1 == f0:
            break
        x0, x1, f0 = x1, x1 - f1 * (x1 - x0) / (f1 - f0), f1
        if not 0.05 < x1 < 5:
            break
        f1 = resum(F, a, b, alpha, x1)[k]
        if abs(x1 - x0) < tol:
            return x1
    raise ValueError("no zero")


# ------------------------------------------------------------------------------------------------- selection
def box(p):
    i, j = p
    return [(i + di, j + dj) for di in range(-RS.BOX, RS.BOX + 1) for dj in range(-RS.BOX, RS.BOX + 1)]


def select(grid, comps=None):
    """grid {(i, j): [x_(K-2), x_(K-1), x_K]}, each x a tuple of components; the central point minimises the sum
    over comps of delta + sigma; per component the value, delta, sigma, the spread over R and the error"""
    nc = len(next(iter(grid.values()))[-1])
    comps = list(range(nc)) if comps is None else comps

    def delta(p, c):
        v = grid[p]
        return max(abs(v[-1][c] - v[-2][c]), abs(v[-2][c] - v[-3][c]))
    dmax, sigma, score = {}, {}, {}
    for p in sorted(grid):
        bx = box(p)
        if any(q not in grid for q in bx):
            continue
        dmax[p] = [max(delta(q, c) for q in bx) for c in range(nc)]
        sigma[p] = [0.5 * (max(grid[q][-1][c] for q in bx) - min(grid[q][-1][c] for q in bx)) for c in range(nc)]
        score[p] = sum(dmax[p][c] + sigma[p][c] for c in comps)
    if not score:
        raise ValueError("no eligible point")
    best = min(sorted(score), key=lambda p: score[p])
    region = [p for p in sorted(score) if score[p] <= RS.REGION * score[best]]
    out = {"best": best, "b": RS.B_GRID[best[0]], "alpha": RS.ALPHA_GRID[best[1]], "region": region,
           "eligible": len(score), "value": list(grid[best][-1]), "delta": dmax[best], "sigma": sigma[best],
           "trunc": grid[best]}
    out["spread"] = [max(abs(grid[p][-1][c] - grid[best][-1][c]) for p in region) for c in range(nc)]
    out["err"] = [max(out["delta"][c], out["sigma"][c], out["spread"][c]) for c in range(nc)]
    return out


def record(s, c=0, dfp=0.0):
    """one quantity of a selection: value, total error (resummation and fixed point) and their parts"""
    return {"value": s["value"][c], "err": s["err"][c] + dfp, "delta": s["delta"][c], "sigma": s["sigma"][c],
            "spread": s["spread"][c], "dfp": dfp, "b": s["b"], "alpha": s["alpha"],
            "trunc": [t[c] for t in s["trunc"]], "region": len(s["region"])}


# ------------------------------------------------------------------------------------------------- parallel scans
POOL = None


def pmap(fn, tasks):
    if POOL is None:
        return [fn(t) for t in tasks]
    return POOL.map(fn, tasks, chunksize=1)


def _fp_row(task):
    f, N, L, j, x0 = task
    F = Field(f, N, L)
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
    f, N, L, j, u, v = task
    F = Field(f, N, L)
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
    X, N, K, j, u, v, slope = task
    alpha = RS.ALPHA_GRID[j]
    out = {}
    for i, b in enumerate(RS.B_GRID):
        try:
            if slope:                       # d/du along vbar = 0, or d/dv on the axis ubar = 0
                h = 1e-5
                p, m = ((resum_at(X, N, 0, v + h, b, alpha, K), resum_at(X, N, 0, v - h, b, alpha, K)) if u == 0 else
                        (resum_at(X, N, u + h, v, b, alpha, K), resum_at(X, N, u - h, v, b, alpha, K)))
                t = [(x - y) / (2 * h) for x, y in zip(p, m)]
            else:
                t = resum_at(X, N, u, v, b, alpha, K)
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        last = [(x,) for x in t[-3:]]
        if all(math.isfinite(x[0]) for x in last):
            out[(i, j)] = last
    return out


def _zero_row(task):
    F, a, x0, j = task
    alpha = RS.ALPHA_GRID[j]
    K = len(F) - 1
    out = {}
    for i, b in enumerate(RS.B_GRID):
        try:
            out[(i, j)] = [(zero1(F, a, b, alpha, k, x0, x0 + 0.06),) for k in range(K - 2, K + 1)]
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
    return out


def scan(row, args):
    grid = {}
    for r in pmap(row, [args[:3] + (j,) + args[3:] for j in range(len(RS.ALPHA_GRID))]):
        grid.update(r)
    return grid


# ------------------------------------------------------------------------------------------------- the analyses
def fp_set(grid, sel):
    """the fixed points that make the uncertainty of the fixed point: R, the neighbourhood of the central point, and
    the two lower truncations there"""
    pts = [grid[p][-1] for p in sel["region"]] + [grid[q][-1] for q in box(sel["best"]) if q in grid]
    return pts + list(grid[sel["best"]][:2])


def at_point(X, N, K, u, v, pts, slope=False):
    """the scan of X (or of its slope) at (u, v), the selection, and the largest change at the central parameters
    over the alternative fixed points pts"""
    s = select(scan(_val_row, (X, N, K, u, v, slope)))
    b, al = s["b"], s["alpha"]
    dfp = 0.0
    for (uu, vv) in pts:
        try:
            if slope:
                h = 1e-5
                p, m = ((resum_at(X, N, 0, vv + h, b, al, K), resum_at(X, N, 0, vv - h, b, al, K)) if uu == 0 else
                        (resum_at(X, N, uu + h, vv, b, al, K), resum_at(X, N, uu - h, vv, b, al, K)))
                x = (p[-1] - m[-1]) / (2 * h)
            else:
                x = resum_at(X, N, uu, vv, b, al, K)[-1]
        except (ValueError, ZeroDivisionError):
            continue
        dfp = max(dfp, abs(x - s["value"][0]))
    return record(s, 0, dfp)


def invert(r):
    """nu = 1/(1/nu): value and errors"""
    sc = r["value"] ** -2
    out = dict(r, value=1 / r["value"], trunc=[1 / x for x in r["trunc"]])
    for k in ("err", "delta", "sigma", "spread", "dfp"):
        out[k] = r[k] * sc
    return out


def exponents(f, N, L, u, v, pts):
    """eta, and nu from 1/nu with the series of nu as a second determination, at (u, v)"""
    nu = invert(at_point(f["inu"], N, L, u, v, pts))
    nd = at_point(f["nu"], N, L, u, v, pts)
    d = abs(nu["value"] - nd["value"])
    nu["direct"] = nd["value"]
    if d > nu["err"] - nu["dfp"]:
        nu["err"] = d + nu["dfp"]
    return {"eta": at_point(f["eta"], N, L, u, v, pts), "nu": nu}


def analyse_cubic(f, N, L, x0):
    f = cut(f, L)
    grid = scan(_fp_row, (f, N, L, x0))
    sel = select(grid)
    u, v = sel["value"]
    pts = fp_set(grid, sel)
    res = {"ustar": record(sel, 0), "vstar": record(sel, 1)}
    og = scan(_om_row, (f, N, L, u, v))
    F = Field(f, N, L)
    for c, name in ((0, "omega1"), (1, "omega2")):
        s = select(og, comps=[c])
        dfp = max(abs(F.omega(uu, vv, s["b"], s["alpha"])[-1][c] - s["value"][c]) for (uu, vv) in pts)
        res[name] = record(s, c, dfp)
    res.update(exponents(f, N, L, u, v, pts))
    res["pts"] = pts
    return res


def analyse_on(f, N, L):
    """the O(N) fixed point: ubar* (the zero of beta(ubar, 0)), omega2 = G_v(ubar*, 0) and from the slope of
    ubar G_v (shift)"""
    f = cut(f, L)
    beta = [f["beta_u"][k][0] for k in range(L + 2)]
    sel = select(scan(_zero_row, (beta, a_ray(N, 0.0), 1.38)))
    u, du = sel["value"][0], sel["err"][0]
    pts = [(u + du, 0.0), (u - du, 0.0)]
    Gv = [[f["Gv"][i][0] if j == 0 else 0.0 for j in range(L + 1 - i)] for i in range(L + 1)]
    res = {"ustar": record(sel), "omega2": at_point(Gv, N, L, u, 0.0, pts)}
    Gs = [[Gv[i - 1][0] if (j == 0 and i >= 1) else 0.0 for j in range(L + 2 - i)] for i in range(L + 2)]
    r = at_point(Gs, N, L + 1, u, 0.0, pts)
    res["omega2_shift"] = dict(r, **{k: r[k] / u for k in ("value", "err", "delta", "sigma", "spread", "dfp")})
    return res


def analyse_ising(f, L):
    """the Ising fixed point (0, vbar*): vbar*, omega1 (the slope of beta_vbar), omega2 = G_u(0, vbar*) (and from the
    series vbar G_u), eta, nu"""
    f = cut(f, L)
    beta = [f["beta_v"][0][k] for k in range(L + 2)]
    sel = select(scan(_zero_row, (beta, A1, 1.38)))
    g, dg = sel["value"][0], sel["err"][0]
    pts = [(0.0, g + dg), (0.0, g - dg)]
    N = 3                                   # irrelevant on the axis ubar = 0
    res = {"vstar": record(sel), "omega2": at_point(f["Gu"], N, L, 0.0, g, pts)}
    Gs = [[f["Gu"][0][j - 1] if (i == 0 and j >= 1) else 0.0 for j in range(L + 2 - i)] for i in range(L + 2)]
    r = at_point(Gs, N, L + 1, 0.0, g, pts)
    res["omega2_shift"] = dict(r, **{k: r[k] / g for k in ("value", "err", "delta", "sigma", "spread", "dfp")})
    res["omega1"] = at_point(f["beta_v"], N, L + 1, 0.0, g, pts, slope=True)
    res.update(exponents(f, N, L, 0.0, g, pts))
    return res


def _diff_row(task):
    X, N, L, j, pc, po, inverse = task
    alpha = RS.ALPHA_GRID[j]
    out = {}
    for i, b in enumerate(RS.B_GRID):
        try:
            c = resum_at(X, N, pc[0], pc[1], b, alpha, L)[-3:]
            o = resum_at(X, N, po[0], po[1], b, alpha, L)[-3:]
            out[(i, j)] = [((1 / x - 1 / y) if inverse else (x - y),) for x, y in zip(c, o)]
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
    return out


def difference(f, N, L, cub, on):
    """nu and eta at the cubic fixed point minus the O(N) one, with the same (b, alpha) for both, scanned and selected
    as one quantity; the uncertainties of both fixed points are added"""
    f = cut(f, L)
    pc, po = (cub["ustar"]["value"], cub["vstar"]["value"]), (on["ustar"]["value"], 0.0)
    du = on["ustar"]["err"]
    out = {}
    for name, key, inverse in (("nu", "inu", True), ("eta", "eta", False)):
        s = select(scan(_diff_row, (f[key], N, L, pc, po, inverse)))

        def val(p, q):
            x = resum_at(f[key], N, p[0], p[1], s["b"], s["alpha"], L)[-1]
            y = resum_at(f[key], N, q[0], q[1], s["b"], s["alpha"], L)[-1]
            return (1 / x - 1 / y) if inverse else (x - y)
        d0 = s["value"][0]
        dfp = (max(abs(val(p, po) - d0) for p in cub["pts"]) +
               max(abs(val(pc, (po[0] + e, 0.0)) - d0) for e in (du, -du)))
        out[name] = record(s, 0, dfp)
    return out


def nc(on, L):
    """N_c from the central omega2(N) at the O(N) fixed point, linear between the two N that bracket its zero; error:
    the error of omega2 at the nearer one over the slope; statistical: that of omega2 at N = 3 over the slope; also
    the same from the series ubar G_v (shift)"""
    pts = [(N, on["%g" % N][str(L)]) for N in NC_GRID]
    out = {}
    for key in ("omega2", "omega2_shift"):
        for (N0, r0), (N1, r1) in zip(pts, pts[1:]):
            w0, w1 = r0[key]["value"], r1[key]["value"]
            if w0 * w1 <= 0:
                sl = (w1 - w0) / (N1 - N0)
                x = N0 - w0 / sl
                if key == "omega2":
                    e = (r0 if abs(x - N0) < abs(x - N1) else r1)[key]["err"] / abs(sl)
                    st = on["3"][str(L)]["stat"]["omega2"] / abs(sl)
                    out.update({"value": x, "err": e, "stat": st, "slope": sl})
                else:
                    out["shift"] = x
    return out


# ------------------------------------------------------------------------------------------------- statistics
def _draw_cubic(task):
    f, N, L, cen = task
    f = cut(f, L)
    F = Field(f, N, L)
    fp = F.fp(cen["fp"][0], cen["fp"][1], F.K, cen["x"])
    if fp is None:
        return None
    u, v = fp
    out = {"ustar": u, "vstar": v}
    for c, name in ((0, "omega1"), (1, "omega2")):
        out[name] = F.omega(u, v, *cen[name])[-1][c]
    out["eta"] = resum_at(f["eta"], N, u, v, cen["eta"][0], cen["eta"][1], L)[-1]
    out["nu"] = 1 / resum_at(f["inu"], N, u, v, cen["nu"][0], cen["nu"][1], L)[-1]
    return out


def _draw_on(task):
    f, N, L, cen = task
    f = cut(f, L)
    beta = [f["beta_u"][k][0] for k in range(L + 2)]
    try:
        u = zero1(beta, a_ray(N, 0.0), cen["ustar"][0], cen["ustar"][1], L + 1, cen["x"] - 0.03, cen["x"] + 0.03)
    except ValueError:
        return None
    Gv = [[f["Gv"][i][0] if j == 0 else 0.0 for j in range(L + 1 - i)] for i in range(L + 1)]
    return {"ustar": u, "omega2": resum_at(Gv, N, u, 0.0, cen["omega2"][0], cen["omega2"][1], L)[-1]}


def statistics(draws, N, L, res, kind):
    """the standard deviation over the draws of every quantity, each draw resummed with the central parameters"""
    if kind == "cubic":
        cen = {"fp": (res["ustar"]["b"], res["ustar"]["alpha"]), "x": (res["ustar"]["value"], res["vstar"]["value"])}
        names, fn = ("omega1", "omega2", "eta", "nu"), _draw_cubic
    else:
        cen = {"x": res["ustar"]["value"], "ustar": (res["ustar"]["b"], res["ustar"]["alpha"])}
        names, fn = ("omega2",), _draw_on
    for nm in names:
        cen[nm] = (res[nm]["b"], res[nm]["alpha"])
    vals = [x for x in pmap(fn, [(d, N, L, cen) for d in draws]) if x is not None]
    out = {"draws": len(vals)}
    for k in sorted(vals[0]):
        x = [d[k] for d in vals]
        m = sum(x) / len(x)
        out[k] = math.sqrt(sum((y - m) ** 2 for y in x) / (len(x) - 1))
    return out


# ------------------------------------------------------------------------------------------------- CPV's procedure
def cpv_params(c):
    a0, b0 = c
    return [(a0 + da, b0 + db) for da in (-2, -1, 0, 1, 2) for db in (-3, -2, -1, 0, 1, 2, 3)]


def E(X, N, p, u, v, alpha, b):
    return resum_at(X, N, u, v, b, alpha, p)[p]


def deriv_u(X):
    K = len(X) - 1
    return [[(i + 1) * X[i + 1][j] if i + 1 + j <= K else 0.0 for j in range(K + 1 - i)] for i in range(K + 1)]


def deriv_v(X):
    K = len(X) - 1
    return [[(j + 1) * X[i][j + 1] if i + j + 1 <= K else 0.0 for j in range(K + 1 - i)] for i in range(K + 1)]


def mean_sd(x):
    m = sum(x) / len(x)
    return [m, math.sqrt(sum((y - m) ** 2 for y in x) / max(1, len(x) - 1))]


def cpv_ustar(f, N, p, alpha, b):
    Gu = [f["Gu"][k][0] for k in range(p + 1)]
    try:
        return zero1(Gu, a_ray(N, 0.0), b, alpha, p, 1.3, 1.45)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def cpv_omega2(f, N, p, u, alpha, b):
    return resum([f["Gv"][k][0] for k in range(p + 1)], a_ray(N, 0.0), b, alpha, u)[p]


def _cpv_on(task):
    f, N, p, q1 = task
    u = cpv_ustar(f, N, p, *q1)
    return None if u is None else (u, [cpv_omega2(f, N, p, u, *q2) for q2 in cpv_params(CPV_BOX_ON[N])])


def cpv_on(f, N, p):
    res = [r for r in pmap(_cpv_on, [(f, N, p, q1) for q1 in cpv_params(CPV_BOX_ON[N])]) if r is not None]
    return {"ustar": mean_sd([u for u, w in res]), "omega2": mean_sd([x for u, w in res for x in w]),
            "combinations": sum(len(w) for u, w in res)}


def _cpv_nc(task):
    fs, p, q1, q2 = task
    vals = []
    for N, f in zip(CPV_NC_GRID, fs):
        u = cpv_ustar(f, N, p, *q1)
        if u is None:
            return None
        vals.append(cpv_omega2(f, N, p, u, *q2))

    def P(x):
        s = 0.0
        for i, Ni in enumerate(CPV_NC_GRID):
            w = 1.0
            for j, Nj in enumerate(CPV_NC_GRID):
                if j != i:
                    w *= (x - Nj) / (Ni - Nj)
            s += w * vals[i]
        return s
    lo, hi = CPV_NC_GRID[0], CPV_NC_GRID[-1]
    if P(lo) * P(hi) > 0:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if P(lo) * P(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def cpv_nc(S, p):
    fs = [S.central(N) for N in CPV_NC_GRID]
    P = cpv_params(CPV_BOX_ON[3])
    x = [r for r in pmap(_cpv_nc, [(fs, p, q1, q2) for q1 in P for q2 in P]) if r is not None]
    return {"Nc": mean_sd(x), "combinations": len(x)}


def _cpv_cubic(task):
    f, N, p, q1, q2, x0 = task
    Gu, Gv = f["Gu"], f["Gv"]
    u, v = x0
    h = 1e-7
    for _ in range(60):
        try:
            F0 = (E(Gu, N, p, u, v, *q1), E(Gv, N, p, u, v, *q2))
            Fu = (E(Gu, N, p, u + h, v, *q1), E(Gv, N, p, u + h, v, *q2))
            Fv = (E(Gu, N, p, u, v + h, *q1), E(Gv, N, p, u, v + h, *q2))
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
        J = [[(Fu[0] - F0[0]) / h, (Fv[0] - F0[0]) / h], [(Fu[1] - F0[1]) / h, (Fv[1] - F0[1]) / h]]
        det = J[0][0] * J[1][1] - J[0][1] * J[1][0]
        if det == 0 or not math.isfinite(det):
            return None
        du = -(J[1][1] * F0[0] - J[0][1] * F0[1]) / det
        dv = -(-J[1][0] * F0[0] + J[0][0] * F0[1]) / det
        s = math.hypot(du, dv)
        if s > 0.1:
            du, dv = 0.1 * du / s, 0.1 * dv / s
        u, v = u + du, v + dv
        if abs(u - x0[0]) > 0.8 or abs(v - x0[1]) > 0.8 or u <= 0:
            return None
        if s < 1e-11:
            break
    else:
        return None
    try:
        O11 = E(deriv_u(f["beta_u"]), N, p, u, v, *q1)
        O22 = E(deriv_v(f["beta_v"]), N, p, u, v, *q2)
        O12 = u * E(deriv_v(Gu), N, p - 1, u, v, *q1)
        O21 = v * E(deriv_u(Gv), N, p - 1, u, v, *q2)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    tr, det = O11 + O22, O11 * O22 - O12 * O21
    r = math.sqrt(max(tr * tr / 4 - det, 0.0))
    return (u, v, tr / 2 + r, tr / 2 - r)


def cpv_cubic(f, N, p):
    P = cpv_params(CPV_BOX_CUBIC[N])
    res = [r for r in pmap(_cpv_cubic, [(f, N, p, q1, q2, START[N]) for q1 in P for q2 in P]) if r is not None]
    return dict({k: mean_sd([r[c] for r in res]) for c, k in enumerate(("ustar", "vstar", "omega1", "omega2"))},
                combinations=len(res))


# ------------------------------------------------------------------------------------------------- the run
def run(sums, ndraw=DRAWS, seed=SEED, log=print):
    S = Series(sums)
    out = {"method": {"b": [RS.B_GRID[0], RS.B_GRID[-1]], "alpha": [RS.ALPHA_GRID[0], RS.ALPHA_GRID[-1]],
                      "step": 0.5, "a": A1, "draws": ndraw, "seed": seed, "loops": list(LS),
                      "Ising": {"nu": NU_I, "eta": ETA_I}},
           "ising": {}, "on": {}, "cubic": {}, "diff": {"3": {}}, "nc": {}, "controls": {}, "cpv": {}}
    f1 = S.central(1)
    for L in LS:
        out["ising"][str(L)] = analyse_ising(f1, L)
        log("ising L=%d done" % L)
    for N in NS:
        f, draws = S.central(N), S.draws(N, ndraw, seed)
        out["on"]["%g" % N], out["cubic"]["%g" % N] = {}, {}
        for L in LS:
            on = analyse_on(f, N, L)
            on["stat"] = statistics(draws, N, L, on, "on")
            out["on"]["%g" % N][str(L)] = on
            c = analyse_cubic(f, N, L, START[N])
            if N != 2:
                c["stat"] = statistics(draws, N, L, c, "cubic")
            if N == 3:
                out["diff"]["3"][str(L)] = difference(f, N, L, c, on)
            c.pop("pts")
            out["cubic"]["%g" % N][str(L)] = c
            log("N=%g L=%d done" % (N, L))
    for N in NC_GRID:
        if "%g" % N in out["on"]:
            continue
        f = S.central(N)
        out["on"]["%g" % N] = {str(L): analyse_on(f, N, L) for L in LS}
        log("O(N) N=%g done" % N)
    for L in LS:
        out["nc"][str(L)] = nc(out["on"], L)
    finf, worst = S.limit()
    out["cubic"]["inf"] = {}
    for L in LS:
        c = analyse_cubic(finf, "inf", L, START["inf"])
        c.pop("pts")
        out["cubic"]["inf"][str(L)] = c
    log("N=inf done")
    out["controls"] = controls(out, worst)
    for p in CPV_P:
        r = {"on": {"%g" % N: cpv_on(S.central(N), N, p) for N in sorted(CPV_BOX_ON)}, "nc": cpv_nc(S, p),
             "cubic": {"%g" % N: cpv_cubic(S.central(N), N, p) for N in sorted(CPV_BOX_CUBIC)}}
        out["cpv"][str(p)] = r
        log("CPV p=%d done" % p)
    return out


def controls(out, worst):
    """the exact controls: N = 2 (cubic = Ising mapped), the Ising omega2, N = infinity"""
    n2 = {}
    for L in LS:
        c, I = out["cubic"]["2"][str(L)], out["ising"][str(L)]
        g = I["vstar"]["value"]
        n2[str(L)] = {"ustar": c["ustar"]["value"] - 5 * g / 3, "vstar": c["vstar"]["value"] + g,
                      "omega1": c["omega1"]["value"] - I["omega1"]["value"],
                      "omega2": c["omega2"]["value"] - I["omega2_shift"]["value"],
                      "eta": c["eta"]["value"] - I["eta"]["value"], "nu": c["nu"]["value"] - I["nu"]["value"],
                      "same_parameters": all(c[k]["b"] == I[k]["b"] and c[k]["alpha"] == I[k]["alpha"]
                                             for k in ("eta", "nu"))}
    return {"N2": n2,
            "Ising": {"omega2_exact": 3 - 2 / NU_I},
            "inf": {"nu_exact": NU_I / (1 - ALPHA_I), "omega2_exact": ALPHA_I / NU_I, "eta_exact": ETA_I,
                    "extrapolation": worst}}


# ------------------------------------------------------------------------------------------------- the report
def q(r):
    return RL.fmt_ve(r["value"], r["err"])


def report(res):
    P = []
    P.append("# The cubic model resummed (groups/resummation.py): errors are those of the resummation, including the "
             "fixed point; statistical standard deviations from %d draws (seed %d)" % (res["method"]["draws"],
                                                                                        res["method"]["seed"]))
    P.append("\nIsing fixed point (0, vbar*): omega2 = G_u(0, vbar*) against 3 - 2/nu_I = %.5f"
             % res["controls"]["Ising"]["omega2_exact"])
    for L in LS:
        r = res["ising"][str(L)]
        P.append("  L=%2d  vbar* %-12s omega1 %-12s omega2 %-12s (shift %s)  eta %-12s nu %s"
                 % (L, q(r["vstar"]), q(r["omega1"]), q(r["omega2"]), q(r["omega2_shift"]), q(r["eta"]), q(r["nu"])))
    for N in ("3", "4", "2", "inf"):
        P.append("\nCubic fixed point, N = %s (L: ubar*, vbar*, omega1, omega2, eta, nu; [statistical s.d.])" % N)
        for L in LS:
            r = res["cubic"][N][str(L)]
            st = r.get("stat")
            stat = "  [%s]" % " ".join("%s %.1e" % (k, st[k]) for k in sorted(st) if k != "draws") if st else ""
            P.append("  L=%2d  %s%s" % (L, "  ".join("%s %s" % (k, q(r[k])) for k in
                                                      ("ustar", "vstar", "omega1", "omega2", "eta", "nu")), stat))
        r = res["cubic"][N]["10"]
        P.append("  L=10 parts: " + "; ".join("%s b=%g alpha=%g delta %.1e sigma %.1e spread %.1e fp %.1e |R| %d"
                                              % (k, r[k]["b"], r[k]["alpha"], r[k]["delta"], r[k]["sigma"],
                                                 r[k]["spread"], r[k]["dfp"], r[k]["region"])
                                              for k in ("ustar", "vstar", "omega1", "omega2", "eta", "nu")))
    P.append("\nCubic minus O(3), the same (b, alpha):")
    for L in LS:
        d = res["diff"]["3"][str(L)]
        P.append("  L=%2d  nu %s  eta %s" % (L, q(d["nu"]), q(d["eta"])))
    P.append("\nO(N) fixed point: ubar*, omega2 = G_v(ubar*, 0) (shift: from ubar G_v)")
    for N in sorted(res["on"], key=float):
        for L in LS:
            r = res["on"][N][str(L)]
            P.append("  N=%-4s L=%2d  ubar* %-13s omega2 %-13s shift %-13s%s" % (
                N, L, q(r["ustar"]), q(r["omega2"]), q(r["omega2_shift"]),
                ("  [stat ustar %.1e omega2 %.1e]" % (r["stat"]["ustar"], r["stat"]["omega2"])) if "stat" in r else ""))
    P.append("\nN_c (omega2 = 0 at the O(N) fixed point):")
    for L in LS:
        r = res["nc"][str(L)]
        P.append("  L=%2d  N_c %s [stat %.1e]  d omega2/dN %.4f  shift %.4f" % (L, RL.fmt_ve(r["value"], r["err"]),
                                                                               r["stat"], r["slope"], r["shift"]))
    c = res["controls"]
    P.append("\nN = 2 control (the cubic fixed point is the Ising one mapped; differences):")
    for L in LS:
        d = c["N2"][str(L)]
        P.append("  L=%2d  %s  same parameters for eta, nu: %s" % (L, "  ".join(
            "%s %.1e" % (k, d[k]) for k in ("ustar", "vstar", "omega1", "omega2", "eta", "nu")), d["same_parameters"]))
    P.append("\nN = infinity control: exact nu %.5f, omega2 %.5f (extrapolation residue %.1e)"
             % (c["inf"]["nu_exact"], c["inf"]["omega2_exact"], c["inf"]["extrapolation"]))
    P.append("\nCPV's procedure (mean (standard deviation) over the combinations of their boxes):")
    for p in sorted(res["cpv"], key=int):
        r = res["cpv"][p]
        P.append("  p=%s  O(N): %s;  N_c %s (%d);  cubic: %s" % (
            p, ", ".join("N=%s ubar* %s omega2 %s" % (N, RL.fmt_ve(*x["ustar"]), RL.fmt_ve(*x["omega2"]))
                         for N, x in sorted(r["on"].items())),
            RL.fmt_ve(*r["nc"]["Nc"]), r["nc"]["combinations"],
            ", ".join("N=%s %s" % (N, " ".join("%s %s" % (k, RL.fmt_ve(*x[k]))
                                               for k in ("ustar", "vstar", "omega1", "omega2")))
                      for N, x in sorted(r["cubic"].items()))))
    return "\n".join(P) + "\n"


def jsonable(x):
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else ",".join(map(str, k))): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def main(argv):
    if not argv or argv[0] not in ("run", "report"):
        print(__doc__)
        return 2
    opts = {"--sums": os.path.join(HERE, "generated", "cubic-sums.json"),
            "--json": os.path.join(HERE, "generated", "cubic-resummation.json"),
            "--draws": str(DRAWS), "--seed": str(SEED), "--jobs": "4"}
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
    global POOL
    jobs = int(opts["--jobs"])
    if jobs > 1:
        POOL = multiprocessing.Pool(jobs)
    try:
        res = run(RG.load_sums(opts["--sums"]), int(opts["--draws"]), int(opts["--seed"]),
                  log=lambda s: sys.stderr.write(s + "\n"))
    finally:
        if POOL is not None:
            POOL.close()
            POOL.join()
    res = jsonable(res)
    tmp = opts["--json"] + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, opts["--json"])
    sys.stdout.write(report(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
# formula.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The formulas of the expansion around the instanton to two loops in any dimension d < 4 and for any N: the
# two-loop vacuum part X, the one-point function T1, the x^2 moment S1, the relative O(t) corrections w2, w4, w2p, wp
# of the discontinuities of the zero-momentum functions, and the closed forms (the closed forms of d1) of d1(beta), d1(eta_phi2),
# d1(eta), from the integrals of the instanton.  Exact rational arithmetic when the inputs are Fractions (d = 0).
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
"""formula.py -- the two-loop formulas of the expansion around the instanton, in any d and for any N (a library).

Normalisation of Malatesta, Parisi and Rizzo (MPR): S = int (1/2)(d phi)^2 + (1/2) phi^2 + (1/2) dm2 phi^2
+ (g/4)(phi.phi)^2, g = g0/6 < 0 on the instanton side, t = -g, eps = sqrt(t); instanton phi_c = (Phi/eps) n with
-Lap Phi + Phi - Phi^3 = 0, I_k = int Phi^k, A = I4/4 = int (d_1 Phi)^2, J1 = int x^2 Phi, H3 = int x^2 Phi^3.
Fluctuations phi = (Phi/eps + eta) n + sum_a xi_a e_a (a = 1 .. N-1):
  longitudinal  M   = -Lap + 1 - 3 Phi^2, propagator L = L_perp + s_t sum_mu |chi_mu><chi_mu| (translations:
                s_t = 1/A^2 is MPR's Gaussian gauge L = (M + sum |chi><chi|)^-1, s_t = 0 the delta gauge);
  transverse    M_T = -Lap + 1 - Phi^2, propagator L_T = G_T^perp + s_r |Phi><Phi| (rotations: s_r = 0 the delta
                gauge, s_r = 1/(kappa^2 I2^2) the Gaussian gauge of weight kappa, which needs the Jacobian of the gauge
                map on the coset, the "coset" term below).
Mass counterterm dm2 = c1 g + c2 g^2; MPR's choice c1 = -(N+2) G0(0), c2 = 2(N+2) K(0) (cbar1 = cbar2 = 0).

Two forms of X, T1, S1:
  unreduced()  any c1, c2 and gauge, in the integrals of L and L_T themselves (finite only for d < 2);
  reduced()    any d < 4, in H = L(x,x) - G0(0), H_T = L_T(x,x) - G0(0) and the identities L Phi = -(Phi + x.grad
               Phi)/2, L Lap Phi = -x.grad Phi/2, G_T^perp d_mu Phi = -x_mu Phi/2 (the paper's the formula of X, the formula of T1 and the formula of w2p).
The integrals are passed in a dict P (keys in the docstrings below; those of data/integrals-d1.json and
data/integrals-d3.json).  mixed=False drops the translation-rotation block of the Faddeev-Popov determinant, i.e.
replaces |det J| by the product of its diagonal elements (the two coincide in the translation block for d <= 1).
"""
import math
from fractions import Fraction as Fr

FUNCS = ("beta", "eta_phi2", "eta", "beta_test", "eta_phi2_test")       # the five d1 of the paper


def _ratio(exact):
    return (lambda a, b: Fr(a, b)) if exact else (lambda a, b: a / b)


def bd(d):
    """B_d = int d^dp/(2 pi)^d (p^2 + 1)^-2 = Gamma(2 - d/2)/(4 pi)^(d/2): 1, 1/4 (exact), 1/(4 pi), 1/(8 pi)"""
    if d == 0:
        return Fr(1)
    if d == 1:
        return Fr(1, 4)
    return math.gamma(2 - d / 2) / (4 * math.pi) ** (d / 2)


# ------------------------------------------------------------------------------------------------- unreduced form
def unreduced(N, d, P, c1, c2, mixed=True):
    """X, T1, S1 for any counterterm c1, c2 and any gauge.  P: A, I1, I2 and, with Ld = L(x,x), LTd = L_T(x,x),
    G = G0(0): VLL = int(Ld^2 - G^2), VLT = int(Ld LTd - G^2), VTT = int(LTd^2 - G^2), EL = int(Ld - G),
    ET = int(LTd - G); the Gram matrix g_XY = int int X L Y of a = Phi Ld, b = Phi LTd, P = Phi, D = Lap Phi (keys
    g_aa, g_ab, g_bb, g_aP, g_bP, g_aD, g_bD, g_PP, g_PD, g_DD); SunL = int int Phi L^3 Phi, SunT = int int Phi L L_T^2
    Phi; trB2 = <tr B^2>; cTc = <d_1 Phi|L_T|d_1 Phi>; PTP = <Phi|L_T|Phi>; with u = L 1: uA, uB, uP, uD = int u (a, b,
    Phi, Lap Phi); F2 = int(u - 1), F2T = int(u_T - 1); with v2 = L x^2: x2A, x2B, x2P, x2D = int v2 (a, b, Phi,
    Lap Phi); Q2, Q2T = int int (x-y)^2 (L - G0), (L_T - G0)."""
    A, I2 = P["A"], P["I2"]
    alpha = c1 + (N - 1) / I2                      # coefficient of Phi in the linear source
    co = {"a": 3, "b": N - 1, "P": alpha, "D": -1 / A}   # s = 3 Phi Ld + (N-1) Phi LTd + alpha Phi - Lap Phi/A
    g = lambda x, y: P["g_" + x + y] if ("g_" + x + y) in P else P["g_" + y + x]
    keys = ("a", "b", "P", "D")
    r = {}
    r["dumbbell"] = sum(co[x] * co[y] * g(x, y) for x in keys for y in keys) / 2
    r["sunsets"] = 3 * P["SunL"] + (N - 1) * P["SunT"]
    r["V4"] = (3 * P["VLL"] + 2 * (N - 1) * P["VLT"] + (N * N - 1) * P["VTT"]) / 4
    r["ct"] = c1 / 2 * (P["EL"] + (N - 1) * P["ET"]) - c2 / 2 * I2
    # second order of ln|det J|: -tr B^2/(2A^2) - (N-1) q^2/(2 I2^2) - sum_mu,b c_mu,b^2/(A I2)
    r["jac2"] = -P["trB2"] / (2 * A * A) - (N - 1) * P["g_PP"] / (2 * I2 * I2)
    if mixed:
        r["jac2"] -= d * (N - 1) * P["cTc"] / (A * I2)
    # the Jacobian of the Gaussian rotation gauge on the coset (zero in the delta gauge, where PTP = 0)
    r["coset"] = (N - 1) * (N - 2) * P["PTP"] / (2 * I2 * I2)
    X = sum(r.values())
    T1 = 3 * P["uA"] + (N - 1) * P["uB"] + alpha * P["uP"] - P["uD"] / A
    S1 = 3 * P["x2A"] + (N - 1) * P["x2B"] + alpha * P["x2P"] - P["x2D"] / A
    return dict(X=X, T1=T1, S1=S1, F2=P["F2"], F2T=P["F2T"], Q2=P["Q2"], Q2T=P["Q2T"], parts=r)


# --------------------------------------------------------------------------------------------------- reduced form
def reduced(N, d, P, cb1=0, cb2=0, s_r=0, mixed=True):
    """X, T1, S1 in any d < 4 (the paper's the formula of X, the formula of T1 and the formula of w2p).  P: A, I1, I2, J1 and, with H = L(x,x) - G0(0),
    H_T = L_T(x,x) - G0(0): DH, DHT, DTT = int int (Phi H) L (Phi H), (Phi H) L (Phi H_T), (Phi H_T) L (Phi H_T);
    PH, PT = int Phi^2 (H, H_T); KP, KT = int Phi x.grad Phi (H, H_T); SL = int int Phi [L^3 - G0^3] Phi,
    ST = int int Phi [L L_T^2 - G0^3] Phi, R = int_p Phi~^2 [K(p) - K(0)]; H2, HHT, HT2 = int H^2, H H_T, H_T^2;
    EH, EHT = int H, H_T (only if cb1 != 0); uPH, uPHT = int u Phi (H, H_T); F2, F2T; sH, sT = int x^2 L(Phi H),
    L(Phi H_T); Q2, Q2T.  cb1, cb2: c1 + (N+2) G0(0), c2 - 2(N+2) K(0) (0 for MPR's counterterm).  s_r: the Gaussian
    rotation gauge (0: delta); the transverse integrals must then be those of L_T = G_T^perp + s_r |Phi><Phi|."""
    q = _ratio(isinstance(P["A"], Fr))
    A, I1, I2, J1 = P["A"], P["I1"], P["I2"], P["J1"]
    al = cb1 + (N - 1) / I2
    r = {}
    r["dumbbell_hh"] = q(9, 2) * P["DH"] + 3 * (N - 1) * P["DHT"] + q((N - 1) ** 2, 2) * P["DTT"]
    Ph = 3 * (P["PH"] + P["KP"]) + (N - 1) * (P["PT"] + P["KT"])     # int Phi h (Phi + x.grad Phi)
    Kh = 3 * P["KP"] + (N - 1) * P["KT"]                                # int Phi h x.grad Phi
    r["dumbbell_hs"] = -al / 2 * Ph + Kh / (2 * A)
    r["sunsets"] = 3 * P["SL"] + (N - 1) * P["ST"] + (N + 2) * P["R"]
    r["V4"] = (3 * P["H2"] + 2 * (N - 1) * P["HHT"] + (N * N - 1) * P["HT2"]) / 4
    # the Jacobian: -d(d-1)/(4A) = <e2(B)>/A^2; -d(N-1)/(2A) = the mixed block -d(N-1)/(4A) and the cross term of the
    # two linear sources; (d-2)(N-1)(N-2)/(8 I2) = the q^2 term and the (N-1)^2 part of the source
    r["jacobian"] = -q(d * (d - 1), 4) / A - q(d * (N - 1), 2 if mixed else 4) / A + q((d - 2) * (N - 1) * (N - 2), 8) / I2
    r["cbar"] = 0
    if cb1 != 0 or cb2 != 0:
        r["cbar"] = (cb1 / 2 * (P["EH"] + (N - 1) * P["EHT"]) - cb2 / 2 * I2 + q(d - 2, 8) * I2 * cb1 * cb1
                     + q((d - 2) * (N - 1), 4) * cb1 - q(d, 4) * cb1 * I2 / A)
    r["coset"] = q((N - 1) * (N - 2), 2) * s_r
    X = sum(r.values())
    T1 = 3 * P["uPH"] + (N - 1) * P["uPHT"] - q(d, 2) * I1 / A + al * q(d - 1, 2) * I1
    S1 = 3 * P["sH"] + (N - 1) * P["sT"] + al * q(d + 1, 2) * J1 - q(d + 2, 2) * J1 / A
    return dict(X=X, T1=T1, S1=S1, F2=P["F2"], F2T=P["F2T"], Q2=P["Q2"], Q2T=P["Q2T"], parts=r)


# ------------------------------------------------------------------------------------------------------- the w's
def ws(N, d, P, R):
    """The relative O(t) corrections of the discontinuities (component 1, averaged over O(N)):
      Im W2      ~ (I1^2/N) t^-b0 e^-A/t [1 + w2 t],  b0 = (N+1+d)/2
      Im W4      ~ (I1^2/N) (3 I1^2/(N+2)) t^-(b0+1) e^-A/t [1 + w4 t]
      Im dW2/dp2 ~ -(I1 J1/(N d)) t^-b0 e^-A/t [1 + w2p t]
    and wp = (J1 w2p - 2 d I1 w2)/H3, that of Im dGamma^(2)/dp^2 when Gamma2 = 1 + O(x^3).  R: unreduced or reduced."""
    I1 = P["I1"]
    X, T1 = R["X"], R["T1"]
    w2 = X + 2 * T1 / I1 + (R["F2"] + (N - 1) * R["F2T"]) / I1 ** 2
    w4 = X + 4 * T1 / I1 + (6 * R["F2"] + 2 * (N - 1) * R["F2T"]) / I1 ** 2
    out = dict(X=X, T1=T1, w2=w2, w4=w4)
    if d > 0:
        J1, H3 = P["J1"], P["H3"]
        out["S1"] = R["S1"]
        out["w2p"] = X + T1 / I1 + R["S1"] / J1 + (R["Q2"] + (N - 1) * R["Q2T"]) / (2 * I1 * J1)
        out["wp"] = (J1 * out["w2p"] - 2 * d * I1 * w2) / H3
    return out


# ---------------------------------------------------------------------------------------- the closed (R1)-(R3)
def closed(N, d, P, w, Bd, beta3, eta2):
    """d1 of beta, eta_phi2 and (if wp is known) eta, Eqs. (R1)-(R3), for MPR's counterterm: the paper scheme with
    its two-loop coefficients beta3, eta2 of beta(ubar) and eta(ubar); the test scheme with eta2 = 0 and the
    test-scheme beta3 (= paper beta3 - 2 eta2)."""
    q = _ratio(isinstance(P["A"], Fr))
    A, I1 = P["A"], P["I1"]
    u1 = (N + 8) * Bd
    At = A * u1
    b = q(N + 3 + d, 2)
    eps = 4 - d
    eps1 = -q(eps * (N + 2), N + 8)
    pert = At ** 2 * (beta3 / (2 * eps) - eta2 / 4)
    out = {"beta": A * w["w4"] + (b + 1) * (At - 1) + pert,
           "eta_phi2": A * w["w2"] + (b + 1) * At - 2 * b - q(d - 2, eps)
           + eps1 * At * I1 ** 2 / ((N + 2) * eps ** 2 * A ** 2) + pert,
           "pert": pert}
    if "wp" in w:
        be = b - 1
        comp = -d * eta2 * u1 ** 2 * I1 ** 3 / (eps * (N + 2) * P["H3"])
        out["eta"] = A * w["wp"] + (be + 1) * At - be + comp + pert
    return out


def pert_d3(N):
    """the paper-scheme beta3, eta2, eps1 of beta(ubar), eta(ubar), eta_phi2(ubar) in d = 3 (exact)"""
    return Fr(-4 * (190 + 41 * N), 27 * (N + 8) ** 2), Fr(8 * (N + 2), 27 * (N + 8) ** 2), Fr(-(N + 2), N + 8)


def pert_d1(N):
    """the paper-scheme beta3, eta2, eps1 in d = 1 (exact): beta3(test) = -28(5N+22)/(3(N+8)^2) = beta3 - 2 eta2"""
    e2 = Fr(16 * (N + 2), 9 * (N + 8) ** 2)
    return Fr(-28 * (5 * N + 22), 3 * (N + 8) ** 2) + 2 * e2, e2, Fr(-3 * (N + 2), N + 8)


def d1s(N, d, P, beta3, eta2, s_r=0, mixed=True):
    """MPR's counterterm, reduced form: the five d1 of the paper (paper scheme; beta and eta_phi2 also in the test
    scheme) and X, T1, S1, w2, w4, w2p, wp, A X, pert (paper scheme)"""
    R = reduced(N, d, P, 0, 0, s_r=s_r, mixed=mixed)
    w = ws(N, d, P, R)
    Bd = bd(d)
    cp = closed(N, d, P, w, Bd, beta3, eta2)
    ct = closed(N, d, P, w, Bd, beta3 - 2 * eta2, 0 * eta2)
    out = dict(w, beta=cp["beta"], eta_phi2=cp["eta_phi2"], beta_test=ct["beta"], eta_phi2_test=ct["eta_phi2"],
               AX=P["A"] * R["X"], pert=cp["pert"])
    if "eta" in cp:
        out["eta"] = cp["eta"]
    return out


def free_energy_dn(A, b, w1, w2, w3):
    """the formula of the d_n for the free energy: d1, d2, d3 from its relative corrections omega_1..3 (the
    discontinuity 1 + omega_1 t + omega_2 t^2 + omega_3 t^3 relative to one loop), the action Atilde = A and b = (d + N -
    3)/2; any numeric type (paper.py in floats, check L20 in Decimals)"""
    return [A * w1, A ** 2 * w2 - b * A * w1, A ** 3 * w3 - (2 * b - 1) * A ** 2 * w2 + b ** 2 * A * w1]

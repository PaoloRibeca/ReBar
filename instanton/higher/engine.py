#!/usr/bin/env python3
# engine.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The one-instanton transseries engine of ../transseries.py extended to any order in 1/k: the higher corrections d1,
# d2, d3, ... of the large-order ratios of beta, eta_phi2 (test and paper schemes) and eta (paper scheme) from the
# discontinuities of W2, W4 and dW2/dp^2 to the order wanted, the inverse map from the d's to the relative corrections
# w^(n) of a bare function, and the map of the discontinuities and of the perturbative series under a mass counterterm
# (a library).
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
"""engine.py -- the large-order corrections d1 ... d_nmax from the one-instanton algebra (a library).

transseries.py (the d1 code of the paper) is exact to every order in t at the one-instanton level: a function is a
pair of a perturbative series in the bare coupling x and a discontinuity e^(-A/t) t^(-beta0) sum_j c_j t^j (Tr), and
compose() returns the discontinuity of f(u) in the renormalised coupling, e^(-At/v) v^(-b') sum_n c_n v^n, v = -u.
What it lacks is the extraction of the higher corrections from that discontinuity.  With omega_n = c_n/c_0 the
dispersion relation f_k = (1/pi) int du Im f(u)/u^(k+1) gives
    f_k ~ (-1)^(k+1) At^(-k-b') Gamma(k+b') sum_n omega_n At^n Gamma(k+b'-n)/Gamma(k+b'),
    Gamma(k+b'-n)/Gamma(k+b') = 1/((k+b'-1)(k+b'-2)...(k+b'-n)),
so that r_k = f_k/(c (-a)^k Gamma(k+b+1)) = 1 + d1/k + d2/k^2 + ... with b' = b+1 and
    d1 = At omega_1,   d2 = At^2 omega_2 - b At omega_1,   ...   (ratio_corrections, any order).
dn_all() returns d1..d_nmax of beta, eta_phi2 (test and paper schemes) and eta (paper), any d, any N, exactly
(Fraction) when the inputs are exact; its inputs are the discontinuities of W2, W4, dW2/dp^2 with nmax + 1 terms
each and the perturbative series (P orders: P >= 8 for d2, P >= 10 for d3, P >= 12 for d4).  counterterm_tr() maps the
discontinuity of a bare function at m0 = 1 to that of the theory with the mass counterterm m0^2 = 1 + c1 x + c2 x^2
(dimensional scaling, any d); counterterm_series() does the same for the perturbative Gamma2, Gamma4,
dGamma^(2)/dp^2 and C.  set_P() sets the number of perturbative orders of the underlying transseries module;
use_float_pow() makes its ps_pow accept floating-point series whose constant term is 1 up to rounding.
"""
import os
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import transseries as TS  # noqa: E402

Tr, Dual, functions, compose = TS.Tr, TS.Dual, TS.functions, TS.compose


def set_P(p):
    TS.P = p


def ps(c):
    return TS.ps(c)


_ps_pow = TS.ps_pow


def _ps_pow_float(a, r):
    """transseries.ps_pow for floats whose a[0] is 1 up to rounding"""
    if isinstance(a[0], float) and a[0] != 1 and abs(a[0] - 1) < 1e-12:
        s = a[0]
        b = _ps_pow([x / s for x in a], r)
        return [x * s ** r for x in b]
    return _ps_pow(a, r)


def use_float_pow():
    TS.ps_pow = _ps_pow_float


def omegas(trv, nmax):
    """(b', [1, omega_1, ..., omega_nmax]) of a discontinuity in v, e^(-At/v) v^(-b') c_0 sum_n omega_n v^n"""
    jm = trv.jmin()
    assert jm + nmax <= trv.jv, "not enough orders: %d terms known, %d wanted" % (trv.jv - jm + 1, nmax + 1)
    c0 = trv.c[jm]
    return trv.beta0 - jm, [trv.c.get(jm + n, 0) / c0 for n in range(nmax + 1)]


def ratio_corrections(At, bp, om, b=None):
    """[d1, ..., d_nmax] of r_k = f_k/(c (-a)^k Gamma(k+b+1)), a = 1/At, from f_k ~ Gamma(k+b') At^-k sum_n om_n
    At^n Gamma(k+b'-n)/Gamma(k+b'); b' = b+1 is required (b defaults to b'-1).  Gamma(k+b'-n)/Gamma(k+b') =
    y^n prod_(i=1..n) 1/(1+(b'-i) y), y = 1/k."""
    nmax = len(om) - 1
    if b is None:
        b = bp - 1
    assert bp - b - 1 == 0, "the exponent b' = %s is not b + 1 = %s" % (bp, b + 1)
    d = [0] * (nmax + 1)
    for n in range(1, nmax + 1):
        L = nmax - n
        s = [Fr(1) if not isinstance(At, float) else 1.0] + [0] * L
        for i in range(1, n + 1):
            c = bp - i
            inv = [(-c) ** m for m in range(L + 1)]
            s = [sum(s[l] * inv[m - l] for l in range(m + 1)) for m in range(L + 1)]
        e = om[n] * At ** n
        for m in range(L + 1):
            d[n + m] += e * s[m]
    return d[1:]


def dn_of(trv, nmax=2, b=None):
    """([d1, ..., d_nmax], b') of a discontinuity in v (r_k normalised with Gamma(k+b+1), b = b'-1 by default)"""
    bp, om = omegas(trv, nmax)
    return ratio_corrections(trv.A, bp, om, b), bp


def dn_all(d, nk, g2, g4, C, dW2, dW4, g2p=None, dW2p=None, nmax=2):
    """{(scheme, function): ([d1, ..., d_nmax], b', perturbative series of the function in ubar)}"""
    res = {}
    for scheme, (U, beta, etap, eta) in TS.functions(d, nk, g2, g4, C, dW2, dW4, g2p, dW2p).items():
        for name, F in (("beta", beta), ("eta_phi2", etap), ("eta", eta)):
            if F is None or (name == "eta" and (dW2p is None or g2p is None)):
                continue
            trv, pser = TS.compose(F, U)
            res[(scheme, name)] = dn_of(trv, nmax) + (pser,)
    return res


def bare_corrections(A, beta0, dlist):
    """the relative corrections [w^(1), w^(2), ...] (in t) of Im f = K t^-beta0 e^(-A/t) [1 + w1 t + w2 t^2 + ...]
    from the [d1, d2, ...] of its coefficients normalised with Gamma(k+beta0): the inverse of ratio_corrections
    (At = A, b' = beta0), whose map eps_n = omega_n A^n -> d_n is triangular with unit diagonal"""
    eps = []
    for n in range(1, len(dlist) + 1):
        om = [1] + [e / A ** (i + 1) for i, e in enumerate(eps)] + [0]
        eps.append(dlist[n - 1] - ratio_corrections(A, beta0, om)[n - 1])
    return [e / A ** (i + 1) for i, e in enumerate(eps)]


def counterterm_series(d, c1, c2, g2, g4, g2p=None):
    """Gamma2, Gamma4, dGamma^(2)/dp^2 of the theory with m0^2 = 1 + c1 x + c2 x^2 from those at m0 = 1 (dimensional
    scaling: Gamma2(m0, x) = m0^2 Gamma2(1, x/m0^(4-d)), Gamma4 = m0^(4-d) Gamma4(1, y), dGamma2/dp^2 = its value at
    y), and C = dM^2/dmu^2 = 1 + c1 (1 - eps/2) x + c2 (1 - eps) x^2, eps = 4 - d"""
    eps = Fr(4 - d) if isinstance(d, (int, Fr)) else 4 - d
    M2 = TS.ps([1, c1, c2])
    Me = TS.ps_pow(M2, eps / 2)
    y = TS.ps_mul(TS.ps([0, 1]), TS.ps_inv(Me))
    G2 = TS.ps_mul(M2, TS.ps_compose(TS.ps(g2), y))
    G4 = TS.ps_mul(Me, TS.ps_compose(TS.ps(g4), y))
    G2p = TS.ps_compose(TS.ps(g2p), y) if g2p is not None else None
    C = TS.ps([1, c1 * (1 - eps / 2), c2 * (1 - eps)])
    return G2, G4, G2p, C


def counterterm_tr(tr, d, c1, c2, p):
    """the discontinuity (Tr in t) of a function scaling as F(m0, x) = m0^-p F(1, x/m0^(4-d)) in the theory with
    m0^2 = 1 + c1 x + c2 x^2 = 1 - c1 t + c2 t^2, from that of F(1, x): with s = m0^2 and t' = t s^(-eps/2),
      t'^(-beta0+j) e^(-A/t') = t^(-beta0+j) e^(-A/t) e^(-A mu1) s^((eps beta0 - p - eps j)/2) e^(-A (mu(t) - mu1)),
    mu(t) = (s^(eps/2) - 1)/t = mu1 + mu2 t + ...; the constant e^(-A mu1) is dropped (common to every function).
    p: 2 for W2, 8 - eps for W4, 4 for dW2/dp^2, -d for the free energy density, 0 for Gamma2p."""
    P = TS.P
    eps = Fr(4 - d) if isinstance(d, (int, Fr)) else 4 - d
    s = TS.ps([1, -c1, c2])
    se = TS.ps_pow(s, eps / 2)
    mu = [se[n + 1] for n in range(P - 1)] + [0]
    ex = TS.ps_exp(TS.ps_scal([0] + mu[1:], -tr.A))
    out = {}
    jm = tr.jmin()
    for j, x in tr.c.items():
        f = TS.ps_mul(ex, TS.ps_pow(s, (eps * tr.beta0 - p - eps * j) / 2))
        for n in range(P):
            out[j + n] = out.get(j + n, 0) + x * f[n]
    return TS.Tr(tr.A, tr.beta0, out, min(tr.jv, jm + P - 1))


# ------------------------------------------------------------------------- the assembly of d_n, affine in the w^(n)
def affine(eng, w, slot):
    """the engine eng(w) -> {key: [d1, d2, ...]} at the expansion point w ({'w2', 'w4', 'w2p': [1, w1, ...]}) and its
    gradient in the w^(slot), by unit steps (d_slot is affine in them, exactly): (e0, {x: {key: [the change of every
    d]}}); d3.py (slot 3), tools/ledger-assemble.py (slot 4) and check L26 (with the engines of d = 1) use it"""
    e0 = eng(w)
    grad = {}
    for x in w:
        w1 = {k: list(v) for k, v in w.items()}
        w1[x][slot] += 1
        e1 = eng(w1)
        grad[x] = {k: [a - b for a, b in zip(e1[k], e0[k])] for k in e1}
    return e0, grad


def assemble(offset, grad, sums):
    """d_n = its value at the n-th-order pieces = 0 plus the gradient in the w^(n) times the sums of the integrals
    (the parts of the w^(n) linear in those pieces), in the order of grad (the code of d3.py and check L26)"""
    return offset + sum(grad[x] * sums[x] for x in grad)

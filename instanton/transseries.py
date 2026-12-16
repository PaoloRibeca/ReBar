#!/usr/bin/env python3
# transseries.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The brute-force route to d1, independent of the closed forms (R1)-(R3): the linearised algebra of one-instanton
# discontinuities, pushed through the exact definitions of ubar, beta, eta_phi2 and eta in the test and the paper
# schemes, then re-expanded in the renormalised coupling.  Exact (Fraction) or floating-point arithmetic.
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
"""transseries.py -- the one-instanton algebra for the 1/k correction (a library).

Every zero-momentum bare function is a pair (Dual): a perturbative series in the bare coupling x and a
discontinuity e^(-A/t) t^(-beta0) sum_j c_j t^j, t = -x > 0 (Tr).  Products of two discontinuities are of order
e^(-2A/t) and dropped, so the algebra is that of dual numbers.  The derivative d/dx acts on e^(-A/t) as well (it
raises the power of 1/t by two), which is why the 1/k correction of beta and eta_phi2 depends on the perturbative
series to two loops.  compose() substitutes x = X(u), the inverse of the renormalised coupling u = U(x), and returns
the discontinuity of f(u) as e^(-At/v) v^(-b') sum_n d_n v^n, v = -u, from which r_k = 1 + d1/k + ...,
d1 = At d_1/d_0 (At = A u1, u1 = U'(0)).  The series are truncated at P orders (x^0 .. x^(P-1)).
"""
from fractions import Fraction as Fr

P = 8


# ------------------------------------------------------------------------------------------------- power series
def ps(c):
    c = [Fr(x) if isinstance(x, int) else x for x in list(c)[:P]]
    return c + [Fr(0)] * (P - len(c))


def ps_mul(a, b):
    return [sum(a[i] * b[n - i] for i in range(n + 1)) for n in range(P)]


def ps_add(a, b):
    return [x + y for x, y in zip(ps(a), ps(b))]


def ps_scal(a, s):
    return [s * x for x in a]


def ps_deriv(a):
    return [(n + 1) * a[n + 1] for n in range(P - 1)] + [0]


def ps_xmul(a):
    return [0] + a[:P - 1]


def ps_pow(a, r):
    """a^r for a[0] = 1 (Miller's recurrence); r a Fraction or an int"""
    assert a[0] == 1
    b = [0] * P
    b[0] = a[0] ** 0
    for n in range(1, P):
        b[n] = sum((k * (r + 1) - n) * a[k] * b[n - k] for k in range(1, n + 1)) / n
    return b


def ps_inv(a):
    s = Fr(1) / a[0] if isinstance(a[0], (int, Fr)) else 1 / a[0]
    return ps_scal(ps_pow(ps_scal(a, s), -1), s)


def ps_exp(a):
    """exp(a) for a[0] = 0 (from e' = a' e)"""
    assert a[0] == 0
    e = [0] * P
    e[0] = 1
    da = ps_deriv(a)
    for n in range(1, P):
        e[n] = sum(da[k] * e[n - 1 - k] for k in range(n)) / n
    return e


def ps_compose(f, g):
    """f(g(x)) for g[0] = 0"""
    assert g[0] == 0
    out = [0] * P
    for c in reversed(f):
        out = ps_mul(out, g)
        out[0] += c
    return out


def ps_revert(f):
    """the inverse series of f = f1 x + ..., f1 != 0 (by iteration)"""
    assert f[0] == 0
    x = [0, 1 / f[1]] + [0] * (P - 2)
    for _ in range(P):
        fx = ps_compose(f, x)
        x = [x[n] - (fx[n] - (1 if n == 1 else 0)) / f[1] for n in range(P)]
    return x


# ----------------------------------------------------------------------------------------------- discontinuities
class Tr:
    """e^(-A/s) s^(-beta0) sum_j c[j] s^j in the small variable s (s = t = -x, or s = v = -u); jv: last exact j"""

    def __init__(self, A, beta0, c, jv):
        self.A, self.beta0, self.c, self.jv = A, beta0, {j: x for j, x in c.items() if j <= jv}, jv

    def jmin(self):
        js = [j for j, x in self.c.items() if x != 0]
        return min(js) if js else self.jv

    def __add__(self, o):
        if o is None:
            return self
        assert self.A == o.A and self.beta0 == o.beta0
        jv = min(self.jv, o.jv)
        c = {}
        for j, x in list(self.c.items()) + list(o.c.items()):
            if j <= jv:
                c[j] = c.get(j, 0) + x
        return Tr(self.A, self.beta0, c, jv)

    def scal(self, s):
        return Tr(self.A, self.beta0, {j: s * x for j, x in self.c.items()}, self.jv)

    def mul_ps(self, p):
        """times a perturbative series p(x) = sum p_n x^n = sum p_n (-s)^n"""
        jm = self.jmin()
        nz = [n for n in range(P) if p[n] != 0]
        if not nz:
            return Tr(self.A, self.beta0, {}, 10 ** 6)
        c = {}
        for j, x in self.c.items():
            for n in nz:
                c[j + n] = c.get(j + n, 0) + x * p[n] * (-1) ** n
        return Tr(self.A, self.beta0, c, min(self.jv + nz[0], jm + P - 1))

    def deriv(self):
        """d/dx = -d/ds; d/ds [e^(-A/s) s^(-beta0+j)] = e^(-A/s) [A s^(-beta0+j-2) + (j-beta0) s^(-beta0+j-1)]"""
        c = {}
        for j, x in self.c.items():
            c[j - 2] = c.get(j - 2, 0) - self.A * x
            c[j - 1] = c.get(j - 1, 0) - (j - self.beta0) * x
        return Tr(self.A, self.beta0, c, self.jv - 2)

    def lead(self):
        jm = self.jmin()
        return jm, self.c.get(jm, 0), self.c.get(jm + 1, 0)


class Dual:
    """a perturbative series p (in x) and a discontinuity tr (None = 0)"""

    def __init__(self, p, tr=None):
        self.p, self.tr = ps(p), tr

    def __add__(self, o):
        if not isinstance(o, Dual):
            o = Dual([o])
        return Dual(ps_add(self.p, o.p), self.tr + o.tr if self.tr is not None else o.tr)

    def __sub__(self, o):
        if not isinstance(o, Dual):
            o = Dual([o])
        return self + o.scal(-1)

    def scal(self, s):
        return Dual(ps_scal(self.p, s), self.tr.scal(s) if self.tr is not None else None)

    def __mul__(self, o):
        if not isinstance(o, Dual):
            return self.scal(o)
        tr = self.tr.mul_ps(o.p) if self.tr is not None else None
        if o.tr is not None:
            tr = o.tr.mul_ps(self.p) + tr if tr is not None else o.tr.mul_ps(self.p)
        return Dual(ps_mul(self.p, o.p), tr)

    def pow(self, r):
        """(p + T)^r = p^r + r p^(r-1) T for p[0] = 1"""
        tr = self.tr.mul_ps(ps_scal(ps_pow(self.p, r - 1), r)) if self.tr is not None else None
        return Dual(ps_pow(self.p, r), tr)

    def inv(self):
        return self.pow(-1)

    def __truediv__(self, o):
        return self * o.inv()

    def deriv(self):
        return Dual(ps_deriv(self.p), self.tr.deriv() if self.tr is not None else None)

    def xmul(self):
        return Dual(ps_xmul(self.p), self.tr.mul_ps(ps([0, 1])) if self.tr is not None else None)


def substitute(tr, T, u1, At):
    """the discontinuity tr (in t) at t = T(v) = (v/u1)(1 + tau(v)), as a Tr in v with A -> At; the constant factors
    e^(-At sigma0) and u1^beta0 are dropped (they are common to every term substituted with the same T)"""
    tau = [0] + [T[n + 1] * u1 for n in range(1, P - 1)] + [0]           # 1 + tau = T u1/v
    one_tau = ps_add(ps([1]), tau)
    sig = ps_inv(one_tau)                                                # 1/(1 + tau) = 1 + sigma(v) v
    sigma = [sig[n + 1] for n in range(P - 1)] + [0]
    ex = ps_exp(ps_scal([0] + sigma[1:], -At))                           # exp(-At (sigma - sigma0))
    base = ps_mul(ex, ps_pow(one_tau, -tr.beta0))
    out = {}
    jm = tr.jmin()
    for j, x in tr.c.items():
        f = ps_mul(base, ps_pow(one_tau, j) if j >= 0 else ps_inv(ps_pow(one_tau, -j)))
        sc = x * (u1 ** (-j) if not isinstance(u1, Fr) else Fr(1) / u1 ** j)
        for n in range(P):
            out[j + n] = out.get(j + n, 0) + sc * f[n]
    return Tr(At, tr.beta0, out, min(tr.jv, jm + P - 1))


def compose(F, U):
    """the discontinuity of F(X(u)), X = U^-1 (F, U Duals in x): (Tr in v, perturbative series of f(u))"""
    u1 = U.p[1]
    Xp = ps_revert(U.p)
    T = [0] + [(-1) ** (n + 1) * Xp[n] for n in range(1, P)]           # t = -X_p(-v)
    At = U.tr.A * u1
    dU = substitute(U.tr, T, u1, At)
    dX = dU.mul_ps(ps_scal(ps_inv(ps_compose(ps_deriv(U.p), Xp)), -1))
    out = dX.mul_ps(ps_compose(ps_deriv(F.p), Xp))
    if F.tr is not None:
        out = substitute(F.tr, T, u1, At) + out
    return out, ps_compose(F.p, Xp)


def d1_of(trv):
    """(d1, b') of a discontinuity in v: r_k = 1 + d1/k + ... for Gamma(k + b')"""
    jm, c0, c1 = trv.lead()
    assert jm + 1 <= trv.jv, "not enough orders"
    return trv.A * c1 / c0, trv.beta0 - jm


# ------------------------------------------------------------------------------------ the zero-momentum functions
def functions(d, nk, g2, g4, C, dW2, dW4, g2p=None, dW2p=None):
    """beta, eta_phi2 and eta as functions of the bare x, and ubar(x), in the test (Z = 1) and the paper
    (m^2 = Z Gamma2) schemes.  g2, g4, g2p: the perturbative Gamma2, Gamma4 (= 6x + ... in MPR's x) and
    dGamma^(2)/dp^2; C: dM^2/dmu^2; dW2, dW4, dW2p: the discontinuities (Tr) of W2 = 1/Gamma2, W4 (connected) and
    dW2/dp^2.  Returns {scheme: (U, beta, eta_phi2, eta)} (eta None in the test scheme)."""
    W2 = Dual(ps_inv(ps(g2)), dW2)
    G2 = W2.inv()
    W4 = Dual(ps_scal(ps_mul(ps(g4), ps_pow(ps_inv(ps(g2)), 4)), -1), dW4)      # W4 = -Gamma4 W2^4
    G4 = (W4 * W2.inv().pow(4)).scal(-1)
    if g2p is None:
        g2p = [1]
    W2p = Dual(ps_scal(ps_mul(ps(g2p), ps_pow(ps_inv(ps(g2)), 2)), -1), dW2p)
    G2p = (W2p * W2.inv().pow(2)).scal(-1)                                      # dGamma/dp^2 = -dW/dp^2 / W^2
    eps = Fr(4 - d) if isinstance(d, (int, Fr)) else 4 - d
    G21 = (G2 - (G2.deriv().xmul()).scal(eps / 2)) / Dual(C)
    etap_x = (G21.deriv().xmul() / G21).scal(eps)                               # (4-d) x (ln G21)'
    out = {}
    for scheme in ("test", "paper"):
        if scheme == "test":
            m2 = G2
            U = (G4 * G2.pow(-eps / 2)).scal(nk)
        else:
            m2 = G2 / G2p                                                       # m^2 = Z Gamma2, 1/Z = G2p
            U = (G4 * G2p.pow(-2) * m2.pow(-eps / 2)).scal(nk)
        Rm = Dual([1]) + (m2.deriv().xmul() / m2).scal(-eps / 2)                # mu d ln m/dmu
        beta = (U.deriv().xmul() / Rm).scal(-eps)
        # eta = m d ln Z/dm = (4-d) x (ln Gamma2p)'/R (zero in the test scheme)
        eta = (G2p.deriv().xmul() / G2p / Rm).scal(eps) if scheme == "paper" else None
        out[scheme] = (U, beta, etap_x / Rm, eta)
    return out


def d1_all(d, nk, g2, g4, C, dW2, dW4, g2p=None, dW2p=None):
    """{(scheme, function): (d1, b', perturbative series of the function in ubar)}"""
    res = {}
    for scheme, (U, beta, etap, eta) in functions(d, nk, g2, g4, C, dW2, dW4, g2p, dW2p).items():
        for name, F in (("beta", beta), ("eta_phi2", etap), ("eta", eta)):
            if F is None or (name == "eta" and (dW2p is None or g2p is None)):
                continue
            trv, pser = compose(F, U)
            res[(scheme, name)] = d1_of(trv) + (pser,)
    return res

#!/usr/bin/env python3
# derived.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The large-order constants of 1/nu = 2 - eta + eta_phi2, nu and omega = d beta/d ubar (Sec.
# the results on d1 to d4) from those of beta, eta_phi2 and eta and from the perturbative series of 1/nu: their amplitudes, their
# exponents b and their corrections d1, d2, ... in the form of the large-order formula, in any numeric type (Fractions in
# d = 0, Decimals in d = 1, floats in d = 3).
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
"""derived.py -- the large-order constants of 1/nu, nu and omega from those of beta, eta_phi2 and eta (a library).

The coefficients f_k of ubar^k of each function behave as c (-a)^k Gamma(k+b+1) r(k), r(k) = 1 + d1/k + d2/k^2 + ...,
with b = b_beta = b_phi for beta and eta_phi2 and b - 1 for eta.  With x = 1/k, every r is handled as its power series
in x (a list [1, d1, d2, ...], truncated after x^n), and:
  V = 1/nu = 2 - eta + eta_phi2: V_k = phi_k - eta_k for k >= 1, eta one Gamma lower, Gamma(k+b)/Gamma(k+b+1) =
      1/(k+b), so that c_V = c_phi, b_V = b and r_V(k) = r_phi(k) - (c_eta/c_phi) r_eta(k)/(k+b):
      d_n(V) = d_n(phi) - (c_eta/c_phi) sum_(j=0)^(n-1) (-b)^j d_(n-1-j)(eta), d_0 = 1;
  omega = d beta/d ubar: omega_k = (k+1) beta_(k+1), so that c_omega = -a c_beta, b_omega = b + 2 and
      r_omega(k) = (k+1)/(k+b+2) r_beta(k+1), d1(omega) = d1(beta) - (b+1);
  nu = 1/V: to first order in the instanton its discontinuity is that of V times the perturbative series G(ubar) =
      -1/V^2 = sum_j g_j ubar^j, so that nu_k = sum_j g_j V_(k-j) (the large-order part of V_(k-j)), c_nu = g_0 c_V,
      b_nu = b and r_nu(k) = sum_j (g_j/g_0) (-a)^-j r_V(k-j) / [(k+b)(k+b-1)...(k+b-j+1)], the term j of order k^-j.
"""


def _mul(p, q, n):
    """the product of two power series in x (lists of coefficients), truncated after x^n"""
    return [sum(p[i] * q[j - i] for i in range(j + 1) if i < len(p) and j - i < len(q)) for j in range(n + 1)]


def _geom(c, m, n, one):
    """(1 + c x)^-m to x^n"""
    out = [one]
    for j in range(1, n + 1):
        out.append(out[-1] * (-(m + j - 1)) * c / j)
    return out


def shifted(ds, s, n, one):
    """the series in x = 1/k of r(k + s) = 1 + sum_m d_m/(k+s)^m, ds = [d1, d2, ...]: sum_m d_m x^m (1 + s x)^-m"""
    out = [one] + [one * 0] * n
    for m in range(1, n + 1):
        if m <= len(ds):
            for j, t in enumerate(_geom(s * one, m, n - m, one)):
                out[m + j] += ds[m - 1] * t
    return out


def inverse_nu(b, ratio, dphi, deta, n=4):
    """[d1, ..., dn] of V = 1/nu from those of eta_phi2 (dphi) and eta (deta), b that of eta_phi2 and ratio =
    c_eta/c_phi: r_V = r_phi - ratio x (1 + b x)^-1 r_eta"""
    one = (b * 0) + 1
    rphi, reta = [one] + list(dphi[:n]), [one] + list(deta[:n])
    low = _mul([one * 0] + _geom(b * one, 1, n - 1, one), reta, n)
    return [rphi[j] - ratio * low[j] for j in range(1, n + 1)]


def omega(b, dbeta, n=4):
    """[d1, ..., dn] of omega = d beta/d ubar from those of beta (b that of beta): r_omega(k) = (1 + x)(1 + (b+2) x)^-1
    r_beta(k + 1)"""
    one = (b * 0) + 1
    pre = _mul([one, one], _geom((b + 2) * one, 1, n, one), n)
    return _mul(pre, shifted(list(dbeta[:n]), 1, n, one), n)[1:]


def inverse_square(V, n=4):
    """the Taylor coefficients g_0..g_n of -1/V(u)^2 from those of V (of the type of the result: not ints), V[0] != 0"""
    inv = [1 / V[0]]                                                    # 1/V, then squared
    for j in range(1, n + 1):
        inv.append(-sum(V[i] * inv[j - i] for i in range(1, j + 1) if i < len(V)) * inv[0])
    return [-x for x in _mul(inv, inv, n)]


def nu(a, b, dV, g, n=4):
    """[d1, ..., dn] of nu = 1/V from those of V (dV), b that of V, a, and the Taylor coefficients g of -1/V^2:
    r_nu = sum_(j=0)^n (g_j/g_0) (-a)^-j prod_(i=0)^(j-1) [x (1 + (b-i) x)^-1] r_V(k - j)"""
    one = (b * 0) + 1
    out = [one * 0] * (n + 1)
    for j in range(n + 1):
        if j >= len(g):
            break
        term = [g[j] / g[0] * (-a) ** -j] + [one * 0] * n
        for i in range(j):
            term = _mul(term, [one * 0] + _geom((b - i) * one, 1, n - 1, one), n)
        term = _mul(term, shifted(list(dV[:n]), -j, n, one), n)
        out = [x + y for x, y in zip(out, term)]
    return out[1:]


def amplitudes(a, b, c_beta, c_phi, g0):
    """{function: (c, b)} of 1/nu, nu and omega, b that of beta and eta_phi2"""
    return {"inverse_nu": (c_phi, b), "nu": (g0 * c_phi, b), "omega": (-a * c_beta, b + 2)}


def all_d(a, b, ratio, dbeta, dphi, deta, V, n=4):
    """{function: [d1, ..., dn]} of 1/nu, nu and omega; V the Taylor coefficients of 1/nu to u^n at least"""
    dV = inverse_nu(b, ratio, dphi, deta, n)
    return {"inverse_nu": dV, "nu": nu(a, b, dV, inverse_square(V, n), n), "omega": omega(b, dbeta, n)}

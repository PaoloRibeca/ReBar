#!/usr/bin/env python3
# poly.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Sparse multivariate Laurent polynomials over the rationals, in N, the counterterms and the constants of the
# instanton: the coefficients of the term lists of gen.py, gen3.py and gen4.py (a library).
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
"""poly.py -- sparse multivariate Laurent polynomials over the rationals (a small library for the generator).

A Poly is a dict {monomial: Fraction}, a monomial being a sorted tuple of (symbol, nonzero integer exponent).
Symbols used by the generators: N, c1 .. c5 (counterterm), A, I1, I2, J1 (instanton constants, also with negative
exponents), sr (the Gaussian rotation-gauge weight); reduce.py and regroup3.py add d, I_k, H3, g0, k0, cb1 .. cb4 and
M_a_b_c.
"""
from fractions import Fraction as Fr


def _mono_mul(a, b):
    d = dict(a)
    for s, e in b:
        d[s] = d.get(s, 0) + e
        if d[s] == 0:
            del d[s]
    return tuple(sorted(d.items()))


class Poly:
    __slots__ = ("t",)

    def __init__(self, t=None):
        self.t = {}
        if t is None:
            return
        if isinstance(t, Poly):
            self.t = dict(t.t)
        elif isinstance(t, dict):
            self.t = {m: Fr(c) for m, c in t.items() if c != 0}
        else:                                           # a number
            if t != 0:
                self.t = {(): Fr(t)}

    @staticmethod
    def sym(s, e=1):
        return Poly({((s, e),): Fr(1)})

    def copy(self):
        return Poly(self)

    def iszero(self):
        return not self.t

    def __add__(self, o):
        o = o if isinstance(o, Poly) else Poly(o)
        r = dict(self.t)
        for m, c in o.t.items():
            v = r.get(m, 0) + c
            if v == 0:
                r.pop(m, None)
            else:
                r[m] = v
        p = Poly()
        p.t = r
        return p

    __radd__ = __add__

    def __neg__(self):
        p = Poly()
        p.t = {m: -c for m, c in self.t.items()}
        return p

    def __sub__(self, o):
        return self + (-(o if isinstance(o, Poly) else Poly(o)))

    def __rsub__(self, o):
        return Poly(o) - self

    def __mul__(self, o):
        if not isinstance(o, Poly):
            o = Fr(o)
            if o == 0:
                return Poly()
            p = Poly()
            p.t = {m: c * o for m, c in self.t.items()}
            return p
        r = {}
        for m1, c1 in self.t.items():
            for m2, c2 in o.t.items():
                m = _mono_mul(m1, m2)
                v = r.get(m, 0) + c1 * c2
                if v == 0:
                    r.pop(m, None)
                else:
                    r[m] = v
        p = Poly()
        p.t = r
        return p

    __rmul__ = __mul__

    def __truediv__(self, o):
        if isinstance(o, Poly):
            assert len(o.t) == 1, "cannot divide by a sum"
            (m, c), = o.t.items()
            return self * Poly({tuple((s, -e) for s, e in m): 1 / c})
        return self * (1 / Fr(o))

    def __pow__(self, n):
        assert isinstance(n, int) and n >= 0
        r = Poly(1)
        for _ in range(n):
            r = r * self
        return r

    def __eq__(self, o):
        o = o if isinstance(o, Poly) else Poly(o)
        return self.t == o.t

    def __hash__(self):
        return hash(tuple(sorted(self.t.items())))

    def subs(self, vals):
        """substitute numbers (Fraction/float) or Polys for some symbols; returns a Poly"""
        out = Poly()
        for m, c in self.t.items():
            term = Poly(c)
            rest = []
            for s, e in m:
                if s in vals:
                    v = vals[s]
                    if isinstance(v, Poly):
                        if e < 0:
                            assert len(v.t) == 1, "cannot invert a sum"
                            (mm, cc), = v.t.items()
                            v = Poly({tuple((x, -y) for x, y in mm): 1 / cc})
                            e = -e
                        term = term * (v ** e)
                    else:
                        term = term * (Fr(v) ** e if isinstance(v, (int, Fr)) else v ** e)
                else:
                    rest.append((s, e))
            if rest:
                term = term * Poly({tuple(rest): Fr(1)})
            out = out + term
        return out

    def value(self, vals):
        """full numerical evaluation (Fraction if all inputs are exact)"""
        tot = 0
        for m, c in self.t.items():
            x = c
            for s, e in m:
                x = x * (vals[s] ** e)
            tot = tot + x
        return tot

    def const(self):
        assert all(m == () for m in self.t), "not a constant: %s" % self
        return self.t.get((), Fr(0))

    def __repr__(self):
        if not self.t:
            return "0"
        parts = []
        for m, c in sorted(self.t.items(), key=lambda x: (len(x[0]), x[0])):
            ms = "*".join(s if e == 1 else "%s^%d" % (s, e) for s, e in m)
            if ms == "":
                parts.append(str(c))
            elif c == 1:
                parts.append(ms)
            elif c == -1:
                parts.append("-" + ms)
            else:
                parts.append("%s*%s" % (c, ms))
        return " + ".join(parts).replace("+ -", "- ")

    def to_json(self):
        """[[coefficient string, {symbol: exponent}], ...]"""
        return [[str(c), {s: e for s, e in m}] for m, c in sorted(self.t.items())]


N = Poly.sym("N")
c1, c2, c3, c4, c5 = Poly.sym("c1"), Poly.sym("c2"), Poly.sym("c3"), Poly.sym("c4"), Poly.sym("c5")
A, I1, I2, J1 = Poly.sym("A"), Poly.sym("I1"), Poly.sym("I2"), Poly.sym("J1")
iA, iI2 = Poly.sym("A", -1), Poly.sym("I2", -1)
ONE = Poly(1)

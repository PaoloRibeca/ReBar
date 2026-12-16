# jacobian.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The expansion of ln|det J| of the collective coordinates in the fluctuations, as patterns of
# insertions, derived from the Schur complement of the delta-gauge Faddeev-Popov matrix.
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
"""jacobian.py -- the expansion of ln|det J| in the fluctuations, as patterns of insertions.

Delta rotation gauge, Gaussian translation gauge (the collective coordinates):
  J = [[A/eps + B, c], [-c^T, -v 1_{N-1}]],  v = I2/eps + q,
  B_mn = -int d_m d_n Phi eta,  q = int Phi eta,  c_mb = int d_m Phi xi_b.
Schur complement on the rotation block:
  |det J| = v^(N-1) det(A/eps + B - c c^T / v), so with x = eps q / I2, b = (eps/A) B,
  k = (eps^2/(A I2)) c c^T / (1 + x),
  ln|det J| - ln[(A/eps)^d (I2/eps)^(N-1)] = (N-1) ln(1 + x) + tr ln(1 + b - k).
Every insertion (B, q, c) carries one fluctuation and one power of eps, so the eps^k term P_k is the sum of the
patterns with k insertions.  A pattern is a list of insertion kinds, the mu-index links between them (the
cyclic chain of a trace: B has two slots, c one) and the O(N) pairings of the c's (c c^T = sum_b c_mb c_nb);
its coefficient is a monomial in n = N-1, a = 1/A, i2 = 1/I2 (the sign of B = -int dd Phi eta included).
"""

from fractions import Fraction
from itertools import product
from math import factorial

from canon import canonical


def binom(n, k):
    if k < 0 or k > n:
        return 0
    return factorial(n) // (factorial(k) * factorial(n - k))


# A coefficient monomial: (Fraction, exps) with exps a dict over n, c1, c2, c3, a, i2.

def _pattern_key(kinds, mu, on):
    labels = list(kinds)
    edges = [(i, j, 'mu') for i, j in mu] + [(i, j, 'on') for i, j in on]
    return canonical(labels, edges)


def jacobian_patterns(kmax=6):
    """{canonical key: [kinds, mu, on, Fraction, {var: exp}]}, summed over the words that give the same pattern.
    Patterns are kept with their first representative (kinds, mu links, O(N) pairs)."""
    out = {}

    def add(kinds, mu, on, coef, exps):
        key = _pattern_key(kinds, mu, on)
        ek = tuple(sorted(exps.items()))
        ent = out.setdefault((key, ek), [list(kinds), list(mu), list(on), Fraction(0), dict(exps)])
        ent[3] += coef

    # (N-1) ln(1 + x) = (N-1) sum_m (-1)^(m+1) x^m / m, x = eps i2 q
    for m in range(1, kmax + 1):
        add(['q'] * m, [], [], Fraction((-1) ** (m + 1), m), {'n': 1, 'i2': m})
    # tr ln(1 + M) = sum_L (-1)^(L+1)/L tr M^L, M = b - k
    for L in range(1, kmax + 1):
        for word in product('bk', repeat=L):
            nb = word.count('b')
            j = word.count('k')
            base = nb + 2 * j
            if base > kmax:
                continue
            for m in range(0, kmax - base + 1):
                # coefficient: (-1)^(L+1)/L * (-1)^j (from -k) * (-1)^nb (B = -int ddPhi eta)
                #   * a^nb * (a i2)^j * (-1)^m C(j+m-1, m) i2^m       [(1+x)^(-j)]
                if j == 0 and m > 0:
                    continue
                bm = 1 if j == 0 else binom(j + m - 1, m)
                c = Fraction((-1) ** (L + 1), L) * (-1) ** j * (-1) ** nb * (-1) ** m * bm
                if c == 0:
                    continue
                kinds, left, right, on = [], [], [], []
                for letter in word:
                    if letter == 'b':
                        i = len(kinds)
                        kinds.append('B')
                        left.append(i)
                        right.append(i)
                    else:
                        i = len(kinds)
                        kinds += ['c', 'c']
                        left.append(i)
                        right.append(i + 1)
                        on.append((i, i + 1))
                mu = [(right[t], left[(t + 1) % L]) for t in range(L)]
                kinds += ['q'] * m
                add(kinds, mu, on, c, {'a': nb + j, 'i2': j + m})
    res = []
    for (key, ek), ent in out.items():
        if ent[3] != 0:
            res.append(ent)
    return res


def describe(p):
    """Readable form: tr/q/c.c structure of a pattern."""
    kinds, mu, on, coef, exps = p
    return '%s * %s  kinds=%s mu=%s on=%s' % (coef, '*'.join('%s^%d' % kv for kv in sorted(exps.items())),
                                              ''.join(kinds), mu, on)


if __name__ == '__main__':
    pats = jacobian_patterns(6)
    for k in range(1, 7):
        ps = [p for p in pats if len(p[0]) == k]
        print('P%d: %d patterns' % (k, len(ps)))
        if k <= 4:
            for p in sorted(ps, key=lambda p: (''.join(sorted(p[0])), str(p))):
                print('   ', describe(p))

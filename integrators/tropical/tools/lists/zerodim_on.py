#!/usr/bin/env python3
"""Exact zero-dimensional O(N) phi^4 sum rules for 1PI graph lists (standard library only).

Zero-dimensional O(N) model: Z = int d^N x exp(-m0^2 x^2/2 - g (x^2)^2/24), with x^2 = sum_i x_i^2.  Then
    G = <x_1^2> = <r^2>/N,   A = <r^4>/(N(N+2))   (<x_i x_j x_k x_l> = A (d_ij d_kl + d_ik d_jl + d_il d_jk)),
    Gamma2 = 1/G,            Gamma4 = -3 (A - G^2)/G^4     (Gamma^(4)_ijkl = Gamma4 * S_ijkl, tree level g),
and, by the radial integral, <r^(2k)> = I(k)/I(0) with
    I(k) = sum_n (-g/24)^n/n! * m0^(-2(k+2n)) * P_(k+2n)(N),   P_j(N) = N (N+2) ... (N+2j-2).
Every coefficient of g is a polynomial in N.

Schemes (unit mass):
  bare (B)  m0^2 = 1.  Gamma2 = 1 + sum_{L>=1} (-1)^(L+1) c2B_L g^L,  Gamma4 = sum_{L>=0} (-1)^L c4B_L g^(L+1)
            c_L = sum over ALL 1PI graphs with L loops, self-loops included, of S_G T_G(N).
  tadpole-free (I)  m0^2 = 1 - g (N+2)/6: the mass shift cancels the bare one-loop tadpole, so every graph with
            a self-loop cancels against a counterterm graph, and
            Gamma2 = 1 + sum_{L>=2} (-1)^(L+1) c2_L g^L,  Gamma4 = sum_{L>=0} (-1)^L c4_L g^(L+1)
            with c_L = sum over the SELF-LOOP-FREE 1PI graphs (one-vertex-reducible ones included) of S_G T_G(N).
Here S_G = E!/|Aut G| and T_G(N) = 3^-V sum over the vertex pairings of N^(closed index loops): the weights of
src/graph.cpp (sym_factor, on_factor).  The thesis's 2003 output soloSumRules (not distributed) holds the same series
(gamma2ZeroB/I to g^8, gamma4ZeroB/I to g^9, mmB$5 = bare mass, gI = intermediate coupling); this script derives them
independently, compares them with such a file (--res FILE), and extends them.

Higher vertex functions (Gamma6, Gamma8, Gamma10; any 2k with KMAX).  With s = J^2 the generating function is radial,
    Z(J)/Z(0) = sum_k <r^(2k)> s^k / (2^k k! P_k(N))     (the angular average of (x.J)^(2k) is r^(2k) s^k (2k-1)!!/P_k(N)),
and w(s) = ln Z(J)/Z(0) gives the connected functions W^(2k) = W_2k S^(2k) with W_2k = (2k)! w_k, where S^(2k) is the
sum of the (2k-1)!! products of deltas divided by (2k-1)!! (so that S^(2k) = 1 at N = 1 and with all indices equal).
The Legendre transform Gamma(phi) = J.phi - W(J) is radial too, Gamma = gamma(t), t = phi^2, with phi = 2 w'(s) J:
    t = 4 s w'(s)^2,   gamma = 2 s w'(s) - w(s)       (parametric in s; s(t) by series reversion),
and Gamma^(2k) = Gamma_2k S^(2k) with Gamma_2k = (2k)! gamma_k.  At N = 1 this is the ordinary Legendre transform;
Gamma2 = 1/G and Gamma4 = -3 (A - G^2)/G^4 are recovered (asserted).  Then, with V = L + k - 1 vertices,
    Gamma_2k = sum_V (-1)^(V+1) c_{2k,L} g^V,   c_{2k,L} = sum over the 1PI graphs with 2k legs and L loops of S_G T_G(N),
the sign being that of a vertex -g S_ijkl per vertex and of Gamma = S - (loops): c6_L, c8_L, c10_L in the two schemes
as c2, c4 above (c2 and c4 are the k = 1, 2 cases of the same formula).  The component Gamma^(2k) with every index
equal to 1 equals Gamma_2k, and T_G(N) (every open-strand pattern counted once) is that component of the graph.

usage: zerodim_on.py [--order K] [--res FILE]     prints the c_L(N) polynomials and the comparison with FILE
As a module: series(K) -> {'c2B','c4B','c2','c4', 'c6B','c6', ..., 'c10B','c10'}: dict L -> list of Fractions
(coefficients of N^0, N^1, ...); Gamma2 to g^(K-1), Gamma_2k to g^(K-1), i.e. L <= K - k.
"""
import re
import sys
from fractions import Fraction
from math import factorial

# ---- polynomials in N: lists of Fractions, index = power
def padd(a, b):
    r = [Fraction(0)] * max(len(a), len(b))
    for i, x in enumerate(a): r[i] += x
    for i, x in enumerate(b): r[i] += x
    return ptrim(r)
def pmul(a, b):
    if not a or not b: return []
    r = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b): r[i + j] += x * y
    return ptrim(r)
def pscale(a, c): return ptrim([x * c for x in a])
def ptrim(a):
    a = list(a)
    while a and a[-1] == 0: a.pop()
    return a
def pdivexact(a, b):
    """a / b for polynomials, exact division required."""
    a = ptrim(a); b = ptrim(b); q = [Fraction(0)] * max(1, len(a) - len(b) + 1)
    while len(a) >= len(b) and a:
        c = a[-1] / b[-1]; k = len(a) - len(b); q[k] = c
        a = ptrim(padd(a, pscale([Fraction(0)] * k + b, -c)))
    if a: raise ValueError('inexact polynomial division')
    return ptrim(q)

# ---- power series in g with polynomial coefficients, truncated at order K (exclusive)
def sadd(a, b): return [padd(x, y) for x, y in zip(a, b)]
def smul(a, b, K):
    r = [[] for _ in range(K)]
    for i in range(K):
        if not a[i]: continue
        for j in range(K - i):
            if b[j]: r[i + j] = padd(r[i + j], pmul(a[i], b[j]))
    return r
def sinv(a, K):
    """1/a; a[0] must be a nonzero constant polynomial."""
    if len(a[0]) != 1: raise ValueError('leading coefficient must be a constant')
    a0 = a[0][0]; q = [[] for _ in range(K)]; q[0] = [1 / a0]
    for n in range(1, K):
        s = []
        for i in range(n):
            if q[i] and a[n - i]: s = padd(s, pmul(q[i], a[n - i]))
        q[n] = pscale(s, -1 / a0)
    return q
def spow(a, k, K):
    r = [[Fraction(1)]] + [[] for _ in range(K - 1)]
    b = a if k >= 0 else sinv(a, K)
    for _ in range(abs(k)): r = smul(r, b, K)
    return r

def P(j):
    """N (N+2) ... (N+2j-2) as a polynomial in N."""
    r = [Fraction(1)]
    for i in range(j): r = pmul(r, [Fraction(2 * i), Fraction(1)])
    return r

def moments(K, m2):
    """I(0), I(1), I(2) as series in g (m2 = m0^2 as a series)."""
    out = []
    for k in range(3):
        I = [[] for _ in range(K)]
        for n in range(K):
            mpow = spow(m2, -(k + 2 * n), K)   # m0^(-2(k+2n))
            c = Fraction((-1) ** n, 24 ** n * factorial(n))
            Pj = pscale(P(k + 2 * n), c)
            for i in range(K - n):
                if mpow[i]: I[n + i] = padd(I[n + i], pmul(Pj, mpow[i]))
        out.append(I)
    return out

def gammas(K, tadpole_free):
    m2 = [[Fraction(1)]] + [[] for _ in range(K - 1)]
    if tadpole_free: m2[1] = [Fraction(-2, 6), Fraction(-1, 6)]   # -(N+2)/6
    I0, I1, I2 = moments(K, m2)
    inv0 = sinv(I0, K)
    r2 = smul(I1, inv0, K); r4 = smul(I2, inv0, K)
    G = [pdivexact(x, [Fraction(0), Fraction(1)]) if x else [] for x in r2]            # / N
    A = [pdivexact(x, [Fraction(0), Fraction(2), Fraction(1)]) if x else [] for x in r4]  # / (N(N+2))
    g2 = sinv(G, K)
    G2 = smul(G, G, K)
    num = [pscale(x, -3) for x in sadd(A, [pscale(y, -1) for y in G2])]
    g4 = smul(num, spow(G, -4, K), K)
    return g2, g4

KMAX = 5   # the vertex functions derived: Gamma2 ... Gamma_(2 KMAX)

# ---- bivariate series: lists over the power of s (0..kmax) of series in g with polynomial coefficients
def gzero(K): return [[] for _ in range(K)]
def bzero(K, kmax): return [gzero(K) for _ in range(kmax + 1)]
def badd(a, b): return [sadd(x, y) for x, y in zip(a, b)]
def bscale(a, c): return [[pscale(p, c) for p in x] for x in a]
def bmul(a, b, K, kmax):
    r = bzero(K, kmax)
    for i in range(kmax + 1):
        for j in range(kmax + 1 - i): r[i + j] = sadd(r[i + j], smul(a[i], b[j], K))
    return r
def bcompose(q, s, K, kmax):
    """q(s(t)) for s with no constant term, truncated at t^kmax"""
    r = bzero(K, kmax); r[0] = q[0]; p = [gzero(K) for _ in range(kmax + 1)]; p[0] = [[Fraction(1)]] + gzero(K)[1:]
    for k in range(1, kmax + 1):
        p = bmul(p, s, K, kmax)
        r = badd(r, bmul(p, [q[k]] + [gzero(K)] * kmax, K, kmax))
    return r
def binv(a, K, kmax):
    """1/a; a[0] must have a nonzero constant leading coefficient"""
    i0 = sinv(a[0], K); u = [gzero(K)] + [smul(x, i0, K) for x in a[1:]]   # (a - a0)/a0, no constant term
    r = bzero(K, kmax); r[0] = [[Fraction(1)]] + gzero(K)[1:]; p = [x[:] for x in r]
    for n in range(1, kmax + 1):
        p = bmul(p, u, K, kmax)
        r = badd(r, bscale(p, (-1) ** n))
    return [smul(x, i0, K) for x in r]

def moments_all(K, m2, kmax):
    """<r^(2k)> I(0), i.e. I(k), for k = 0..kmax as series in g (m2 = m0^2 as a series)."""
    out = []
    for k in range(kmax + 1):
        I = gzero(K)
        for n in range(K):
            mpow = spow(m2, -(k + 2 * n), K)   # m0^(-2(k+2n))
            c = Fraction((-1) ** n, 24 ** n * factorial(n))
            Pj = pscale(P(k + 2 * n), c)
            for i in range(K - n):
                if mpow[i]: I[n + i] = padd(I[n + i], pmul(Pj, mpow[i]))
        out.append(I)
    return out

def gammas_all(K, tadpole_free, kmax=KMAX):
    """Gamma_2k for k = 1..kmax as series in g (lists of polynomials in N), by the radial generating function and
    the Legendre transform (module docstring); the first two are asserted equal to gammas()'s."""
    m2 = [[Fraction(1)]] + gzero(K)[1:]
    if tadpole_free: m2[1] = [Fraction(-2, 6), Fraction(-1, 6)]   # -(N+2)/6
    I = moments_all(K, m2, kmax)
    inv0 = sinv(I[0], K)
    z = []   # Z(J)/Z(0) = sum_k z_k s^k
    for k in range(kmax + 1):
        Mk = smul(I[k], inv0, K)
        z.append([pscale(pdivexact(x, P(k)), Fraction(1, 2 ** k * factorial(k))) if x else [] for x in Mk])
    assert z[0] == [[Fraction(1)]] + gzero(K)[1:]
    u = [gzero(K)] + z[1:]
    w = bzero(K, kmax); p = [x[:] for x in w]; p[0] = [[Fraction(1)]] + gzero(K)[1:]
    for n in range(1, kmax + 1):   # w = ln(1 + u)
        p = bmul(p, u, K, kmax)
        w = badd(w, bscale(p, Fraction((-1) ** (n + 1), n)))
    wp = [[pscale(q, k + 1) for q in w[k + 1]] for k in range(kmax)] + [gzero(K)]   # w'(s)
    s1 = [gzero(K), [[Fraction(1)]] + gzero(K)[1:]] + [gzero(K)] * (kmax - 1)         # the series s itself
    q = binv(bscale(bmul(wp, wp, K, kmax), 4), K, kmax)                               # 1/(4 w'(s)^2)
    s = bzero(K, kmax)
    for _ in range(kmax): s = bmul(s1, bcompose(q, s, K, kmax), K, kmax)              # s(t) = t q(s(t))
    gam = badd(bscale(bmul(s1, wp, K, kmax), 2), bscale(w, -1))                      # 2 s w'(s) - w(s)
    gam = bcompose(gam, s, K, kmax)
    out = [[pscale(x, factorial(2 * k)) for x in gam[k]] for k in range(1, kmax + 1)]
    g2, g4 = gammas(K, tadpole_free)
    assert out[0] == g2 and out[1] == g4
    return out

def series(K, kmax=KMAX):
    """Sum-rule coefficients c_L(N) (see module docstring); Gamma2 to g^(K-1), Gamma_2k to g^(K-1) (L <= K - k)."""
    out = {}
    for tag, tf in (('B', False), ('I', True)):
        gs = gammas_all(K, tf, kmax)
        g2, g4 = gs[0], gs[1]
        c2 = {L: pscale(g2[L], (-1) ** (L + 1)) for L in range(1, K)}
        c4 = {L: pscale(g4[L + 1], (-1) ** L) for L in range(0, K - 1)}
        assert g2[0] == [1] and g4[0] == [] and g4[1] == [1]
        if tf: assert not g2[1]
        out['c2' + ('B' if tag == 'B' else '')] = c2
        out['c4' + ('B' if tag == 'B' else '')] = c4
        for k in range(3, kmax + 1):   # Gamma_2k: V = L + k - 1 vertices, sign (-1)^(V+1), no tree level
            g = gs[k - 1]
            assert all(not g[V] for V in range(min(k, K)))
            c = {L: pscale(g[L + k - 1], (-1) ** (L + k)) for L in range(1, K - k + 1)}
            assert all(x >= 0 for p in c.values() for x in p)
            out['c%d' % (2 * k) + ('B' if tag == 'B' else '')] = c
    return out

def fmt(p):
    """polynomial -> '(a0 + a1 N + ...)/den'"""
    if not p: return '0'
    den = 1
    for x in p:
        d = x.denominator; a, b = den, d
        while b: a, b = b, a % b
        den = den * d // a
    terms = []
    for k, x in enumerate(p):
        c = x * den
        if c == 0: continue
        terms.append('%d%s' % (c, '' if k == 0 else ' N' if k == 1 else ' N^%d' % k))
    return '(' + ' + '.join(terms) + ')/%d' % den

# ---- reader for the 2003 Mathematica output (+ - * / ^, parentheses, integers, symbols)
def parse_res(path):
    text = open(path).read()
    out = {}
    for m in re.finditer(r'RES\["ZeroDim",\s*"(\w+)"\]\s*=\s*(.*?)(?=RES\[|\Z)', text, re.S):
        out[m.group(1)] = _Parser(m.group(2)).parse()
    return out

class _Parser:
    """Expression -> {(power of the coupling, power of n): Fraction}; the bare mass mmB$5 is set to 1."""
    def __init__(self, s):
        self.t = re.findall(r'\d+|[A-Za-z][A-Za-z0-9$]*|[-+*/^()]', s); self.i = 0
    def peek(self): return self.t[self.i] if self.i < len(self.t) else None
    def take(self): self.i += 1; return self.t[self.i - 1]
    def parse(self):
        v = self.expr()
        if self.peek() is not None: raise ValueError('trailing tokens %r' % self.t[self.i:])
        return v
    def expr(self):
        v = self.term()
        while self.peek() in ('+', '-'):
            op = self.take(); w = self.term()
            v = _padd2(v, w if op == '+' else {k: -x for k, x in w.items()})
        return v
    def term(self):
        v = self.factor()
        while self.peek() in ('*', '/'):
            op = self.take(); w = self.factor()
            if op == '*': v = _pmul2(v, w)
            else:
                if set(w) != {(0, 0)}: raise ValueError('division by a non-constant')
                v = {k: x / w[(0, 0)] for k, x in v.items()}
        return v
    def factor(self):
        if self.peek() == '-': self.take(); return {k: -x for k, x in self.factor().items()}
        if self.peek() == '+': self.take(); return self.factor()
        v = self.atom()
        if self.peek() == '^':
            self.take(); e = int(self.take()); r = {(0, 0): Fraction(1)}
            for _ in range(e): r = _pmul2(r, v)
            v = r
        return v
    def atom(self):
        t = self.take()
        if t == '(':
            v = self.expr()
            if self.take() != ')': raise ValueError('missing )')
            return v
        if t.isdigit(): return {(0, 0): Fraction(int(t))}
        if t in ('gI', 'lambdaB$5'): return {(1, 0): Fraction(1)}
        if t == 'n': return {(0, 1): Fraction(1)}
        if t == 'mmB$5': return {(0, 0): Fraction(1)}
        raise ValueError('unknown symbol %r' % t)

def _padd2(a, b):
    r = dict(a)
    for k, x in b.items(): r[k] = r.get(k, 0) + x
    return {k: x for k, x in r.items() if x}
def _pmul2(a, b):
    r = {}
    for (i, j), x in a.items():
        for (k, l), y in b.items(): r[(i + k, j + l)] = r.get((i + k, j + l), 0) + x * y
    return {k: x for k, x in r.items() if x}

def res_coeff(expr, power):
    """coefficient of coupling^power as a polynomial in n"""
    d = {j: x for (i, j), x in expr.items() if i == power}
    return ptrim([d.get(j, Fraction(0)) for j in range(max(d) + 1)]) if d else []

def compare_res(path, S):
    """Compare the derived Gamma2/Gamma4 series with the 2003 file, coefficient by coefficient."""
    res = parse_res(path); lines = []; ok = True
    plan = (('gamma2ZeroB', 'c2B', lambda L: L, lambda L: (-1) ** (L + 1), 1),
            ('gamma2ZeroI', 'c2', lambda L: L, lambda L: (-1) ** (L + 1), 1),
            ('gamma4ZeroB', 'c4B', lambda L: L + 1, lambda L: (-1) ** L, 0),
            ('gamma4ZeroI', 'c4', lambda L: L + 1, lambda L: (-1) ** L, 0))
    for name, key, gp, sgn, L0 in plan:
        if name not in res: lines.append('%s: not in file' % name); ok = False; continue
        e = res[name]; top = max(i for i, _ in e)
        Ls = [L for L in sorted(S[key]) if L >= L0 and gp(L) <= top]
        bad = [L for L in Ls if pscale(res_coeff(e, gp(L)), sgn(L)) != S[key][L]]
        const_ok = res_coeff(e, 0) == ([Fraction(1)] if name.startswith('gamma2') else [])
        ok = ok and not bad and const_ok
        lines.append('%s: coefficients of g^%d..g^%d (L = %d..%d) %s%s' % (name, gp(Ls[0]), gp(Ls[-1]), Ls[0], Ls[-1],
                     'all EQUAL to the derived series' if not bad else 'DIFFERENT at L = %s' % bad,
                     '' if const_ok else '; constant term DIFFERENT'))
    return ok, lines

def main(argv):
    K = 11; res = None
    i = 0
    while i < len(argv):
        if argv[i] == '--order': K = int(argv[i + 1]) + 1; i += 2
        elif argv[i] == '--res': res = argv[i + 1]; i += 2
        else: raise SystemExit(__doc__)
    S = series(K)
    names = {}
    for k in range(1, KMAX + 1):
        names['c%dB' % (2 * k)] = 'Gamma%d, all 1PI graphs (self-loops included), bare' % (2 * k)
        names['c%d' % (2 * k)] = 'Gamma%d, self-loop-free 1PI graphs (tadpole-free scheme)' % (2 * k)
    for key in [k for k in sorted(names, key=lambda n: (n.endswith('B'), int(n.strip('cB')))) if k in S]:
        print('# %s: sum_G S_G T_G(N) at L loops' % names[key])
        for L in sorted(S[key]):
            p = S[key][L]
            print('%s\tL=%d\t%s\tN=1: %s' % (key, L, fmt(p), sum(p)))
    if res:
        ok, lines = compare_res(res, S)
        print('# comparison with %s' % res)
        for l in lines: print(l)
        print('-> %s' % ('ALL EQUAL' if ok else 'DIFFERENCES'))
        return 0 if ok else 1
    return 0

if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

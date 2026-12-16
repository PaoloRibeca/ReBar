#!/usr/bin/env python3
# toycheck.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The self-checks of topogen.py against direct Laplace expansions in zero dimensions: the literal
# d = 0 O(N) model and a formal model with one independent value per ingredient.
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
"""toycheck.py -- the self-checks of topogen.py against direct Laplace expansions in zero dimensions.

1. The literal d = 0 O(N) model.  With no space there are no translations and Phi = 1, I2 = 1, A = I4/4 = 1/4,
   M = 1 - 3 Phi^2 = -2 (L = -1/2), and the delta rotation gauge leaves no transverse fluctuation (L_T = 0):
   the instanton integral is the radial one,
       Z_inst(h) = int dr r^(N-1) exp(-(1 + dm2) r^2/2 + t r^4/4 + h r),   r = 1/eps + eta,
   expanded around the saddle directly (not with the vertex list of topogen.py), and
       Z_pert(h) = int d^N psi exp(-(1 + dm2) psi^2/2 + t (psi^2)^2/4 + h psi_1)
   around 0; the pieces are the cumulants of ln Z_inst - ln Z_pert.  The graphs are evaluated with L = -1/2,
   L_T = 0, G0 = 1, Phi = 1, a = 4, i2 = 1 (and no B, c insertions).

2. A formal zero-dimensional model with one independent value per ingredient (the strong check): eta and xi
   (N-1 components) Gaussian with variances lam and lamT, Phi -> phi, every Jacobian insertion at one point,
   B = -eta U with U = diag(u_i), c_mb = w_m xi_b, q = phi eta, and the determinant taken exactly by the matrix
   determinant lemma,
       ln|det J| - ln[...] = n ln(1+x) + sum_i ln(1 - eps a eta u_i)
                             + ln(1 - eps^2 a i2 (xi.xi) (1+x)^(-1) sum_i w_i^2/(1 - eps a eta u_i)),
   x = eps i2 phi eta, so that a cycle of k B's in a graph is t_k = sum_i u_i^k and a chain c B^k c is
   s_k = sum_i w_i^2 u_i^k, both kept as free symbols (the patterns of different mu structure are independent
   for d large).  The graphs are evaluated with L -> lam, L_T -> lamT, G0 -> gam (the 'sub' graphs give
   prod(lam, lamT) - prod(gam)), Phi -> phi, x^2 -> sigS, (x-y)^2 -> sigQ; the direct side is
   ln<exp(V + J)> - ln<exp(V_pert + J)>_pert with the same random rational values, exactly.

Usage: toycheck.py [--quick] [PIECES.json]      (default build/pieces.json; --quick: the formal model at one point)
"""

import json
import os
import random
import sys
from fractions import Fraction
from math import factorial

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "theories"))
import identifier as ID  # noqa: E402
from topogen import coef_from_json  # noqa: E402

EMAX = 6      # the highest power of eps kept: main() raises it to the highest order of the list (8 at O(t^4))
HMAX = 4


def dfact(k):  # (k-1)!! for even k, 0 for odd
    if k % 2:
        return 0
    r = 1
    for i in range(k - 1, 0, -2):
        r *= i
    return r


# -- series in eps with polynomial coefficients in (eta, s) --------------------------------------------------
# A "field series" is a list of EMAX+1 dicts {(p_eta, k_s): Fraction}.

def fs_zero():
    return [dict() for _ in range(EMAX + 1)]


def fs_add_term(f, o, p, k, c):
    if o > EMAX or not c:
        return
    d = f[o]
    v = d.get((p, k), 0) + c
    if v:
        d[(p, k)] = v
    else:
        d.pop((p, k), None)


def fs_mul(f, g):
    r = fs_zero()
    for o1 in range(EMAX + 1):
        if not f[o1]:
            continue
        for o2 in range(EMAX + 1 - o1):
            if not g[o2]:
                continue
            for (p1, k1), c1 in f[o1].items():
                for (p2, k2), c2 in g[o2].items():
                    fs_add_term(r, o1 + o2, p1 + p2, k1 + k2, c1 * c2)
    return r


def fs_exp(v):
    """exp of a series with no eps^0 term."""
    assert not v[0]
    r = fs_zero()
    fs_add_term(r, 0, 0, 0, Fraction(1))
    term = fs_zero()
    fs_add_term(term, 0, 0, 0, Fraction(1))
    for m in range(1, EMAX + 1):
        term = fs_mul(term, v)
        for o in range(EMAX + 1):
            for (p, k), c in term[o].items():
                fs_add_term(r, o, p, k, c / factorial(m))
    return r


def fs_scale(f, c):
    return [{pk: v * c for pk, v in d.items()} for d in f]


def fs_sum(*fs):
    r = fs_zero()
    for f in fs:
        for o in range(EMAX + 1):
            for (p, k), c in f[o].items():
                fs_add_term(r, o, p, k, c)
    return r


def fs_mono(o, p, k, c=1):
    r = fs_zero()
    fs_add_term(r, o, p, k, Fraction(c))
    return r


def fs_log1p(u):
    """ln(1 + u) for u with no eps^0 term."""
    assert not u[0]
    r = fs_zero()
    term = fs_mono(0, 0, 0)
    for m in range(1, EMAX + 1):
        term = fs_mul(term, u)
        r = fs_sum(r, fs_scale(term, Fraction((-1) ** (m + 1), m)))
    return r


def fs_inv1p(u):
    """1/(1 + u) for u with no eps^0 term."""
    r = fs_mono(0, 0, 0)
    term = fs_mono(0, 0, 0)
    for m in range(1, EMAX + 1):
        term = fs_mul(term, fs_scale(u, -1))
        r = fs_sum(r, term)
    return r


# -- Gaussian averages and the cumulants of the sources --------------------------------------------------------

def source_cumulants(E, moment):
    """E: field series (exp of the interaction); moment(p, b, g, k) = <eta^p xi1^b xi2^g s^k>.
    Returns {(alpha, beta, gamma): [eps^0..eps^EMAX]} the joint cumulants of (eta, xi1, xi2), up to total degree
    HMAX (beta even ... handled by the moments), alpha+beta+gamma <= HMAX."""
    idx = [(al, be, ga) for al in range(HMAX + 1) for be in range(HMAX + 1) for ga in range(3)
           if al + be + ga <= HMAX]
    # Z(h) = sum_{alpha beta gamma} h^.../(alpha! beta! gamma!) Z_abg(eps)
    Z = {}
    for (al, be, ga) in idx:
        ser = [Fraction(0)] * (EMAX + 1)
        for o in range(EMAX + 1):
            for (p, k), c in E[o].items():
                ser[o] += c * moment(p + al, be, ga, k)
        Z[(al, be, ga)] = [x / (factorial(al) * factorial(be) * factorial(ga)) for x in ser]
    # ln Z in the multivariate series (eps, h0, h1, h2)
    z0 = Z[(0, 0, 0)]
    # divide by z0 (a series in eps with z0[0] != 0)
    inv = [Fraction(0)] * (EMAX + 1)
    inv[0] = 1 / z0[0]
    for o in range(1, EMAX + 1):
        inv[o] = -sum(z0[i] * inv[o - i] for i in range(1, o + 1)) / z0[0]

    def smul(a, b):
        return [sum(a[i] * b[o - i] for i in range(o + 1)) for o in range(EMAX + 1)]

    U = {key: smul(v, inv) for key, v in Z.items() if key != (0, 0, 0)}
    # ln(1 + U) over the h monomials
    logz0 = slog(z0)
    res = {(0, 0, 0): logz0}
    acc = {}
    term = {(0, 0, 0): [Fraction(1)] + [Fraction(0)] * EMAX}
    for m in range(1, HMAX + 1):
        new = {}
        for k1, s1 in term.items():
            for k2, s2 in U.items():
                kk = (k1[0] + k2[0], k1[1] + k2[1], k1[2] + k2[2])
                if sum(kk) > HMAX or kk[2] > 2:
                    continue
                pr = smul(s1, s2)
                if kk in new:
                    new[kk] = [x + y for x, y in zip(new[kk], pr)]
                else:
                    new[kk] = pr
        term = new
        for kk, s in term.items():
            c = Fraction((-1) ** (m + 1), m)
            acc[kk] = [x + c * y for x, y in zip(acc.get(kk, [Fraction(0)] * (EMAX + 1)), s)]
    for kk, s in acc.items():
        res[kk] = [x * factorial(kk[0]) * factorial(kk[1]) * factorial(kk[2]) for x in s]
    return res


def slog(z):
    """ln z(eps) - ln z(0), as a series."""
    u = [x / z[0] for x in z]
    u[0] = Fraction(0)
    r = [Fraction(0)] * (EMAX + 1)
    term = [Fraction(1)] + [Fraction(0)] * EMAX
    for m in range(1, EMAX + 1):
        term = [sum(term[i] * u[o - i] for i in range(o + 1)) for o in range(EMAX + 1)]
        r = [x + Fraction((-1) ** (m + 1), m) * y for x, y in zip(r, term)]
    return r


def moment_factory(var_eta, var_xi, ncomp):
    """<eta^p xi1^b xi2^g s^k>, eta ~ N(0, var_eta) independent of xi ~ N(0, var_xi 1_ncomp), s = xi.xi."""
    cache = {}

    def m(p, b, g, k):
        key = (p, b, g, k)
        if key in cache:
            return cache[key]
        if p % 2 or b % 2 or g % 2:
            cache[key] = 0
            return 0
        r = Fraction(dfact(p)) * Fraction(var_eta) ** (p // 2) if p else Fraction(1)
        j = (b + g) // 2
        r *= dfact(b) * dfact(g) * Fraction(var_xi) ** (j + k) if (b or g or k) else 1
        for l in range(j, j + k):
            r *= ncomp + 2 * l
        cache[key] = r
        return r
    return m


# -- the direct sides ---------------------------------------------------------------------------------------

PIECE_IDX = {'X': (0, 0, 0), 'T': (1, 0, 0), 'F2': (2, 0, 0), 'F2T': (0, 2, 0), 'K3': (3, 0, 0),
             'K3T': (1, 2, 0), 'K4': (4, 0, 0), 'K4a': (2, 2, 0), 'K4T': (0, 4, 0), 'K4ab': (0, 2, 2),
             'S': (1, 0, 0), 'Q': (2, 0, 0), 'QT': (0, 2, 0)}


def direct_formal(v):
    """The formal model: cumulants of ln Z_inst - ln Z_pert, per piece, as eps series."""
    phi, a, i2, n, N = v['phi'], v['a'], v['i2'], v['n'], v['n'] + 1
    # -(1/2) dm2 (2 Phi eta/eps + rho), dm2 = sum_k c_k g^k, g = -eps^2: (-1)^(k+1) c_k eps^(2k-1) Phi eta and
    # (-1)^(k+1) (c_k/2) eps^(2k) rho, for the c_k that enter through eps^EMAX (k <= (EMAX + 1)/2: the linear term)
    cs = [(k, Fraction(v['c%d' % k]) * (-1) ** (k + 1)) for k in range(1, (EMAX + 1) // 2 + 1)]
    # rho = eta^2 + s
    rho = fs_sum(fs_mono(0, 2, 0), fs_mono(0, 0, 1))
    V = fs_zero()
    V = fs_sum(V, fs_scale(fs_mul(fs_mono(1, 1, 0, phi), rho), 1))                  # eps Phi eta rho
    V = fs_sum(V, fs_scale(fs_mul(fs_mul(fs_mono(2, 0, 0), rho), rho), Fraction(1, 4)))  # eps^2 rho^2/4
    for k, c in cs:
        if 2 * k <= EMAX:
            V = fs_sum(V, fs_scale(fs_mul(fs_mono(2 * k, 0, 0), rho), c / 2))
        V = fs_sum(V, fs_mono(2 * k - 1, 1, 0, c * phi))
    # Jacobian
    x = fs_mono(1, 1, 0, i2 * phi)
    V = fs_sum(V, fs_scale(fs_log1p(x), n))
    for k in range(1, EMAX + 1):
        V = fs_sum(V, fs_mono(k, k, 0, -Fraction(a) ** k * v['t%d' % k] / k))
    ws = fs_zero()
    for k in range(0, EMAX - 1):
        fs_add_term(ws, k, k, 0, Fraction(a) ** k * v['s%d' % k])
    kk = fs_mul(fs_mul(fs_mono(2, 0, 1, -a * i2), fs_inv1p(x)), ws)
    V = fs_sum(V, fs_log1p(kk))
    E = fs_exp(V)
    inst = source_cumulants(E, moment_factory(v['lam'], v['lamT'], N - 1))
    # perturbative: psi in R^N, S = psi.psi plays the role of s (eta -> psi_1 is part of S here)
    Vp = fs_zero()
    Vp = fs_sum(Vp, fs_mono(2, 0, 2, Fraction(1, 4)))
    for k, c in cs:
        if 2 * k <= EMAX:
            Vp = fs_sum(Vp, fs_mono(2 * k, 0, 1, c / 2))
    Ep = fs_exp(Vp)
    gam = v['gam']
    mp = moment_factory(0, gam, N)  # eta unused; psi1, psi2, psi3 from the xi formula with 3 named components

    def mpert(p, b, g, k):
        # <psi1^p psi2^b psi3^g S^k>, all components of variance gam
        if p % 2 or b % 2 or g % 2:
            return 0
        j = (p + b + g) // 2
        r = Fraction(dfact(p) * dfact(b) * dfact(g)) * Fraction(gam) ** (j + k)
        for l in range(j, j + k):
            r *= N + 2 * l
        return r
    pert = source_cumulants(Ep, mpert)
    return inst, pert


def direct_d0(v):
    """The literal d = 0 model by its radial integral (v: n, c1, c2, ...)."""
    n, N = v['n'], v['n'] + 1
    dm2 = [(2 * k, Fraction(v['c%d' % k]) * (-1) ** k) for k in range(1, (EMAX + 1) // 2 + 1)]   # dm2 = sum_k c_k (-eps^2)^k
    # exponent in eta at fixed eps, without the eta-independent constants and the Gaussian part:
    #   -(1 + dm2)(1/eps + eta)^2/2 + eps^2 (1/eps + eta)^4/4,  dm2 = -c1 eps^2 + c2 eps^4 - c3 eps^6 + ...
    # = const + [-eta/eps + eta/eps] + [-eta^2/2 + 3 eta^2/2] + eps eta^3 + eps^2 eta^4/4
    #   - dm2 (eta/eps + eta^2/2)
    V = fs_zero()
    V = fs_sum(V, fs_mono(1, 3, 0), fs_mono(2, 4, 0, Fraction(1, 4)))
    for o, c in dm2:
        V = fs_sum(V, fs_mono(o - 1, 1, 0, -c))
        if o <= EMAX:
            V = fs_sum(V, fs_mono(o, 2, 0, -c / 2))
    # the radial measure r^(N-1) = eps^(1-N) (1 + eps eta)^(N-1)
    V = fs_sum(V, fs_scale(fs_log1p(fs_mono(1, 1, 0)), n))
    E = fs_exp(V)
    # the Gaussian part exp(eta^2) has variance -1/2; no xi
    inst = source_cumulants(E, moment_factory(Fraction(-1, 2), 0, 0))
    Vp = fs_zero()
    Vp = fs_sum(Vp, fs_mono(2, 0, 2, Fraction(1, 4)))
    for o, c in dm2:
        if o <= EMAX:
            Vp = fs_sum(Vp, fs_mono(o, 0, 1, -c / 2))

    def mpert(p, b, g, k):
        if p % 2 or b % 2 or g % 2:
            return 0
        j = (p + b + g) // 2
        r = Fraction(dfact(p) * dfact(b) * dfact(g))
        for l in range(j, j + k):
            r *= N + 2 * l
        return r
    pert = source_cumulants(fs_exp(Vp), mpert)
    return inst, pert


# -- the graph side ---------------------------------------------------------------------------------------------

def eval_graph(g, v):
    """the value of a graph (an identifier.Graph: points 1, Phi, x2, ddPhi, dPhi; lines L, T; links mu, X2; the
    decoration sub) at the point v of the formal model"""
    lab = [c for c, _ in g.vertices]
    npt = len(lab)
    val = Fraction(1)
    nL = nT = 0
    mu_adj = {}
    for kind in lab:
        if kind == 'Phi':
            val *= v['phi']
        elif kind == 'x2':
            val *= v['sigS']
    for a, b, t in g.edges:
        if t == 'L':
            nL += 1
        elif t == 'T':
            nT += 1
        elif t == 'X2':
            val *= v['sigQ']
        elif t == 'mu':
            mu_adj.setdefault(a, []).append(b)
            mu_adj.setdefault(b, []).append(a)
        else:
            raise ValueError(t)
    # mu structure: cycles of ddPhi -> t_k, chains dPhi ddPhi^k dPhi -> s_k
    seen = set()
    for i in range(npt):
        if lab[i] == 'dPhi' and i not in seen:
            k = 0
            prev, cur = None, i
            seen.add(i)
            while True:
                nbs = list(mu_adj[cur])
                if prev is not None:
                    nbs.remove(prev)
                nxt = nbs[0]
                seen.add(nxt)
                if lab[nxt] == 'dPhi':
                    break
                k += 1
                prev, cur = cur, nxt
            val *= v['s%d' % k]
    for i in range(npt):
        if lab[i] == 'ddPhi' and i not in seen:
            # a cycle through i
            k = 0
            prev, cur = None, i
            while True:
                seen.add(cur)
                k += 1
                nbs = list(mu_adj[cur])
                if prev is not None:
                    nbs.remove(prev)
                nxt = nbs[0]
                if nxt == i:
                    break
                prev, cur = cur, nxt
            val *= v['t%d' % k]
    prod = Fraction(v['lam']) ** nL * Fraction(v['lamT']) ** nT
    if 'sub' in g.decorations:
        prod -= Fraction(v['gam']) ** (nL + nT)
    return val * prod


SYMBOL = {'N': lambda v, e: (Fraction(v['n']) + 1) ** e, 'A': lambda v, e: Fraction(v['a']) ** (-e),
          'I2': lambda v, e: Fraction(v['i2']) ** (-e)}      # the rules' symbols at the model's point (n = N-1,
#                                                               a = 1/A, i2 = 1/I2; c1, c2, c3 as they are)


def eval_coef(d, v):
    tot = Fraction(0)
    for m, c in d.items():
        t = Fraction(c)
        for name, e in m:
            t *= SYMBOL[name](v, e) if name in SYMBOL else Fraction(v[name]) ** e
        tot += t
    return tot


def graph_side(pieces, v):
    out = {}
    for name, orders in pieces.items():
        for o, terms in orders.items():
            tot = Fraction(0)
            for t in terms:
                tot += eval_graph(ID.from_text(t['id']), v) * eval_coef(coef_from_json(t['coeff']), v)
            out[(name, int(o))] = tot
    return out


def rnd(rng):
    return Fraction(rng.randint(-999, 999) or 1, rng.randint(1, 999))


def main(argv):
    quick = '--quick' in argv
    argv = [a for a in argv if a != '--quick']
    path = argv[0] if argv else os.path.join(HERE, 'build', 'pieces.json')
    with open(path) as fh:
        d = json.load(fh)
    if d.get('format') != 'rebar-terms 3':
        raise SystemExit('%s: not a term list of format rebar-terms 3 (topogen.py -o)' % path)
    pieces = d['terms']
    global EMAX
    EMAX = max([EMAX] + [int(o) for byo in pieces.values() for o in byo])
    NC = (EMAX + 1) // 2                             # the counterterms c_1 .. c_NC enter the graphs through eps^EMAX
    RC = (Fraction(3, 7), Fraction(-5, 11), Fraction(2, 13), Fraction(-7, 17), Fraction(4, 19))
    nfail = 0
    # 1. literal d = 0
    for N in (() if quick else (1, 2, 3, 4)):
        for cs in ((0,) * NC, RC[:NC]):
            v = {'n': N - 1, 'lam': Fraction(-1, 2), 'lamT': 0, 'gam': 1, 'phi': 1, 'a': 4, 'i2': 1, 'sigS': 0, 'sigQ': 0}
            v.update(('c%d' % (k + 1), c) for k, c in enumerate(cs))
            for k in range(1, EMAX + 1):
                v['t%d' % k] = 0
            for k in range(0, EMAX - 1):
                v['s%d' % k] = 0
            inst, pert = direct_d0(v)
            gs = graph_side({p: o for p, o in pieces.items() if p not in ('S', 'Q', 'QT')}, v)
            for (name, o), val in sorted(gs.items()):
                idx = PIECE_IDX[name]
                d = inst[idx][o] - pert[idx][o]
                ok = d == val
                nfail += not ok
                if not ok or (N == 1 and not any(cs)):
                    print('d=0 N=%d c=%s %-4s eps^%d: graphs %s direct %s %s' % (
                        N, '0' if not any(cs) else 'r', name, o, val, d, 'OK' if ok else 'MISMATCH'))
    print('d=0 literal model: %s' % ('all pieces agree (N = 1..4, c = 0 and c random)' if not nfail
                                     else '%d MISMATCHES' % nfail))
    # 2. formal model at random rational points
    nf2 = 0
    for seed in ((1,) if quick else (1, 2, 3)):
        rng = random.Random(seed)
        v = {name: rnd(rng) for name in ('phi', 'a', 'i2', 'c1', 'c2', 'c3', 'lam', 'lamT', 'gam', 'sigS', 'sigQ')}
        v['n'] = rnd(rng)
        for k in range(1, 7):
            v['t%d' % k] = rnd(rng)
        for k in range(0, 5):
            v['s%d' % k] = rnd(rng)
        # (the values above in the order of the O(t^3) check; those that only a higher order needs after them)
        for k in range(4, NC + 1):
            v['c%d' % k] = rnd(rng)
        for k in range(7, EMAX + 1):
            v['t%d' % k] = rnd(rng)
        for k in range(5, EMAX - 1):
            v['s%d' % k] = rnd(rng)
        inst, pert = direct_formal(v)
        gs = graph_side(pieces, v)
        for (name, o), val in sorted(gs.items()):
            idx = PIECE_IDX[name]
            d = inst[idx][o] - pert[idx][o]
            if name == 'S':
                d *= v['sigS']
            elif name in ('Q', 'QT'):
                d *= v['sigQ']
            ok = d == val
            nf2 += not ok
            if not ok:
                print('formal seed %d %-4s eps^%d: graphs %s direct %s MISMATCH' % (seed, name, o, val, d))
        print('formal model, seed %d: %d piece/orders compared' % (seed, len(gs)))
    print('formal model: %s' % ('all pieces agree' if not nf2 else '%d MISMATCHES' % nf2))
    return 1 if nfail or nf2 else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

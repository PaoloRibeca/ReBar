#!/usr/bin/env python3
# d0fourth.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The expansion around the instanton at relative order t^4 in zero dimensions: the d = 0 values of the generated
# pieces, their comparison with the direct Laplace expansion in both rotation gauges, the exact d1..d4 through the
# engine, and d1..d4 extracted from the exact series (a library, used by check L22).
#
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
"""d0fourth.py -- d = 0 at relative order t^4 (a library).

In d = 0 the instanton is Phi = 1: A = 1/4, I_n = int Phi^n = 1, J1 = int x^2 Phi = 0; L = (1 - 3 Phi^2)^-1 = -1/2;
L_T = s_r |Phi><Phi| = s_r (0 in the delta rotation gauge); G0 = 1.  A term vanishes if it has a factor other than
Phi (a derivative or a coordinate), a weight (x - y)^2 or an index chain; otherwise it is the product of its lines,
minus 1 (the product of the G0 lines) if it carries the subtraction of the perturbative vacuum (subG0).  The vacuum
pieces get the classical counterterm constants of gen4.constants().

  pieces(lists, sr)       the d = 0 values of the pieces of term lists (termio.load_terms), as Polys in N, c1..c5 and
                          sr (a number, or Poly.sym("sr") to keep it), with the partial sums that the negative
                          controls remove;
  run_cases(P, srs)       f, w2, w4 through t^4 (compose4) against d0direct4 for N = 1..6 and three counterterms;
  symbolic(Pd, Pg)        the same with N, c1..c5 and s_r symbolic: the Gaussian gauge must be free of s_r and equal
                          to the delta gauge; the N dependence against d0direct4 at 20 rational N, and N = 0;
  controls(data)          negative controls: one ingredient dropped or perturbed at a time;
  engine(P, Ns, Ps)       the exact d1..d4 of beta and eta_phi2 from the generated w's through engine.dn_all;
  extract(series, N, f)   d1..d4 from the exact series of instanton/exact/d0.py, with their precision.
"""
import os
import sys
from decimal import Decimal as Dec
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compose4 as C4  # noqa: E402
import d0direct4 as DD  # noqa: E402
import gen4 as G4  # noqa: E402
from poly import Poly  # noqa: E402

TOP = ("X4", "T7", "S7", "F2_3", "F2T_3", "Q2_3", "Q2T_3", "K3_2", "K3T_2", "K4_1", "K4T_1", "K4TT_1")
BLIND = ("S7", "Q2_3", "Q2T_3")                          # the pieces that d = 0 cannot see (weights x^2, (x - y)^2)
GENERIC = (Fr(1, 3), Fr(-2, 5), Fr(3, 7), Fr(-5, 11), Fr(7, 13))
CNAMES = ("c1", "c2", "c3", "c4", "c5")
D0 = {"A": Fr(1, 4), "I1": Fr(1), "I2": Fr(1), "d": Fr(0), "J1": Fr(0), "H3": Fr(0)}
D0.update({"I%d" % k: Fr(1) for k in range(3, 20)})
LINE = {"L": Fr(-1, 2), "G0": Fr(1)}
NMAX = 4
_REF = {}


def _has(t, pred):
    return any(pred(x) for org in t.origin for x in org)


CONTROLS = {                                             # the term predicates of the negative controls
    "c4_vertices": lambda t: _has(t, lambda x: x in ("L7", "C4a", "C4b")),
    "jacobian_78": lambda t: _has(t, lambda x: x.startswith("J7_") or x.startswith("J8_")),
    "rotgauss_78": lambda t: _has(t, lambda x: x.startswith("R7_") or x.startswith("R8_")),
    "cubic_V3a8": lambda t: any(tuple(org) == ("V3a",) * 8 for org in t.origin),
}


def value(key, subG0, sr):
    """the d = 0 value of a term (a Fraction, or a Poly in sr), or None if it vanishes"""
    desc, edges, r2, chains = key
    if r2 or chains or any(f != "Phi" for d in desc for f in d):
        return None
    v = Fr(1)
    for e in edges:
        v = v * (LINE[e[2]] if e[2] in LINE else sr)
    if subG0:
        v = v - 1
    if (isinstance(v, Poly) and v.iszero()) or v == 0:
        return None
    return v


def pieces(lists, sr):
    """{"pieces": {name: Poly}, "parts": {control: {name: Poly}}, "single": {name: (index, id, Poly)}, "counts":
    {name: [terms, nonzero in d = 0]}} of the term lists ({quantity: {order: [Term]}}, several of them)"""
    res = {"pieces": {}, "parts": {c: {} for c in list(CONTROLS) + ["subG0"]}, "single": {}, "counts": {}}
    const = G4.constants()
    for terms in lists:
        for q, byo in sorted(terms.items()):
            for o, ts in sorted(byo.items()):
                name = G4.PIECES[(q, o)]
                tot, sub = Poly(0), Poly(0)
                parts = {c: Poly(0) for c in CONTROLS}
                nz = 0
                for i, t in enumerate(ts):
                    v = value(t.key, t.subG0, sr)
                    if v is None:
                        continue
                    nz += 1
                    x = t.coeff * v
                    tot = tot + x
                    if t.subG0:
                        sub = sub - t.coeff                  # the -1 (the product of the G0 lines) of this term
                    for c, pred in CONTROLS.items():
                        if pred(t):
                            parts[c] = parts[c] + x
                    if name in TOP and name not in res["single"]:
                        res["single"][name] = (i, getattr(t, "id", ""), x.subs(D0))
                if q == "X":
                    tot = tot + const.get(o, Poly(0))
                res["pieces"][name] = tot.subs(D0)
                res["parts"]["subG0"][name] = sub.subs(D0)
                for c in CONTROLS:
                    res["parts"][c][name] = parts[c].subs(D0)
                res["counts"][name] = [len(ts), nz]
    syms = set(s for p in res["pieces"].values() for m in p.t for s, e in m)
    if not syms <= {"N", "c1", "c2", "c3", "c4", "c5", "sr"}:
        raise ValueError("symbols left in the d = 0 pieces: %s" % sorted(syms))
    return res


def cts_sets(N):
    return (("none", (0, 0, 0, 0, 0)), ("MPR", (-(N + 2), 2 * (N + 2), 0, 0, 0)), ("generic", GENERIC))


def ref(N, cts):
    k = (N, tuple(cts))
    if k not in _REF:
        _REF[k] = DD.direct(N, *cts)
    return _REF[k]


def compose_at(P, N, cts, sr=None, k4tt=None):
    """f, w2, w4 of compose4 at numeric N and counterterms; sr a number, or None (kept as a symbol)"""
    vals = {"N": Fr(N)}
    vals.update({c: Fr(x) for c, x in zip(CNAMES, cts)})
    if sr is not None:
        vals["sr"] = Fr(sr)
    q = {}
    for k, p in P.items():
        v = p.subs(vals)
        q[k] = v.const() if sr is not None else v
    if k4tt is not None:
        q["K4TT_1"] = q["K4TT_1"] * k4tt(N)
    return C4.compose(N, q, Fr(1))


def _const(x):
    if isinstance(x, Poly):
        return x.t.get((), Fr(0)) if all(m == () for m in x.t) else None
    return x


def agrees(w, r):
    return all(_const(w[a][i]) == r[b][i] for a, b in (("f", "F"), ("w2", "w2"), ("w4", "w4")) for i in range(1, 5))


def run_cases(P, srs, Ns=range(1, 7), k4tt=None, log=None):
    """every (N, counterterms, s_r) case against d0direct4: (all agree, the number of cases)"""
    ok, n = True, 0
    for N in Ns:
        for lab, cts in cts_sets(N):
            r = ref(N, cts)
            for sr in srs:
                w = compose_at(P, N, cts, sr, k4tt)
                good = agrees(w, r)
                ok = ok and good
                n += 1
                if log is not None:
                    log.append((N, lab, "symbol" if sr is None else str(sr), _const(w["f"][4]), _const(w["w2"][4]),
                                _const(w["w4"][4]), good))
    return ok, n


def lagrange(points):
    """the coefficients (low to high) of the polynomial through [(x, y)]"""
    n = len(points)
    coef = [Fr(0)] * n
    for i, (xi, yi) in enumerate(points):
        basis, den = [Fr(1)], Fr(1)
        for j, (xj, _) in enumerate(points):
            if j != i:
                basis = [Fr(0)] + basis
                for k in range(len(basis) - 1):
                    basis[k] -= xj * basis[k + 1]
                den *= xi - xj
        for k in range(n):
            coef[k] += yi * basis[k] / den
    while len(coef) > 1 and coef[-1] == 0:
        coef.pop()
    return coef


def poly_in_N(p):
    """a Poly in N only -> its list of coefficients"""
    out = {}
    for m, c in p.t.items():
        e = dict(m).get("N", 0)
        assert set(dict(m)) <= {"N"} and e >= 0, m
        out[e] = c
    return [out.get(k, Fr(0)) for k in range(max(out) + 1)] if out else [Fr(0)]


def symbolic(Pd, Pg):
    """(the Gaussian gauge free of s_r, identical to the delta gauge, d0direct4 at 20 rational N = the generated
    polynomial in N for f, w2, w4 at t^1..t^4 and three counterterms, {case: value at N = 0})"""
    sym = {"delta": C4.compose(Poly.sym("N"), Pd, Fr(1)), "rotgauss": C4.compose(Poly.sym("N"), Pg, Fr(1))}
    free = all(not any(s == "sr" for m in sym["rotgauss"][k][i].t for s, e in m)
               for k in ("f", "w2", "w4") for i in range(5))
    same = all(sym["rotgauss"][k][i] == sym["delta"][k][i] for k in ("f", "w2", "w4") for i in range(5))
    NS = [Fr(n) for n in range(1, 7)] + [Fr(1, 2), Fr(3, 2), Fr(5, 2), Fr(7, 2), Fr(9, 2), Fr(1, 3), Fr(2, 3),
                                          Fr(4, 3), Fr(5, 3), Fr(7, 3), Fr(11, 2), Fr(13, 3), Fr(8), Fr(10)]
    Nsym = Poly.sym("N")
    allok, zero = True, {}
    for lab in ("none", "MPR", "generic"):
        cv = {"none": dict(zip(CNAMES, (0,) * 5)), "generic": dict(zip(CNAMES, GENERIC)),
              "MPR": {"c1": -(Nsym + 2), "c2": (Nsym + 2) * 2, "c3": 0, "c4": 0, "c5": 0}}[lab]
        for i in range(1, 5):
            for k, rk in (("f", "F"), ("w2", "w2"), ("w4", "w4")):
                pN = poly_in_N(sym["delta"][k][i].subs(cv))
                pts = []
                for x in NS:
                    cts = {"none": (0,) * 5, "generic": GENERIC, "MPR": (-(x + 2), 2 * (x + 2), 0, 0, 0)}[lab]
                    pts.append((x, ref(x, cts)[rk][i]))
                ok = all(sum(c * x ** e for e, c in enumerate(pN)) == y for x, y in pts) and lagrange(pts) == pN
                allok = allok and ok
                zero["%s/%s_%d" % (lab, k, i)] = pN[0]
    return free, same, allok, zero


def controls(data):
    """the negative controls on data = {"delta": pieces(...), "rotgauss": pieces(...)} (N = 1, 2, 3, 5, three
    counterterms, s_r = 0 and 1): [(label, the comparison passes, it should pass)]"""
    out = []

    def control(label, mod, expect=False, k4tt=None, gauges=("delta", "rotgauss")):
        ok = True
        for g in gauges:
            pc = dict(data[g]["pieces"])
            mod(pc, data[g])
            ok = ok and run_cases(pc, (Fr(0),) if g == "delta" else (Fr(1),), Ns=(1, 2, 3, 5), k4tt=k4tt)[0]
        out.append((label, ok, expect))

    def drop_piece(name):
        def mod(pc, d):
            pc[name] = Poly(0)
        return mod

    def perturb(name):
        def mod(pc, d):
            pc[name] = pc[name] + d["single"][name][2] * Fr(1, 10 ** 9)
        return mod

    def drop_part(part, names=TOP):
        def mod(pc, d):
            for n in names:
                pc[n] = pc[n] - d["parts"][part][n]
        return mod

    def drop_c5(pc, d):
        pc["X4"] = pc["X4"] - Poly.sym("c5") * Fr(1, 2)

    seen = lambda n: tuple(g for g in ("delta", "rotgauss") if n in data[g]["single"])
    note = lambda gs: "" if len(gs) == 2 else " (%s gauge)" % gs[0]
    control("unaltered", lambda pc, d: None, expect=True)
    for n in TOP:
        if n in BLIND:
            control("the piece %s dropped (invisible in d = 0)" % n, drop_piece(n), expect=True)
        elif seen(n):
            control("the piece %s dropped%s" % (n, note(seen(n))), drop_piece(n), gauges=seen(n))
    for n in TOP:
        if n not in BLIND and seen(n):
            control("one term of %s times (1 + 1e-9)%s" % (n, note(seen(n))), perturb(n), gauges=seen(n))
    control("the c4 vertices L7, C4a, C4b dropped at t^4", drop_part("c4_vertices"))
    control("the Jacobian terms of order 7, 8 dropped", drop_part("jacobian_78"))
    control("the rotation-gauge terms of order 7, 8 dropped", drop_part("rotgauss_78"), gauges=("rotgauss",))
    control("the perturbative vacuum (subG0) dropped at t^4", drop_part("subG0"))
    control("the multiset V3a^8 dropped from X4", drop_part("cubic_V3a8", ("X4",)))
    control("the constant +c5 I2/2 of X4 dropped", drop_c5)
    control("<Y1 Y1 Y2 Y2> = 0 (K4TT_1 rescaled by 3/(N+1))", lambda pc, d: None, k4tt=lambda N: Fr(3, N + 1))
    return out


def engine(P, Ns=range(5), Ps=(12, 14)):
    """({N: {"test/beta": [d1..d4], "test/eta_phi2", "paper/beta", "paper/eta_phi2"}} as Fractions, all checks pass):
    for each N the closed-form bare W2, W4 of zerodim3; the generated w2, w4 and f (the delta-gauge pieces P through
    compose4) must equal the relative corrections of the closed-form discontinuities, bare and with MPR's
    counterterm; put in their place they give d1..d4 through engine.dn_all(nmax = 4), which must be the same with
    the counterterm, with every number of perturbative orders in Ps, and equal to nmax = 3 in d1..d3.  In d = 0 the
    scheme of the paper is the engine's "test" branch (Z = 1: there is no momentum)."""
    import engine as E
    import zerodim3 as Z

    def rel(tr):
        jm = tr.jmin()
        return [tr.c[jm + i] / tr.c[jm] for i in range(NMAX + 1)]

    def with_w(tr, w):
        jm = tr.jmin()
        return E.Tr(tr.A, tr.beta0, {jm + i: tr.c[jm] * w[i] for i in range(NMAX + 1)}, jm + NMAX)

    out, ok = {}, True
    for Pp in Ps:
        E.set_P(Pp)
        for N in Ns:
            W2, W4, lnZ = Z.bare(N)
            g2 = E.TS.ps_inv(W2.p)
            g4 = E.TS.ps_scal(E.TS.ps_mul(W4.p, E.TS.ps_pow(g2, 4)), -1)
            nk = Fr(N + 8, 6)
            for lab in ("bare", "mpr"):
                dW2, dW4, dZ, G2, G4_, Cc = W2.tr, W4.tr, lnZ, g2, g4, [1]
                c1, c2 = (0, 0) if lab == "bare" else (-(N + 2), 2 * (N + 2))
                if lab == "mpr":
                    G2, G4_, _, Cc = E.counterterm_series(0, Fr(c1), Fr(c2), g2, g4)
                    dW2 = E.counterterm_tr(dW2, 0, Fr(c1), Fr(c2), 2)
                    dW4 = E.counterterm_tr(dW4, 0, Fr(c1), Fr(c2), 4)
                    dZ = E.counterterm_tr(dZ, 0, Fr(c1), Fr(c2), 0)
                w = compose_at(P, N, (c1, c2, 0, 0, 0), Fr(0))
                ok = ok and w["w2"] == rel(dW2) and w["w4"] == rel(dW4) and w["f"] == rel(dZ)
                rg = E.dn_all(0, nk, G2, G4_, Cc, with_w(dW2, w["w2"]), with_w(dW4, w["w4"]), nmax=NMAX)
                r3 = E.dn_all(0, nk, G2, G4_, Cc, dW2, dW4, nmax=3)
                ds = {"%s/%s" % k: list(v[0]) for k, v in rg.items() if k[1] in ("beta", "eta_phi2")}
                ok = ok and all(ds["%s/%s" % k][:3] == list(r3[k][0])[:3] for k in rg if k[1] in ("beta", "eta_phi2"))
                if N in out:
                    ok = ok and out[N] == ds                  # the counterterm and the number of orders
                else:
                    out[N] = ds
    return out, ok


def extract(series, N, f, prec, other=None, KS=(280, 290, 300), MS=(40, 50, 60, 70, 80), central=(300, 60)):
    """(the constant and d1..d4, their precisions) from the coefficients series[f] (decimal strings, 300 orders) of
    the exact d = 0 series: t_k = f_k / prod_(i=1..k) [-a (i + b)] -> C (1 + d1/k + ...), with (a, b) of
    asymptotics.leading(0, f, N) and the constant left free, so that nothing of the expansion around the instanton
    enters.  The central value is the factorial-series interpolation through k = K - M..K (extract_factorial) at
    central; its precision the largest deviation over the windows KS x MS and from the same series computed at
    another working precision (other), never below 10^-(prec - 10).  Also |Richardson - factorial| at central."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exact"))
    import asymptotics as AS

    def run(s):
        a, b, c = AS.leading(0, f, N)
        t = AS.normalized([Dec(x) for x in s[f]], a, b, len(s[f]) - 1)
        return {(K, M): AS.extract_factorial(t, K, M, b, 4) for K in KS for M in MS}, AS.extract_richardson(
            t, central[0], central[1], 4)

    ex, rich = run(series)
    cen = ex[central]
    exo = run(other)[0][central] if other else None
    floor = Dec(10) ** -(prec - 10)
    precs = []
    for n in range(5):
        dev = max(abs(v[n] - cen[n]) for v in ex.values())
        if exo:
            dev = max(dev, abs(exo[n] - cen[n]))
        precs.append(max(dev, floor * max(abs(cen[n]), Dec(1))))
    return cen, precs, [abs(rich[n] - cen[n]) for n in range(5)]

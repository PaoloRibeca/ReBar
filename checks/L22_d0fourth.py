#!/usr/bin/env python3
# L22_d0fourth.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L22: in zero dimensions the expansion at relative order t^4 equals the direct Laplace expansion in both
# rotation gauges and gives the exact d4, which 300 exact orders of the series confirm; and the large-order constants
# of 1/nu, nu and omega derived from those of beta, eta_phi2 and eta agree with their exact series in d = 0 and 1.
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
"""L22 -- d = 0: the generated O(t^4) expansion equals the Laplace expansion, and gives the exact d4; the constants of
1/nu, nu and omega against their exact series (d = 0 and 1).

Claim (the exact series, zero dimensions: "At relative order t^4 the generated pieces equal the direct
Laplace expansion in the same way, in both rotation gauges, and give the exact d4 of the model, for instance d4(beta)
= -84167925/524288 at N = 1, which the exact series, extrapolated from 300 orders, confirm"): in zero dimensions the
pieces of the expansion through relative order t^4 (the lists of instanton/higher/generate.py: delta and wick4 in
the delta rotation gauge, rotgauss and wick4rg in the Gaussian one, with the Jacobian of the coset), composed into
the relative corrections w^(1)..w^(4) of the free energy, W2 and W4 (compose4.py), equal the direct Laplace
expansion of the O(N) integral with a source around its saddle (d0direct4.py) as exact rationals: N = 1..6, no
counterterm, MPR's and a generic one (c1..c5 = 1/3, -2/5, 3/7, -5/11, 7/13), the delta gauge and the Gaussian one
with s_r kept as a symbol and at s_r = 1, 4, 1/3; with N, c1..c5 and s_r all symbolic the Gaussian gauge is free of
s_r and identical to the delta gauge, and its dependence on N is that of the Laplace expansion at 20 rational N;
through the engine the generated w's give exactly d1..d4 of beta and eta_phi2 of the model, N = 0..4, the same with
MPR's counterterm and with 12 or 14 perturbative orders; these agree with d1..d4 extracted from 300 exact orders of
the series (instanton/data/exact-d0-N<N>-K300-p<digits>.json.xz, computed with 300 and 400 digits), within the
precision of the extraction; and each deliberate alteration of the expansion is detected.  Also (the large-order constants of the derived functions: "These relations reproduce the constants extracted from the exact series of
nu^-1, nu and omega in d = 0 (300 orders, from the exact constants of beta and eta_phi2) and in d = 1, where eta
does not vanish (250 orders), within the precision of the extraction"): the amplitudes and d1..d4 of 1/nu = 2 - eta +
eta_phi2, nu and omega = d beta/d ubar that the relations of instanton/derived.py give from those of beta, eta_phi2
and eta equal those extracted from the series of the three functions, built from the stored exact series of beta,
eta_phi2 (and eta), and four deliberate alterations of the relations are detected.

Inputs: instanton/higher (d0fourth.py, compose4.py, d0direct4.py, gen4.py, gen4fast.py, wick4.cpp, engine.py,
zerodim3.py, series.py, termio.py; generate.py writes the term lists, cached in checks/build/cache/higher-*),
instanton/exact (asymptotics.py, d0.py), instanton/data/exact-d0-N*-K300-p*.json.xz; for (f) instanton/derived.py,
instanton/data/exact-d1-N*-K250.json.xz and exact-d1.json.
What runs: the four term lists (the two of relative O(t^4) take about four minutes each the first time), the
d = 0 values of their pieces, (a) the cases against d0direct4, (b) the symbolic composition, (c) the negative
controls, (d) the engine, (e) the extraction from the stored series, whose first 30 orders at N = 1 are recomputed
by d0.py with 300 digits and must be the stored strings; (f) the series of 1/nu, nu (the inverse series) and omega
((k + 1) beta_(k+1)) built from the stored series of beta, eta_phi2 (and eta, d = 1), N = 0..4, their constants
extracted as in (e), with their a and b (b + 2 for omega), at both working precisions in d = 0 (300 orders) and at 150
digits in d = 1 (250 orders, 249 for omega), against instanton/derived.py applied to the exact constants of (d) (d =
0) and to the stored constants of beta, eta_phi2 and eta in instanton/data/exact-d1.json, their uncertainties
propagated (d = 1); then four alterations of derived.py: omega with r_beta(k) for r_beta(k + 1), nu without the
terms j >= 1 of its sum, 1/nu with 1/(k + b + 1) for 1/(k + b) and with the sign of eta reversed (both seen only in d
= 1).  About 20 minutes, thirteen once the lists are cached.
PASS: (a) every case exact; (b) free of s_r, identical, the N dependence exact; (c) every alteration behaves as it
must (the comparison fails, or still passes for the three pieces that d = 0 cannot see); (d) the generated w's
equal the closed-form ones, the d's are independent of the counterterm and of the number of perturbative orders,
d4(beta, N = 1) = -84167925/524288; (e) |d_n(series) - d_n(exact)| within the precision of the extraction for n =
1..4, every N and function, that of d4 below 1e-19 (1e-21 at N = 1); the recomputed orders identical; (f) every
amplitude and d1..d4 of the three functions within the precision of the extraction (plus, in d = 1, the propagated
uncertainties), every alteration detected.
"""
import json
import lzma
import os
import sys
import tempfile
import time
from decimal import Decimal as Dec, getcontext, localcontext
from fractions import Fraction as Fr

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("d = 0: the O(t^4) expansion equals the Laplace expansion exactly (N = 1..6, three counterterms, delta and "
         "Gaussian rotation gauges), gives the exact d1..d4 through the engine, agrees with 300 exact orders, and each "
         "alteration of it is detected; the large-order constants of 1/nu, nu and omega from those of beta, eta_phi2 "
         "and eta agree with their exact series in d = 0 and d = 1, and each alteration of the relations is detected")
QUICK = False
DATA = os.path.join(C.ROOT, "instanton", "data")
QUOTED = Fr(-84167925, 524288)                           # d4(beta) at N = 1, as the paper prints it
PRECS = (300, 400)
DERIVED = ("inverse_nu", "nu", "omega")                   # 1/nu, nu, omega (instanton/derived.py)


def series(N, prec):
    with lzma.open(os.path.join(DATA, "exact-d0-N%d-K300-p%d.json.xz" % (N, prec)), "rt") as fh:
        return json.load(fh)["series"][str(N)]


def derived_series(beta, phi, eta):
    """the coefficients of 1/nu = 2 - eta + eta_phi2, nu and omega = d beta/d ubar from those of beta, eta_phi2 and eta
    (Decimals; eta None in d = 0, where it vanishes): nu by the inversion of the series of 1/nu, omega_k = (k + 1)
    beta_(k+1), one order fewer"""
    V = [Dec(2)] + [phi[k] - (eta[k] if eta else 0) for k in range(1, len(phi))]
    inv = [1 / V[0]]
    for k in range(1, len(V)):
        inv.append(-sum(V[i] * inv[k - i] for i in range(1, k + 1)) * inv[0])
    return {"inverse_nu": V, "nu": inv, "omega": [(k + 1) * beta[k + 1] for k in range(len(beta) - 1)]}


def extract_derived(AS, coefs, other, a, b, prec):
    """([c, d1, ..., d4], their precisions) from the coefficients of a derived function, with its a and b, as
    d0fourth.extract does for beta and eta_phi2: the factorial series through k = K - M..K on the windows K - 20, K -
    10, K x M = 40..80, the central value at (K, 60), its precision the largest deviation over the windows and from
    the same series at another working precision (other, when there is one), never below 10^-(prec - 10); c =
    C/Gamma(b + 1)"""
    K = len(coefs) - 1

    def run(s):
        t = AS.normalized(s, a, b, K)
        return {(k, m): AS.extract_factorial(t, k, m, b, 4) for k in (K - 20, K - 10, K) for m in (40, 50, 60, 70, 80)}
    ex = run(coefs)
    cen = ex[K, 60]
    oth = run(other)[K, 60] if other else None
    floor = Dec(10) ** -(prec - 10)
    precs = []
    for n in range(5):
        dev = max(abs(v[n] - cen[n]) for v in ex.values())
        if oth:
            dev = max(dev, abs(oth[n] - cen[n]))
        precs.append(max(dev, floor * max(abs(cen[n]), Dec(1))))
    gb = AS.gamma_q(b + 1)
    return [cen[0] / gb] + cen[1:], [precs[0] / gb] + precs[1:]


def derived_inputs(ds):
    """(f): per (d, N) the extracted constants of 1/nu, nu and omega and the inputs of instanton/derived.py: d = 0 at
    PRECS[0] digits, the exact d1..d4 of beta and eta_phi2 of (d) and the 300 stored orders; d = 1 at 150 digits, the
    constants of beta, eta_phi2 and eta of instanton/data/exact-d1.json (extracted from 250 orders, with their
    uncertainties) and the 250 stored orders of instanton/data/exact-d1-N<N>-K250.json.xz"""
    sys.path.insert(0, os.path.join(C.ROOT, "instanton", "exact"))
    import asymptotics as AS
    dec = lambda x: Dec(x.numerator) / Dec(x.denominator)
    out = {}
    with localcontext() as ctx:
        ctx.prec = PRECS[0]
        for N in sorted(ds):
            s, so = series(N, PRECS[0]), series(N, PRECS[1])
            ser = derived_series([Dec(x) for x in s["beta"]], [Dec(x) for x in s["eta_phi2"]], None)
            oth = derived_series([Dec(x) for x in so["beta"]], [Dec(x) for x in so["eta_phi2"]], None)
            lead = {f: AS.leading(0, f, N) for f in ("beta", "eta_phi2")}
            a, b = lead["beta"][0], Fr(lead["beta"][1])
            ext = {f: extract_derived(AS, ser[f], oth[f], a, b + (2 if f == "omega" else 0), PRECS[0])
                   for f in DERIVED}
            base = {f: [dec(x) for x in ds[N]["test/%s" % f]] for f in ("beta", "eta_phi2")}
            base["eta"] = [Dec(0)] * 4
            out[0, N] = dict(a=a, b=dec(b), c={f: lead[f][2] for f in lead}, ratio=Dec(0), base=base,
                             unc={f: [Dec(0)] * 4 for f in base}, V=ser["inverse_nu"][:5], ext=ext, prec=PRECS[0])
    st = json.load(open(os.path.join(DATA, "exact-d1.json")))
    with localcontext() as ctx:
        ctx.prec = 150
        for N in sorted(ds):
            with lzma.open(os.path.join(DATA, "exact-d1-N%d-K250.json.xz" % N), "rt") as fh:
                raw = json.load(fh)
            s = {f: [Dec(x) for x in raw[f + "_paper"]] for f in ("beta", "eta_phi2", "eta")}
            ser = derived_series(s["beta"], s["eta_phi2"], s["eta"])
            lead = {f: AS.leading(1, f, N) for f in s}
            a, b = lead["beta"][0], Fr(lead["beta"][1])
            assert lead["eta_phi2"][1] == b and lead["eta"][1] == b - 1
            ext = {f: extract_derived(AS, ser[f], None, a, b + (2 if f == "omega" else 0), 150) for f in DERIVED}
            E = st["N"][str(N)]
            out[1, N] = dict(a=a, b=dec(b), c={f: lead[f][2] for f in lead}, ratio=lead["eta"][2] / lead["eta_phi2"][2],
                             base={f: [Dec(E[f + "_paper"]["d%d" % n]["value"]) for n in range(1, 5)] for f in s},
                             unc={f: [Dec(E[f + "_paper"]["d%d" % n]["unc"]) for n in range(1, 5)] for f in s},
                             V=ser["inverse_nu"][:5], ext=ext, prec=150)
    return out


def derived_compare(DV, inp, log=None):
    """(f): instanton/derived.py (the module DV, possibly altered) applied to the constants of beta, eta_phi2 and eta
    against the constants extracted from the series of 1/nu, nu and omega: |c(formula)/c(extracted) - 1| and |d_n
    (formula) - d_n(extracted)| within the precision of the extraction plus, in d = 1, the uncertainties of the
    constants of beta, eta_phi2 and eta propagated (in quadrature, by moving each by its uncertainty); (all within,
    the largest |difference| over its tolerance)"""
    ok, worst = True, 0.0
    for (d, N), x in sorted(inp.items()):
        with localcontext() as ctx:
            ctx.prec = x["prec"]
            run = lambda base: DV.all_d(x["a"], x["b"], x["ratio"], base["beta"], base["eta_phi2"], base["eta"], x["V"])
            val = run(x["base"])
            var = {f: [Dec(0)] * 4 for f in DERIVED}
            for g in x["base"]:
                for n in range(4):
                    if x["unc"][g][n]:
                        B = {h: list(v) for h, v in x["base"].items()}
                        B[g][n] += x["unc"][g][n]
                        for f, v in run(B).items():
                            var[f] = [s + (y - y0) ** 2 for s, y, y0 in zip(var[f], v, val[f])]
            amp = DV.amplitudes(x["a"], x["b"], x["c"]["beta"], x["c"]["eta_phi2"], DV.inverse_square(x["V"])[0])
            for f in DERIVED:
                ev, ep = x["ext"][f]
                rc = abs(amp[f][0] / ev[0] - 1)
                tc = ep[0] / abs(ev[0])
                diff = [abs(val[f][n] - ev[n + 1]) for n in range(4)]
                tol = [ep[n + 1] + var[f][n].sqrt() for n in range(4)]
                good = rc <= tc and all(diff[n] <= tol[n] for n in range(4))
                ok = ok and good
                worst = max([worst, float(rc / tc)] + [float(diff[n] / tol[n]) for n in range(4)])
                if log is not None:
                    log.append("  d=%d N=%d %-10s |c/c(series) - 1| %.0e (precision %.0e); d1..d4 |difference| %s, "
                               "tolerance %s: %s" % (d, N, f, rc, tc, " ".join("%.0e" % v for v in diff),
                                                     " ".join("%.0e" % v for v in tol),
                                                     "within" if good else "NOT within"))
    return ok, worst


def derived_controls(DV, inp):
    """(f): deliberate alterations of instanton/derived.py, each of which the comparison must detect: omega with
    r_beta(k) in place of r_beta(k + 1); nu without the terms j >= 1 of its sum; 1/nu with 1/(k + b + 1) in place of
    1/(k + b) for eta, and with the sign of eta reversed (both seen only in d = 1, where eta does not vanish)"""
    shifted, inverse_square, inverse_nu = DV.shifted, DV.inverse_square, DV.inverse_nu
    alterations = (
        ("omega with r_beta(k) for r_beta(k + 1)", "shifted",
         lambda ds, s, n, one: shifted(ds, 0 if s == 1 else s, n, one)),
        ("nu without the terms j >= 1 of its sum", "inverse_square", lambda V, n=4: inverse_square(V, n)[:1]),
        ("1/nu with 1/(k + b + 1) for 1/(k + b)", "inverse_nu",
         lambda b, ratio, dphi, deta, n=4: inverse_nu(b + 1, ratio, dphi, deta, n)),
        ("1/nu with the sign of eta reversed", "inverse_nu",
         lambda b, ratio, dphi, deta, n=4: inverse_nu(b, -ratio, dphi, deta, n)))
    out = []
    for label, name, fn in alterations:
        keep = getattr(DV, name)
        setattr(DV, name, fn)
        try:
            out.append((label, derived_compare(DV, inp)[0]))
        finally:
            setattr(DV, name, keep)
    return out


def main():
    t0 = time.time()
    sys.path.insert(0, C.HIGHER)
    F = C.load("d0fourth", os.path.join(C.HIGHER, "d0fourth.py"))
    TIO = C.load("termio", os.path.join(C.HIGHER, "termio.py"))
    Poly = F.Poly
    load = lambda what, f: TIO.load_terms(os.path.join(C.higher_terms(what), f))["terms"]
    data = {}
    for g, names, sr in (("delta", (("delta", "terms3.json"), ("wick4", "terms4-wick.json")), Fr(0)),
                         ("rotgauss", (("rotgauss", "terms3-rotgauss.json"), ("wick4rg", "terms4-wick-rotgauss.json")),
                          Poly.sym("sr"))):
        data[g] = F.pieces([load(w, f) for w, f in names], sr)
        n = sum(data[g]["counts"][p][0] for p in F.TOP)
        nz = sum(data[g]["counts"][p][1] for p in F.TOP)
        print("%s gauge: %d pieces, %d terms at relative O(t^4), %d of them nonzero in d = 0 (%.0f s)" % (
            g, len(data[g]["pieces"]), n, nz, time.time() - t0))
        sys.stdout.flush()
    P = {g: data[g]["pieces"] for g in data}
    # (a) the cases
    oka, cases = True, 0
    for g, srs in (("delta", (Fr(0),)), ("rotgauss", (None, Fr(1), Fr(4), Fr(1, 3)))):
        log = []
        ok, n = F.run_cases(P[g], srs, log=log)
        oka, cases = oka and ok, cases + n
        for e in log:
            if not e[6] or (e[0] in (1, 4) and e[2] in ("0", "symbol")):
                print("  %-8s N=%d %-8s s_r=%-6s f4 %-24s w2^(4) %-24s w4^(4) %-24s %s" % (
                    (g,) + e[:6] + ("exact" if e[6] else "MISMATCH",)))
        print("(a) %s gauge: %d cases against d0direct4, %s" % (g, n, "all exact" if ok else "MISMATCH"))
    # (b) symbolic
    free, same, okn, zero = F.symbolic(P["delta"], P["rotgauss"])
    okb = free and same and okn
    print("(b) N, c1..c5, s_r symbolic: the Gaussian gauge free of s_r: %s; identical to the delta gauge: %s; the "
          "dependence on N that of d0direct4 at 20 rational N: %s; at N = 0 without counterterm: f4 %s, w2^(4) %s, "
          "w4^(4) %s" % (free, same, okn, zero["none/f_4"], zero["none/w2_4"], zero["none/w4_4"]))
    sys.stdout.flush()
    # (c) negative controls
    ctl = F.controls(data)
    okc = all(p == e for _, p, e in ctl)
    for label, p, e in ctl:
        print("    %-52s %s" % (label, ("passes" if p else "fails") + (", as it must" if p == e else " (BAD)")))
    nfail = sum(1 for _, p, e in ctl if not e)
    print("(c) %d controls, %d of them alterations that must fail: %s" % (len(ctl), nfail, "all as expected" if okc
                                                                          else "NOT as expected"))
    sys.stdout.flush()
    # (d) the engine
    ds, okd = F.engine(P["delta"])
    for N in sorted(ds):
        print("  N=%d  beta d1..d4 = %s;  eta_phi2 d1..d4 = %s" % (
            N, ", ".join(str(x) for x in ds[N]["test/beta"]), ", ".join(str(x) for x in ds[N]["test/eta_phi2"])))
    okq = ds[1]["test/beta"][3] == QUOTED
    print("(d) generated w's = closed forms, d's independent of the counterterm and of the perturbative orders, "
          "d1..d3 = nmax 3: %s; d4(beta, N = 1) = %s: %s" % (okd, QUOTED, okq))
    okd = okd and okq
    sys.stdout.flush()
    # (e) the exact series
    getcontext().prec = PRECS[0]
    dec = lambda x: Dec(x.numerator) / Dec(x.denominator)
    oke, worst, wprec = True, Dec(0), Dec(0)
    for N in sorted(ds):
        s, so = series(N, PRECS[0]), series(N, PRECS[1])
        for f in ("beta", "eta_phi2"):
            cen, precs, rich = F.extract(s, N, f, PRECS[0], so)
            diff = [abs(cen[n] - dec(ds[N]["test/%s" % f][n - 1])) for n in range(1, 5)]
            good = all(diff[n - 1] <= precs[n] for n in range(1, 5)) and precs[4] < Dec("1e-19" if N != 1 else "1e-21")
            oke = oke and good
            worst, wprec = max(worst, diff[3]), max(wprec, precs[4])
            print("  N=%d %-9s d4 series %s +- %.1e, exact %s, |difference| %.1e; d1..d3 |difference| %s; |Richardson "
                  "- factorial| %.1e: %s" % (N, f, format(cen[4], ".30e"), precs[4], ds[N]["test/%s" % f][3], diff[3],
                                              " ".join("%.0e" % x for x in diff[:3]), rich[4],
                                              "within" if good else "NOT within"))
            sys.stdout.flush()
    d = tempfile.mkdtemp(prefix="rebar-L22-")
    out = os.path.join(d, "d0.json")
    st, so_, se = C.run([sys.executable, "-I", "-B", os.path.join(C.ROOT, "instanton", "exact", "d0.py"), "--K", "30",
                         "--N", "1", "--json", out], env=dict(C.ENV, D0PREC=str(PRECS[0])))
    same30 = False
    if st == 0:
        new = json.load(open(out))["series"]["1"]
        old = series(1, PRECS[0])
        same30 = all(new[f] == old[f][:31] for f in ("beta", "eta_phi2"))
    print("(e) d1..d4 from 300 exact orders within the precision of the extraction: %s (d4: precision <= %.1e, "
          "|difference| <= %.1e); 30 orders at N = 1 recomputed with %d digits identical: %s" % (
              oke, wprec, worst, PRECS[0], same30))
    oke = oke and same30
    sys.stdout.flush()
    # (f) the large-order constants of 1/nu, nu and omega (instanton/derived.py) against their exact series
    sys.path.insert(0, os.path.join(C.ROOT, "instanton"))
    import derived as DV
    inp = derived_inputs(ds)
    log = []
    okf, worstf = derived_compare(DV, inp, log)
    for line in log:
        print(line)
    ctlf = derived_controls(DV, inp)
    for label, p in ctlf:
        print("    %-52s %s" % (label, "passes (BAD)" if p else "fails, as it must"))
    print("(f) 1/nu, nu, omega: the relations of instanton/derived.py on the exact constants of beta and eta_phi2 "
          "(d = 0) and on the extracted ones of beta, eta_phi2, eta (d = 1) give the constants extracted from their "
          "series, N = 0..4: %s (largest |difference| / tolerance %.1e); %d alterations detected: %s" % (
              okf, worstf, len(ctlf), not any(p for _, p in ctlf)))
    okf = okf and not any(p for _, p in ctlf)
    ok = oka and okb and okc and okd and oke and okf
    C.verdict("L22", ok, "%d d = 0 cases exact at t^4 (f, w2, w4; delta and Gaussian rotation gauges); symbolic in N, "
              "c1..c5, s_r: %s; %d controls as expected (%d alterations fail); d1..d4 of beta, eta_phi2 exact through "
              "the engine, N = 0..4, d4(beta, N = 1) = %s; 300 exact orders agree (d4 to %.0e, precision %.0e); the "
              "constants of 1/nu, nu, omega agree with their series in d = 0 and 1: %s, %d alterations detected; %.0f s"
              % (cases, "yes" if okb else "NO", len(ctl), nfail, ds[1]["test/beta"][3], worst, wprec,
                 "yes" if okf else "NO", sum(1 for _, p in ctlf if not p), time.time() - t0))


if __name__ == "__main__":
    main()

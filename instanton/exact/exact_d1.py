#!/usr/bin/env python3
# exact_d1.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The large-order corrections of the exact d = 1 O(N) series, from the factorial-series fits
# of extract.cpp: C and d1..d4 of every function for N = 0..4 with their uncertainties, the leading amplitudes
# against series/largeorder.py transcribed to d = 1, and the closed forms of d1 -> instanton/data/exact-d1.json.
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
"""exact_d1.py -- tables and instanton/data/exact-d1.json from the extractions of the exact d = 1 series.

usage: exact_d1.py --dir DIR [--json OUT]

Reads DIR/extract-N<N>-K<K>.txt (extract.cpp on the first K = 250, 200 and 150 orders of the series of N = 0..4; at
N = 0, where E0 vanishes identically, without E0).
For every series and quantity (C, d1..d4) the value is that of the fit at kend = K, m = 50, and its uncertainty the
largest deviation from it (plus the radius of the ball) of the fits with kend = K, K-10 and m = 30..120 (fits whose
radius exceeds 1e-35 are skipped and counted); err200 and err150 are the differences of the K = 200 and K = 150
values from the K = 250 one, a test of the uncertainties. Then
  - the amplitude ratios c(exact)/c(largeorder.py at d = 1) - 1 of the K = 250 extraction;
  - the checks d1(E0) = -(21N^2+54N+20)/72 and d1(paper) - d1(test) = 4(N+2)/243;
  - integer relations (LLL at 20 digits, then checked to the full precision) for d1 in the basis {1, 1/pi^2, pi^2},
    which holds for N = 1 only;
  - the closed forms of d1 for every N (asymptotics.closed_d1) against the extracted values.
--json writes all of this (instanton/data/exact-d1.json)."""
import json
import os
import sys
from decimal import Decimal as D, getcontext
from fractions import Fraction as F

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import asymptotics as AS  # noqa: E402

SERIES = ("beta_paper", "eta_phi2_paper", "eta_paper", "beta_test", "eta_phi2_test", "E0")
QUANTITIES = ("C", "d1", "d2", "d3", "d4")
KS = (250, 200, 150)
M_CENTRAL, M_SPREAD = 50, (30, 40, 50, 60, 70, 80, 100, 120)


def read_extract(path):
    """the 'fit' rows {(name, kend, m): [(midpoint, radius) for C, d1..d4]} and the 'amplitude' ratios"""
    fits, amp = {}, {}
    with open(path) as fh:
        for line in fh:
            w = line.split()
            if w and w[0] == "fit":
                fits[(w[1], int(w[2]), int(w[3]))] = [(D(w[4 + 2 * i]), float(w[5 + 2 * i])) for i in range(5)]
            elif w and w[0] == "amplitude" and len(w) > 3:
                amp[w[1]] = line.split(None, 2)[2].split("] ", 1)[1].strip()
    return fits, amp


def summarize(fits, K):
    """{name: {q: [value, uncertainty]}} as described in the docstring"""
    out = {}
    for name in dict.fromkeys(k[0] for k in fits):
        c = fits[(name, K, M_CENTRAL)]
        res = {}
        for i, q in enumerate(QUANTITIES):
            devs = [abs(v[i][0] - c[i][0]) + D(v[i][1]) for (n, ke, m), v in fits.items()
                    if n == name and ke in (K, K - 10) and m in M_SPREAD and v[i][1] <= 1e-35]
            res[q] = [str(c[i][0]), "%.1e" % max(devs)]
        out[name] = res
    return out


def lll(B, delta=F(3, 4)):
    """LLL reduction of the integer row basis B, in exact rationals"""
    B = [list(map(int, r)) for r in B]
    n = len(B)

    def dot(u, v):
        return sum(F(a) * b for a, b in zip(u, v))

    def gram_schmidt():
        bs, mu = [], [[F(0)] * n for _ in range(n)]
        for i in range(n):
            v = [F(x) for x in B[i]]
            for j in range(i):
                mu[i][j] = dot(B[i], bs[j]) / dot(bs[j], bs[j])
                v = [a - mu[i][j] * b for a, b in zip(v, bs[j])]
            bs.append(v)
        return bs, mu
    bs, mu = gram_schmidt()
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            q = round(mu[k][j])
            if q:
                B[k] = [a - q * b for a, b in zip(B[k], B[j])]
                bs, mu = gram_schmidt()
        if dot(bs[k], bs[k]) >= (delta - mu[k][k - 1] ** 2) * dot(bs[k - 1], bs[k - 1]):
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            bs, mu = gram_schmidt()
            k = max(k - 1, 1)
    return B


def relation(x, digits, basis):
    """the smallest integer relation c0 x + sum_i c_i basis_i = 0 at 'digits' digits, as (c0, [c_i])"""
    vals = [x] + basis
    S = D(10) ** digits
    rows = []
    for i, v in enumerate(vals):
        r = [0] * len(vals)
        r[i] = 1
        rows.append(r + [int((v * S).to_integral_value())])
    red = lll(rows)
    best = min(red, key=lambda r: max(abs(c) for c in r[:-1]) if r[0] else 10 ** 99)
    return best[0], best[1:len(vals)]


def main(argv):
    if "--dir" not in argv:
        sys.exit(__doc__)
    ddir = argv[argv.index("--dir") + 1]
    getcontext().prec = 80
    out = {"N": {}}
    summ, amps = {}, {}
    for n in (0, 1, 2, 3, 4):
        for k in KS:
            p = os.path.join(ddir, "extract-N%d-K%d.txt" % (n, k))
            if os.path.exists(p):
                fits, amp = read_extract(p)
                summ[(n, k)] = summarize(fits, k)
                if k == KS[0]:
                    amps[n] = amp
    print("The exact d = 1 O(N) series: large-order corrections from K = 250 orders (uncertainty: spread of the "
          "factorial-series fits; err200, err150 = |value(K) - value(250)|)")
    for n in (0, 1, 2, 3, 4):
        S = {k: summ.get((n, k)) for k in KS}
        if not S[250]:
            continue
        rn = {}
        print("N = %d   (a = 3/%d, b = %s, b_eta = %s)" % (n, n + 8, F(n + 4, 2), F(n + 2, 2)))
        for s in SERIES:
            if s not in S[250]:
                continue
            rn[s] = {}
            for q in QUANTITIES:
                v, u = S[250][s][q]
                e = ["%.1e" % abs(D(S[k][s][q][0]) - D(v)) if S[k] and s in S[k] else "  -  " for k in KS[1:]]
                rn[s][q] = {"value": v, "unc": u, "err200": e[0], "err150": e[1]}
            print("  %-15s C  %s +- %s" % (s, D(rn[s]["C"]["value"]).quantize(D(10) ** -30), rn[s]["C"]["unc"]))
            for q in QUANTITIES[1:]:
                r = rn[s][q]
                print("  %-15s %s %s +- %s   (err200 %s, err150 %s)" % ("", q, format(D(r["value"]), "+.28f"),
                                                                     r["unc"], r["err200"], r["err150"]))
        out["N"][n] = rn
    print("amplitudes: c(exact series)/c(largeorder.py at d = 1, DBAR13 = e^2/3) - 1   [kend = 250, m = 80]")
    for n in sorted(amps):
        print("  N = %d: %s" % (n, ";  ".join("%s %s" % kv for kv in amps[n].items())))
    out["amplitude_ratio_minus_1"] = amps
    print("checks of the extraction")
    for n in out["N"]:
        rn = out["N"][n]
        if "E0" in rn:
            e0, ex = D(rn["E0"]["d1"]["value"]), AS.closed_d1(1, "E0", n)
            print("  N = %d  E0 d1 = %s, exact -(21N^2+54N+20)/72 = %s, diff %.1e" % (n, format(e0, "+.28f"),
                                                                                  format(ex, "+.28f"), e0 - ex))
        sh = D(4 * (n + 2)) / 243
        for f in ("beta", "eta_phi2"):
            dd = D(rn[f + "_paper"]["d1"]["value"]) - D(rn[f + "_test"]["d1"]["value"])
            print("  N = %d  d1(%s paper) - d1(%s test) = %s, 4(N+2)/243 = %s, diff %.1e" % (
                n, f, f, format(dd, "+.28f"), format(sh, "+.28f"), dd - sh))
    print("integer relations for d1 in the basis {1, 1/pi^2, pi^2} (LLL at 20 digits, then checked to all digits)")
    cf = {}
    p2 = AS.pi() ** 2
    for n in out["N"]:
        for s in SERIES[:5]:
            r = out["N"][n][s]["d1"]
            x, u = D(r["value"]), D(r["unc"])
            basis = [D(1), 1 / p2, p2]
            c0, c = relation(x, 20, basis)
            if c0 == 0:
                continue
            pred = -(c[0] * basis[0] + c[1] * basis[1] + c[2] * basis[2]) / c0
            ok = abs(pred - x) <= 3 * u + D(10) ** -27
            form = "%s %s/pi^2 %s pi^2" % (F(-c[0], c0), F(-c[1], c0), F(-c[2], c0))
            print("  N = %d  %-15s d1 = %-40s  (pred - value = %.1e, unc %.1e) %s" % (
                n, s, form, pred - x, u, "CONFIRMED" if ok else "rejected"))
            if ok:
                cf.setdefault(n, {})[s] = form
    out["closed_forms_d1"] = cf
    print("closed forms of d1 for every N:")
    print("  d1(beta)     = (405N^2+890N+124)/1944 - [48+2(N-1)(7 zeta(3)-2)]/(3 pi^2)")
    print("  d1(eta_phi2) = (405N^2-82N-1172)/1944 - [8+(N-1)(7 zeta(3)-2)]/(3 pi^2) - pi^2/8")
    print("  (paper scheme; the test scheme is smaller by 4(N+2)/243)")
    gen = {}
    for n in out["N"]:
        for s in ("beta_test", "eta_phi2_test", "beta_paper", "eta_phi2_paper"):
            f, scheme = s.rsplit("_", 1)
            v = AS.closed_d1(1, f, n, scheme)
            r = out["N"][n][s]["d1"]
            dd = v - D(r["value"])
            gen.setdefault(n, {})[s] = {"formula": format(v, "+.30f"), "diff": "%.1e" % dd, "unc": r["unc"]}
            print("  N = %d  %-15s formula %s   extracted %s   diff %.1e (unc %s)" % (
                n, s, format(v, "+.27f"), format(D(r["value"]), "+.27f"), dd, r["unc"]))
    out["closed_forms_d1_general_N"] = gen
    if 1 in out["N"]:
        print("d1(eta) at N = 1: %s +- %s" % (format(D(out["N"][1]["eta_paper"]["d1"]["value"]), "+.25f"),
                                             out["N"][1]["eta_paper"]["d1"]["unc"]))
    if "--json" in argv:
        doc = {"_comment": "The exact d = 1 O(N) series (instanton/data/exact-d1-N<N>-K250.json.xz): amplitudes C and "
               "corrections d1..d4 of r_k = coef_k/(C (-a)^k Gamma(k+b+1)/Gamma(b+1)) extracted from 250 orders, "
               "with uncertainties; closed forms of d1 in d = 1.  Written by instanton/exact/exact_d1.py from the "
               "fits of instanton/exact/extract."}
        doc.update(out)
        with open(argv[argv.index("--json") + 1], "w") as fh:
            json.dump(doc, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

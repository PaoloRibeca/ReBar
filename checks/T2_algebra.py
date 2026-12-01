#!/usr/bin/env python3
# T2_algebra.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check T2: the RG functions of the cubic and O(n) x O(2) models obey their exact properties.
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
"""T2 -- the RG functions of the cubic and O(n) x O(2) models obey their exact properties.

Claim (paper, Sec. "Other symmetry groups"; groups/README.md): the Callan-Symanzik relations with two couplings
(groups/rg.py) give coefficients that reproduce the exact one- and two-loop terms of Carmona, Pelissetto and Vicari
(CPV, eqs. 2.13-2.16) and of Pelissetto, Rossi and Vicari (PRV, Tables I and II); reduce at v = 0 to the O(N) series
(O(2n) for O(n) x O(2)) and, for the cubic model at u = 0, to the Ising series, both from the same integrals; and
obey CPV's identities at N = 1 and N = 2 (Sec. II, (iii) and (iv)) and, for O(n) x O(2) at n = 1, the vanishing of
the v dependence of beta_ubar (PRV's factor N - 1).

Inputs: groups/generated/{cubic,onm}-{sums,coefficients}.json; results/checks/groups/cpv-cubic.tsv, prv-onm.tsv (the
exact rows); series/coefficients.py (the single-coupling Callan-Symanzik algebra of the ten-loop paper).
What runs:
  (a) the exact one- and two-loop entries of CPV and PRV against ours at every N of the tables;
  (b) the v = 0 entries (u = 0 for the Ising reduction) against series/coefficients.py's rg() fed with our sums at
      v = 0 (at N = 1), at every N of the tables;
  (c) the identities, evaluated with the tables at N = 1 and N = 2 on 20 points |ubar|, |vbar| <= 0.4 (every degree
      separately, since they hold degree by degree), and the beta_ubar entries with j >= 1 of O(n) x O(2) at n = 1;
  (d) the polynomials in N of the coefficients files at the N of the tables against the tables.
PASS: (a) relative deviation <= 1e-13; (b) <= 1e-12; (c) <= 1e-12 of the size of the terms; (d) <= 1e-11.
"""
import json, os, random, sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = "the cubic and O(n) x O(2) coefficients reproduce the exact one- and two-loop terms of CPV and PRV, reduce to O(N), O(2n) and Ising, and obey CPV's N = 1, N = 2 identities (groups/)"
QUICK = True


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b)) if a != b else 0.0


def evaluate(tab, t, group, R, ub, vb, deg):
    """(the degree-deg part of the function of table t at (ubar, vbar), from the entries R^-i X_ij at this N; the sum of
    the absolute values of its terms)"""
    LIT = C.groups_module("literature")
    tot = size = 0.0
    for key, (v, e) in tab[t].items():
        i, j = map(int, key.split(","))
        if LIT.degree(group, t, i, j) != deg:
            continue
        if t == "bu":
            x = v * R ** i * ub ** (i + 1) * vb ** j
        elif t == "bv":
            x = v * R ** i * ub ** i * vb ** (j + 1)
        else:
            x = v * R ** i * ub ** i * vb ** j
        tot += x
        size += abs(x)
    return tot, size


def violation(lhs, rhs):
    """|sum lhs - sum rhs| over the sizes of all their terms, for lists of (value, size)"""
    size = sum(s for v, s in lhs + rhs)
    return abs(sum(v for v, s in lhs) - sum(v for v, s in rhs)) / size if size else 0.0


def main():
    LIT = C.groups_module("literature")
    rg = C.groups_module("rg")
    CO = C.series_module("coefficients")
    gen = os.path.join(C.GROUPS, "generated")
    res = {g: json.load(open(os.path.join(gen, "%s-coefficients.json" % g))) for g in ("cubic", "onm")}
    sums = {g: rg.load_sums(os.path.join(gen, "%s-sums.json" % g)) for g in ("cubic", "onm")}
    ok = True
    # (a) exact low orders
    wa, na = 0.0, 0
    for g, fn in (("cubic", "cpv-cubic.tsv"), ("onm", "prv-onm.tsv")):
        for t, d in LIT.load(fn).items():
            for (i, j), terms in d.items():
                if not all(x[4] for x in terms):
                    continue
                for Nk, tab in res[g]["N"].items():
                    v, e, ex = LIT.at(terms, float(Nk))
                    wa = max(wa, rel(tab[t]["%d,%d" % (i, j)][0], v))
                    na += 1
    print("  (a) %d exact one- and two-loop entries x N (CPV eqs. 2.13-2.16, PRV Tables I-II): largest relative deviation %.1e"
          % (na, wa))
    ok &= wa <= 1e-13
    # (b) v = 0 and u = 0 against the single-coupling algebra
    wb, nb = 0.0, 0
    for g in ("cubic", "onm"):
        for Nk, tab in res[g]["N"].items():
            N = float(Nk)
            NO = N if g == "cubic" else 2 * N                     # O(N) or O(2n)
            R = 9.0 / (NO + 8)
            at = rg.sums_at(sums[g], N)
            vals = {(kd, L): s.get((0, 0), 0.0) for o, (kd, L, V, s, tk, Cv) in at.items()}
            ref = CO.rg(vals, NO)
            for t, f in (("bu", "beta"), ("ephi", "eta"), ("et", "eta_phi2"), ("nu", "nu")):
                for key, (v, e) in tab[t].items():
                    i, j = map(int, key.split(","))
                    if j:
                        continue
                    n = i + 1 if (t == "bu" and g == "cubic") else i
                    if n >= len(ref[f]):
                        continue
                    want = ref[f][n] / R ** i if t != "bu" or g == "cubic" else ref[f][n] * R ** (1 - i)
                    wb = max(wb, rel(v, want))
                    nb += 1
            if g == "cubic":
                at1 = rg.sums_at(sums[g], 1)
                ising = CO.rg({(kd, L): s.get((0, 0), 0.0) for o, (kd, L, V, s, tk, Cv) in at1.items()}, 1.0)
                for t, f, sh in (("bv", "beta", 1), ("ephi", "eta", 0), ("et", "eta_phi2", 0), ("nu", "nu", 0)):
                    for key, (v, e) in tab[t].items():
                        i, j = map(int, key.split(","))
                        if i or j + sh >= len(ising[f]):
                            continue
                        wb = max(wb, rel(v, ising[f][j + sh]))
                        nb += 1
    print("  (b) %d entries at v = 0 (O(N); O(2n)) and u = 0 (Ising) against series/coefficients.py on the same sums: "
          "largest relative deviation %.1e" % (nb, wb))
    ok &= wb <= 1e-12
    # (c) identities
    rnd = random.Random(2026)
    pts = [(rnd.uniform(-0.4, 0.4), rnd.uniform(-0.4, 0.4)) for _ in range(20)]
    wc = 0.0
    c = res["cubic"]
    t1, t2, R2 = c["N"]["1"], c["N"]["2"], 9.0 / 10
    ev = lambda tab, t, R, u, v, deg: evaluate(tab, t, "cubic", R, u, v, deg)
    for deg in range(1, c["degrees"]["bu"] + 1):
        for ub, vb in pts:
            # N = 1: beta_ubar(u, x - u) + beta_vbar(u, x - u) = beta_vbar(0, x), here x = vb
            wc = max(wc, violation([ev(t1, "bu", 1.0, ub, vb - ub, deg), ev(t1, "bv", 1.0, ub, vb - ub, deg)],
                                   [ev(t1, "bv", 1.0, 0.0, vb, deg)]))
            # N = 2: beta_ubar(T x) + 5/3 beta_vbar(T x) = beta_ubar(x), beta_vbar(T x) = -beta_vbar(x), T x = (u + 5v/3, -v)
            u2, v2 = ub + 5.0 / 3.0 * vb, -vb
            a, b = ev(t2, "bu", R2, u2, v2, deg), ev(t2, "bv", R2, u2, v2, deg)
            wc = max(wc, violation([a, (5.0 / 3.0 * b[0], 5.0 / 3.0 * b[1])], [ev(t2, "bu", R2, ub, vb, deg)]))
            b2 = ev(t2, "bv", R2, ub, vb, deg)
            wc = max(wc, violation([b], [(-b2[0], b2[1])]))
    for t in ("ephi", "et"):
        for deg in range(1, c["degrees"][t] + 1):
            for ub, vb in pts:
                wc = max(wc, violation([ev(t1, t, 1.0, ub, vb - ub, deg)], [ev(t1, t, 1.0, 0.0, vb, deg)]))
                wc = max(wc, violation([ev(t2, t, R2, ub + 5.0 / 3.0 * vb, -vb, deg)], [ev(t2, t, R2, ub, vb, deg)]))
    t1 = res["onm"]["N"]["1"]["bu"]
    scale = max(abs(v) for v, e in t1.values())
    wn = max(abs(v) for key, (v, e) in t1.items() if int(key.split(",")[1]) >= 1) / scale
    print("  (c) cubic N = 1 (CPV (iii)) and N = 2 (CPV (iv)) identities, every degree, 20 points: largest violation %.1e "
          "of the terms; O(n) x O(2) at n = 1, beta_ubar entries with j >= 1: largest %.1e of the largest entry" % (wc, wn))
    ok &= wc <= 1e-12 and wn <= 1e-12
    # (d) polynomials in N against the tables
    wd = 0.0
    for g in ("cubic", "onm"):
        for t, d in res[g]["poly"].items():
            for key, cs in d.items():
                for Nk, tab in res[g]["N"].items():
                    N = float(Nk)
                    v = sum(x * N ** p for p, x in enumerate(cs))
                    scale = sum(abs(x) * N ** p for p, x in enumerate(cs))
                    wd = max(wd, abs(v - tab[t][key][0]) / scale if scale else abs(tab[t][key][0]))
    print("  (d) the polynomials in N at the N of the tables: largest deviation %.1e of the size of their terms" % wd)
    ok &= wd <= 1e-11
    C.verdict("T2", ok, "exact one- and two-loop terms of CPV and PRV to %.0e (%d); v = 0 (O(N), O(2n)) and u = 0 (Ising) = "
              "the single-coupling algebra to %.0e (%d); N = 1, N = 2, n = 1 identities to %.0e; polynomials to %.0e"
              % (wa, na, wb, nb, max(wc, wn), wd))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# T4_phi4tools.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check T4: the cubic coefficients agree with Phi4tools' through seven loops for beta, eight for eta and eta_phi2.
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
"""T4 -- the cubic coefficients agree with Phi4tools' (beta to seven loops, eta and eta_phi2 to eight).

Claim (paper, Sec. "Other symmetry groups"): the coefficients of the cubic model agree with those of Sberveglieri and
Spada (Phi4tools, JHEP 05 (2024) 073, App. E, Tables 2-5) within the combined errors, at every N = 0-4, from three
loops to the last one they give; two entries of their typeset Table 4 (e^(phi)_30 at N^0, e^(phi)_40 at N^3) are
misprints, which CPV's values and the N = 1 identity of eta correct.

Inputs: groups/generated/cubic-coefficients.json; results/checks/groups/phi4tools-cubic.tsv (the typeset tables, the
two misprints replaced; its header gives the source and why the Zenodo record is not used), cpv-cubic.tsv;
papers/ten-loop/generated/groups.tex.
What runs: groups/literature.py compares every entry at every N (pull with Phi4tools' errors and the rounding of
their last digit); the two corrected entries are checked against CPV's and against the N = 1 identity eta(u, x - u)
= eta(0, x) applied to Phi4tools' own entries of the same degree (at N = 1, e_(i, n-i) = binom(n, i) e_(0, n)).
PASS: every |pull| <= 3; the typeset values violate the N = 1 identity and the corrected ones satisfy it (1e-7);
\\grpPhimaxpull, \\grpPhiEtamaxpull, \\grpPhiEtapull and \\grpPhiEtatpull of groups.tex are these numbers.
"""
import json, math, os, sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = "the cubic coefficients agree with Phi4tools' (beta to seven loops, eta and eta_phi2 to eight) at N = 0-4; two misprints of its Table 4 (groups/)"
QUICK = True
TYPESET = {(3, 0, 0): 0.643805171872750, (4, 0, 3): -0.000087586116896}


def main():
    LIT = C.groups_module("literature")
    res = json.load(open(os.path.join(C.GROUPS, "generated", "cubic-coefficients.json")))
    macros = C._macros(os.path.join(C.PAPER, "generated"))
    p4 = LIT.load("phi4tools-cubic.tsv")
    rows = LIT.compare(res, "cubic", "Phi4tools", p4)
    s = LIT.summary(rows)
    for (t, l), v in sorted(s.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        w = v["worst"]
        print("  %-4s L=%d  %3d entries x N  max |pull| %4.2f  mean pull %+5.2f  max relative deviation %.1e  (worst %d,%d at "
              "N = %g)" % (t, l, v["n"], v["max_pull"], v["mean_pull"], v["max_rel"], w[1], w[2], w[3]))
    mx = max(abs(r[9]) for r in rows if r[9] is not None)
    ok = mx <= 3
    # The misprints: at N = 1 eta depends on ubar + vbar alone (R_1 = 1), so e_(i, n-i) = binom(n, i) e_(0, n).
    def n1_identity(tab, n):
        e0 = LIT.at(tab[(0, n)], 1.0)[0]
        return max(abs(LIT.at(tab[(i, n - i)], 1.0)[0] - math.factorial(n) // (math.factorial(i) * math.factorial(n - i)) * e0)
                   / abs(math.factorial(n) // (math.factorial(i) * math.factorial(n - i)) * e0) for i in range(n + 1))
    bad = {}
    for n in (3, 4):
        e = dict(p4["ephi"])
        good = n1_identity(e, n)
        i, j, p = (3, 0, 0) if n == 3 else (4, 0, 3)
        e[(i, j)] = [(f, pp, TYPESET[(i, j, p)] if pp == p else x, er, ex) for f, pp, x, er, ex in e[(i, j)]]
        bad[n] = (good, n1_identity(e, n))
    cpv = LIT.load("cpv-cubic.tsv")["ephi"]
    agree = all(abs(next(x for f, pp, x, er, ex in cpv[(i, j)] if pp == p) - next(x for f, pp, x, er, ex in p4["ephi"][(i, j)]
                                                                                  if pp == p)) < 1e-15 for (i, j, p) in TYPESET)
    print("  Table 4 misprints: the N = 1 identity of eta at degree 3 and 4 holds to %.1e and %.1e with the corrected entries, "
          "fails by %.1e and %.1e with the typeset ones; the corrected entries are CPV's: %s"
          % (bad[3][0], bad[4][0], bad[3][1], bad[4][1], "yes" if agree else "NO"))
    ok &= all(b[0] <= 1e-7 and b[1] > 1e-3 for b in bad.values()) and agree

    def maxpull(lo, hi, tabs):
        return max(abs(r[9]) for r in rows if lo <= r[4] <= hi and r[0] in tabs and r[9] is not None)

    def meanpull(l, tabs):
        xs = [r[9] for r in rows if r[4] == l and r[0] in tabs and r[9] is not None]
        return sum(xs) / len(xs)
    want = {"grpPhimaxpull": "%.1f" % maxpull(3, 7, ("bu", "bv")), "grpPhiEtamaxpull": "%.1f" % maxpull(3, 8, ("ephi", "et")),
            "grpPhiEtapull": "%.1f" % meanpull(8, ("ephi",)),
            "grpPhiEtatpull": "%.1f" % meanpull(7, ("et",))}
    wrong = [k for k, v in want.items() if macros.get(k) != v]
    print("  groups.tex: %s" % ("the four numbers as quoted" if not wrong else "DIFFERENT or missing: %s" % wrong))
    ok &= not wrong
    C.verdict("T4", ok, "%d entries x N (N = 0-4): largest |pull| %.2f; beta 3-7 loops at most %s, mean pull of the "
              "eight-loop eta %s, of the seven-loop eta_phi2 %s; the two misprints of Table 4 confirmed"
              % (len(rows), mx, want["grpPhimaxpull"], want["grpPhiEtapull"], want["grpPhiEtatpull"]))


if __name__ == "__main__":
    main()

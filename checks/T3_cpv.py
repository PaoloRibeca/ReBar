#!/usr/bin/env python3
# T3_cpv.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check T3: the cubic and O(n) x O(2) coefficients agree with the six-loop series of Carmona, Pelissetto and Vicari
# and of Pelissetto, Rossi and Vicari.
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
"""T3 -- the cubic and O(n) x O(2) coefficients agree with the six-loop series of CPV and PRV.

Claim (paper, Sec. "Other symmetry groups"): our coefficients of the cubic model agree with those of Carmona,
Pelissetto and Vicari (PRB 61 (2000) 15136, CPV: beta, eta, eta_t to six loops) and those of O(n) x O(2) with those
of Pelissetto, Rossi and Vicari (PRB 63 (2001) 140414, PRV: beta to six loops) within errors at three to five loops.
At six loops CPV's beta is shifted from ours by about three of our standard deviations, uniformly, and by as much
from Phi4tools' (Sberveglieri and Spada 2024), with which ours agree: the shift is in the six-loop integrals that CPV
took from Nickel, Meiron and Baker (1977); PRV's six-loop beta, from the same integrals, is reported.

Inputs: groups/generated/{cubic,onm}-coefficients.json; results/checks/groups/cpv-cubic.tsv, prv-onm.tsv,
phi4tools-cubic.tsv (their sources in their headers); papers/ten-loop/generated/groups.tex.
What runs: groups/literature.py compares every entry at every N of our tables (cubic N = 0-4; O(n) x O(2) n = 1, 2,
3, 4, 6, 8), pull = (ours - theirs) / sqrt(ours' error^2 + theirs'^2), theirs being half a unit of the last digit
printed; the six-loop beta entries of CPV are also compared with Phi4tools' (pull with Phi4tools' errors and CPV's
rounding), and with ours.
PASS: every |pull| <= 3 at three to five loops; at six loops ours agree with Phi4tools' beta (every |pull| <= 3), so
that the deviation of CPV from ours is its deviation from Phi4tools (both printed); every six-loop beta entry of ours
lies below CPV's (every pull negative) and the mean pull is 3 in absolute value once rounded, as the text says; the
numbers \\grpCPVmaxpull, \\grpCPVsixpull, \\grpCPVsixrel (the median relative deviation of those entries, one digit),
\\grpPRVmaxpull, \\grpPRVsixpull of groups.tex are these.
"""
import json, math, os, sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = "the cubic and O(n) x O(2) coefficients agree with CPV's and PRV's six-loop series at three to five loops; CPV's six-loop beta is shifted from ours as from Phi4tools' (groups/)"
QUICK = True


def main():
    LIT = C.groups_module("literature")
    gen = os.path.join(C.GROUPS, "generated")
    res = {g: json.load(open(os.path.join(gen, "%s-coefficients.json" % g))) for g in ("cubic", "onm")}
    macros = C._macros(os.path.join(C.PAPER, "generated"))
    ok, out = True, {}
    for g, name, fn in (("cubic", "CPV", "cpv-cubic.tsv"), ("onm", "PRV", "prv-onm.tsv")):
        rows = LIT.compare(res[g], g, name, LIT.load(fn))
        s = LIT.summary(rows)
        print("  %s against %s:" % (g, name))
        for (t, l), v in sorted(s.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            if v["exact"]:
                continue
            print("    %-4s L=%d  %3d entries x N  max |pull| %4.2f  mean pull %+5.2f  max relative deviation %.1e"
                  % (t, l, v["n"], v["max_pull"], v["mean_pull"], v["max_rel"]))
        low = [r for r in rows if 3 <= r[4] <= 5 and r[9] is not None]
        six = [r for r in rows if r[4] == 6 and r[0] in ("bu", "bv") and r[9] is not None]
        mx = max(abs(r[9]) for r in low)
        mean6 = sum(r[9] for r in six) / len(six)
        rel = sorted(r[10] for r in six)
        out[name] = (mx, mean6, len(low), len(six), (rel[(len(rel) - 1) // 2] + rel[len(rel) // 2]) / 2,
                     sum(1 for r in six if r[9] >= 0))
        ok &= mx <= 3
        print("    three to five loops: %d entries x N, largest |pull| %.2f; six-loop beta: %d, mean pull %+.2f"
              % (len(low), mx, len(six), mean6))
    # CPV against Phi4tools at six loops, and ours against Phi4tools there
    cpv, p4 = LIT.load("cpv-cubic.tsv"), LIT.load("phi4tools-cubic.tsv")
    pl, po = [], []
    for t in ("bu", "bv"):
        for (i, j), terms in cpv[t].items():
            if LIT.loops("cubic", t, i, j) != 6:
                continue
            for Nk, tab in res["cubic"]["N"].items():
                N = float(Nk)
                a, ea, _ = LIT.at(terms, N)
                b, eb, _ = LIT.at(p4[t][(i, j)], N)
                pl.append((a - b) / math.hypot(ea, eb))
                v, e = tab[t]["%d,%d" % (i, j)]
                po.append((v - b) / math.hypot(e, eb))
    mcp = sum(pl) / len(pl)
    mo = max(abs(x) for x in po)
    print("  six-loop beta of the cubic model, %d entries x N: CPV against Phi4tools mean pull %+.2f (largest |pull| %.2f); "
          "ours against Phi4tools largest |pull| %.2f, mean %+.2f" % (len(pl), mcp, max(abs(x) for x in pl), mo, sum(po) / len(po)))
    # ours = Phi4tools within errors at six loops: then ours - CPV is Phi4tools - CPV
    ok &= mo <= 3
    # the text: every six-loop coefficient of beta below CPV's, by about grpCPVsixrel (the median relative deviation,
    # one digit), three of our standard deviations on average
    med = out["CPV"][4]
    e = int(math.floor(math.log10(med)))
    d = int(round(med / 10 ** e))
    d, e = (1, e + 1) if d == 10 else (d, e)
    below = out["CPV"][5] == 0 and round(abs(out["CPV"][1])) == 3
    print("  six-loop beta against CPV: %s, mean pull %+.2f; median relative deviation %.2e" % (
        "every pull negative" if out["CPV"][5] == 0 else "%d pulls >= 0" % out["CPV"][5], out["CPV"][1], med))
    ok &= below
    want = {"grpCPVmaxpull": "%.1f" % out["CPV"][0], "grpCPVsixpull": "%.1f" % out["CPV"][1],
            "grpPRVmaxpull": "%.1f" % out["PRV"][0], "grpPRVsixpull": "%.1f" % out["PRV"][1],
            "grpCPVsixrel": "%d\\times10^{%d}" % (d, e)}
    wrong = [k for k, v in want.items() if k in macros and macros[k] != v]
    missing = [k for k in want if k not in macros]
    print("  groups.tex: %s" % ("the five numbers as quoted" if not wrong and not missing else
                                 "DIFFERENT %s, missing %s" % (wrong, missing)))
    ok = ok and not wrong and not missing
    C.verdict("T3", ok, "three to five loops: largest |pull| %.2f against CPV (%d), %.2f against PRV (%d); six-loop beta "
              "mean pull %+.2f against CPV, %+.2f against PRV; CPV against Phi4tools %+.2f, ours against Phi4tools at most %.2f"
              % (out["CPV"][0], out["CPV"][2], out["PRV"][0], out["PRV"][2], out["CPV"][1], out["PRV"][1], mcp, mo))


if __name__ == "__main__":
    main()

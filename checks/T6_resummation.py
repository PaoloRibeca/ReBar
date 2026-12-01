#!/usr/bin/env python3
# T6_resummation.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check T6: the resummation of the cubic model passes its exact controls, reproduces the six-loop analysis of
# Carmona, Pelissetto and Vicari with their own procedure, and gives the stored numbers.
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
"""T6 -- the resummation of the cubic model: exact controls, CPV's six-loop analysis, the stored numbers.

Claim (paper, Sec. "Other symmetry groups"): the resummation of groups/resummation.py, the method of the paper
extended to two couplings, passes three exact controls: at N = 2 the cubic fixed point is the Ising one mapped by
(ubar, vbar) -> (ubar + 5 vbar/3, -vbar) (Carmona, Pelissetto and Vicari, CPV, PRB 61 (2000) 15136, eq. 2.18), to
round-off; at the Ising fixed point omega2 = -alpha_I/nu_I = 3 - 2/nu_I; at N -> infinity nu = nu_I/(1 - alpha_I) and
omega2 = alpha_I/nu_I (nu_I of the conformal bootstrap, as in series/resum.py), both within the resummation errors.
With CPV's own procedure (their Sec. III: the boxes of parameters of their Tables VII and VIII, the mean and the
standard deviation over the combinations) our six-loop series give their six-loop O(N) fixed points and omega2 for
N = 2, 3, 4, their cubic fixed point and stability matrix for N = 3, and their N_c, within their errors.  The numbers
of the stored run (groups/generated/cubic-resummation.json), from which groups/paper.py writes the paper's numbers
(check T5 regenerates them), follow from the code and the series.

Inputs: groups/generated/cubic-sums.json, cubic-resummation.json; groups/resummation.py, rg.py; series/resum.py.
What runs, with REBAR_JOBS worker processes:
  (a) live, at ten loops: the cubic fixed point at N = 2 with the stored central (b, alpha), and the zero of
      beta_vbar(0, vbar) (Ising) with the same parameters; the stored controls at six to ten loops (fixed point, eta,
      nu at their own parameters, which must be the same as Ising's);
  (b) the stored central values recomputed at their stored parameters: the cubic fixed point (Newton), omega1, omega2,
      eta and nu for N = 3 and 4, omega2 at the O(3) fixed point and N_c from the stored omega2(N), at ten loops;
  (c) the stored Ising omega2 against 3 - 2/nu_I and the stored N -> infinity nu and omega2 against nu_I/(1 - alpha_I)
      and alpha_I/nu_I, at ten loops;
  (d) CPV's procedure on our series at six loops, live: ubar* and omega2 at the O(N) fixed point for N = 2, 3, 4, the
      cubic fixed point with omega1, omega2 for N = 3, and N_c; against CPV's six-loop values (resummation.LITERATURE,
      checked in their source) and against the stored ones.
REBAR_T6_FULL=1 also repeats the whole run (about 20 minutes on four cores) and compares it with the stored file
byte for byte.
PASS: (a) every difference below 1e-9 and the parameters equal; (b) every value within 1e-8 of the stored one;
(c) every difference within the resummation error; (d) every |ours - CPV's| within their standard deviation plus ours
(the boxes give comparable spreads), and every value equal to the stored one to 1e-9.
"""
import json, math, multiprocessing, os, sys, tempfile

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = "the resummation of the cubic model passes its exact controls (N = 2, Ising, N -> infinity), reproduces CPV's six-loop analysis with their procedure and gives the stored numbers (groups/)"
QUICK = True


def main():
    RE = C.groups_module("resummation")
    RG = C.groups_module("rg")
    gen = os.path.join(C.GROUPS, "generated")
    res = json.load(open(os.path.join(gen, "cubic-resummation.json")))
    S = RE.Series(RG.load_sums(os.path.join(gen, "cubic-sums.json")))
    if C.JOBS > 1:
        RE.POOL = multiprocessing.Pool(C.JOBS)
    ok, notes = True, []
    L = 10
    # (a) N = 2: the cubic fixed point is the Ising one, mapped
    f2, f1 = RE.cut(S.central(2), L), RE.cut(S.central(1), L)
    c2 = res["cubic"]["2"][str(L)]
    b, al = c2["ustar"]["b"], c2["ustar"]["alpha"]
    F = RE.Field(f2, 2, L)
    u, v = F.fp(b, al, F.K, (c2["ustar"]["value"], c2["vstar"]["value"]))
    g = RE.zero1([f1["beta_v"][0][k] for k in range(L + 2)], RE.A1, b, al, L + 1, 1.38, 1.44)
    live = max(abs(u - 5 * g / 3), abs(v + g))
    stored = max(abs(d[k]) for d in res["controls"]["N2"].values() for k in ("ustar", "vstar", "eta", "nu"))
    same = all(d["same_parameters"] for d in res["controls"]["N2"].values())
    oka = live < 1e-9 and stored < 1e-9 and same
    print("(a) N = 2, ten loops, (b, alpha) = (%g, %g): ubar* - 5 g/3 and vbar* + g, live: %.1e; stored, six to ten "
          "loops (fixed point, eta, nu): %.1e; eta, nu with Ising's parameters: %s  %s"
          % (b, al, live, stored, same, "OK" if oka else "FAIL"))
    ok &= oka
    # (b) the stored central values at their parameters
    worst = 0.0
    for N in (3, 4):
        r = res["cubic"][str(N)][str(L)]
        f = RE.cut(S.central(N), L)
        F = RE.Field(f, N, L)
        u, v = F.fp(r["ustar"]["b"], r["ustar"]["alpha"], F.K, (r["ustar"]["value"], r["vstar"]["value"]))
        got = {"ustar": u, "vstar": v,
               "omega1": F.omega(u, v, r["omega1"]["b"], r["omega1"]["alpha"])[-1][0],
               "omega2": F.omega(u, v, r["omega2"]["b"], r["omega2"]["alpha"])[-1][1],
               "eta": RE.resum_at(f["eta"], N, u, v, r["eta"]["b"], r["eta"]["alpha"], L)[-1],
               "nu": 1 / RE.resum_at(f["inu"], N, u, v, r["nu"]["b"], r["nu"]["alpha"], L)[-1]}
        dev = max(abs(got[k] - r[k]["value"]) for k in got)
        worst = max(worst, dev)
        print("    N = %d: %s; largest difference %.1e" % (N, ", ".join("%s %.6f" % kv for kv in got.items()), dev))
    o = res["on"]["3"][str(L)]
    f = RE.cut(S.central(3), L)
    beta = [f["beta_u"][k][0] for k in range(L + 2)]
    u = RE.zero1(beta, RE.a_ray(3, 0.0), o["ustar"]["b"], o["ustar"]["alpha"], L + 1, 1.38, 1.44)
    Gv = [[f["Gv"][i][0] if j == 0 else 0.0 for j in range(L + 1 - i)] for i in range(L + 1)]
    w = RE.resum_at(Gv, 3, u, 0.0, o["omega2"]["b"], o["omega2"]["alpha"], L)[-1]
    nc = RE.nc(res["on"], L)
    dev = max(abs(u - o["ustar"]["value"]), abs(w - o["omega2"]["value"]), abs(nc["value"] - res["nc"][str(L)]["value"]))
    worst = max(worst, dev)
    okb = worst < 1e-8
    print("    O(3): ubar* %.6f, omega2 %.6f; N_c from the stored omega2(N) %.5f; largest difference %.1e" % (
        u, w, nc["value"], dev))
    print("(b) the stored ten-loop values recomputed at their central parameters: largest difference %.1e  %s"
          % (worst, "OK" if okb else "FAIL"))
    ok &= okb
    # (c) Ising and N -> infinity
    ctl = res["controls"]
    rows = [("Ising omega2", res["ising"][str(L)]["omega2"], ctl["Ising"]["omega2_exact"]),
            ("N = inf nu", res["cubic"]["inf"][str(L)]["nu"], ctl["inf"]["nu_exact"]),
            ("N = inf omega2", res["cubic"]["inf"][str(L)]["omega2"], ctl["inf"]["omega2_exact"])]
    okc = True
    for name, r, exact in rows:
        d = (r["value"] - exact) / r["err"]
        okc &= abs(d) <= 1
        print("    %-15s %.5f +- %.5f against %.5f: %+.2f errors" % (name, r["value"], r["err"], exact, d))
    print("(c) exact Ising and N -> infinity relations within the resummation errors  %s" % ("OK" if okc else "FAIL"))
    ok &= okc
    # (d) CPV's procedure at six loops
    lit = RE.LITERATURE["CPV6"]
    p = 6
    cp = res["cpv"][str(p)]
    okd, comp = True, []

    def compare(name, mine, theirs, stored):
        nonlocal okd
        good = abs(mine[0] - theirs[0]) <= theirs[1] + mine[1] and abs(mine[0] - stored[0]) < 1e-9
        okd &= good
        comp.append(good)
        print("    %-22s ours %.4f(%.4f), CPV %s, stored %.4f  %s" % (name, mine[0], mine[1], theirs[2], stored[0],
                                                                       "OK" if good else "FAIL"))
    for N in (2, 3, 4):
        r = RE.cpv_on(S.central(N), N, p)
        for k in ("ustar", "omega2"):
            compare("O(%d) %s" % (N, k), r[k], lit["on"][N][k], cp["on"][str(N)][k])
    r = RE.cpv_cubic(S.central(3), 3, p)
    for k in ("ustar", "vstar", "omega1", "omega2"):
        compare("cubic N = 3 %s" % k, r[k], lit["cubic"][3][k], cp["cubic"]["3"][k])
    r = RE.cpv_nc(S, p)
    compare("N_c", r["Nc"], lit["Nc"], cp["nc"]["Nc"])
    print("(d) CPV's procedure on our six-loop series: %d of %d values within the errors of CPV's  %s"
          % (sum(comp), len(comp), "OK" if okd else "FAIL"))
    ok &= okd
    if RE.POOL is not None:
        RE.POOL.close()
        RE.POOL.join()
        RE.POOL = None
    full = ""
    if os.environ.get("REBAR_T6_FULL") == "1":
        d = tempfile.mkdtemp(prefix="rebar-T6-")
        out = os.path.join(d, "cubic-resummation.json")
        st, so, se = C.python(os.path.join(C.GROUPS, "resummation.py"), "run", "--sums", os.path.join(gen, "cubic-sums.json"),
                              "--json", out, "--jobs", str(C.JOBS))
        same = not st and open(out, "rb").read() == open(os.path.join(gen, "cubic-resummation.json"), "rb").read()
        os.remove(out)
        os.rmdir(d)
        print("(full) the whole run repeated: %s" % ("byte-identical to the stored file" if same else "DIFFERENT"))
        ok &= same
        full = "; full run repeated byte for byte"
    C.verdict("T6", ok, "N = 2 control to %.0e (live) and %.0e (stored); stored values recomputed to %.0e; Ising and "
              "N = inf exact relations within errors; CPV's procedure at six loops: %d of %d values within CPV's errors%s"
              % (live, stored, worst, sum(comp), len(comp), full))


if __name__ == "__main__":
    main()

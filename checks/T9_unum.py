#!/usr/bin/env python3
# T9_unum.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check T9: the U(n) x U(m) and O(n) x O(3) series and the dilute Ising model: the stored general sums of U(n) x U(m)
# and the stored ten-loop orders of O(n) x O(m) are those of the cluster runs over the ledger's classes; the series
# obey their exact limits, agree with the published ones (Butti, Pelissetto and Vicari; Pelissetto and Vicari;
# Calabrese and Parruccini; the MN model of Pelissetto and Vicari at N = 0) and with each other (U(2) x U(2) =
# O(4) x O(2), O(2) x O(3) = O(3) x O(2)).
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
"""T9 -- the U(n) x U(m) and O(n) x O(3) series and the dilute Ising model, against the literature and each other.

Claim (paper, Sec. "The cubic, O(n) x O(m) and U(n) x U(m) models"; groups/README.md): the general sums of U(n) x
U(m) stored in results/checks/groups/gsums/UnxUm/ (made on a CPU cluster, n and m symbolic) are those of every class of
the ledger, none failed; the ten-loop four-point orders of O(n) x O(2) and O(n) x O(3) stored in
results/checks/groups/orders/ (made on a CPU cluster) are those of every class of the ledger, none failed, every class
passing both exact checks, and are the orders of the generated sums; the series of U(n) x U(m) at m = 2, 3, 4, 6 and
of O(n) x O(3) obey their exact limits; at n = m they agree with the beta functions of Butti, Pelissetto and Vicari
(JHEP 08 (2003) 029, BPV03) at three to five loops, and at six loops differ from them by the shift of their six-loop
input, every coefficient below theirs at n = m = 2; at n = m = 2 with eta and eta_phi2 of
Pelissetto and Vicari (PRD 88 (2013) 105018, PV13) to six loops, but for the sign of one coefficient; they give the
six terms of the pseudo-epsilon series of n^+(m, 3) of Calabrese and Parruccini (JHEP 05 (2004) 018, CP04) to their
digits; U(2) x U(2) is O(4) x O(2) and O(2) x O(3) is O(3) x O(2), coefficient by coefficient; and the cubic series at
N = 0 are those of the randomly dilute Ising model of Pelissetto and Vicari (PRB 62 (2000) 6393, PV00: the MN model at
M = 1, N = 0), with which they agree at three to five loops.

Inputs: results/checks/groups/gsums/UnxUm/ (the stored general sums, SHA256SUMS, received.sha256);
results/checks/groups/orders/onm/, onm3/ (the stored orders, SHA256SUMS, received.sha256); ledger/orders.json
(the number of classes of every order); theories/groups/UnxUm.json, OnxOm.json; groups/build/classes/ if present;
groups/generated/{unum2,unum3,unum4,unum6,onm3,onm,cubic}-{sums,coefficients}.json and unum-pseudoeps.json;
results/checks/groups/unum-literature.json, pv-mn.tsv, cpv-cubic.tsv; groups/unum.py, literature.py, rg.py;
series/coefficients.py (the single-coupling algebra); papers/ten-loop/generated/groups.tex.
What runs:
  (a) the stored general sums: their SHA-256 (SHA256SUMS), those of the files as received and of the group file
      (received.sha256), the classes of every order against the ledger's, none failed; the class tables they summed
      against groups/build/classes/<order>.tsv when it is there (else not checked); the stored orders of O(n) x O(m)
      in the same way, and their counter, m, order, the counts of their exact checks (v0 and n1: every class
      passing), and their index and sums against those of the order in groups/generated/<model>-sums.json;
  (b) the exact limits: at v = 0 the entries of U(n) x U(m) are those of O(2mn), of O(n) x O(3) those of O(3n)
      (series/coefficients.py on the same sums); at n = 1 U(1) x U(m) is O(2m) with the coupling u + v (beta_u +
      beta_v, eta, eta_phi2, nu functions of u + v, degree by degree on 20 points), and the beta_ubar entries of
      O(1) x O(3) with j >= 1 vanish; the one- and two-loop terms of BPV03;
  (c) BPV03 (n = m = 2, 3, 4, 6; its Table 3 at m = 4) and PV13 (m = 2): pulls by loop order (unum.py), the flagged
      entry of PV13 apart: as printed and with its sign reversed;
  (d) CP04: the central pseudo-epsilon coefficients from the polynomial sums (unum.py) against theirs (half a unit
      of their last digit), and against the stored generated/unum-pseudoeps.json;
  (e) the identities: U(2) x U(2) (unum2, n = 2) against O(4) x O(2) (onm, n = 4) through u_O = u + v/2, v_O = -v,
      every coefficient; O(2) x O(3) (onm3, n = 2) against O(3) x O(2) (onm, n = 3), every entry;
  (f) PV00: its typed MN series at M = 1 against CPV's cubic series (an independent typesetting of the same input,
      at N = 0-4), and our cubic series at N = 0 against it; the exact checks of every class of O(n) x O(3);
  (g) the macros of groups.tex that quote these numbers.
PASS: (a) all equal, every class summed once (and checked, for the stored orders); (b) deviations <= 1e-12
(relative, or of the size of the terms); (c) every |pull| <= 3 at three to five loops, and at six loops for PV13;
every six-loop pull of BPV03's beta at n = m = 2 negative (the text: every coefficient below theirs); the flagged
entry |pull| > 100 as printed and <= 3 with its sign reversed; (d) every published term within one unit of its last
digit, the stored central values equal to 1e-12; (e) <= 1e-12; (f) |pull| <= 3 at three to five loops (PV00 against
CPV at every loop order), no class of O(n) x O(3) failing a check; (g) as quoted.  Informational: the size of the
six-loop pulls (the shift of the input of BPV03 and PV00, as for CPV and PRV in check T3).
"""
import hashlib, json, lzma, math, os, random, sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the U(n) x U(m) and O(n) x O(3) series obey their exact limits, agree with BPV03, PV13 and CP04 and with "
         "each other (U(2) x U(2) = O(4) x O(2), O(2) x O(3) = O(3) x O(2)); the cubic series at N = 0 are those of "
         "the dilute Ising model of PV00 (groups/)")
QUICK = True
STORE = os.path.join(C.RESULTS, "groups", "gsums", "UnxUm")
OSTORE = os.path.join(C.RESULTS, "groups", "orders")
ORDER_MODELS = ("onm", "onm3")


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b)) if a != b else 0.0


def sci(x):
    """as paper.py writes a small deviation: 1.234e-15 -> '1.2\\times10^{-15}'"""
    if x == 0:
        return "0"
    m, e = C.series_module("rebar_ledger").fmt_sci(x, 2)
    return "%s\\times10^{%d}" % (m, e)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def part_a(problems):
    lines = [x.split() for x in open(os.path.join(STORE, "SHA256SUMS")) if x.strip()]
    bad = [n for h, n in lines if sha(open(os.path.join(STORE, n), "rb").read()) != h]
    received, tables = {}, {}
    for x in open(os.path.join(STORE, "received.sha256")):
        if x.startswith("#") or not x.strip():
            continue
        h, n = x.split()
        (tables if n.startswith("classes/") else received)[n] = h
    ledger = json.load(open(os.path.join(C.LEDGER, "orders.json")))["orders"]
    G = C.groups_module("gsums")
    nclass, checked, missing = 0, 0, 0
    for h, n in lines:
        o = n[:-len(".json.xz")]
        raw = lzma.open(os.path.join(STORE, n)).read()
        if sha(raw) != received.get(o + ".json"):
            bad.append(o + ".json (as received)")
        hd = G.head(os.path.join(STORE, n))
        want = ledger[o]["classes"] if o in ledger and "classes" in ledger[o] else 1
        if hd["classes"] != want or hd["failed"] or hd["file"] != "UnxUm.json" or hd["set"]:
            problems.append("(a) %s: %d classes (ledger %d), %d failed, file %s, set %s" % (
                o, hd["classes"], want, len(hd["failed"]), hd["file"], hd["set"]))
        nclass += hd["classes"]
        t = os.path.join(C.GROUPS, "build", "classes", o + ".tsv")
        if os.path.exists(t):
            checked += 1
            if sha(open(t, "rb").read()) != tables.get("classes/%s.tsv" % o):
                problems.append("(a) %s: the class table of groups/build differs from the one summed" % o)
        else:
            missing += 1
    g = os.path.join(C.ROOT, "theories", "groups", "UnxUm.json")
    if sha(open(g, "rb").read()) != received.get("UnxUm.json"):
        bad.append("theories/groups/UnxUm.json")
    if bad:
        problems.append("(a) SHA-256 different: %s" % ", ".join(bad[:5]))
    print("  (a) the stored general sums of U(n) x U(m): %d orders, %d classes, none failed, every order the ledger's "
          "classes; SHA-256 of the %d files, of the files as received and of the group file %s; class tables: %s" % (
              len(lines), nclass, len(lines), "as recorded" if not bad else "DIFFERENT",
              "%d of %d as summed" % (checked, checked + missing) if checked else "not checked (no groups/build/classes)"))
    return nclass


def part_a_orders(problems, sums, models):
    """the stored orders of O(n) x O(2) and O(n) x O(3) (results/checks/groups/orders/<model>/): as recorded, the
    ledger's classes, none failed, every class passing every exact check, and the orders of the generated sums"""
    ledger = json.load(open(os.path.join(C.LEDGER, "orders.json")))["orders"]
    bad, out, checked, missing = [], [], 0, 0
    for g in ORDER_MODELS:
        d = os.path.join(OSTORE, g)
        lines = [x.split() for x in open(os.path.join(d, "SHA256SUMS")) if x.strip()]
        received, tables = {}, {}
        for x in open(os.path.join(d, "received.sha256")):
            if x.startswith("#") or not x.strip():
                continue
            h, n = x.split()
            (tables if n.startswith("classes/") else received)[n] = h
        gf = os.path.join(C.ROOT, "theories", "groups", "OnxOm.json")
        if sha(open(gf, "rb").read()) != received.get("OnxOm.json"):
            bad.append("theories/groups/OnxOm.json (%s)" % g)
        for h, n in lines:
            o = n[:-len(".json.xz")]
            if sha(open(os.path.join(d, n), "rb").read()) != h:
                bad.append("%s/%s" % (g, n))
            raw = lzma.open(os.path.join(d, n)).read()
            if sha(raw) != received.get(o + ".json"):
                bad.append("%s/%s.json (as received)" % (g, o))
            e = json.loads(raw)
            want = ledger[o]["classes"] if o in ledger and "classes" in ledger[o] else 1
            m = int(models[g]["fixed"]["m"])
            if (e["group"], e["m"], "%s%d" % (e["kind"], e["L"])) != ("onm", m, o) or e["classes"] != want or \
                    e["failed"] or sorted(e["checks"]) != ["n1", "v0"] or \
                    any(c != [want, 0] for c in e["checks"].values()):
                problems.append("(a) %s %s: %s m = %s %s%s, %d classes (ledger %d), %d failed, checks %s" % (
                    g, o, e["group"], e["m"], e["kind"], e["L"], e["classes"], want, e["failed"],
                    json.dumps(e["checks"])))
            s = sums[g]["orders"].get(o)
            if not s or s["poly"] != {"index": e["index"], "sum": e["sum"]} or s["checks"] != e["checks"]:
                problems.append("(a) %s %s: the order of groups/generated/%s-sums.json is not the stored one" % (
                    g, o, g))
            t = os.path.join(C.GROUPS, "build", "classes", o + ".tsv")
            if os.path.exists(t):
                checked += 1
                if sha(open(t, "rb").read()) != tables.get("classes/%s.tsv" % o):
                    problems.append("(a) %s %s: the class table of groups/build differs from the one summed" % (g, o))
            else:
                missing += 1
            out.append("%s %s (%d classes)" % (g, o, e["classes"]))
    if bad:
        problems.append("(a) SHA-256 different: %s" % ", ".join(bad[:5]))
    print("  (a) the stored orders of O(n) x O(m): %s; none failed, every class passing v0 and n1, the ledger's "
          "classes; SHA-256 of the files, as received and of the group file %s; the orders of the generated sums; "
          "class tables: %s" % (", ".join(out), "as recorded" if not bad else "DIFFERENT",
                  "%d of %d as summed" % (checked, checked + missing) if checked else
                  "not checked (no groups/build/classes)"))
    return len(out)


def part_b(problems, res, sums, models):
    UN = C.groups_module("unum")
    CO = C.series_module("coefficients")
    rg = C.groups_module("rg")
    wb, nb = 0.0, 0
    for g in ("unum2", "unum3", "unum4", "unum6", "onm3"):
        m = int(models[g]["fixed"]["m"])
        for Nk, tab in res[g]["N"].items():
            n = float(Nk)
            NO = 2 * m * n if g.startswith("unum") else m * n
            R = 9.0 / (NO + 8)
            at = rg.sums_at(sums[g], n)
            ref = CO.rg({(kd, L): s.get((0, 0), 0.0) for o, (kd, L, V, s, tk, Cv) in at.items()}, NO)
            for t, f in (("bu", "beta"), ("ephi", "eta"), ("et", "eta_phi2"), ("nu", "nu")):
                for key, (v, e) in tab[t].items():
                    i, j = map(int, key.split(","))
                    if j or i >= len(ref[f]):
                        continue
                    want = ref[f][i] * R ** (1 - i) if t == "bu" else ref[f][i] / R ** i
                    wb = max(wb, rel(v, want))
                    nb += 1
    # n = 1: U(1) x U(m) = O(2m) with u + v, degree by degree in our couplings
    rnd = random.Random(2026)
    pts = [(rnd.uniform(-0.4, 0.4), rnd.uniform(-0.4, 0.4)) for _ in range(20)]
    wn = 0.0
    for g in ("unum2", "unum3", "unum4", "unum6"):
        R = UN.raw(models[g], res[g]["N"]["1"])
        F = dict(R)
        F["beta"] = dict(R["beta_u"])
        for k, (x, e) in R["beta_v"].items():
            y = F["beta"].get(k, (0.0, 0.0))[0]
            F["beta"][k] = (x + y, 0.0)
        for f in ("beta", "eta", "eta_phi2", "nu"):
            for d in range(1, max(a + b for a, b in F[f]) + 1):
                for u, v in pts:
                    lhs = [x * u ** a * v ** b for (a, b), (x, e) in F[f].items() if a + b == d]
                    rhs = [x * (u + v) ** a for (a, b), (x, e) in F[f].items() if a == d and b == 0]
                    size = sum(abs(z) for z in lhs + rhs)
                    if size:
                        wn = max(wn, abs(sum(lhs) - sum(rhs)) / size)
    t1 = res["onm3"]["N"]["1"]["bu"]
    w3 = max(abs(v) for key, (v, e) in t1.items() if int(key.split(",")[1]) >= 1) / max(abs(v) for v, e in t1.values())
    # the exact one- and two-loop terms of BPV03
    data = UN.load()
    we, ne = 0.0, 0
    for g in ("unum2", "unum3", "unum4", "unum6"):
        for r in UN.compare(data, res[g], models[g]):
            if r[0] == "BPV03" and r[4] <= 2:
                we = max(we, r[10])
                ne += 1
    print("  (b) v = 0: %d entries of U(n) x U(m) and O(n) x O(3) against O(2mn) and O(3n) (series/coefficients.py on "
          "the same sums), largest relative deviation %.1e; n = 1: U(1) x U(m) a function of u + v (O(2m)) to %.1e of "
          "the terms, the beta_ubar entries of O(1) x O(3) with j >= 1 at most %.1e of the largest; the %d exact one- "
          "and two-loop entries of BPV03 to %.1e" % (nb, wb, wn, w3, ne, we))
    if max(wb, wn, w3, we) > 1e-12:
        problems.append("(b) the exact limits: %.1e, %.1e, %.1e, %.1e" % (wb, wn, w3, we))


def part_c(problems, res, models):
    UN = C.groups_module("unum")
    data = UN.load()
    out = {}
    for g in ("unum2", "unum3", "unum4", "unum6"):
        rows = UN.compare(data, res[g], models[g])
        for (src, f, l), s in sorted(UN.summary(rows).items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
            if s["exact"]:
                continue
            print("    %-5s %-8s %-8s L=%d  %2d entries  max |pull| %4.2f  mean pull %+5.2f  max relative deviation %.1e"
                  % (g, src, f, l, s["n"], s["max_pull"], s["mean_pull"], s["max_rel"]))
        out[g] = rows
    low = [r for g in out for r in out[g] if r[0].startswith("BPV03") and 3 <= r[4] <= 5 and r[9] is not None]
    six = [r[9] for r in out["unum2"] if r[0] == "BPV03" and r[4] == 6 and r[9] is not None]
    pv = [r for r in out["unum2"] if r[0] == "PV13" and r[9] is not None and not r[11]]
    flag = [r for r in out["unum2"] if r[11]]
    mb, mp = max(abs(r[9]) for r in low), max(abs(r[9]) for r in pv)
    if mb > 3 or mp > 3:
        problems.append("(c) |pull| %.2f (BPV03), %.2f (PV13)" % (mb, mp))
    if not six or any(x >= 0 for x in six):      # the text: every six-loop coefficient below theirs (n = m = 2)
        problems.append("(c) BPV03 at six loops: %d of %d pulls >= 0" % (sum(1 for x in six if x >= 0), len(six)))
    if len(flag) != 1:
        problems.append("(c) %d flagged entries, not one" % len(flag))
        return {}
    r = flag[0]
    back = (r[5] + r[7]) / math.hypot(r[6], r[8])
    if abs(r[9]) <= 100 or abs(back) > 3:
        problems.append("(c) the flagged entry: pull %.1f as printed, %.1f with its sign reversed" % (r[9], back))
    print("  (c) BPV03 at three to five loops (n = m = 2, 3, 4, 6, and its Table 3): %d entries, largest |pull| %.2f; "
          "six-loop beta at n = m = 2, all pulls negative, mean %+.2f; PV13 (U(2) x U(2), eta and eta_phi2 to six "
          "loops): %d entries, largest |pull| %.2f; its [u v^4] of eta: ours %.10g(%.1g), printed %+.9g: pull %.0f, "
          "%+.2f with the sign reversed" % (len(low), mb, sum(six) / len(six), len(pv), mp, r[5], r[6], r[7], r[9], back))
    return {"grpBPVmaxpull": "%.1f" % max(abs(x[9]) for x in low if x[0] == "BPV03"),
            "grpBPVsixpull": "%.1f" % (sum(six) / len(six)), "grpPVmaxpull": "%.1f" % mp}


def part_d(problems, sums):
    UN = C.groups_module("unum")
    data = UN.load()
    stored = json.load(open(os.path.join(C.GROUPS, "generated", "unum-pseudoeps.json")))["models"]
    worst, ws, nterm, nnew = 0.0, 0.0, 0, 0
    for g in ("unum2", "unum3", "unum4"):
        m = int(g[4:])
        tau = UN.pseudo_central(sums[g], g)
        lit = UN.cp_series(data, m)
        for k, (th, et) in enumerate(lit):
            worst = max(worst, abs(tau[k] - th) / (2 * et))
        nterm, nnew = len(lit), len(tau) - len(lit)
        st = [c for c, e in stored[g]["tau"]]
        if len(st) != len(tau):
            problems.append("(d) %s: %d stored terms, %d recomputed" % (g, len(st), len(tau)))
            continue
        ws = max([ws] + [rel(a, b) for a, b in zip(st, tau)])
        print("    n^+(%d, 3): ours %s" % (m, " ".join("%.6f" % c for c in tau)))
    if worst > 1 or ws > 1e-12:
        problems.append("(d) CP04: %.2f units of the last digit; stored central values %.1e" % (worst, ws))
    print("  (d) CP04's %d terms of n^+(m, 3), m = 2, 3, 4, against ours: largest deviation %.2f units of their last "
          "digit; %d terms beyond; the stored central values equal to %.1e" % (nterm, worst, nnew, ws))
    return {"grpCPmaxdev": "%.1f" % worst}


def part_e(problems, res, models):
    UN = C.groups_module("unum")
    w = UN.identity_u2o4(res["unum2"], models["unum2"], res["onm"], models["onm"])
    a = max(v[0] for v in w.values())
    by = {}
    for (f, l), v in w.items():
        by[f] = max(by.get(f, 0), l)
    w3 = UN.identity_tables(res["onm3"], "2", res["onm"], "3")
    b = max(v[0] for v in w3.values())
    if a > 1e-12 or b > 1e-12:
        problems.append("(e) the identities: %.1e, %.1e" % (a, b))
    print("  (e) U(2) x U(2) against O(4) x O(2): %d functions x loop orders (beta through %d loops, eta, eta_phi2, "
          "nu through %d), every coefficient to %.1e; O(2) x O(3) against O(3) x O(2): %d tables x degrees to %.1e" % (
              len(w), by["beta_u"], by["eta"], a, len(w3), b))
    return {"grpUtwoOfourDev": sci(a), "grpOthreeOtwoDev": sci(b)}


def part_f(problems, res, sums):
    LIT = C.groups_module("literature")
    pv, cpv = LIT.load("pv-mn.tsv"), LIT.load("cpv-cubic.tsv")
    wt, wx, nt, nx = 0.0, 0.0, 0, 0
    for t, d in pv.items():
        for (i, j), terms in d.items():
            if (i, j) not in cpv.get(t, {}):
                problems.append("(f) PV00 has %s (%d,%d), CPV not" % (t, i, j))
                continue
            for N in range(5):
                a, ea, xa = LIT.at(terms, float(N))
                b, eb, xb = LIT.at(cpv[t][(i, j)], float(N))
                if xa and xb:
                    wx = max(wx, rel(a, b))
                    nx += 1
                else:
                    wt = max(wt, abs(a - b) / math.hypot(ea, eb))
                    nt += 1
    rows = [r for r in LIT.compare(res["cubic"], "cubic", "PV00", pv) if r[3] == 0]
    low = [r for r in rows if 3 <= r[4] <= 5 and r[9] is not None]
    six = [r[9] for r in rows if r[4] == 6 and r[0] in ("bu", "bv") and r[9] is not None]
    ex = max([r[10] for r in rows if r[9] is None] + [0.0])
    ml = max(abs(r[9]) for r in low)
    nf = sum(max(c[1] for c in e["checks"].values()) for e in sums["onm3"]["orders"].values())
    if wt > 3 or wx > 1e-13 or ml > 3 or ex > 1e-13 or nf:
        problems.append("(f) PV00 against CPV %.2f, %.1e; ours %.2f, exact %.1e; O(n) x O(3) failed checks %d" % (
            wt, wx, ml, ex, nf))
    print("  (f) PV00 (MN model, M = 1) against CPV (cubic) at N = 0-4: %d exact entries x N to %.1e, %d typeset ones "
          "largest |pull| %.2f; ours at N = 0 against PV00: exact terms to %.1e, three to five loops largest |pull| "
          "%.2f (%d entries), six-loop beta mean pull %+.2f (informational); O(n) x O(3): %d classes failing an exact "
          "check" % (nx, wx, nt, wt, ex, ml, len(low), sum(six) / len(six), nf))
    return {"grpPVdilmaxpull": "%.1f" % ml, "grpPVdilsixpull": "%.1f" % (sum(six) / len(six)),
            "grpOnmThreeChecksFailed": "%d" % nf}


def main():
    gen = os.path.join(C.GROUPS, "generated")
    rg = C.groups_module("rg")
    names = ("unum2", "unum3", "unum4", "unum6", "onm3", "onm", "cubic")
    res = {g: json.load(open(os.path.join(gen, "%s-coefficients.json" % g))) for g in names}
    sums = {g: rg.load_sums(os.path.join(gen, "%s-sums.json" % g)) for g in names}
    models = {g: rg.load_model(g) for g in names}
    problems, want = [], {}
    nclass = part_a(problems)
    nstored = part_a_orders(problems, sums, models)
    part_b(problems, res, sums, models)
    want.update(part_c(problems, res, models))
    want.update(part_d(problems, sums))
    want.update(part_e(problems, res, models))
    want.update(part_f(problems, res, sums))
    macros = C._macros(os.path.join(C.PAPER, "generated"))
    wrong = [k for k, v in want.items() if macros.get(k) != v]
    print("  (g) groups.tex: %s" % ("the %d numbers as quoted" % len(want) if not wrong else
                                     "DIFFERENT or missing: %s" % ", ".join("%s %s (%s)" % (k, macros.get(k), want[k])
                                                                            for k in wrong)))
    if wrong:
        problems.append("(g) macros %s" % ", ".join(wrong))
    for p in problems:
        print("  " + p)
    C.verdict("T9", not problems, "%d classes of U(n) x U(m) stored as summed, %d stored orders of O(n) x O(m) as "
              "recorded, every class checked; exact limits; BPV03 at three to five "
              "loops |pull| <= %s, PV13 <= %s (one sign misprint); CP04 within %s units of its last digit; U(2) x U(2) = "
              "O(4) x O(2) to %s, O(2) x O(3) = O(3) x O(2) to %s; PV00 at N = 0 |pull| <= %s%s" % (
                  nclass, nstored, want.get("grpBPVmaxpull"), want.get("grpPVmaxpull"), want.get("grpCPmaxdev"),
                  want.get("grpUtwoOfourDev"), want.get("grpOthreeOtwoDev"), want.get("grpPVdilmaxpull"),
                  "" if not problems else "; %d PROBLEMS" % len(problems)))


if __name__ == "__main__":
    main()

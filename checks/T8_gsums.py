#!/usr/bin/env python3
# T8_gsums.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check T8: the general route of groups/ -- the general sums of the engine (--gsums), turned into the sums of rg.py by
# gsums.py, equal the sums of the hard-wired route; the factor of a class interpolated from numeric runs (interp.py)
# equals the symbolic one exactly; partial sums merged, with classes added back by interpolation, equal the direct
# ones.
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
"""T8 -- the general route of groups/: general sums, their reduction to the sums of rg.py, interpolation and merge.

Claim (groups/README.md, "Model files" and "The general route"): a model with two couplings needs only its group file
and its model file.  The engine's general sums of any group file (rebar-forge.groups --gsums), with the dimensions
but one fixed by gsums.py order, are the sums that the hard-wired route writes (--model cubic|onm --sums, the
OrderSums of the counters), and give the same coefficients through rg.py; a class too large for the symbolic engine
is computed exactly by interp.py from runs with the dimensions fixed (its bound nu(G) on the degree, the n <-> m
symmetry, the modes num, sym and all); and the general sums of disjoint sets of classes, those completed by
interp.py batch included, add up (gsums.py merge) to the sums of the whole order.

Inputs: groups/src (built into checks/build/strands as check T7 does); groups/gsums.py, interp.py, rg.py and
models/{cubic,onm}.json; theories/groups/{cubic,OnxOm,UnxUm}.json; the class tables groups/build/classes/<o>.tsv (made
by groups/classes.py if missing, as G7 does).
What runs:
  (a) cubic.json and OnxOm.json with m = 2: the general sums of b1-b6, h2-h6, c1-c6 through gsums.py order (models
      cubic and onm) against the engine's --model --sums of the same orders: the same components, every sum and
      covariance equal to 1e-14 relative; then rg.py sums and coefficients from both, every table entry and error
      equal to 1e-12 relative; OnxOm.json with m symbolic, b1-b5, h2-h5, c1-c5, at m = 2 (to 1e-12 of the largest
      component of its kind, the scale of the cancellations of the powers of m);
  (b) interp.py on every class of b1-b4, h2-h5, c1-c5 and every 25th of b5 and b6 with UnxUm.json (n and m
      symbolic, --symmetric n,m, mode num), on those of b1-b4 also in the modes all and sym, on every 10th of b1-b5
      with OnxOm.json (m symbolic, symmetric) and every 25th of b6 with cubic.json (one dimension): the polynomial,
      printed as the engine prints it, against the engine's symbolic output, character for character;
  (c) UnxUm.json b6: its general sums without five classes (--lines), completed by interp.py batch --lines, and its
      general sums under a 100 MB cap (the classes out of memory failed), completed by interp.py batch, both merged
      against the general sums of the whole order (1e-14 of the largest component of its kind), a second batch
      that finds everything done, and gsums.py merge refusing a class summed twice.
PASS: all equal, every interpolated class identical to the engine's.
"""
import json, os, shutil, subprocess, sys, tempfile, time
from fractions import Fraction

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("the general sums of the engine reduce to the sums of the hard-wired route and give the same coefficients; a "
         "class interpolated from numeric runs equals its symbolic factor exactly; partial sums, completed by "
         "interpolation, merge into the sums of the whole order (groups/)")
QUICK = False
GROUPS = os.path.join(C.ROOT, "theories", "groups")
ORDERS = ["b%d" % L for L in range(1, 7)] + ["h%d" % L for L in range(2, 7)] + ["c%d" % L for L in range(1, 7)]
SMALL = ["b%d" % L for L in range(1, 6)] + ["h%d" % L for L in range(2, 6)] + ["c%d" % L for L in range(1, 6)]
INTERP = ["b%d" % L for L in range(1, 5)] + ["h%d" % L for L in range(2, 6)] + ["c%d" % L for L in range(1, 6)]
LEFT = [3, 100, 230, 323, 497]                    # the lines of b6 left out and added back in (c)


def fmt(poly):
    """a polynomial {((symbol, exponent), ...): Fraction} as the engine prints it (theories/src/exact.cpp, str)"""
    if not poly:
        return "0"
    items = []
    for mono, c in poly.items():
        key = sorted((s, -e) for s, e in mono)
        txt = "*".join(s if e == -1 else "%s^%d" % (s, -e) for s, e in key)
        items.append((-sum(e for _, e in mono), key, txt, c))
    out = ""
    for _, _, mono, c in sorted(items, key=lambda x: (x[0], x[1])):
        a = abs(c)
        r = "%d" % a.numerator if a.denominator == 1 else "%d/%d" % (a.numerator, a.denominator)
        txt = r if not mono else (mono if a == 1 else r + "*" + mono)
        out = (("-" if c < 0 else "") + txt) if not out else out + (" - " if c < 0 else " + ") + txt
    return out


def load_order(path):
    """(index, sums, full covariance) of an order file of rg.py"""
    with open(path) as fh:
        d = json.load(fh)
    return [tuple(x) for x in d["index"]], d["sum"], d["cov"]


def worst(a, b, scale=None):
    """the largest |a - b| relative to max(|a|, |b|) (scale None) or to the largest |value| of both"""
    top = max([abs(x) for x in list(a) + list(b)] + [1e-300])
    w = 0.0
    for x, y in zip(a, b):
        if x != y:
            w = max(w, abs(x - y) / (top if scale else max(abs(x), abs(y))))
    return w


def gfile(path):
    """{component: sum}, {(component, component): covariance} and the head of a general-sums file"""
    G = C.groups_module("gsums")
    h = G.head(path)
    s, c = G.numbers(path)
    idx = [tuple(k) for k in h["index"]]
    cov, q = {}, 0
    for a in range(len(idx)):
        for b in range(a, len(idx)):
            cov[(idx[a], idx[b])] = c[q]
            q += 1
    return dict(zip(idx, s)), cov, h


def gdiff(p, q):
    """the largest difference of the sums and of the covariances of two general-sums files, relative to the largest
    absolute value of its kind"""
    sa, ca, _ = gfile(p)
    sb, cb, _ = gfile(q)
    out = []
    for x, y in ((sa, sb), (ca, cb)):
        keys = sorted(set(x) | set(y))
        out.append(worst([x.get(k, 0.0) for k in keys], [y.get(k, 0.0) for k in keys], scale=True))
    return out


def part_a(exe, G7, work, problems):
    gs, rg = os.path.join(C.GROUPS, "gsums.py"), os.path.join(C.GROUPS, "rg.py")
    n, worst_s, worst_c, t0 = 0, 0.0, 0.0, time.time()
    for model, g, sets in (("cubic", "cubic.json", []), ("onm", "OnxOm.json", ["--set", "m=2"])):
        for route in ("general", "counted"):
            os.makedirs(os.path.join(work, route, model), exist_ok=True)
        for o in ORDERS:
            table = G7.class_table(o, work)[0]
            gen, cnt = (os.path.join(work, r, model, o + ".json") for r in ("general", "counted"))
            st1, _, se1 = C.run([exe, os.path.join(GROUPS, g)] + sets + ["--classes", table, "--order", o,
                                                                          "--gsums", gen + ".g"])
            st2, _, se2 = C.python(gs, "order", gen + ".g", gen, "--model", model)
            st3, _, se3 = C.run([exe, os.path.join(GROUPS, g)] + sets + ["--classes", table, "--model", model,
                                                                          "--order", o, "--sums", cnt])
            if st1 or st2 or st3:
                problems.append("(a) %s %s: exit status %d, %d, %d: %s" % (model, o, st1, st2, st3,
                                                                            (se1 + se2 + se3)[-300:]))
                continue
            ia, sa, ca = load_order(gen)
            ib, sb, cb = load_order(cnt)
            if ia != ib:
                problems.append("(a) %s %s: the components differ (%d, %d)" % (model, o, len(ia), len(ib)))
                continue
            ws, wc = worst(sa, sb), worst(ca, cb)
            worst_s, worst_c = max(worst_s, ws), max(worst_c, wc)
            if ws > 1e-14 or wc > 1e-14:
                problems.append("(a) %s %s: sums differ by %.2g, covariances by %.2g" % (model, o, ws, wc))
            n += 1
        # the coefficients of rg.py from both
        res = {}
        for route in ("general", "counted"):
            sums, coef = (os.path.join(work, route, model + x) for x in ("-sums.json", "-coefficients.json"))
            st1, _, se1 = C.python(rg, "sums", model, "--build", os.path.join(work, route), "--out", sums)
            st2, _, se2 = C.python(rg, "coefficients", model, "--sums", sums, "--json", coef)
            if st1 or st2:
                problems.append("(a) rg.py %s %s: %s" % (model, route, (se1 + se2)[-300:]))
                break
            with open(coef) as fh:
                res[route] = json.load(fh)
        if len(res) == 2:
            a, b, wq, wp = res["general"], res["counted"], 0.0, 0.0
            for N in b["N"]:
                for t in b["N"][N]:
                    for key, (v, e) in b["N"][N][t].items():
                        v2, e2 = a["N"][N][t][key]
                        wq = max(wq, worst([v, e], [v2, e2]))
            for t in b["poly"]:
                for key, c in b["poly"][t].items():
                    c2 = a["poly"][t].get(key, [])
                    wp = max(wp, worst(c, c2) if len(c) == len(c2) else 1.0)
            if wp > 1e-12 or wq > 1e-12:
                problems.append("(a) rg.py %s: the coefficients differ (%.2g, polynomials %.2g)" % (model, wq, wp))
            print("  (a) %-5s the coefficients of rg.py from both routes: entries and errors equal to %.1g, their "
                  "polynomials in N to %.1g" % (model, wq, wp))
    # OnxOm.json with m symbolic, at m = 2
    wm = [0.0, 0.0]
    for o in SMALL:
        table = G7.class_table(o, work)[0]
        gen = os.path.join(work, "msym-%s.json" % o)
        st1, _, se1 = C.run([exe, os.path.join(GROUPS, "OnxOm.json"), "--classes", table, "--order", o, "--gsums",
                             gen + ".g"])
        st2, _, se2 = C.python(gs, "order", gen + ".g", gen, "--model", "onm")
        cnt = os.path.join(work, "counted", "onm", o + ".json")
        if st1 or st2:
            problems.append("(a) OnxOm.json %s: %s" % (o, (se1 + se2)[-300:]))
            continue
        ia, sa, ca = load_order(gen)
        ib, sb, cb = load_order(cnt)
        da, db = dict(zip(ia, sa)), dict(zip(ib, sb))
        keys = sorted(set(da) | set(db))
        w = [worst([da.get(k, 0.0) for k in keys], [db.get(k, 0.0) for k in keys], scale=True)]
        na, nb = len(ia), len(ib)
        fa = {(ia[i], ia[j]): ca[i * na + j] for i in range(na) for j in range(na)}
        fb = {(ib[i], ib[j]): cb[i * nb + j] for i in range(nb) for j in range(nb)}
        keys = sorted(set(fa) | set(fb))
        w.append(worst([fa.get(k, 0.0) for k in keys], [fb.get(k, 0.0) for k in keys], scale=True))
        wm = [max(x, y) for x, y in zip(wm, w)]
        if max(w) > 1e-12:
            problems.append("(a) OnxOm.json m symbolic %s at m = 2: %.2g, %.2g" % (o, w[0], w[1]))
    print("  (a) %d orders of cubic and O(n) x O(2): general sums through gsums.py order = the engine's --sums, the "
          "sums to %.1g, the covariances to %.1g; OnxOm.json with m symbolic at m = 2, %d orders: %.1g, %.1g of the "
          "largest; %.1f s" % (n, worst_s, worst_c, len(SMALL), wm[0], wm[1], time.time() - t0))
    return n


def part_b(exe, G7, work, problems):
    I = C.groups_module("interp")
    t0, n, runs, cpu = time.time(), 0, 0, 0.0
    cases = []
    for o in INTERP:
        cases += [("UnxUm.json", ["n", "m"], ["num"], x) for x, _ in G7.class_table(o, work)[1]]
    for o in ("b5", "b6"):
        cases += [("UnxUm.json", ["n", "m"], ["num"], x) for x, _ in G7.class_table(o, work)[1][::25]]
    for o in ("b1", "b2", "b3", "b4"):
        for mode in ("all", "sym"):
            cases += [("UnxUm.json", ["n", "m"], [mode], x) for x, _ in G7.class_table(o, work)[1]]
    for o in ("b1", "b2", "b3", "b4", "b5"):
        cases += [("OnxOm.json", ["n", "m"], ["num"], x) for x, _ in G7.class_table(o, work)[1][::10]]
    cases += [("cubic.json", None, ["num"], x) for x, _ in G7.class_table("b6", work)[1][::25]]
    per = {}
    for q, (g, sym, modes, nickel) in enumerate(cases):
        k = per.setdefault("%s %s" % (g, modes[0]), [0, 0])
        k[0] += 1
        path = os.path.join(GROUPS, g)
        Gr = I.Group(path, [])
        R = I.Runner(exe, path, [], 2, 1500)
        try:
            d = I.do_class(R, Gr, nickel, os.path.join(work, "interp", "%d" % q), modes, sym, True)
        except ValueError as e:
            problems.append("(b) %s %s: %s" % (g, nickel, e))
            k[1] += 1
            continue
        finally:
            R.pool.shutdown()
        n += 1
        runs += d["runs"]
        cpu += d["cpu"]
        polys = {s: {} for s in d["structures"]}
        for t in d["terms"]:
            mono = tuple((s, e) for s, e in zip(d["symbols"], t[1:-1]) if e)
            polys[d["structures"][t[0]]][mono] = Fraction(t[-1])
        st, so, se = C.run([exe, path, "--nickel", nickel])
        want = so[so.index("# basis"):] if "# basis" in so else so
        got = "# basis %s, symmetrized over the legs\n" % d["basis"] + "".join(
            "%s\t%s\n" % (s, fmt(polys[s])) for s in d["structures"])
        if st or want.split("\n", 1)[1] != got.split("\n", 1)[1] or not want.startswith("# basis " + d["basis"]):
            problems.append("(b) %s %s mode %s: the interpolation differs from the engine" % (g, nickel, modes[0]))
            k[1] += 1
    for key, (a, b) in sorted(per.items()):
        print("      %-20s %4d classes, %d different" % (key, a, b))
    print("  (b) %d classes interpolated (%d engine runs, %.1f CPU s), each against the engine's symbolic factor; "
          "%.1f s" % (n, runs, cpu, time.time() - t0))
    return n


def part_c(exe, G7, work, problems):
    gs, ip = os.path.join(C.GROUPS, "gsums.py"), os.path.join(C.GROUPS, "interp.py")
    t0 = time.time()
    table, rows = G7.class_table("b6", work)
    g = os.path.join(GROUPS, "UnxUm.json")
    full, part, capped = (os.path.join(work, "b6-%s.json" % x) for x in ("full", "part", "capped"))
    last = len(rows) + 1                         # the lines of the table: a comment, then one per class
    keep, a = [], 1
    for x in LEFT + [last + 1]:
        if a <= x - 1:
            keep.append("%d-%d" % (a, x - 1))
        a = x + 1
    st1, _, se1 = C.run([exe, g, "--classes", table, "--order", "b6", "--gsums", full])
    st2, _, se2 = C.run([exe, g, "--classes", table, "--order", "b6", "--gsums", part, "--lines", ",".join(keep)])
    env = dict(os.environ, OMP_NUM_THREADS="1")
    p = subprocess.run(["/bin/sh", "-c", 'ulimit -v 102400 && exec "$@"', "sh", exe, g, "--classes", table, "--order",
                        "b6", "--gsums", capped], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, env=env)
    if st1 or st2 or p.returncode > 1 or not os.path.exists(capped):
        problems.append("(c) the general sums of b6: %s" % (se1 + se2 + p.stderr)[-300:])
        return 0
    nfail = len(C.groups_module("gsums").head(capped)["failed"])
    done = []
    for src, extra, name in ((part, ["--lines", ",".join(str(x) for x in LEFT)], "left out"), (capped, [], "capped")):
        out = src[:-5] + "-merged.json"
        st, so, se = C.python(ip, "batch", src, table, out, "--symmetric", "n,m", "--procs", "2", "--mem", "500",
                              "--engine", exe, *extra)
        if st:
            problems.append("(c) interp.py batch (%s): %s" % (name, (so + se)[-300:]))
            continue
        ws, wc = gdiff(out, full)
        h = C.groups_module("gsums").head(out)
        if ws > 1e-14 or wc > 1e-14 or h["failed"] or h["classes"] != len(rows):
            problems.append("(c) %s: merged against the whole order %.2g, %.2g, %d classes, %d failed" % (
                name, ws, wc, h["classes"], len(h["failed"])))
        st, so, se = C.python(ip, "batch", src, table, out + ".again", "--symmetric", "n,m", "--work", out + ".work",
                              "--engine", exe, *extra)
        if st or "(0 new runs" not in so:
            problems.append("(c) %s: a second batch ran the engine again: %s" % (name, so.strip()[-200:]))
        done.append("%s %.1g, %.1g" % (name, ws, wc))
    st, so, se = C.python(gs, "merge", os.path.join(work, "twice.json"), full, part)
    if not st:
        problems.append("(c) gsums.py merge accepted classes summed twice")
    print("  (c) b6 of U(n) x U(m) (%d classes): five left out and %d out of memory under 100 MB, added back by "
          "interp.py batch and merged: %s of the largest component of the whole order (sums, covariances); a second "
          "batch runs nothing; a class summed twice refused; %.1f s" % (len(rows), nfail, "; ".join(done),
                                                                         time.time() - t0))
    return nfail


def main():
    G7 = C.load("G7_strands", os.path.join(C.HERE, "G7_strands.py"))
    T7 = C.load("T7_strands_cpp", os.path.join(C.HERE, "T7_strands_cpp.py"))
    exe = T7.strands_binary()
    if not exe:
        C.verdict("T8", False, "groups/src/strands*.cpp could not be built (g++ with C++17 and OpenMP)")
    problems = []
    work = tempfile.mkdtemp(prefix="T8_")
    try:
        t0 = time.time()
        na = part_a(exe, G7, work, problems)
        nb = part_b(exe, G7, work, problems)
        nc = part_c(exe, G7, work, problems)
        print("  %.1f s in all" % (time.time() - t0))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for p in problems[:20]:
        print("  " + p)
    C.verdict("T8", not problems, "%d orders by both routes; %d classes interpolated exactly; b6 merged with 5 classes "
              "left out and %d out of memory added back%s" % (na, nb, nc, "" if not problems else
                                                              "; %d DIFFERENCES" % len(problems)))


if __name__ == "__main__":
    main()

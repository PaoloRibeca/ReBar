#!/usr/bin/env python3
# ledger-assemble.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The assembly of d3 and d4 in d = 3 from the instanton ledger (instanton/ledger/README.md, 'The error model'): per
# unit the estimate from its registers (the sample-weighted mean over the runs, the covariance of the two gauges
# from each run's replica scatter, the U-statistic of a square) or, where the part's assembly says so, from its exact
# value, as zero by symmetry, from its reduced form or from a cured part (README, 'Reduced units' to 'Cured parts');
# then, per part of kind d4, the arithmetic of the packages' d4asm.py (coefficients of the compact integrals,
# one-point factors and integrals, factorized ones, the kernel-table correction, the leaf-table systematic) with d4 at
# the fourth-order pieces = 0 from the engine at the composition (higher/compose4.py, through sens4.py) of the pieces
# (the connected correlation functions of the sources of the instanton's fluctuations: instanton/README.md) of
# relative orders t to t^3 of d2 and d3, t the coupling of the expansion around the instanton; per part of kind d3,
# that of d3asm.py --mode new on top of higher/d3.py's compute(); per part of kind w1, the reduced forms against the
# stored units or the change between two kernel tables.  With --runs, the comparison of the runs of a part (its
# contributions as the manifest records them, the pulls unit by unit of every pair of runs with shared units and, for
# a part of kind d4, the gradient-weighted differences of d4, the statistical error with the first run alone and with
# all, and the split of the statistical variance by class of unit; with reduced units, also by the number of points
# left to sample once every point tied to at most two others is integrated out, ledger_w1.sp_left), what the
# generator of the paper reads.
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
"""ledger-assemble.py -- d3 or d4 from the registers of the instanton ledger.

usage: ledger-assemble.py --part PART [--ledger DIR] [--json OUT.json] [--text OUT.txt] [--runs OUT.json]
                          [--compare REF.json] [--quiet]

The part's kind (orders.json) selects the assembly: d4 (d4asm.py's: data/d4-d3.json), d3 (d3asm.py --mode new on
higher/d3.py: data/d3-leaf-d3.json) or w1 (the reduced units, ledger_w1.py: role comparison, the reduced forms against
the stored units; role values, the change between the kernel tables against the edge part of the stored correction).
In d3 and d4 a unit with a reduced form in a part of assembly.replace is taken from the first that holds it, its
registers unread (README, 'Reduced units'), and with assembly.exact a unit (or a core of a reduced unit) with an exact
value in its part's input exact from that value, its registers kept only for the comparison (README, 'Exact values');
with assembly.cured a unit (or core) listed "replace" in a cured part is taken from that part's registers alone, one
listed "validate" keeps its exact value and its cured registers are only compared with it (README, 'Cured parts').  The inputs are the part's (orders.json: inputs, onept, tablecorr, assembly) and
the repository's own generated/d2-d3.json, generated/d3-d3.json (make -C instanton higher first) and, for d4, the d3
of data/d3-leaf-d3.json (the output of the d3 part: its third-order pieces with their covariance, assembly.pieces3).
The offset of d4 is d4 at the fourth-order pieces = 0, gauge by gauge: the engine at the w^(1), w^(2), the full w^(3)
and the products of lower-order pieces of the w^(4), compose4.py's composition of the pieces of d2 and of
assembly.pieces3; its error from the lower orders (err_w3) is that of the third-order pieces through the w^(3) and
the products together, with that of X2's multi-point integrals and the quadrature of the pieces of d2 (err_w3_parts).
The packages' assemblers took the offsets at w^(3) = 0 (d3) and w^(4) = 0 with the w^(3) of assembly.w3 (d4), without
those products; the assembly computes them so as well, for --compare.  --runs: the runs of the part compared (generated/instanton-
runs.json; a file that already holds other parts keeps them, so that one file holds every part; for a part of kind
d3 this needs no assembly, hence no one-point file, unless --json, --text or --compare is asked for as well).
--compare: every number of REF.json, the frozen result of the packages' assembler, against the assembly without the
products of lower-order pieces (text and path fields excluded): the largest relative deviation per field group, exit
status 1 above 1e-12 (relative to the number, or to a tenth of the largest number of its group for the fields that
are differences of large ones)."""
import array
import collections
import json
import math
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "higher"))
sys.path.insert(0, os.path.dirname(HERE))
import instanton_ledger as IL  # noqa: E402
import inputs as IN  # noqa: E402
import tablecorr as TC  # noqa: E402
import ledger_w1 as W1  # noqa: E402
import ledger_exact as EX  # noqa: E402
import ledger_cured as CU  # noqa: E402

FUNCS = ("beta", "eta_phi2", "eta")
GAUGES = ("dd", "gd")
WS = ("w2", "w4", "w2p")
K = 15                                   # (f, N) pairs: k = 5 f + N
ACCEPT = 1e-12
DIFFERENCES = ("research_max_dev", "d3asm/new_minus_published")  # compare: groups of differences of the N/<n> numbers
FLOOR = 0.1       # compare: a deviation is relative to at least this fraction of the largest number of its group
RENAMED = {"products": "factorized"}   # compare: the components of d4 named otherwise in the frozen reference


def lst(s):
    return [x for x in s.split(",") if x]


def unit_class(key):
    """the class of a unit for the split of the variance: its points, then 'r' when its key carries factors
    (x_i - x_j)^2 (the last field, after the subtraction flag), else 'x' when a weight carries x^2 (the integrals of
    the derivative with respect to p^2, those of eta), else nothing: '3', '5r', '4x'"""
    f = key.split("|")
    return f[0] + ("r" if len(f) > 5 and f[5] else "x" if "x2" in f[1].split(";") or "*x2" in f[1] else "")


def zeros():
    return array.array("d", [0.0]) * (2 * K)


def part_path(ledger, part, rel):
    return os.path.join(IL.part_dir(ledger, part), rel)


def inst_path(rel):
    """a path of the assembly choices, relative to instanton/ (data/..., generated/...)"""
    return rel if os.path.isabs(rel) else os.path.join(IL.INSTANTON, rel)


def load_det(files):
    """rebar-integrate.radial --det files ('id I_dd I_gd'; leafbuild in the packages): {id: (dd, gd)}
    (d4asm.load_det)"""
    out = {}
    for fn in files:
        with IL.openf(fn) as fh:
            for line in fh:
                p = line.split()
                if not p or p[0].startswith("#"):
                    continue
                i = int(p[0])
                v = (float(p[1]), float(p[2]))
                if i in out and out[i] != v:
                    raise SystemExit("one-point integral %d twice with different values (%s)" % (i, fn))
                out[i] = v
    return out


def onept_file(ledger, part, P, table):
    rec = P.get("onept", {}).get(table)
    if not rec or not rec.get("present"):
        raise IL.LedgerError("part %s: the one-point file %s is not in the ledger%s" % (
            part, table, " (IMPORT NEEDED: expected SHA-256 %s)" % rec["expected_sha256"] if rec and
            rec.get("expected_sha256") else ""))
    return part_path(ledger, part, rec["file"])


# --------------------------------------------------------------------------------------------- the unit estimates
class Part:
    """a part of the ledger: its entry, units and registers"""

    def __init__(self, ledger, part):
        self.ledger, self.part = ledger, part
        orders = IL.load_orders(ledger)
        if part not in orders["parts"]:
            raise IL.LedgerError("part %s is not in %s" % (part, IL.orders_path(ledger)))
        self.P = orders["parts"][part]
        self.units = IL.read_units(ledger, part, self.P["files"])
        self.pos = {u[0]: k for k, u in enumerate(self.units)}
        self.stats = IL.Stats.read(ledger, part, self.P["files"], len(self.units))
        self.seeds = list(self.stats.seeds)
        # the reduced units (README, 'Reduced units'): a unit with a reduced form in a part of the assembly's 'replace'
        # list (the first that holds it) is taken from it, and its registers are never read; they stay in the part,
        # for the comparison
        names = self.P.get("assembly", {}).get("replace", []) if self.P["kind"] in ("d3", "d4") else []
        # the units and cores whose integrals vanish by symmetry (ledger_w1.vanishes) taken as exactly zero, when the
        # assembly says so (assembly.symmetry_zero)
        self.zero = bool(self.P.get("assembly", {}).get("symmetry_zero")) and self.P["kind"] in ("d3", "d4")
        # the units taken from their exact values (README, 'Exact values'), when the assembly says so
        # (assembly.exact): each from its exact value or from its registers, never both, and never also from a
        # reduced form or as zero by symmetry; the cores of the reduced units likewise, when their parts say so too
        self.exact = EX.of_part(ledger, part, self.P, self.units) if self.P["kind"] in ("d3", "d4") else {}
        xc = bool(self.P.get("assembly", {}).get("exact")) and self.P["kind"] in ("d3", "d4")
        # the keys sampled again with the cured surrogate of the R lines (README, 'Cured parts'), when the assembly
        # says so (assembly.cured): a key listed replace from its cured registers alone, never pooled with its own; one
        # listed validate keeps its exact value; the cores of the reduced units likewise, when their parts say so too
        cc = bool(self.P.get("assembly", {}).get("cured")) and self.P["kind"] in ("d3", "d4")
        self.cured = CU.Cured(ledger, part, self.P, self.units) if cc else None
        self.sources = W1.sources(ledger, part, names, zero=self.zero, exact=xc, cured=cc) if names else {}
        both = sorted(i for i in self.exact if i in self.sources)
        if both:
            raise IL.LedgerError("part %s: units with an exact value and a reduced form, e.g. %s" % (part, both[:5]))
        if self.zero:
            zx = sorted(i for i in self.exact if W1.vanishes(self.units[self.pos[i]][4]))
            if zx:
                raise IL.LedgerError("part %s: units with an exact value that vanish by symmetry, e.g. %s" % (
                    part, zx[:5]))
        if self.cured:
            # the order of a key's sources: exact value > zero by symmetry > reduced form > cured registers > its own
            self.cured.refuse(part, "with a reduced form", self.sources)
            if self.zero:
                self.cured.refuse(part, "that vanish by symmetry", {i for i in self.cured.replace
                                                                    if W1.vanishes(self.units[self.pos[i]][4])})

    def estimates(self, ids, minreps=2, seeds=None):
        """{id: estimate} over the units with at least minreps complete replicas (seeds: only these runs); a reduced
        unit from its source (ledger_w1.Reduced.estimate), whatever minreps and seeds; with symmetry_zero, a unit whose
        integral vanishes by symmetry exactly zero (ledger_w1.zero_estimate); with exact values, a unit that has one
        from it (ledger_exact.estimate), its registers kept only as the comparison; with cured parts, a unit listed
        replace from its cured registers (ledger_cured.replaced), whatever minreps and seeds, its own kept only as the
        comparison, and a validated one's cured registers kept beside its exact value (ledger_cured.validated)"""
        out = {}
        for i in ids:
            src = self.sources.get(i)
            if src is not None:
                out[i] = src.estimate(self.part, i)
                continue
            pos = self.pos.get(i)
            if pos is None:
                continue
            if self.cured and i in self.cured.replace:
                regs = self.stats.regs(pos)
                out[i] = CU.replaced(IL.estimate(regs) if regs else None, self.cured.replace[i])
                continue
            regs = self.stats.regs(pos)
            if seeds is not None:
                regs = [(s, r) for s, r in regs if s in seeds]
            if not regs:
                continue
            e = IL.estimate(regs)
            if e["R"] >= minreps:
                if i in self.exact:
                    out[i] = EX.estimate(e, self.exact[i])
                    if self.cured and i in self.cured.validate:
                        out[i] = CU.validated(out[i], self.cured.validate[i])
                else:
                    out[i] = W1.zero_estimate(e) if self.zero and W1.vanishes(self.units[pos][4]) else e
        return out


def zero_note(pt, est):
    """the line of the notes and the record of the units and cores taken as zero by symmetry in an assembly (est: its
    estimates {id: estimate}): their numbers and the pulls of their sampled estimates against zero, per gauge (n,
    chi^2 / n, largest |z|), the test of the rule"""
    items = [e["sampled"] for e in est.values() if e.get("zero")]
    cores = {}
    for e in est.values():
        for k, x in e.get("kest", {}).items():
            if x.get("zero"):
                cores[(e["source"], k)] = x["sampled"]
    items += list(cores.values())
    rec = collections.OrderedDict(units=sum(1 for e in est.values() if e.get("zero")), cores=len(cores))
    for g, gn in enumerate(GAUGES):
        z = [x["I"][g] / math.sqrt(x["C"][g][g]) for x in items if x["C"][g][g] > 0]
        rec[gn] = dict(n=len(z), chi2_n=sum(t * t for t in z) / len(z) if z else 0.0,
                       max_z=max([abs(t) for t in z] or [0.0]))
    line = ("vanishing by symmetry (assembly.symmetry_zero): %d units and %d cores taken as zero; their sampled "
            "estimates against zero: %s" % (rec["units"], rec["cores"], "; ".join(
                "%s n %d, chi^2/n %.3f, largest |z| %.2f" % (gn, rec[gn]["n"], rec[gn]["chi2_n"], rec[gn]["max_z"])
                for gn in GAUGES)))
    return line, rec


def reduced_note(pt, ids):
    """the line of the notes on the reduced units of an assembly"""
    used = [i for i in ids if i in pt.sources]
    cnt = collections.Counter(pt.sources[i].part for i in used)
    core = sum(1 for i in used if pt.sources[i].forms[(pt.part, i)][1])
    return ("reduced units (assembly.replace %s): %d of the part's units taken from their reduced forms (%s), %d of "
            "them with sampled cores, %d from one-point integrals only; their registers are not read" % (
                ", ".join(pt.P["assembly"]["replace"]), len(used),
                ", ".join("%s %d" % (n, cnt[n]) for n in pt.P["assembly"]["replace"]), core, len(used) - core))


# ---------------------------------------------------------------------------------------------------- kind d4
def load_units_compact(fn):
    U = IL.load_json(fn)
    if "units_compact" in U:
        return [dict(u=r[0], ids=r[1], rep=r[2], key=r[3], sk=r[4],
                     coef={f: r[5][5 * fi:5 * fi + 5] for fi, f in enumerate(FUNCS)}) for r in U["units_compact"]]
    return [dict(u=x["u"], ids=x["ids"], rep=x["rep"], key=x["key"], sk=x["sk"], coef=x["coef"]) for x in U["units"]]


def engine_offsets(d3files, w3gauge, g4ref, eng, pieces3=None):
    """d4 at the fourth-order pieces = 0, per N, gauge and f: with pieces3 (the d3 file whose third-order pieces the
    composition takes, generated by higher/d3.py), the engine of higher/sens4.py at sens4.expansion_point of each
    gauge, compose4's composition of the pieces of orders t, t^2 of generated/d2-d3.json (X2 of gd, as d3.py) and of
    the third-order pieces of pieces3: the w^(1), w^(2), the full w^(3) and the products of lower-order pieces of the
    w^(4); its error from the covariance of the third-order pieces (through the w^(3) and the products together, the
    two gauges jointly for their difference), from the multi-point integrals of X2 and from the quadrature of the
    lower-order pieces; the shift with two more orders, the g4 against those of the input weights, the point used.  Without pieces3,
    d4asm.engine_offsets: the engine at w^(4) = 0 with the w^(3) of d3files (their weighted mean) in gauge w3gauge,
    the same in both gauges (the packages' assembler's offset, which left the products of lower-order pieces out)"""
    if pieces3:
        return engine_offsets_products(pieces3, g4ref, eng)
    import sens4 as S4  # noqa: E402
    d2 = IN.load_json(IN.generated_path("d2-d3.json"))
    d3s = [IN.load_json(f) for f in d3files]
    sym = d2["constants"]
    P_, Pchk = eng.get("P", 12), eng.get("check_P", 14)
    orders = eng.get("orders", S4.ORDERS)
    out = {}
    for N in range(5):
        w3 = {}
        for w in WS:
            # the w^(3) without the products of lower-order pieces (w3_sums, where the d3 file has them apart)
            vs = [d["N"][str(N)][w3gauge].get("w3_sums", d["N"][str(N)][w3gauge]["w3"])[w] for d in d3s]
            if len(vs) == 1:
                w3[w] = list(vs[0])
            else:
                wt = [1.0 / v[1] ** 2 for v in vs]
                w3[w] = [sum(a * v[0] for a, v in zip(wt, vs)) / sum(wt), 1.0 / math.sqrt(sum(wt))]
        base = {f: list(d2["N"][str(N)]["gd"]["w"][f][:3]) for f in WS}
        w = {f: base[f] + [w3[f][0], 0.0] for f in WS}
        e0 = S4.engine(N, w, sym, P_, orders)
        chk = S4.engine(N, w, sym, Pchk, {k: v + 2 for k, v in orders.items()})
        g3, g4 = {}, {}
        for x in WS:
            for slot, store in ((3, g3), (4, g4)):
                w1 = {k: list(v) for k, v in w.items()}
                w1[x][slot] += 1.0
                e1 = S4.engine(N, w1, sym, P_, orders)
                store[x] = {f: e1[f + "_paper"][3] - e0[f + "_paper"][3] for f in FUNCS}
        r = {}
        for f in FUNCS:
            k = f + "_paper"
            r[f] = dict(value=e0[k][3], d1_d3=e0[k][:3], more_orders=chk[k][3] - e0[k][3],
                        err_w3=math.sqrt(sum((g3[x][f] * w3[x][1]) ** 2 for x in WS)),
                        g3={x: g3[x][f] for x in WS}, g4={x: g4[x][f] for x in WS},
                        g4_dev=max(abs(g4[x][f] - g4ref[str(N)][f][x]) / max(1.0, abs(g4ref[str(N)][f][x]))
                                   for x in WS))
        r["w3"] = w3
        # the same offset in both gauges: it cancels in their difference
        out[N] = {"dd": r, "gd": r, "diff_err": {f: 0.0 for f in FUNCS}}
    return out


def engine_offsets_products(pieces3, g4ref, eng):
    """engine_offsets with the products of lower-order pieces: per N {g: {f: dict(value, d1_d3, more_orders, err_w3
    (the error from the lower orders: the third-order pieces, X2, the quadrature, in quadrature), err_w3_parts, g3, g4,
    g4_dev)}, 'diff_err': {f: the error of offset(dd) - offset(gd) from the third-order pieces of the two gauges},
    'point': {g: the w's of the expansion point}, 'w3_check': {g: the largest |w^(3) composed here - the w3 of
    pieces3|}}"""
    import compose3 as C3  # noqa: E402
    import d3 as D3  # noqa: E402
    import engine as E  # noqa: E402
    import sens4 as S4  # noqa: E402
    d2 = IN.load_json(IN.generated_path("d2-d3.json"))
    d3 = IN.load_json(pieces3)
    sym = d2["constants"]
    I1, J1 = sym["I1"], sym["J1"]
    P_, Pchk = eng.get("P", 12), eng.get("check_P", 14)
    orders = eng.get("orders", S4.ORDERS)
    NP = len(D3.PIECES3)
    out = {}
    for N in range(5):
        rn3 = d3["N"][str(N)]
        cov = rn3["pieces3_cov"]
        lin = C3.linear(N, I1, J1)
        res = {"point": {}, "w3_check": {}, "diff_err": {}}
        grads = {}
        for gi, g in enumerate(GAUGES):
            q, qerr = D3.lower_pieces(d2, N, g)
            for p in D3.PIECES3:
                q[p] = rn3[g]["pieces3"][p][0]
            w = S4.expansion_point(N, q, I1, J1)
            res["point"][g] = w
            res["w3_check"][g] = max(abs(w[x][3] - rn3[g]["w3"][x][0]) for x in WS)
            e0 = S4.engine(N, w, sym, P_, orders)
            chk = S4.engine(N, w, sym, Pchk, {k: v + 2 for k, v in orders.items()})
            # the gradients in the w^(1) .. w^(4) (d4 is affine in the w^(3), w^(4); steps of 1e-6 in the w^(1),
            # w^(2), in which it is a polynomial of low degree)
            gw = {}
            for x in WS:
                for slot, h in ((1, 1e-6), (2, 1e-6)):
                    w1 = {k: list(v) for k, v in w.items()}
                    w1[x][slot] += h
                    e1 = S4.engine(N, w1, sym, P_, orders)
                    gw[(x, slot)] = {f: (e1[f + "_paper"][3] - e0[f + "_paper"][3]) / h for f in FUNCS}
            # in the w^(3), w^(4), in which d4 is affine: engine.affine, as check L26 runs it with the engine of d = 1
            for slot in (3, 4):
                _, ga = E.affine(lambda x, N=N: S4.engine(N, x, sym, P_, orders), w, slot)
                for x in WS:
                    gw[(x, slot)] = {f: ga[x][f + "_paper"][3] for f in FUNCS}
            # the third-order pieces: through the w^(3) (compose3.linear) and the products of the w^(4)
            dw4 = {}
            for p in D3.PIECES3:
                q1 = dict(q)
                q1[p] += 1.0
                w1 = S4.expansion_point(N, q1, I1, J1)
                dw4[p] = {x: w1[x][4] - w[x][4] for x in WS}
            gp = {f: [sum(gw[(x, 3)][f] * lin[x][p] + gw[(x, 4)][f] * dw4[p][x] for x in WS) for p in D3.PIECES3]
                  for f in FUNCS}
            grads[g] = gp
            o = NP * gi
            ep = {f: math.sqrt(max(0.0, sum(gp[f][a] * gp[f][b] * cov[o + a][o + b] for a in range(NP)
                                            for b in range(NP)))) for f in FUNCS}
            # X2 (the multi-point integrals of d2; the same in both gauges) through every w at once
            cw = d2["N"][str(N)]["gd"]["pieces"]["X2"][2]
            ex2 = math.sqrt(sum((c * d2["multipoint"][i]["continuum"]["gd"][1]) ** 2 for i, c in cw.items()))
            q1 = dict(q)
            q1["X2"] += ex2
            e1 = S4.engine(N, S4.expansion_point(N, q1, I1, J1), sym, P_, orders)
            ex = {f: abs(e1[f + "_paper"][3] - e0[f + "_paper"][3]) for f in FUNCS}
            # the quadrature of the lower-order pieces, each moved by its error, linearly (as higher/d3.py)
            eq = {f: 0.0 for f in FUNCS}
            for p, e in qerr.items():
                if e == 0:
                    continue
                q1 = dict(q)
                q1[p] += e
                w1 = S4.expansion_point(N, q1, I1, J1)
                for f in FUNCS:
                    eq[f] += abs(sum(gw[(x, s)][f] * (w1[x][s] - w[x][s]) for x in WS for s in (1, 2, 3, 4)))
            r = res[g] = {}
            for f in FUNCS:
                k = f + "_paper"
                r[f] = dict(value=e0[k][3], d1_d3=e0[k][:3], more_orders=chk[k][3] - e0[k][3],
                            err_w3=math.sqrt(ep[f] ** 2 + ex[f] ** 2 + eq[f] ** 2),
                            err_w3_parts=dict(pieces3=ep[f], x2=ex[f], quad=eq[f]),
                            g3={x: gw[(x, 3)][f] for x in WS}, g4={x: gw[(x, 4)][f] for x in WS},
                            g4_dev=max(abs(gw[(x, 4)][f] - g4ref[str(N)][f][x]) / max(1.0, abs(g4ref[str(N)][f][x]))
                                       for x in WS))
        # the difference of the two gauges: the third-order pieces of the two, with their covariance
        for f in FUNCS:
            v = 0.0
            for gi, gj, s in ((0, 0, 1.0), (1, 1, 1.0), (0, 1, -2.0)):
                a, b = grads[GAUGES[gi]][f], grads[GAUGES[gj]][f]
                v += s * sum(a[i] * b[j] * cov[NP * gi + i][NP * gj + j] for i in range(NP) for j in range(NP))
            res["diff_err"][f] = math.sqrt(max(0.0, v))
        out[N] = res
    return out


class D4Maps:
    """the coefficient maps of d4asm.main: per unit, one-point spec and pair the coefficients c_g(k)"""

    def __init__(self, rows, units, ONE, spec_det, L):
        spec_unit = {}
        for ui, u in enumerate(units):
            for s in u["ids"]:
                spec_unit[s] = ui
        both = [s for s in spec_det if s in spec_unit]
        if both:
            raise SystemExit("specs both one-point and in a unit: %s" % both[:10])
        self.spec_unit = spec_unit
        L.append("ledger-assemble d4: %d integrals, %d GPU units (%d specs), %d one-point specs" % (
            len(rows), len(units), len(spec_unit), len(spec_det)))
        self.det_part = [0.0] * (2 * K)
        self.lin = collections.defaultdict(zeros)
        self.dlin = collections.defaultdict(zeros)
        self.dd2 = collections.defaultdict(zeros)
        self.du = collections.defaultdict(zeros)
        self.pairs = collections.defaultdict(zeros)
        self.inprod = set()
        nkind = collections.Counter()
        for coef, ones, mids in rows:
            og = [1.0, 1.0]
            for key in ones:
                og[0] *= ONE[key]["dd"]
                og[1] *= ONE[key]["gd"]
            cg = [coef[k] * og[g] for g in (0, 1) for k in range(K)]
            if not mids:
                nkind["none"] += 1
                for j in range(2 * K):
                    self.det_part[j] += cg[j]
                continue
            src = []
            for s in mids:
                if s in spec_unit:
                    src.append(("u", spec_unit[s]))
                elif s in spec_det:
                    src.append(("d", s))
                else:
                    raise SystemExit("factor spec %d neither a unit nor one-point" % s)
            if len(src) == 1:
                t, x = src[0]
                nkind["single-" + t] += 1
                a = self.lin[x] if t == "u" else self.dlin[x]
            else:
                (t1, x1), (t2, x2) = src
                nkind["product-" + t1 + t2] += 1
                if t1 == "d" and t2 == "d":
                    a = self.dd2[tuple(sorted((x1, x2)))]
                elif t1 == "u" and t2 == "u":
                    a = self.pairs[tuple(sorted((x1, x2)))]
                    self.inprod.add(x1)
                    self.inprod.add(x2)
                else:
                    d, u = (x1, x2) if t1 == "d" else (x2, x1)
                    a = self.du[(d, u)]
                    self.inprod.add(u)
            for j in range(2 * K):
                a[j] += cg[j]
        L.append("integrals: %s" % " ".join("%s %d" % kv for kv in sorted(nkind.items())))
        self.nkind = nkind
        self.need_u = set(self.lin) | set(u for p in self.pairs for u in p) | set(u for d, u in self.du)
        self.need_d = set(self.dlin) | set(x for p in self.dd2 for x in p) | set(d for d, u in self.du)


def d4_core(M, val, det):
    """d4asm.main's totals, gradients and variances from the unit estimates val {ui: estimate} and the one-point
    integrals det {spec: (dd, gd)}; the totals by kind of integral: det (no MPF), onept (one-point integrals and
    products of two), units (one unit) and factorized (a one-point integral times a unit, or two units: the
    integrals split into two factors, not the products of lower-order pieces, which are in the offset)"""
    T = {"det": M.det_part[:], "onept": [0.0] * (2 * K), "units": [0.0] * (2 * K), "factorized": [0.0] * (2 * K)}
    grad = collections.defaultdict(zeros)
    dgrad = collections.defaultdict(zeros)
    for s, a in M.dlin.items():
        for g in (0, 1):
            for k in range(K):
                T["onept"][g * K + k] += a[g * K + k] * det[s][g]
                dgrad[s][g * K + k] += a[g * K + k]
    for (s, t), a in M.dd2.items():
        for g in (0, 1):
            for k in range(K):
                T["onept"][g * K + k] += a[g * K + k] * det[s][g] * det[t][g]
                dgrad[s][g * K + k] += a[g * K + k] * det[t][g]
                dgrad[t][g * K + k] += a[g * K + k] * det[s][g]
    for ui, a in M.lin.items():
        I = val[ui]["I"]
        for g in (0, 1):
            for k in range(K):
                T["units"][g * K + k] += a[g * K + k] * I[g]
                grad[ui][g * K + k] += a[g * K + k]
    for (d, ui), a in M.du.items():
        I = val[ui]["I"]
        for g in (0, 1):
            for k in range(K):
                T["factorized"][g * K + k] += a[g * K + k] * det[d][g] * I[g]
                grad[ui][g * K + k] += a[g * K + k] * det[d][g]
                dgrad[d][g * K + k] += a[g * K + k] * I[g]
    for (u, v), a in M.pairs.items():
        A, B = val[u]["I"], val[v]["I"]
        if u == v:
            if val[u]["U"] is not None:
                P = val[u]["U"]
            else:
                P = [A[g] * A[g] - (val[u]["C"][g][g] or 0.0) for g in (0, 1)]
        else:
            P = [A[0] * B[0], A[1] * B[1]]
        for g in (0, 1):
            for k in range(K):
                T["factorized"][g * K + k] += a[g * K + k] * P[g]
                grad[u][g * K + k] += a[g * K + k] * B[g]
                grad[v][g * K + k] += a[g * K + k] * A[g]
    var = [0.0] * (2 * K)
    vdiff = [0.0] * K
    # vstep: the variance of the step in N, d4(N + 1) - d4(N), of each function and gauge (index g K + k, k the
    # lower N; unused where k is the last N of a function): the two values share their integrals, so that the error
    # of their difference is not that of two independent values
    vstep = [0.0] * (2 * K)
    # a reduced unit is linear in its cores, which other reduced units may share: its gradient goes to its cores (the
    # gradient of a core: sum over the units of a_u times the unit's coefficient of the core, per gauge), and the
    # variance is that of the cores
    kgrad, kest = collections.OrderedDict(), {}
    for ui, gr in grad.items():
        if "keys" not in val[ui]:
            continue
        for k, cf in val[ui]["keys"].items():
            kk = (val[ui]["source"], k)
            kest[kk] = val[ui]["kest"][k]
            kg = kgrad.setdefault(kk, zeros())
            for j in range(2 * K):
                kg[j] += gr[j] * cf[j // K]
    for ui, gr in [(ui, gr) for ui, gr in grad.items() if "keys" not in val[ui]] + \
            [(kk, kg) for kk, kg in kgrad.items()]:
        C = kest[ui]["C"] if ui in kest else val[ui]["C"]
        c01 = C[0][1] if C[0][1] is not None else 0.0
        for k in range(K):
            a, b = gr[k], gr[K + k]
            var[k] += a * a * C[0][0]
            var[K + k] += b * b * C[1][1]
            vdiff[k] += a * a * C[0][0] + b * b * C[1][1] - 2 * a * b * c01
            if k % 5 < 4:
                vstep[k] += (gr[k + 1] - a) ** 2 * C[0][0]
                vstep[K + k] += (gr[K + k + 1] - b) ** 2 * C[1][1]
    for (u, v), a in M.pairs.items():
        CA, CB = val[u]["C"], val[v]["C"]
        f2 = 2.0 if u == v else 1.0
        ca = CA[0][1] if CA[0][1] is not None else 0.0
        cb = CB[0][1] if CB[0][1] is not None else 0.0
        for k in range(K):
            var[k] += f2 * a[k] ** 2 * CA[0][0] * CB[0][0]
            var[K + k] += f2 * a[K + k] ** 2 * CA[1][1] * CB[1][1]
            vdiff[k] += f2 * (a[k] ** 2 * CA[0][0] * CB[0][0] + a[K + k] ** 2 * CA[1][1] * CB[1][1] -
                              2 * a[k] * a[K + k] * ca * cb)
            if k % 5 < 4:
                vstep[k] += f2 * (a[k + 1] - a[k]) ** 2 * CA[0][0] * CB[0][0]
                vstep[K + k] += f2 * (a[K + k + 1] - a[K + k]) ** 2 * CA[1][1] * CB[1][1]
    return T, grad, dgrad, var, vdiff, vstep


def assemble_d4(pt, want_runs=False):
    """d4asm.py's dict from part pt (kind d4); with want_runs also the comparison of the runs"""
    P, ledger, part = pt.P, pt.ledger, pt.part
    A = P["assembly"]
    inp = {k: part_path(ledger, part, v["file"]) for k, v in P["inputs"].items()}
    for k in ("integrals", "units", "plan", "onept_factors", "weights"):
        if k not in inp:
            raise IL.LedgerError("part %s: input %s is not in the ledger" % (part, k))
    L = []
    CI = IL.load_json(inp["integrals"])
    units = load_units_compact(inp["units"])
    ONE = IL.load_json(inp["onept_factors"])
    spec_det = set()
    with IL.openf(inp["plan"]) as fh:
        for line in fh:
            p = line.split()
            if p and p[0] == "D":
                spec_det.add(int(p[1]))
    M = D4Maps(CI["integrals"], units, ONE, spec_det, L)
    CI["integrals"] = None
    # the coefficient check of d4asm.main
    worst, nchk = 0.0, 0
    for ui, a in M.lin.items():
        if ui in M.inprod:
            continue
        for fi, f in enumerate(FUNCS):
            sc = max(max(abs(units[ui]["coef"][f][N]), abs(a[5 * fi + N])) for N in range(5))
            if sc == 0:
                continue
            for N in range(5):
                worst = max(worst, abs(a[5 * fi + N] - units[ui]["coef"][f][N]) / sc)
                nchk += 1
    L.append("check: dd coefficients of %d units (not in products) against the units file: largest difference %.2e "
             "of the unit's largest |c| per function, over %d values" % (
                 sum(1 for u in M.lin if u not in M.inprod), worst, nchk))
    # gates: those coefficients equal (a coefficient moved between integrals shows here), and the units and the
    # one-point specs are as many as the list and the one-point files of the part hold
    if worst > 1e-12 or len(units) != P["list"]["units"] or len(spec_det) != P["onept"]["h025"]["ids"]:
        raise IL.LedgerError("part %s: the coefficients of the units against the units file differ by %.1e (above "
                             "1e-12), or %d units for %d in the list, %d one-point specs for %d one-point integrals" % (
                                 part, worst, len(units), P["list"]["units"], len(spec_det), P["onept"]["h025"]["ids"]))
    # ----------------------------------------------------------------------------- unit values from the registers
    rep2u = {units[ui]["rep"]: ui for ui in M.need_u}
    est = pt.estimates(rep2u.keys(), minreps=2)
    val = {rep2u[rid]: e for rid, e in est.items()}
    nmulti = sum(1 for e in val.values() if len(e["runs"]) > 1)
    nfall = sum(1 for e in val.values() if e["pooled"])
    L.append("registers: %d runs (%s); %d units with >= 2 complete replicas, %d of them with more than one run, %d "
             "with the pooled covariance (a run of one replica)" % (
                 len(pt.seeds), ", ".join(str(s) for s in pt.seeds), len(val), nmulti, nfall))
    if pt.sources:
        L.append(reduced_note(pt, [units[ui]["rep"] for ui in val]))
    zrec = None
    if pt.zero:
        zline, zrec = zero_note(pt, val)
        L.append(zline)
    xrec = None
    if pt.exact:
        xline, xrec = EX.note(val)
        L.append(xline + "; no correction of the kernel table and no leaf-table systematic for them")
    crec = None
    if pt.cured:
        cline, crec = CU.note(est, pt.cured.names, pt.part)
        L.append(cline + "; the correction of the kernel table and the leaf-table systematic as for the stored units")
    miss_u = sorted(M.need_u - set(val))
    det = load_det([onept_file(ledger, part, P, "h025")])
    miss_d = sorted(M.need_d - set(det))
    S_all, S_cov = {}, {}
    for f in FUNCS:
        for N in range(5):
            S_all["%s|%d" % (f, N)] = sum(abs(u["coef"][f][N]) * u["sk"] for u in units)
            S_cov["%s|%d" % (f, N)] = sum(abs(units[ui]["coef"][f][N]) * units[ui]["sk"] for ui in val)
    L.append("values: %d of %d units (model Neyman sum covered: beta N=4 %.1f%%, eta_phi2 N=4 %.1f%%, eta N=4 "
             "%.1f%%), %d of %d one-point integrals" % (
                 len(M.need_u) - len(miss_u), len(M.need_u), 100 * S_cov["beta|4"] / S_all["beta|4"],
                 100 * S_cov["eta_phi2|4"] / S_all["eta_phi2|4"], 100 * S_cov["eta|4"] / S_all["eta|4"],
                 len(M.need_d) - len(miss_d), len(M.need_d)))
    if miss_u or miss_d:
        raise IL.LedgerError("\n".join(L) + "\nmissing values: %d units (e.g. %s), %d one-point (e.g. %s)" % (
            len(miss_u), [units[u]["rep"] for u in miss_u[:5]], len(miss_d), miss_d[:5]))
    # ------------------------------------------------------------------------------------------------ totals
    T, grad, dgrad, var, vdiff, vstep = d4_core(M, val, det)
    # ------------------------------------------------------------------- the correction of the kernel table
    tab = dict(value=[0.0] * (2 * K), var=[0.0] * (2 * K), order4=[0.0] * (2 * K), vdiff=[0.0] * K, units=0, onept=0)
    tc = P.get("tablecorr", {})
    if tc.get("key") != "unit":
        raise IL.LedgerError("part %s: no per-unit kernel-table correction (tablecorr.key = unit)" % part)
    TI = TC.read(part_path(ledger, part, tc["file"]))["integrals"]
    nint = 0
    for ui, gr in grad.items():
        t = TI.get(units[ui]["rep"])
        if t is None or val[ui].get("zero") or val[ui].get("exact"):
            # a unit that vanishes by symmetry is zero on every table, an exact one the continuum value: no
            # correction
            continue
        if val[ui].get("table") == "r24":
            # a reduced unit on the table extended to r = 24: its edge is gone, the corrections of the interpolation
            # in the step and of the angular nodes remain (higher/tablecorr.py, interior)
            t = TC.interior(t)
            nint += 1
        tab["units"] += 1
        for g, gn in enumerate(GAUGES):
            C, eC = t[gn]["C"]
            c4 = TC.c4(t, gn)
            for k in range(K):
                tab["value"][g * K + k] += gr[g * K + k] * C
                tab["var"][g * K + k] += (gr[g * K + k] * eC) ** 2
                tab["order4"][g * K + k] += gr[g * K + k] * (c4 - C)
        for k in range(K):
            tab["vdiff"][k] += TC.var(t, gr[k], -gr[K + k])
    if pt.sources:
        L.append("kernel-table correction: %d reduced units on the table extended to r = 24 take the parts of the "
                 "interpolation in the step and of the angular nodes only, 16/15 (b1 + Da)" % nint)
    h2 = load_det([onept_file(ledger, part, P, "h0125")])
    h4 = load_det([onept_file(ledger, part, P, "h00625")])
    a129 = load_det([onept_file(ledger, part, P, "a129")])
    for s, gr in dgrad.items():
        if s not in h2 or s not in h4 or s not in a129:
            continue
        tab["onept"] += 1
        for g in (0, 1):
            D1 = h2[s][g] - det[s][g]
            D2 = h4[s][g] - h2[s][g]
            Da = a129[s][g] - det[s][g]
            C, c4 = TC.comb(TC.TWO_TERM, D1, D2, Da), TC.comb(TC.ORDER4, D1, D2, Da)
            for k in range(K):
                tab["value"][g * K + k] += gr[g * K + k] * C
                tab["order4"][g * K + k] += gr[g * K + k] * (c4 - C)
    rel_tab = float(A.get("rel_tab", 9.5e-5))
    tabsys = [rel_tab * (sum(abs(gr[j] * val[ui]["I"][j // K]) for ui, gr in grad.items()
                             if not val[ui].get("exact")) +
                         sum(abs(gr[j] * det[s][j // K]) for s, gr in dgrad.items())) for j in range(2 * K)]
    # ---------------------------------------------------------------------------- leaf-table systematics
    det2 = load_det([part_path(ledger, part, P["onept"][t]["file"]) for t in A.get("onept_variant", [])
                     if P["onept"].get(t, {}).get("present")])
    rel_leaf = float(A.get("rel_leaf", 4.2e-6))
    leafq = [0.0] * (2 * K)
    nq = 0
    for s, gr in dgrad.items():
        if s in det2:
            nq += 1
            for j in range(2 * K):
                leafq[j] += abs(gr[j] * (det2[s][j // K] - det[s][j // K]))
    leafu = [0.0] * (2 * K)
    errx = [0.0] * (2 * K)
    for ui, gr in grad.items():
        if val[ui].get("exact"):
            # an exact unit uses no stored leaf table: its own error instead, summed coherently
            for j in range(2 * K):
                errx[j] += abs(gr[j] * val[ui]["exact_err"][j // K])
        elif "T" in units[ui]["key"].split("|")[1]:
            for j in range(2 * K):
                leafu[j] += abs(gr[j] * val[ui]["I"][j // K]) * rel_leaf
        for k, x in val[ui].get("kest", {}).items():
            if x.get("exact"):
                # a reduced unit with an exact core: the core's error through its coefficient
                a = val[ui]["keys"][k]
                for j in range(2 * K):
                    errx[j] += abs(gr[j] * a[j // K] * x["exact_err"][j // K])
    if xrec is not None:
        xrec["error"] = {f: {gn: [errx[g * K + 5 * fi + N] for N in range(5)] for g, gn in enumerate(GAUGES)}
                         for fi, f in enumerate(FUNCS)}
    # ------------------------------------------------------------------------------------- the lower orders
    W4 = IL.load_json(inp["weights"])
    d3files = [inst_path(x) for x in A["w3"]["sources"]]
    w3gauge = A["w3"].get("gauge", "dd")
    # d4 at the fourth-order pieces = 0 (the products of lower-order pieces of compose4, from the third-order pieces of
    # A["pieces3"]); and, for the comparison with the packages' assembler, d4 at w^(4) = 0 as it computed it
    off = engine_offsets(d3files, w3gauge, W4["g4"], A.get("engine", {}), inst_path(A["pieces3"]))
    off0 = engine_offsets(d3files, w3gauge, W4["g4"], A.get("engine", {}))
    # gates: the g4 of the engine are those that the coefficients carry (the input weights), and the w^(3) composed here are
    # those that d3.py published with the pieces (both about 1e-15 today)
    g4d = max(off[N][g][f]["g4_dev"] for N in range(5) for g in GAUGES for f in FUNCS)
    w3c = max(off[N]["w3_check"][g] for N in range(5) for g in GAUGES)
    # and the offset does not move with two more orders of the series and a larger P (0 today), and the d1, d2, d3 of
    # the same engine calls are d2.py's (generated/d2-d3.json, gd) and those of pieces3 (about 1e-9, 1e-12 today)
    mo = max(abs(off[N][g][f]["more_orders"]) / max(1.0, abs(off[N][g][f]["value"])) for N in range(5) for g in GAUGES
             for f in FUNCS)
    d2j, p3j = IN.load_json(IN.generated_path("d2-d3.json")), IN.load_json(inst_path(A["pieces3"]))
    low = max(abs(a - b) / max(1.0, abs(b)) for N in range(5) for g in GAUGES for f in FUNCS for a, b in zip(
        off[N][g][f]["d1_d3"], (d2j["d2"][str(N)][f + "_paper"]["d1"], d2j["d2"][str(N)][f + "_paper"]["gd"][0],
                                p3j["N"][str(N)][g]["d3"][f]["value"])))
    if g4d > 1e-9 or w3c > 1e-9 or mo > 1e-9 or low > 1e-8:
        raise SystemExit("ledger-assemble: g4 against the input weights' %.1e, the w^(3) against %s's %.1e (above 1e-9?), the "
                         "offset with more orders %.1e (above 1e-9?), d1..d3 of the engine against d2-d3.json and %s "
                         "%.1e (above 1e-8?)" % (g4d, A["pieces3"], w3c, mo, A["pieces3"], low))
    L.append("offset, d4 at the fourth-order pieces = 0: the engine (P = %d; beta to ubar^6, eta, eta_phi2 to ubar^5) "
             "at the composition (compose4) of the pieces of orders t, t^2 of d2 and of the third-order pieces of %s, "
             "gauge by gauge, with the products of lower-order pieces of the w^(4); g4 against those of the input weights (the "
             "coefficients carry them): largest relative difference %.1e; the w^(3) composed against those of %s: "
             "largest difference %.1e" % (A.get("engine", {}).get("P", 12), A["pieces3"],
                                          max(off[N][g][f]["g4_dev"] for N in range(5) for g in GAUGES for f in FUNCS),
                                          A["pieces3"], max(off[N]["w3_check"][g] for N in range(5) for g in GAUGES)))
    cd = CI["const_d4"]

    def results(off, products):
        """the output and its lines of text with the offsets off"""
        out = collections.OrderedDict()
        out["about"] = ("ledger-assemble.py: d4 in d = 3 (paper scheme, MPR), N = 0..4, gauges dd, gd, from the "
                        "instanton ledger" + ("" if products else "; the offset at w^(4) = 0, without the products of "
                                              "lower-order pieces (the packages' assembler's)"))
        out["notes"] = L
        out["d4"] = {}
        out["gauge_check"] = {}
        out["inputs"] = collections.OrderedDict([("ledger_part", part), ("runs", [c["id"] for c in P["contributions"]])] +
                                                [(k, v["file"]) for k, v in P["inputs"].items()] +
                                                [("onept_" + t, v["file"]) for t, v in P["onept"].items()] +
                                                [("tablecorr", tc["file"]), ("w3", A["w3"])] +
                                                ([("pieces3", A["pieces3"])] if products else []) +
                                                [("rel_leaf", rel_leaf), ("rel_tab", rel_tab)])
        res_lines = ["", "d4 = offset + K + det + onept + units + factorized + table; errors: stat (replicas) | w^(3) "
                         "(offset: %s) | table correction (its error) | order 4 (the change that Richardson at "
                         "order 4 would make) | leaf tables (EXTRAPOLATED)" % (
                             "the lower orders, the third-order pieces through the w^(3) and the products" if products
                             else "the w^(3)")]
        res_lines.append("%-9s N g  %11s %10s %11s %12s %13s %13s %10s %13s  %9s %8s %9s %9s %9s" % (
            "function", "offset", "K", "det", "onept", "units", "factorized", "table", "d4", "stat", "w3", "table",
            "order4", "leaf"))
        for fi, f in enumerate(FUNCS):
            for g, gn in enumerate(GAUGES):
                for N in range(5):
                    k = 5 * fi + N
                    j = g * K + k
                    ov = off[N][gn][f]["value"]
                    tv, te, o2 = tab["value"][j], math.sqrt(tab["var"][j]), tab["order4"][j]
                    lf = leafq[j] + leafu[j]
                    v = ov + cd[f][N] + T["det"][j] + T["onept"][j] + T["units"][j] + T["factorized"][j] + tv
                    r = dict(value=v, offset=ov, constants=cd[f][N], det=T["det"][j], onept=T["onept"][j],
                             units=T["units"][j], factorized=T["factorized"][j], table=tv, stat=math.sqrt(var[j]),
                             err_w3=off[N][gn][f]["err_w3"], more_orders=off[N][gn][f]["more_orders"], table_err=te,
                             table_applied=True, order4=o2, leaf=lf, leaf_onept=leafq[j], leaf_units=leafu[j],
                             table_sys_extrapolated=tabsys[j])
                    if products:
                        r["err_w3_parts"] = off[N][gn][f]["err_w3_parts"]
                    out["d4"].setdefault(f, {}).setdefault(gn, []).append(r)
                    res_lines.append("%-9s %d %s %+11.2f %+10.3f %+11.3f %+12.3f %+13.3f %+13.3f %+10.4f %+13.3f  "
                                     "%9.3f %8.3f %9.2e %9.2e %9.2e" % (
                                         f, N, gn, ov, cd[f][N], T["det"][j], T["onept"][j], T["units"][j],
                                         T["factorized"][j], tv, v, r["stat"], r["err_w3"], te, o2, lf))
        res_lines.append("")
        res_lines.append("gauge check d4(dd) - d4(gd) (%s; errors from the 2 x 2 covariances of the replicas):" % (
            "the offsets differ by the gauge dependence of the lower-order pieces, their error from the third-order "
            "pieces of the two gauges jointly" if products else "the offset cancels"))
        for fi, f in enumerate(FUNCS):
            row = []
            for N in range(5):
                k = 5 * fi + N
                a, b = out["d4"][f]["dd"][N], out["d4"][f]["gd"][N]
                d = a["value"] - b["value"]
                e = math.sqrt(vdiff[k] + tab["vdiff"][k] + off[N]["diff_err"][f] ** 2)
                row.append((d, e))
                out["gauge_check"].setdefault(f, []).append(dict(value=d, error=e))
            res_lines.append("  %-8s %s" % (f, "  ".join("N=%d %+.3f +- %.3f (%+.1f sigma)" % (
                N, d, e, d / e if e > 0 else 0.0) for N, (d, e) in enumerate(row))))
        # the steps in N: the two values share their integrals, so that the replica error of d4(N + 1) - d4(N) comes
        # from the differences of the coefficients; the other errors (w^(3), table, leaf tables) are not known to be
        # correlated between the two N and are added linearly as a bound
        out["N_steps"] = {}
        res_lines.append("")
        res_lines.append("steps in N, d4(N + 1) - d4(N): value +- replica error of the difference (bound of the other "
                         "errors: w^(3), table, leaf tables, added linearly):")
        for fi, f in enumerate(FUNCS):
            for g, gn in enumerate(GAUGES):
                row = []
                for N in range(4):
                    a, b = out["d4"][f][gn][N], out["d4"][f][gn][N + 1]
                    other = sum(x["err_w3"] + x["table_err"] + x["leaf"] for x in (a, b))
                    st = dict(value=b["value"] - a["value"], stat=math.sqrt(vstep[g * K + 5 * fi + N]),
                              other_bound=other)
                    out["N_steps"].setdefault(f, {}).setdefault(gn, []).append(st)
                    row.append("N=%d->%d %+.2f +- %.2f (%.2f)" % (N, N + 1, st["value"], st["stat"], other))
                res_lines.append("  %-8s %s  %s" % (f, gn, "  ".join(row)))
        res_lines.append("table correction: %d units from %s, %d one-point integrals from the h/2, h/4, 129-node "
                         "variants" % (tab["units"], tc["file"], tab["onept"]))
        res_lines.append("leaf tables: %d one-point integrals compared with a second variant; GPU units with tables at "
                         "%.1e relative (EXTRAPOLATED)" % (nq, rel_leaf))
        out["missing"] = dict(units=len(miss_u), onept=len(miss_d))
        out["S_model_covered"] = {k: S_cov[k] / S_all[k] for k in S_all}
        if zrec is not None:
            out["symmetry_zero"] = zrec
        if xrec is not None:
            out["exact"] = xrec
        if crec is not None:
            out["cured"] = crec
        return out, res_lines
    out, res_lines = results(off, True)
    # the lower orders of the offset, per gauge: the products of the w^(4) and the errors from the lower orders
    res_lines.append("")
    res_lines.append("the offset's lower orders (gauge dd | gd): the products of lower-order pieces of the w^(4) (w2, "
                     "w4, w2p); errors of the offset from the third-order pieces, X2, the quadrature")
    for N in range(5):
        res_lines.append("  N=%d  %s" % (N, " | ".join("w4prod %s; %s" % (
            " ".join("%+.6f" % off[N]["point"][g][x][4] for x in WS),
            " ".join("%s %.1f %.1f %.1e" % ((f,) + tuple(off[N][g][f]["err_w3_parts"][k] for k in
                                                         ("pieces3", "x2", "quad"))) for f in FUNCS))
            for g in GAUGES)))
    out_lin = results(off0, False)[0]
    text = "\n".join(L + res_lines) + "\n"
    runs = runs_d4(pt, M, val, det, grad, rep2u, var, units) if want_runs else None
    return out, text, runs, out_lin


def contributions_of(P):
    """the contributions of a part as the manifest records them (the facts the paper quotes: no host, path or UUID)"""
    contribs = []
    for c in P["contributions"]:
        contribs.append(collections.OrderedDict(
            id=c["id"], seed=c["seed"], first=c["first"], reps=c["reps"], part_label=c["part_label"],
            package=c.get("package"), units=c["units"], coverage=c["coverage"], replicas=c["replicas"],
            samples=c["samples"], device_s=c["device_s"], complete=c["complete"],
            jobs=[collections.OrderedDict((k, j[k]) for k in ("job", "name", "exit", "wall_s", "production_s",
                                                               "selftest_pass", "selftest_fail", "refcheck_pass",
                                                               "refcheck_fail", "classes")) for j in c["jobs"]],
            check=c.get("check")))
    return contribs


def pulls_of(per, seeds):
    """per pair of runs (seed bases a > b in manifest order) with shared units: the units they share and the pulls
    (I_a - I_b) / sqrt(C_a + C_b) of their estimates, per gauge; per: {unit: {seed: run}} over the units with more
    than one run (the 'runs' of IL.estimate)"""
    out = collections.OrderedDict()
    for ia in range(len(seeds)):
        for ib in range(ia):
            a, b = seeds[ia], seeds[ib]
            shared = [u for u, runs in per.items() if a in runs and b in runs]
            if not shared:
                continue
            pulls = {"dd": [], "gd": []}
            for u in shared:
                x, y = per[u][a], per[u][b]
                for g, gn in enumerate(GAUGES):
                    s = math.sqrt(x["C"][g][g] + y["C"][g][g])
                    if s > 0:
                        pulls[gn].append((x["I"][g] - y["I"][g]) / s)
            out["%d-%d" % (a, b)] = (shared, collections.OrderedDict(
                units=len(shared),
                pulls={gn: dict(chi2=round(sum(v * v for v in pulls[gn]), 1), n=len(pulls[gn]),
                                max=round(max(abs(v) for v in pulls[gn]), 2),
                                over3=sum(1 for v in pulls[gn] if abs(v) > 3))
                       for gn in GAUGES}))
    return out


def runs_generic(pt):
    """the runs of a part of any kind compared from the registers alone: the contributions and, per pair of runs
    with shared units, the pulls of their estimates"""
    seeds = [c["seed"] for c in pt.P["contributions"]]
    per = {}
    for pos in range(len(pt.units)):
        regs = pt.stats.regs(pos)
        if len(regs) > 1:
            per[pos] = {r["seed"]: r for r in IL.estimate(regs)["runs"]}
    compare = collections.OrderedDict((k, v) for k, (shared, v) in pulls_of(per, seeds).items())
    return collections.OrderedDict(contributions=contributions_of(pt.P), units_multi=len(per), compare=compare)


def runs_d4(pt, M, val, det, grad, rep2u, var_all, units):
    """the runs of the part compared: per contribution its facts, per pair of
    contributions with shared units the pulls and the gradient-weighted differences of d4, the statistical error of
    d4 with the first contribution alone and with all, and the split of the statistical variance of d4 by class of
    unit (unit_class; a product of two units counts with the class of the first)"""
    P = pt.P
    seeds = [c["seed"] for c in P["contributions"]]
    # per unit and run: I_j, e_j
    per = {}
    for ui, e in val.items():
        if "source" in e or e.get("cured"):
            # a reduced unit, or one taken from its cured registers: the runs compared are the stored ones, whose
            # registers stay in the part (the comparison of the contributions, not the assembly)
            e = IL.estimate(pt.stats.regs(pt.pos[units[ui]["rep"]]))
        if len(e["runs"]) > 1:
            per[ui] = {r["seed"]: r for r in e["runs"]}
    compare = collections.OrderedDict()
    for pair, (shared, rec) in pulls_of(per, seeds).items():
        a, b = (int(s) for s in pair.split("-"))
        diff, dvar = [0.0] * (2 * K), [0.0] * (2 * K)
        for ui in shared:
            gr = grad.get(ui)
            if gr is None:
                continue
            x, y = per[ui][a], per[ui][b]
            for j in range(2 * K):
                g = j // K
                diff[j] += gr[j] * (x["I"][g] - y["I"][g])
                dvar[j] += gr[j] ** 2 * (x["C"][g][g] + y["C"][g][g])
        rec["diff"] = {f: {gn: [[round(diff[g * K + 5 * fi + N], 1), round(math.sqrt(dvar[g * K + 5 * fi + N]), 1)]
                            for N in range(5)] for g, gn in enumerate(GAUGES)} for fi, f in enumerate(FUNCS)}
        compare[pair] = rec
    # the statistical variance by class of unit
    cls = lambda ui: unit_class(units[ui]["key"])
    acc = collections.defaultdict(lambda: [0.0] * (2 * K))
    # with reduced units, the same variance also by the points that series-parallel steps would leave in each sampled
    # key (W1.sp_left; 1: none), read by paper.py
    spc = lambda key: str(W1.sp_left(key))
    accsp = collections.defaultdict(lambda: [0.0] * (2 * K))
    # with exact values, the same variance also by whether the sampled key holds a sunset R (ledger_w1.has_r): what the
    # MPFs with a sunset that stay sampled hold, read by paper.py
    rc = lambda key: "R" if W1.has_r(key) else "other"  # noqa: E731
    accr = collections.defaultdict(lambda: [0.0] * (2 * K))
    # the reduced units through their cores (d4_core), each core in the class of its own key (cores are MPFs)
    kgrad, kest = collections.OrderedDict(), {}
    for ui, gr in grad.items():
        if "keys" in val[ui]:
            for k, cf in val[ui]["keys"].items():
                kk = (val[ui]["source"], k)
                kest[kk] = (val[ui]["kest"][k], unit_class(val[ui]["ktext"][k]), val[ui]["ktext"][k])
                kg = kgrad.setdefault(kk, [0.0] * (2 * K))
                for j in range(2 * K):
                    kg[j] += gr[j] * cf[j // K]
            continue
        C, a = val[ui]["C"], acc[cls(ui)]
        b = accsp[spc(units[ui]["key"])] if pt.sources else None
        r_ = accr[rc(units[ui]["key"])] if pt.exact else None
        for j in range(2 * K):
            a[j] += gr[j] ** 2 * C[j // K][j // K]
            if b is not None:
                b[j] += gr[j] ** 2 * C[j // K][j // K]
            if r_ is not None:
                r_[j] += gr[j] ** 2 * C[j // K][j // K]
    for kk, kg in kgrad.items():
        C, a, b = kest[kk][0]["C"], acc[kest[kk][1]], accsp[spc(kest[kk][2])]
        r_ = accr[rc(kest[kk][2])] if pt.exact else None
        for j in range(2 * K):
            a[j] += kg[j] ** 2 * C[j // K][j // K]
            b[j] += kg[j] ** 2 * C[j // K][j // K]
            if r_ is not None:
                r_[j] += kg[j] ** 2 * C[j // K][j // K]
    for (u, v), a_ in M.pairs.items():
        CA, CB = val[u]["C"], val[v]["C"]
        f2 = 2.0 if u == v else 1.0
        a = acc[cls(u)]
        b = accsp[spc(units[u]["key"])] if pt.sources else None
        r_ = accr[rc(units[u]["key"])] if pt.exact else None
        for j in range(2 * K):
            g = j // K
            a[j] += f2 * a_[j] ** 2 * CA[g][g] * CB[g][g]
            if b is not None:
                b[j] += f2 * a_[j] ** 2 * CA[g][g] * CB[g][g]
            if r_ is not None:
                r_[j] += f2 * a_[j] ** 2 * CA[g][g] * CB[g][g]
    for j in range(2 * K):
        if abs(sum(a[j] for a in acc.values()) - var_all[j]) > 1e-9 * var_all[j]:
            raise IL.LedgerError("the split of the statistical variance does not add up")
    classes = sorted(acc)
    split = collections.OrderedDict(
        about="the statistical variance of d4 (stat^2) split by class of unit (its points, then r for factors "
              "(x_i - x_j)^2, x for a weight x^2), per function and gauge, N = 0..4; a product of two units counts "
              "with the class of the first",
        units={c: sum(1 for ui in val if cls(ui) == c) for c in classes},
        var={f: {gn: {c: [acc[c][g * K + 5 * fi + N] for N in range(5)] for c in classes}
                 for g, gn in enumerate(GAUGES)} for fi, f in enumerate(FUNCS)})
    if pt.sources:
        split["var_sp"] = {f: {gn: {c: [accsp[c][g * K + 5 * fi + N] for N in range(5)] for c in sorted(accsp)}
                               for g, gn in enumerate(GAUGES)} for fi, f in enumerate(FUNCS)}
        split["about_sp"] = ("var_sp: the same by the points that series-parallel steps would leave in each sampled "
                             "key (ledger_w1.sp_left; 1: none), the units that no reduction replaces and the cores of "
                             "those replaced")
    if pt.exact:
        split["var_r"] = {f: {gn: {c: [accr[c][g * K + 5 * fi + N] for N in range(5)] for c in sorted(accr)}
                              for g, gn in enumerate(GAUGES)} for fi, f in enumerate(FUNCS)}
        split["about_r"] = ("var_r: the same by whether the sampled key holds a sunset R (ledger_w1.has_r), the units "
                            "taken from their exact values with no variance")
    # the statistical error with the first run alone
    est1 = pt.estimates(rep2u.keys(), minreps=2, seeds={seeds[0]})
    val1 = {rep2u[rid]: e for rid, e in est1.items()}
    missing1 = [ui for ui in M.need_u if ui not in val1]
    stat = collections.OrderedDict()
    if not missing1:
        T1, g1, dg1, var1, vd1, _ = d4_core(M, val1, det)
        stat["first"] = {f: {gn: [math.sqrt(var1[g * K + 5 * fi + N]) for N in range(5)] for g, gn in enumerate(GAUGES)}
                         for fi, f in enumerate(FUNCS)}
    stat["all"] = {f: {gn: [math.sqrt(var_all[g * K + 5 * fi + N]) for N in range(5)] for g, gn in enumerate(GAUGES)}
                   for fi, f in enumerate(FUNCS)}
    return collections.OrderedDict(contributions=contributions_of(P), units_multi=len(per),
                                   units_pooled=sum(1 for e in val.values() if e["pooled"]), compare=compare, stat=stat,
                                   split=split)


# ---------------------------------------------------------------------------------------------------- kind d3
def assemble_d3(pt, with_registers=True):
    """d3asm.py --mode new's dict (higher/d3.py's compute() with the sums from the registers) from part pt (kind d3)"""
    import d3 as D3  # noqa: E402
    P, ledger, part = pt.P, pt.ledger, pt.part
    A = P["assembly"]
    if "units" not in P["inputs"]:
        raise IL.LedgerError("part %s: input units (d3-units.json) is not in the ledger" % part)
    tc = P.get("tablecorr", {})
    if tc.get("key") != "integral":
        raise IL.LedgerError("part %s: no per-integral kernel-table correction (tablecorr.key = integral)" % part)
    tabpath = inst_path(tc["file"]) if not os.path.exists(part_path(ledger, part, tc["file"])) else \
        part_path(ledger, part, tc["file"])
    pub = IN.load_json(IN.generated_path("d3-d3.json"))
    d2 = inst_path(A["d2"]) if A.get("d2") else None
    L = []
    extra = {}
    Mf = {name: D3.manifest(name)[key] for name, key in (("multipoint", "integrals"), ("low", "specs"))}
    old = {}
    for name in ("multipoint", "low"):
        cls, runs, dup = D3.load_runs(name)
        old.update(D3.combine(cls, {x["id"]: x["spec"] for x in Mf[name]}))
    U = IL.load_json(part_path(ledger, part, P["inputs"]["units"]["file"]))
    unit_of, ukey, kind, tabs = {}, {}, {}, {}
    for i, r in U["integrals"].items():
        i = int(i)
        tabs[i] = r["tables"]
        if r["key"] == "det":
            unit_of[i] = None
            kind[i] = "onept"
        else:
            unit_of[i] = r["unit"]
            ukey[r["unit"]] = r["key"]
            kind[i] = "unchanged" if r["core"] == r["points"] else "reduced"
    cnt = collections.Counter(u for u in unit_of.values() if u is not None)
    if any(v > 1 for v in cnt.values()):
        raise IL.LedgerError("units shared by several integrals: not supported")
    det = load_det([onept_file(ledger, part, P, "h025")])
    det2 = load_det([part_path(ledger, part, P["onept"][t]["file"]) for t in A.get("onept_variant", [])
                     if P["onept"].get(t, {}).get("present")])
    base = U["idbase"]
    minreps = int(A.get("minreps", 2))
    # per unit from the registers: d3.py's combine's dict
    est = pt.estimates(ukey.keys(), minreps=minreps)
    ures = {}
    for u, e in est.items():
        ok = e["R"] > 1 or "source" in e
        ures[u] = dict(R=e["R"], N=e["N"],
                       dd=(e["I"][0], math.sqrt(e["C"][0][0]) if ok else float("nan")),
                       gd=(e["I"][1], math.sqrt(e["C"][1][1]) if ok else float("nan")),
                       diff=(e["I"][0] - e["I"][1], math.sqrt(e["ediff2"]) if ok else float("nan")))
    # a reduced unit on the table extended to r = 24: the correction of its integral keeps the parts of the
    # interpolation in the step and of the angular nodes only (higher/tablecorr.py, interior)
    tabover = {}
    if pt.sources:
        TAB = TC.read(tabpath)["integrals"]
        tabover = {i: TC.interior(TAB[i]) for i, u in unit_of.items() if u is not None and u in pt.sources
                   and est[u].get("table") == "r24" and i in TAB}
        L.append(reduced_note(pt, list(est)) + "; %d integrals with the interior and angular parts of the "
                 "correction of the table only" % len(tabover))
    if pt.zero:
        zline, extra["symmetry_zero"] = zero_note(pt, est)
        L.append(zline)
    if pt.exact:
        # an exact unit is the continuum value: no correction of the kernel table (higher/tablecorr.py, exact)
        TAB = TC.read(tabpath)["integrals"]
        nx = 0
        for i, u in unit_of.items():
            if u is not None and u in est and est[u].get("exact") and i in TAB:
                tabover[i] = TC.exact(TAB[i])
                nx += 1
        xline, extra["exact"] = EX.note(est)
        L.append(xline + "; %d integrals without the correction of the table" % nx)
    if pt.cured:
        cline, extra["cured"] = CU.note(est, pt.cured.names, pt.part)
        L.append(cline + "; the correction of the table and the leaf-table systematic as for the stored units")
    res, missing = {}, []
    for i, u in unit_of.items():
        if u is None:
            if (base + i) not in det:
                missing.append(i)
                continue
            dd, gd = det[base + i]
            res[i] = dict(R=0, N=0, dd=(dd, 0.0), gd=(gd, 0.0), diff=(dd - gd, 0.0))
        elif u in ures:
            res[i] = ures[u]
        else:
            missing.append(i)
    nclasses = sum(c["classes"] for c in P["contributions"])
    dup = sum(c["duplicates"] for c in P["contributions"])
    runs_txt = ["ledger %s: %s" % (part, ", ".join(c["id"] for c in P["contributions"]))]
    L.append("ledger-assemble d3: %d state classes (%d duplicates ignored) of %d run(s); %d units with >= %d complete "
             "replicas; %d integrals with values (%s); missing %d" % (
                 nclasses, dup, len(P["contributions"]), len(ures), minreps, len(res),
                 " ".join("%s %d" % kv for kv in sorted(collections.Counter(kind[i] for i in res).items())),
                 len(missing)))
    if missing:
        raise IL.LedgerError("\n".join(L) + "\nmissing integrals, e.g. %s" % missing[:10])

    def source(name, specs):
        """d3.py's sums() reads the integrals' values from res (d3asm.py's), with these run statistics"""
        return res, dict(integrals=len(specs), with_data=sum(1 for i in specs if i in res), runs=runs_txt,
                         duplicates=dup, missing=[i for i in specs if i not in res],
                         fewer_than_2_replicas=sum(1 for i in specs if i in res and 0 < res[i]["R"] < 2),
                         replicas=sorted(collections.Counter(res[i]["R"] for i in specs if i in res).items()),
                         samples=sum(res[i]["N"] for i in specs if i in res))
    # per integral against the published values (independent samples)
    ch = collections.defaultdict(lambda: [0.0, 0, 0.0])
    for i, r in res.items():
        for g in GAUGES:
            s = math.hypot(r[g][1], old[i][g][1])
            z = (r[g][0] - old[i][g][0]) / s if s > 0 else 0.0
            a = ch[(kind[i], g)]
            a[0] += z * z
            a[1] += 1
            a[2] = max(a[2], abs(z))
    L.append("per integral, this - first computation (h = 0.025 kernel table) / sqrt(e_new^2 + e_pub^2): " + "; ".join(
        "%s %s chi^2 %.1f / %d, max |pull| %.2f" % (k[0], k[1], v[0], v[1], v[2]) for k, v in sorted(ch.items())))
    extra["per_integral_chi2"] = {"%s|%s" % k: v for k, v in ch.items()}
    rel = float(A.get("rel_leaf", 4.2e-6))
    sysq = {f: {g: [0.0] * 5 for g in GAUGES} for f in FUNCS}
    sysu = {f: {g: [0.0] * 5 for g in GAUGES} for f in FUNCS}
    sysx = {f: {g: [0.0] * 5 for g in GAUGES} for f in FUNCS}
    nd2 = 0
    for name, key, gcoef in (("multipoint", "integrals", False), ("low", "specs", True)):
        for x in Mf[name]:
            i = x["id"]
            ex = est.get(unit_of[i], {}) if unit_of[i] is not None else {}
            for f in FUNCS:
                for N in range(5):
                    for gi, g in enumerate(GAUGES):
                        c = x["coef"][g][f][N] if gcoef else x["coef"][f][N]
                        if kind[i] == "onept" and (base + i) in det2:
                            sysq[f][g][N] += abs(c * (det2[base + i][gi] - det[base + i][gi]))
                        elif ex.get("exact"):
                            # an exact unit uses no stored leaf table: its own error instead, summed coherently
                            sysx[f][g][N] += abs(c * ex["exact_err"][gi])
                        elif kind[i] != "onept" and tabs[i]:
                            sysu[f][g][N] += abs(c * res[i][g][0]) * rel
            if kind[i] == "onept" and (base + i) in det2:
                nd2 += 1
    extra["leaf_systematic"] = dict(onept=sysq, units=sysu, onept_compared=nd2, rel_units=rel)
    if pt.exact:
        extra["exact"]["error"] = sysx
    if pt.sources:
        # the statistical variance of d3 (dd, N = 1 and 4) by the points left to sample: a unit that no reduction
        # replaces in the class of its own points, a core of the reduced units in the class of its points, with the
        # sum of its coefficients over the integrals that use it (a core may be shared); read by paper.py
        npts = {u[0]: u[6] for u in pt.units}
        red = {r.part: r for r in pt.sources.values()}
        vb = {f: {str(N): collections.Counter() for N in (1, 4)} for f in FUNCS}
        vs = {f: {str(N): collections.Counter() for N in (1, 4)} for f in FUNCS}
        # with exact values, also by whether the sampled key holds a sunset R (ledger_w1.has_r)
        vr = {f: {str(N): collections.Counter() for N in (1, 4)} for f in FUNCS}
        rc = lambda key: "R" if W1.has_r(key) else "other"  # noqa: E731
        for f in FUNCS:
            for N in (1, 4):
                grad = collections.defaultdict(float)
                for name, gcoef in (("multipoint", False), ("low", True)):
                    for x in Mf[name]:
                        u = unit_of.get(x["id"])
                        if u is None:
                            continue
                        c = x["coef"]["dd"][f][N] if gcoef else x["coef"][f][N]
                        if u in pt.sources:
                            r = pt.sources[u]
                            for k, a in r.forms[(pt.part, u)][1].items():
                                grad[(r.part, k)] += c * a[0]
                        elif res[x["id"]]["dd"][1] == res[x["id"]]["dd"][1]:
                            v = (c * res[x["id"]]["dd"][1]) ** 2
                            vb[f][str(N)][str(npts[u])] += v
                            vs[f][str(N)][str(W1.sp_left(ukey[u]))] += v
                            vr[f][str(N)][rc(ukey[u])] += v
                for (p, k), g in grad.items():
                    v = g * g * red[p].keys[k]["C"][0][0]
                    vb[f][str(N)][str(IL.points(red[p].ktext[k]))] += v
                    vs[f][str(N)][str(W1.sp_left(red[p].ktext[k]))] += v
                    vr[f][str(N)][rc(red[p].ktext[k])] += v
        if pt.exact:
            extra["variance_r"] = {f: {N: dict(sorted(v.items())) for N, v in d.items()} for f, d in vr.items()}
        extra["variance_by_points"] = {f: {N: dict(sorted(v.items())) for N, v in d.items()} for f, d in vb.items()}
        # the same by the points that series-parallel steps would leave (ledger_w1.sp_left)
        extra["variance_by_sp"] = {f: {N: dict(sorted(v.items())) for N, v in d.items()} for f, d in vs.items()}
    res3 = D3.compute(d2, source=source, table=tabpath, **({"tab_override": tabover} if tabover else {}))
    # without the products of lower-order pieces (the offset at w^(3) = 0), as the packages' assembler computed it
    lin3 = D3.compute(d2, source=source, table=tabpath, products=False,
                      **({"tab_override": tabover} if tabover else {}))
    text = D3.summary(res3)
    worst, nnum = [0.0], [0]

    def walk(a, b):
        if isinstance(a, dict):
            for k in a:
                if k in ("stats",):
                    continue
                if k in b:
                    walk(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            for x, y in zip(a, b):
                walk(x, y)
        elif isinstance(a, float) and isinstance(b, (float, int)):
            nnum[0] += 1
            worst[0] = max(worst[0], abs(a - b) / max(abs(b), 1e-300) if a != b else 0.0)
    walk(json.loads(json.dumps(res3)), pub)
    L.append("against generated/d3-d3.json (the first computation): %d numbers compared (run statistics excluded), largest "
             "relative difference %.3g" % (nnum[0], worst[0]))
    wv = max(abs(res3["N"][str(N)][g]["d3"][f]["value"] - pub["N"][str(N)][g]["d3"][f]["value"]) /
             abs(pub["N"][str(N)][g]["d3"][f]["value"]) for f in FUNCS for g in GAUGES for N in range(5))
    ww = max(abs(res3["N"][str(N)][g]["w3"][w][0] - pub["N"][str(N)][g]["w3"][w][0]) /
             abs(pub["N"][str(N)][g]["w3"][w][0]) for w in D3.WS for g in GAUGES for N in range(5))
    L.append("values only: d3 (3 functions x 2 gauges x 5 N) largest relative difference %.3g, w^(3) %.3g" % (wv, ww))
    L.append("this - first computation of d3 (Monte Carlo errors of both; the correction of the table, common, cancels):")
    cmpd = {}
    for f in FUNCS:
        for g in GAUGES:
            row = []
            for N in range(5):
                a = res3["N"][str(N)][g]["d3"][f]
                b = pub["N"][str(N)][g]["d3"][f]
                ea = math.sqrt(max(0.0, a["error"] ** 2 - a["table"]["sums"][1] ** 2))
                eb = math.sqrt(max(0.0, b["error"] ** 2 - b["table"]["sums"][1] ** 2))
                d, e = a["value"] - b["value"], math.hypot(ea, eb)
                row.append((d, e))
            cmpd["%s|%s" % (f, g)] = row
            L.append("  %-8s %s: %s" % (f, g, "  ".join("N=%d %+.3f +- %.3f (%+.1f)" % (N, d, e, d / e if e else 0)
                                                        for N, (d, e) in enumerate(row))))
    extra["new_minus_published"] = cmpd
    ls = extra["leaf_systematic"]
    L.append("leaf-table systematics (dd): one-point quadrature against the second variant (%d integrals) | GPU "
             "units, relative %.2g x sum |c I| (EXTRAPOLATED):" % (ls["onept_compared"], ls["rel_units"]))
    for f in FUNCS:
        L.append("  %-8s %s" % (f, "  ".join("N=%d %.2e | %.2e" % (N, ls["onept"][f]["dd"][N],
                                                                   ls["units"][f]["dd"][N]) for N in range(5))))
    res3["d3asm"] = dict(mode="ledger", notes=L, **extra)
    if (pt.sources or pt.exact or pt.cured) and with_registers:
        # d3 from the registers alone (the reduced, the exact and the cured units' own registers): what the four-gauge
        # test (higher/gauges3.py), which replays the stored replicas, compares itself with
        src, exa, cur, pt.sources, pt.exact, pt.cured = pt.sources, pt.exact, pt.cured, {}, {}, None
        try:
            reg = assemble_d3(pt)[0]
        finally:
            pt.sources, pt.exact, pt.cured = src, exa, cur
        res3["d3asm"]["registers_only"] = {str(N): {g: {f: reg["N"][str(N)][g]["d3"][f]["value"] for f in FUNCS}
                                                   for g in GAUGES} for N in range(5)}
    # the same comparisons hold without the products (they cancel in new - published, and the rest does not hold them)
    lin3["d3asm"] = res3["d3asm"]
    return res3, "\n".join(L) + "\n" + text, lin3


# ---------------------------------------------------------------------------------------------------- kind w1
def edge_ratio(pt, r, comps):
    """per target: the change of the reduced units between this part's table and that of its comparison part (the
    same samples) against the edge part of the stored correction of the table of the same integrals, 2 a1 = 2 (16 D2
    - D1) / 7 (higher/tablecorr.py: the motion of the anchor of the continuation beyond the edge), over the units
    whose 2 a1 is above 5 times its error (D1, D2 independent) and whose value changes between the tables by more than
    1e-6 of itself (those with weight beyond the edge): the median and quartiles of the ratio (dd)"""
    out = collections.OrderedDict()
    orders = IL.load_orders(pt.ledger)["parts"]
    for target in pt.P["assembly"].get("targets", []):
        T = orders[target]
        tc = T.get("tablecorr", {})
        if tc.get("key") == "unit":
            TI = TC.read(part_path(pt.ledger, target, tc["file"]))["integrals"]
            tab = {u: TI[u] for u in r.units(target) if u in TI}
        else:
            path = part_path(pt.ledger, target, tc["file"])
            TI = TC.read(path if os.path.exists(path) else inst_path(tc["file"]))["integrals"]
            U = IL.load_json(part_path(pt.ledger, target, T["inputs"]["units"]["file"]))
            tab = {x["unit"]: TI[int(i)] for i, x in U["integrals"].items() if x["key"] != "det" and int(i) in TI}
        rat = []
        for c in comps:
            for u in r.units(target):
                t = tab.get(u)
                if t is None:
                    continue
                (D1, e1), (D2, e2) = t["dd"]["D1"], t["dd"]["D2"]
                a2, ea2 = 2 * (16 * D2 - D1) / 7, 2 * math.hypot(16 * e2, e1) / 7
                v, w = r.estimate(target, u)["I"][0], c.estimate(target, u)["I"][0]
                if abs(a2) > 5 * ea2 and abs(v - w) > 1e-6 * abs(w):
                    rat.append((v - w) / a2)
        rat.sort()
        if rat:
            out[target] = collections.OrderedDict([("units", len(rat)), ("median", rat[len(rat) // 2]),
                                                   ("q1", rat[len(rat) // 4]), ("q3", rat[3 * len(rat) // 4])])
    return out


def assemble_w1(pt):
    """a part of kind w1 (ledger_w1.py): its reduced forms counted per target; for a part of role comparison (the
    same cores on the production's table), the reduced forms against the stored units of the targets, unit by unit
    (ledger_w1.compare_stored); for a part of role values, the change of its units between its table and that of its
    comparison part (the same samples), relative to the value"""
    r = W1.Reduced(pt.ledger, pt.part)
    A = pt.P["assembly"]
    L = ["ledger-assemble w1: part %s (role %s, table %s, version %s): %d cores, %d with >= 2 replicas" % (
        pt.part, r.role, r.table, A.get("version"), len(pt.units), len(r.keys))]
    out = collections.OrderedDict([("part", pt.part), ("role", r.role), ("table", r.table), ("targets",
                                   collections.OrderedDict())])
    for target in A.get("targets", []):
        us = r.units(target)
        core = sum(1 for u in us if r.forms[(target, u)][1])
        out["targets"][target] = collections.OrderedDict([("units", len(us)), ("with_cores", core),
                                                          ("onept_only", len(us) - core)])
        L.append("  %s: %d reduced units, %d with sampled cores, %d from one-point integrals only" % (
            target, len(us), core, len(us) - core))
    if r.role == "comparison":
        groups, worst, small = W1.compare_stored(pt.ledger, pt.part)
        out["comparison"] = groups
        out["beyond4"] = [list(w) for w in worst]
        out["small_values"] = small
        L.append("the reduced forms against the stored units (same table): pulls (new - old) / sqrt(e_new^2 + "
                 "e_old^2); expected: unbiased estimates with errors estimated from their replicas (Student's t)")
        for k, g in groups.items():
            L.append("  %-16s n %5d  mean %+.3f  chi^2/n %.3f (expected %.3f)  beyond 3: %3d (%.1f)  beyond 4: %2d "
                     "(%.2f)" % (k, g["n"], g["mean"], g["chi2_n"], g["expected_chi2_n"], g["beyond3"],
                                 g["expected_beyond3"], g["beyond4"], g["expected_beyond4"]))
        L.append("  beyond 4: %s" % (", ".join("%s %d %s %+.2f" % tuple(w) for w in worst) or "none"))
        L.append("  the gauge difference not compared (R-held forms with values below %g): %s" % (
            W1.SMALL, ", ".join("%s %d" % kv for kv in small.items()) or "none"))
    else:
        comp = [n for n, P in IL.load_orders(pt.ledger)["parts"].items()
                if P["kind"] == "w1" and P.get("assembly", {}).get("values") == pt.part]
        out["paired"] = collections.OrderedDict()
        out["edge"] = edge_ratio(pt, r, [W1.Reduced(pt.ledger, c) for c in comp])
        for t, x in out["edge"].items():
            L.append("  %s: the change between the tables against the part of the stored correction of the table that "
                     "the motion of the edge's anchor accounts for, 2 a1 (units with |2 a1| above 5 errors: %d): "
                     "median ratio %.2f, quartiles %.2f, %.2f" % (t, x["units"], x["median"], x["q1"], x["q3"]))
        for c in comp:
            rc = W1.Reduced(pt.ledger, c)
            for target in A.get("targets", []):
                rel = sorted(abs(r.estimate(target, u)["I"][0] - rc.estimate(target, u)["I"][0]) /
                             max(abs(rc.estimate(target, u)["I"][0]), 1e-300) for u in r.units(target))
                if not rel:
                    continue
                out["paired"]["%s|%s" % (c, target)] = collections.OrderedDict([
                    ("units", len(rel)), ("median_rel", rel[len(rel) // 2]), ("max_rel", rel[-1]),
                    ("above_1e-6", sum(1 for x in rel if x > 1e-6))])
                L.append("  %s against %s (%s): |value(%s) / value(%s) - 1| (dd) median %.2e, largest %.2e, %d units "
                         "above 1e-6" % (target, c, rc.table, r.table, rc.table, rel[len(rel) // 2], rel[-1],
                                         sum(1 for x in rel if x > 1e-6)))
    return out, "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------- the comparison
TEXT_KEYS ={"about", "notes", "inputs", "runs", "mode"}


def compare(mine, ref, path=""):
    """every number of ref against mine: {group: (largest relative deviation, count)} by the first two path
    components; text and path fields skipped; a number missing in mine counts as a deviation of inf.  A deviation
    is relative to the larger of the two numbers, or to FLOOR times the largest number of the group when that is
    larger: a field that is a difference of large numbers of its group (the offsets of d3, of order 1e3, and their
    differences) carries their rounding, not its own"""
    out, scale = {}, {}

    def group(p):
        return "/".join(p.split("/")[1:3])

    def sizes(b, p):
        if isinstance(b, dict):
            for k, v in b.items():
                if k not in TEXT_KEYS:
                    sizes(v, p + "/" + str(k))
        elif isinstance(b, (list, tuple)):
            for y in b:
                sizes(y, p)
        elif isinstance(b, (int, float)) and not isinstance(b, bool) and b == b and abs(b) != float("inf"):
            scale[group(p)] = max(scale.get(group(p), 0.0), abs(b))

    def walk(a, b, p):
        if isinstance(b, dict):
            if not isinstance(a, dict):
                note(p, float("inf"))
                return
            for k, v in b.items():
                if k in TEXT_KEYS:
                    continue
                walk(a.get(RENAMED.get(k, k) if k not in a and p.startswith("/d4/") else k), v, p + "/" + str(k))
        elif isinstance(b, (list, tuple)):
            if not isinstance(a, (list, tuple)) or len(a) != len(b):
                note(p, float("inf"))
                return
            for x, y in zip(a, b):
                walk(x, y, p)
        elif isinstance(b, bool) or b is None or isinstance(b, str):
            if a != b:
                note(p, float("inf"))
        elif isinstance(b, (int, float)):
            if not isinstance(a, (int, float)) or isinstance(a, bool):
                note(p, float("inf"))
                return
            if a == b or (a != a and b != b):
                note(p, 0.0)
            else:
                sc = max(abs(a), abs(b), FLOOR * scale.get(group(p), 0.0))
                note(p, abs(a - b) / sc if sc > 0 else 0.0)

    def note(p, d):
        g = group(p)
        w, n = out.get(g, (0.0, 0))
        out[g] = (max(w, d), n + 1)
    sizes(ref, path)
    # the groups that hold only differences of the numbers of the groups N/<n> take their scale
    top = max([v for g, v in scale.items() if g.startswith("N/")] or [0.0])
    for g in list(scale):
        if g.split("/")[0] in DIFFERENCES or g in DIFFERENCES:
            scale[g] = max(scale[g], top)
    walk(mine, ref, path)
    return out


def main(argv):
    o = dict(part="", ledger=IL.LEDGER, json="", text="", runs="", compare="")
    quiet = False
    k = 0
    while k < len(argv):
        a = argv[k]
        if a == "--quiet":
            quiet = True
            k += 1
        elif a.startswith("--") and a[2:] in o and k + 1 < len(argv):
            o[a[2:]] = argv[k + 1]
            k += 2
        else:
            raise SystemExit(__doc__)
    if not o["part"]:
        raise SystemExit(__doc__)
    pt = Part(o["ledger"], o["part"])
    kind = pt.P["kind"]
    assembly = bool(o["json"] or o["text"] or o["compare"]) or not o["runs"]
    if kind == "d4":
        out, text, runs, lin = assemble_d4(pt, want_runs=bool(o["runs"]))
    elif kind == "d3":
        runs = runs_generic(pt) if o["runs"] else None
        out, text, lin = assemble_d3(pt) if assembly else (None, "", None)
    elif kind == "w1":
        runs = runs_generic(pt) if o["runs"] else None
        out, text = assemble_w1(pt)
        lin = None
    else:
        raise IL.LedgerError("part %s: no assembly of kind %s" % (o["part"], kind))
    if not quiet:
        sys.stdout.write(text)
    if o["text"]:
        IN.write_text(o["text"], text)
    if o["json"]:
        IN.write_json(o["json"], out)
    if o["runs"]:
        if runs is None:
            raise IL.LedgerError("--runs: not for a part of kind %s" % kind)
        parts = {}
        if os.path.exists(o["runs"]):
            old = IL.load_json(o["runs"])
            if old.get("format") == "rebar-instanton-runs-1":
                parts = dict(old.get("parts", {}))
        parts[o["part"]] = runs
        IN.write_json(o["runs"], collections.OrderedDict(
            format="rebar-instanton-runs-1",
            about="ledger-assemble.py --runs: the runs of the parts of the instanton ledger compared (per contribution "
                  "its facts from the manifest; per pair of runs with shared units the pulls of their estimates; for a "
                  "part of kind d4 also the gradient-weighted differences of d4, the statistical error of d4 with the "
                  "first run alone and with all, and the split of its statistical variance by class of unit); a part "
                  "already in the file is replaced, the others are kept",
            parts=collections.OrderedDict(sorted(parts.items()))))
    rc = 0
    if o["compare"]:
        # the frozen references are the results of the packages' assemblers, which left out the products of
        # lower-order pieces of the w^(3), w^(4): they are compared with the same assembly without them (the offsets at
        # w^(3) = 0, w^(4) = 0), the rest of which is that of the output
        ref = IL.load_json(o["compare"])
        print("compare: the reference against the assembly without the products of lower-order pieces (the offset at "
              "w^(%d) = 0, as the packages' assembler computed it)" % (3 if kind == "d3" else 4))
        dev = compare(json.loads(json.dumps(lin)), ref)
        worst = 0.0
        for g in sorted(dev):
            w, n = dev[g]
            worst = max(worst, w)
            print("compare %-40s %4d numbers, largest relative deviation %.3g" % (g or "(top)", n, w))
        # a frozen reference is binding only while the ledger holds exactly the contributions it was computed from
        # (its reference_runs); with more runs merged since, the assembly differs by the new data, and the reference
        # is superseded: reported, not failed (check L19 then relies on the replay of the registers)
        have = [c["id"] for c in pt.P["contributions"]]
        want = ref.get("reference_runs")
        if want is not None and sorted(want) != sorted(have):
            print("compare: largest relative deviation %.3g over %d numbers: the reference was computed from %s and "
                  "the ledger now holds %s: SUPERSEDED (not compared)" % (
                      worst, sum(n for w, n in dev.values()), ", ".join(want), ", ".join(have)))
        else:
            print("compare: largest relative deviation %.3g over %d numbers (acceptance %.0e): %s" % (
                worst, sum(n for w, n in dev.values()), ACCEPT, "PASS" if worst <= ACCEPT else "FAIL"))
            rc = 0 if worst <= ACCEPT else 1
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except IL.LedgerError as e:
        sys.stderr.write("ledger-assemble.py: %s\n" % e)
        sys.exit(1)

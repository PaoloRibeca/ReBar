#!/usr/bin/env python3
# radial-tests.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The tests of the radial integrals of d3 and d4: every one-point
# integral recomputed on the table of the propagators extended to r = 24, at the order of the quadrature of the
# production and at twice it, through the assembly of the instanton ledger; the MPFs exposed to the region beyond the
# edge of the production table sampled again on both tables with the same samples; 596 one-point integrals of d4
# sampled whole by the sampler of the MPFs, and two more whole samplings with independent samples (72 one-point
# integrals of d3 and 176 of those 596; the 72 of d3 again with four times the samples); the order of the quadrature
# on five of them.  From the stored data of
# instanton/data and the ledger, into data/radial-tests.json, which paper.py reads.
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
"""radial-tests.py -- the radial integrals of d3 and d4 against the extended table of the propagators, an
independent sample and the order of the quadrature.

usage: radial-tests.py [--json OUT] [--ledger DIR] [--jobs N] [--quiet]

Inputs: data/d34-onept-r24.txt.xz (every one-point integral of d4 and d3 on the table extended to r = 24, at the
orders 24 and 48 of the quadrature), data/d34-mpf-r24.txt.xz (the paired GPU run of the exposed MPFs, one line per
MPF), data/d4-radial-whole.txt.xz (the whole sampling of 596 one-point integrals of d4, one line per integral, with
its strata), data/d4-radial-quadrature.txt (five of them at the orders 24, 48, 96), data/d34-radial-second.txt.xz
(a second whole sampling, with independent samples, of 72 one-point integrals of d3 and 176 of those 596, one line
per integral, table and gauge), data/d34-radial-third.txt.xz (a third, of those 72 of d3 again, with four times the
samples, in the same form); the instanton ledger (its
registers, inputs, leaf plan and one-point files); data/d3-leaf-d3.json, data/d4-d3.json (the results and their
errors), the manifests of d3.

What runs:
  - the assembly (tools/ledger-assemble.py, --jobs at a time) of d3 and of d4 on scratch copies of the ledger in
    which the one-point file of the part (onept-h025) holds the values recomputed on the extended table, at q 24 and
    at q 48; the shifts against data/d3-leaf-d3.json, data/d4-d3.json and between the two orders.  The assembly of
    d4 reads the third-order pieces of the stored d3: the change of d4 through those of the recomputed d3 (its offset,
    d4 at the fourth-order pieces = 0 from the engine of the assembly at their composition: the w^(3) and the products
    of lower-order pieces of the w^(4)) is added for the 'full' change.  The assembly answers a change of
    the one-point values on the production table also through the correction of the table of the propagators of
    d4, measured against the finer tables of r 14.08 (the h/2, h/4 and angular variants are not substituted); the
    change of the terms alone (sum of the gradient times the change, 'terms') is reported beside it;
  - the gradient of d4 with respect to every MPF and one-point integral (the d4_core of the assembly on the ledger's
    estimates) and the coefficients of the MPFs of d3 in d3 (the manifests); the shift of d3 and d4 from the paired
    run of the MPFs, sum a dI, with the error sqrt(sum a^2 var dI); for d4 also through the third-order pieces of d3
    in each gauge (the MPFs' coefficients in them: higher/d3.py's piece_coefficients) ('full');
    the selection of the MPFs of the run recomputed from the rule (a weight x^2 on a point or in the closure of a
    radial table, or a factor (x_i - x_j)^2) on the ledger's keys and leaf plan; the relative changes of single MPFs;
  - the strata of every one-point integral of d4 (kind, unfolded points, depth) from the leaf plan, and the
    selection of the 596 (seed 20261113) reproduced; per line and gauge the pull (whole - leaf) / error of the whole
    sampling against the ledger's values (h025) and against the recomputed ones (r24); chi^2, the robust scale of the
    pulls (1.4826 times their median absolute value), the numbers beyond 3 and 4, the weighted mean relative
    difference by kind and by points; their expectation for errors estimated from R replicas (the tabulated side
    exact: Student's t with R - 1 degrees of freedom, E z^2 = (R - 1) / (R - 3)), and the same comparison with the
    errors from the variance of the samples within each replica; the exposure of d4 to a common relative bias of
    the lines with the radial table of x^2 (T44 = L[x^2]); the paired change r24 - h025 against that of the radial
    tables;
  - the second whole sampling: per group (the 72 radial integrals of d3, the 87 of d4 with the radial table of x^2,
    the 98 of two and three points) its pulls and weighted mean relative difference against the tabulated values on
    the production table, and the same samples on the extended table against its tabulated values at q 24 and at
    q 48; the exposure of d3 to a common relative bias, of the size of the mean of the group d3, of all its radial
    integrals (sum of their coefficients in d3 times their values, the coefficients of the manifests);
  - the third whole sampling (the 72 of d3): its mean as for the second, the two runs line by line (the pulls of
    their difference), and per line the two combined by inverse variance with the mean of the combination;
  - the order of the quadrature: on the five lines, the change r24 - h025 of the radial tables at q 24, 48, 96
    against that of the whole sampling; on every line, |I(q 48) / I(q 24) - 1|.
Errors of d3 and d4: those of the paper (paper.py's d3of and d4of): for d3 error_total, for d4 the statistical error,
the lower orders (err_w3), the leaf tables and the correction of the table in quadrature, in each gauge.
"""
import collections
import copy
import hashlib
import importlib.util
import json
import lzma
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
INST = os.path.dirname(HERE)
for _p in (INST, os.path.join(INST, "higher"), HERE):
    sys.path.insert(0, _p)
import instanton_ledger as IL  # noqa: E402
import inputs as IN  # noqa: E402
import d3 as D3  # noqa: E402

_spec = importlib.util.spec_from_file_location("ledger_assemble", os.path.join(HERE, "ledger-assemble.py"))
LA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LA)

FUNCS = ("beta", "eta_phi2", "eta")
GAUGES = ("dd", "gd")
K = 15
FILES = ("d34-onept-r24.txt.xz", "d34-mpf-r24.txt.xz", "d4-radial-whole.txt.xz", "d4-radial-quadrature.txt",
         "d34-radial-second.txt.xz", "d34-radial-third.txt.xz")
KINDS = ("x2far", "x2root", "t44", "x2in", "y", "dot", "plain")
DECAY = ("Phi", "xdPhi", "rPhi")
BASE3 = 3000000                       # the ids of d3: 3000000 + its integral
SIG_Z, SIG_V = 5.0, 100.0             # single MPFs: |dI| > 5 errors, |I| > 100 errors (relative changes that mean one)
# the selection of the whole sampling, as it was drawn: per kind a share of TOTAL lines
SEL_SEED, SEL_TOTAL, SEL_TOP = 20261113, 600, 8
SHARE = dict(x2far=0.15, x2root=0.12, t44=0.15, x2in=0.10, y=0.12, dot=0.12, plain=0.24)
QLINES = (721, 972, 7452, 7453, 1480)


def say(quiet, *a):
    if not quiet:
        print(*a)
        sys.stdout.flush()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def quantile(xs, q):
    xs = sorted(xs)
    return xs[int(q * (len(xs) - 1))] if xs else None


# --------------------------------------------------------------------------------------------- the stored inputs
def read_onept(path):
    """{id: (dd, gd)} of a one-point file"""
    out = {}
    with IL.openf(path) as fh:
        for line in fh:
            p = line.split()
            if p and not p[0].startswith("#"):
                out[int(p[0])] = (float(p[1]), float(p[2]))
    return out


def read_sections(path):
    """{(part, order): (text of the section, {id: (dd, gd)})} of data/d34-onept-r24.txt.xz"""
    out, cur = {}, None
    with IL.openf(path) as fh:
        for line in fh:
            if line.startswith("## "):
                f = line.split()
                cur = out[(f[1], f[2])] = ([], {})
            elif cur is not None:
                cur[0].append(line)
                p = line.split()
                if p and not p[0].startswith("#"):
                    cur[1][int(p[0])] = (float(p[1]), float(p[2]))
    return {k: ("".join(v[0]), v[1]) for k, v in out.items()}


def read_mpf(path):
    rows = []
    with IL.openf(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                p = line.split()
                v = [float(x) for x in p[4:]]
                rows.append(dict(id=int(p[0]), cls=p[1], R=int(p[2]), W=int(p[3]), I=(v[0], v[4]), eI=(v[1], v[5]),
                                 d=(v[2], v[6]), e=(v[3], v[7])))
    return rows


def read_whole(path):
    rows = []
    with IL.openf(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                p = line.split()
                v = [float(x) for x in p[7:]]
                rows.append(dict(id=int(p[0]), kind=p[1], points=int(p[2]), depth=int(p[3]), tags=p[4].split(","),
                                 R=int(p[5]), W=int(p[6]), I=(v[0], v[2]), e=(v[1], v[3]), I24=(v[4], v[6]),
                                 e24=(v[5], v[7]), d=(v[8], v[10]), ed=(v[9], v[11]), dev=(v[12], v[13]),
                                 ew=(v[14], v[15]), ew24=(v[16], v[17])))
    return rows


def read_second(path):
    """[{part, id, groups, R, W, I, e, ew, leaf, ext}] of data/d34-radial-second.txt.xz on the production table; ext
    {g: (I, e, leaf q 24, leaf q 48)} the same samples on the extended table (r24), whose tabulated values were
    computed at both orders of the quadrature"""
    rows, ext = collections.OrderedDict(), {}
    with IL.openf(path) as fh:
        for line in fh:
            if not line.startswith("#"):
                p = line.split()
                part = "d3" if p[1] == "d3" else "d4"
                g = GAUGES.index(p[3])
                if p[2] == "h025":
                    u = rows.setdefault((part, int(p[0])), dict(part=part, id=int(p[0]), groups=p[1].split(","),
                                                                 R=int(p[4]), W=int(p[5]), I={}, e={}, ew={}, leaf={}))
                    u["I"][g], u["e"][g], u["ew"][g], u["leaf"][g] = (float(x) for x in p[6:10])
                elif p[2] == "r24":
                    ext.setdefault((part, int(p[0])), {})[g] = (float(p[6]), float(p[7]), float(p[10]), float(p[11]))
    for k, u in rows.items():
        u["ext"] = ext[k]
    return list(rows.values())


# ------------------------------------------------------------------------- Student's t (errors from R replicas)
def _betacf(a, b, x):
    """the continued fraction of the incomplete beta function (modified Lentz)"""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        for aa in (m * (b - m) * x / ((a - 1.0 + 2 * m) * (a + 2 * m)),
                   -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 1.0 + 2 * m))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def betai(a, b, x):
    """the regularised incomplete beta function I_x(a, b)"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_tail(t, nu):
    """P(|T| > t) for Student's t with nu degrees of freedom"""
    return betai(nu / 2.0, 0.5, nu / (nu + t * t))


def t_quartile(nu):
    """the median of |T|: P(|T| > q) = 1/2"""
    lo, hi = 0.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_tail(mid, nu) > 0.5 else (lo, mid)
    return (lo + hi) / 2


def expectation(nus):
    """for pulls whose error comes from R replicas (nu = R - 1; the other side exact): E z^2 = nu / (nu - 2) on
    average, the expected numbers beyond 3 and 4 (and for a Gaussian), the expected robust scale"""
    n = len(nus)
    return collections.OrderedDict(
        chi2_n=sum(nu / (nu - 2.0) for nu in nus) / n,
        beyond3=sum(t_tail(3.0, nu) for nu in nus), beyond4=sum(t_tail(4.0, nu) for nu in nus),
        gauss_beyond3=n * math.erfc(3.0 / math.sqrt(2.0)), gauss_beyond4=n * math.erfc(4.0 / math.sqrt(2.0)),
        robust_scale=1.4826 * sum(t_quartile(nu) for nu in set(nus)) / len(set(nus)))


def read_quadrature(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if p and not p[0].startswith("#"):
                out[(int(p[0]), p[1], p[2])] = (float(p[3]), float(p[4]))
    return out


# ------------------------------------------------------------------------------------------------- the leaf plan
def read_plan(path):
    T, D = {}, {}
    with IL.openf(path) as fh:
        for line in fh:
            f = line.split()
            if not f or f[0].startswith("#"):
                continue
            if f[0] == "T":
                T[int(f[1])] = dict(kappa=int(f[2]), w=f[3].split("*"), sl=f[4], lines=f[5].split(","), nd=int(f[7]),
                                    kids=[] if f[8] == "-" else [int(x) for x in f[8].split(",")])
            elif f[0] == "D":
                D[int(f[1])] = dict(w=[] if f[2] in ("", "1") else f[2].split("*"), sl=f[3])
    return T, D


def leaves(fac):
    return [int(x[1:]) for x in fac if x.startswith("T")]


def closure(T, ks):
    """the radial tables of the leaves ks and, recursively, of their kids"""
    out, st = [], list(ks)
    while st:
        k = st.pop()
        out.append(k)
        st += T[k]["kids"]
    return out


def unfolded(T, ks, depth=1):
    """(points, depth) of the leaves ks unfolded into points: every leaf a point, its kids and leaves below it"""
    n, dmax = 0, 0
    for k in ks:
        m, d = unfolded(T, T[k]["kids"] + leaves(T[k]["w"]), depth + 1)
        n += 1 + m
        dmax = max(dmax, depth, d)
    return n, dmax


def kind_of(T, d):
    """the kind of a D line (the first that applies)"""
    fac = [x for x in d["w"] if not x.startswith("T")]
    kids = leaves(d["w"])
    cl = closure(T, kids)
    if "x2" in fac:
        decay = any(x.startswith("Phi") or x in ("xdPhi", "rPhi") for x in fac) or d["sl"] != "-"
        return "x2far" if not decay and sum(T[k]["kappa"] for k in kids) == 1 else "x2root"
    if 44 in cl:
        return "t44"
    if any("x2" in T[k]["w"] for k in cl):
        return "x2in"
    if any(any(ln.startswith("Y") for ln in T[k]["lines"]) for k in cl):
        return "y"
    if any(T[k]["nd"] for k in cl):
        return "dot"
    return "plain"


def strata(T, D):
    out = {}
    for i, d in D.items():
        n, dep = unfolded(T, leaves(d["w"]))
        out[i] = (kind_of(T, d), 1 + n, dep)
    return out


def exposed(T, ledger, part):
    """{id: class} of the MPFs of a part exposed to the region beyond the edge of the table, as the paired run selected them:
    e a weight x^2 on a point, l-bare / l-phi a table with a weight x^2 in the closure of its radial tables (bare:
    without Phi, xdPhi or rPhi, the radial table of x^2), r2 a factor (x_i - x_j)^2 and no x^2"""
    x2tab = {k for k, t in T.items() if "x2" in t["w"]}
    bare = {k for k in x2tab if not any(x in DECAY for x in T[k]["w"])}
    P = IL.load_orders(ledger)["parts"][part]
    out = {}
    for u in IL.read_units(ledger, part, P["files"]):
        key = u[4]
        ws = [w.split("*") for w in key.split("|")[1].split(";")]
        hit = set(closure(T, [k for w in ws for k in leaves(w)])) & x2tab
        tags = (["e"] if any("x2" in w for w in ws) else []) + (["l-bare" if hit & bare else "l-phi"] if hit else [])
        if tags:
            out[u[0]] = "+".join(tags)
        elif key.split("|")[3]:
            out[u[0]] = "r2"
    return out


# ------------------------------------------------------------------------------------------ the scratch ledgers
def scratch_ledger(ledger, where, subst):
    """a copy of the ledger in where: links to its files, and the one-point files subst {part: {id: (dd, gd)}} written
    in place of <part>/onept-h025.txt.xz (the values printed with 17 digits, as rebar-integrate.radial prints them)"""
    for root, dirs, files in os.walk(ledger):
        rel = os.path.relpath(root, ledger)
        os.makedirs(os.path.join(where, rel), exist_ok=True)
        for f in files:
            dst = os.path.join(where, rel, f)
            if f == "onept-h025.txt.xz" and rel in subst:
                with lzma.open(dst, "wt", preset=1) as fh:
                    fh.write("# the one-point integrals of part %s recomputed (radial-tests.py)\n" % rel)
                    for i in sorted(subst[rel]):
                        fh.write("%d %.17g %.17g\n" % ((i,) + subst[rel][i]))
                continue
            try:
                os.symlink(os.path.abspath(os.path.join(root, f)), dst)
            except OSError:
                shutil.copy(os.path.join(root, f), dst)
    return where


def assemble_all(jobs, njobs, quiet):
    """run ledger-assemble.py for every (part, scratch ledger, out) of jobs, njobs at a time"""
    todo, running, failed = list(jobs), [], []
    while todo or running:
        while todo and len(running) < max(1, njobs):
            part, led, out = todo.pop(0)
            p = subprocess.Popen([sys.executable, "-I", "-B", os.path.join(HERE, "ledger-assemble.py"), "--part", part,
                                  "--ledger", led, "--quiet", "--json", out], stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, universal_newlines=True)
            running.append((p, part, out, time.time()))
        p, part, out, t0 = running.pop(0)
        so, se = p.communicate()
        say(quiet, "  ledger-assemble.py --part %s -> %s: exit %d, %.0f s" % (part, os.path.basename(out),
                                                                            p.returncode, time.time() - t0))
        if p.returncode:
            failed.append("%s: %s" % (os.path.basename(out), (se or so).strip()[-500:]))
    if failed:
        raise SystemExit("radial-tests.py: the assembly failed: " + "; ".join(failed))


# ---------------------------------------------------------------------------------------- d3, d4 and their errors
def values_d3(d):
    return {(f, g, N): d["N"][str(N)][g]["d3"][f]["value"] for f in FUNCS for g in GAUGES for N in range(5)}


def values_d4(d):
    return {(f, g, N): d["d4"][f][g][N]["value"] for f in FUNCS for g in GAUGES for N in range(5)}


def errors(d3, d4):
    """the errors of the paper: d3 its error_total, d4 its four errors in quadrature (paper.py's d3of, d4of)"""
    e3 = {(f, g, N): d3["N"][str(N)][g]["d3"][f]["error_total"] for f in FUNCS for g in GAUGES for N in range(5)}
    e4 = {(f, g, N): math.sqrt(sum(d4["d4"][f][g][N][k] ** 2 for k in ("stat", "err_w3", "leaf", "table_err")))
          for f in FUNCS for g in GAUGES for N in range(5)}
    return e3, e4


def table(fn):
    """{f: {g: [fn(f, g, N) for N]}}"""
    return {f: {g: [fn(f, g, N) for N in range(5)] for g in GAUGES} for f in FUNCS}


def largest(t, funcs=FUNCS):
    """max |x| of a table over the functions funcs, the gauges and N (a value or a [value, error] pair)"""
    return max(abs(x[0] if isinstance(x, list) else x) for f in funcs for g in GAUGES for x in t[f][g])


class D4Gradient:
    """the gradient of d4 (assemble_d4's d4_core) with respect to every MPF (by its list id) and one-point integral,
    the statistical error recomputed, and the engine of its offset for the w^(3) of other d3 files"""

    def __init__(self, ledger):
        pt = LA.Part(ledger, "d4")
        P = self.P = pt.P
        inp = {k: LA.part_path(ledger, "d4", v["file"]) for k, v in P["inputs"].items()}
        CI = IL.load_json(inp["integrals"])
        units = LA.load_units_compact(inp["units"])
        ONE = IL.load_json(inp["onept_factors"])
        spec_det = set()
        with IL.openf(inp["plan"]) as fh:
            for line in fh:
                p = line.split()
                if p and p[0] == "D":
                    spec_det.add(int(p[1]))
        M = LA.D4Maps(CI["integrals"], units, ONE, spec_det, [])
        del CI
        rep2u = {units[ui]["rep"]: ui for ui in M.need_u}
        est = pt.estimates(rep2u.keys(), minreps=2)
        val = {rep2u[rid]: e for rid, e in est.items()}
        self.det = LA.load_det([LA.onept_file(ledger, "d4", P, "h025")])
        T, grad, dgrad, var, vdiff, vstep = LA.d4_core(M, val, self.det)
        self.unit = {units[ui]["rep"]: list(g) for ui, g in grad.items()}
        self.onept = {s: list(g) for s, g in dgrad.items()}
        self.stat = [math.sqrt(v) for v in var]
        self.w4 = IL.load_json(inp["weights"])

    def offsets(self, leaf=None):
        """{(f, g, N): d4 at the fourth-order pieces = 0} with the third-order pieces of the assembly's d3
        (assembly.pieces3, data/d3-leaf-d3.json), or with those of the d3 file leaf instead"""
        A = self.P["assembly"]
        src = leaf or LA.inst_path(A["pieces3"])
        off = LA.engine_offsets([], None, self.w4["g4"], A.get("engine", {}), src)
        return {(f, g, N): off[N][g][f]["value"] for f in FUNCS for g in GAUGES for N in range(5)}


def d3_piece_coefficients(ledger):
    """{MPF id: {g: {piece: [its coefficient in the third-order piece, N = 0..4]}}} of the MPFs of d3 (as
    d3_coefficients, piece by piece: higher/d3.py's piece_coefficients)"""
    P = IL.load_orders(ledger)["parts"]["d3"]
    U = IL.load_json(LA.part_path(ledger, "d3", P["inputs"]["units"]["file"]))
    unit = {int(i): r["unit"] for i, r in U["integrals"].items() if r["key"] != "det"}
    O = {g: D3.pieces3()["onept"][g] for g in GAUGES}
    out = {}
    for name, key, gcoef in (("multipoint", "integrals", False), ("low", "specs", True)):
        for x in D3.manifest(name)[key]:
            if x["id"] not in unit:
                continue
            cp = D3.piece_coefficients(x, gcoef, O)
            c = out.setdefault(unit[x["id"]], {g: {p: [0.0] * 5 for p in D3.PIECES3} for g in GAUGES})
            for g in GAUGES:
                for p in D3.PIECES3:
                    for N in range(5):
                        c[g][p][N] += cp[g][p][N]
    return out


def d3_coefficients(ledger, onept=False):
    """{MPF id: {g: [the coefficient in d3 of (f, N), k = 5 f + N]}} of the MPFs of d3 (the integral i of the
    manifests is the MPF 3000000 + i: ledger/d3/inputs/d3-units.json); onept: the same for the one-point (radial)
    integrals of d3 instead, by their ids in its one-point file (3000000 + i as well)"""
    P = IL.load_orders(ledger)["parts"]["d3"]
    U = IL.load_json(LA.part_path(ledger, "d3", P["inputs"]["units"]["file"]))
    if onept:
        unit = {int(i): U["idbase"] + int(i) for i, r in U["integrals"].items() if r["key"] == "det"}
    else:
        unit = {int(i): r["unit"] for i, r in U["integrals"].items() if r["key"] != "det"}
    out = {}
    for name, key, gcoef in (("multipoint", "integrals", False), ("low", "specs", True)):
        for x in D3.manifest(name)[key]:
            if x["id"] not in unit:
                continue
            c = out.setdefault(unit[x["id"]], {g: [0.0] * K for g in GAUGES})
            for g in GAUGES:
                for fi, f in enumerate(FUNCS):
                    for N in range(5):
                        c[g][5 * fi + N] += x["coef"][g][f][N] if gcoef else x["coef"][f][N]
    return out


# ------------------------------------------------------------------------------------------- the whole sampling
def summary(rows):
    """chi^2 / n, the robust scale, the largest |pull| and the weighted mean relative difference of rows
    (pull, rel, rel_err)"""
    n = len(rows)
    wsum = sum(1 / r[2] ** 2 for r in rows)
    m = sum(r[1] / r[2] ** 2 for r in rows) / wsum
    return dict(n=n, chi2=sum(r[0] ** 2 for r in rows), robust_scale=1.4826 * sorted(abs(r[0]) for r in rows)[n // 2],
                max_pull=max(abs(r[0]) for r in rows), beyond3=sum(1 for r in rows if abs(r[0]) > 3),
                beyond4=sum(1 for r in rows if abs(r[0]) > 4), mean_rel=m, err=1 / math.sqrt(wsum))


def comparison(W, L, key, ekey, st):
    """the whole estimates W against the leaf values L: per line and gauge (pull, rel, rel_err), summarised for all,
    by gauge, by kind and by points"""
    rows = []
    for w in W:
        for g in (0, 1):
            l, e = L[w["id"]][g], w[ekey][g]
            if e > 0 and l != 0:
                rows.append((w, g, ((w[key][g] - l) / e, (w[key][g] - l) / l, e / abs(l))))
    out = collections.OrderedDict(all=summary([r[2] for r in rows]))
    for g, gn in enumerate(GAUGES):
        out["gauge " + gn] = summary([r[2] for r in rows if r[1] == g])
    for k in KINDS:
        out["kind " + k] = summary([r[2] for r in rows if r[0]["kind"] == k])
    for lo, hi in ((2, 3), (4, 4), (5, 5), (6, 6), (7, 8)):
        out["points %d-%d" % (lo, hi)] = summary([r[2] for r in rows if lo <= r[0]["points"] <= hi])
    out["largest_pulls"] = [[r[0]["id"], GAUGES[r[1]], r[2][0]] for r in sorted(rows, key=lambda r: -abs(r[2][0]))[:5]]
    return out


def selection(st, coef, stat):
    """the 596 lines of the whole sampling as they were drawn: {id: [tags]}"""
    rng = random.Random(SEL_SEED)
    sel = {}
    for k in KINDS:
        ids = [i for i, v in st.items() if v[0] == k]
        want = min(len(ids), int(round(SHARE[k] * SEL_TOTAL)))
        byp = collections.defaultdict(list)
        for i in ids:
            byp[st[i][1]].append(i)
        alloc = {p: min(len(v), 2) for p, v in byp.items()}
        rest = want - sum(alloc.values())
        if rest > 0:
            tot = sum(len(v) - alloc[p] for p, v in byp.items())
            for p, v in byp.items():
                alloc[p] += min(len(v) - alloc[p], int(rest * (len(v) - alloc[p]) / tot)) if tot else 0
        for p in sorted(byp):
            for i in rng.sample(sorted(byp[p]), alloc[p]):
                sel[i] = ["random"]
    # the lines of largest |a D| / stat (N = 4, either gauge) in each function
    for fi, f in enumerate(FUNCS):
        score = {s: max(abs(a[g * K + 5 * fi + 4] * coef[1][s][g]) / stat[g * K + 5 * fi + 4] for g in (0, 1))
                 for s, a in coef[0].items()}
        for s in sorted(score, key=lambda s: -score[s])[:SEL_TOP]:
            sel.setdefault(s, []).append("top-" + f)
    return sel


# ------------------------------------------------------------------------------------------------------- main
def main(argv):
    out_json, ledger, njobs, quiet = None, IL.LEDGER, int(os.environ.get("REBAR_JOBS", "1")), False
    it = iter(argv)
    for a in it:
        if a == "--json":
            out_json = next(it)
        elif a == "--ledger":
            ledger = next(it)
        elif a == "--jobs":
            njobs = int(next(it))
        elif a == "--quiet":
            quiet = True
        else:
            raise SystemExit(__doc__)
    t0 = time.time()
    data = {f: IN.data_path(f) for f in FILES}
    res = collections.OrderedDict()
    res["format"] = "rebar-radial-tests-1"
    res["about"] = ("radial-tests.py: the radial integrals of d3 and d4 against the table of the propagators extended "
                    "to r = 24, the whole sampling of 596 of those of d4, the order of the quadrature; shifts of d3 "
                    "and d4 in units of their errors (paper.py's d3of, d4of), N = 0..4, gauges dd, gd")
    res["inputs"] = collections.OrderedDict(("data/" + f, sha256(p)) for f, p in data.items())
    d3s, d4s = IN.load_json(IN.data_path("d3-leaf-d3.json")), IN.load_json(IN.data_path("d4-d3.json"))
    e3, e4 = errors(d3s, d4s)
    v3, v4 = values_d3(d3s), values_d4(d4s)
    S = read_sections(data[FILES[0]])
    T, D = read_plan(LA.part_path(ledger, "d4", IL.load_orders(ledger)["parts"]["d4"]["inputs"]["plan"]["file"]))
    h = {p: read_onept(LA.onept_file(ledger, p, IL.load_orders(ledger)["parts"][p], "h025")) for p in ("d4", "d3")}
    # -------------------------------------------------------------------- the one-point integrals, line by line
    say(quiet, "the one-point integrals on the table extended to r = 24 (q 24, q 48):")
    one = collections.OrderedDict()
    for part in ("d4", "d3"):
        a, b = S[(part, "q24")][1], S[(part, "q48")][1]
        if not (set(a) == set(b) == set(h[part])):
            raise SystemExit("radial-tests.py: the one-point integrals of %s on r24 are not those of the ledger" % part)
        r1 = [abs(a[i][g] / h[part][i][g] - 1) for i in a for g in (0, 1) if h[part][i][g]]
        r2 = [abs(b[i][g] / a[i][g] - 1) for i in a for g in (0, 1) if a[i][g]]
        one[part] = collections.OrderedDict(
            lines=len(a),
            r24=dict(median=quantile(r1, .5), p90=quantile(r1, .9), max=max(r1)),
            q48=dict(median=quantile(r2, .5), p90=quantile(r2, .9), p99=quantile(r2, .99), max=max(r2),
                     above_1e5=sum(1 for x in r2 if x > 1e-5), values=len(r2),
                     larger=sum(1 for i in a for g in (0, 1) if a[i][g] and abs(b[i][g]) > abs(a[i][g])) / len(r2)))
        say(quiet, "  %s: %d lines; |r24/h025 - 1| median %.2g, 90%% %.2g, largest %.2g; |q48/q24 - 1| median %.2g, "
                   "90%% %.2g, above 1e-5 %d of %d" % (
                       part, len(a), one[part]["r24"]["median"], one[part]["r24"]["p90"], one[part]["r24"]["max"],
                       one[part]["q48"]["median"], one[part]["q48"]["p90"], one[part]["q48"]["above_1e5"], len(r2)))
    res["onept"] = one
    # ---------------------------------------------------------------------------------- the assemblies
    tmp = tempfile.mkdtemp(prefix="radial-tests-")
    try:
        jobs, outs = [], {}
        for q in ("q24", "q48"):
            for part in ("d4", "d3"):
                led = scratch_ledger(ledger, os.path.join(tmp, "%s-%s" % (part, q)), {part: S[(part, q)][1]})
                outs[(part, q)] = os.path.join(tmp, "%s-%s.json" % (part, q))
                jobs.append((part, led, outs[(part, q)]))
        say(quiet, "the assemblies on copies of the ledger with the recomputed one-point integrals (%d at a time):"
            % max(1, njobs))
        assemble_all(jobs, njobs, quiet)
        A = {k: IL.load_json(v) for k, v in outs.items()}
        # ------------------------------------------------------------------------------------- the gradient of d4
        t1 = time.time()
        G4 = D4Gradient(ledger)
        sdev = max(abs(G4.stat[gi * K + 5 * fi + N] / d4s["d4"][f][g][N]["stat"] - 1) for fi, f in enumerate(FUNCS)
                   for gi, g in enumerate(GAUGES) for N in range(5))
        off0 = G4.offsets()
        off = {q: G4.offsets(outs[("d3", q)]) for q in ("q24", "q48")}
        say(quiet, "the gradient of d4 and the offsets of the engine: %.0f s (statistical error recomputed: largest "
                   "relative difference %.1e)" % (time.time() - t1, sdev))
        # the paired run of the MPFs of d3 moves its third-order pieces (and so its w^(3)), which d4's offset reads, in
        # both gauges: the offset so moved
        M = read_mpf(data[FILES[1]])
        C3 = d3_coefficients(ledger)
        CP = d3_piece_coefficients(ledger)
        M3 = [r for r in M if r["id"] >= BASE3]
        dw = {(gi, fi, N): sum(C3[r["id"]][g][5 * fi + N] * r["d"][gi] for r in M3) for gi, g in enumerate(GAUGES)
              for fi in range(3) for N in range(5)}
        mod = copy.deepcopy(d3s)
        for N in range(5):
            for gi, g in enumerate(GAUGES):
                rn = mod["N"][str(N)][g]
                for p in D3.PIECES3:
                    rn["pieces3"][p][0] += sum(CP[r["id"]][g][p][N] * r["d"][gi] for r in M3)
                ch = {x: D3._derive_one(x, {f: dw[(gi, fi, N)] for fi, f in enumerate(FUNCS)}) for x in D3.WS}
                for x in D3.WS:
                    rn["w3"][x][0] += ch[x]
        modp = os.path.join(tmp, "d3-mpf.json")
        IN.write_json(modp, mod)
        off_mpf = G4.offsets(modp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # ------------------------------------------------------------------------------------ the radial shifts
    say(quiet, "the shifts of d3 and d4 (in units of their errors; d4: its own one-point integrals | with the "
               "w^(3) of the recomputed d3 | the terms alone):")
    asm = collections.OrderedDict()
    for q, ref3, ref4, refoff, ref1 in (("r24", v3, v4, off0, h), ("q48", None, None, off["q24"], None)):
        src = "q24" if q == "r24" else "q48"
        b3 = ref3 or values_d3(A[("d3", "q24")])
        b4 = ref4 or values_d4(A[("d4", "q24")])
        n3, n4 = values_d3(A[("d3", src)]), values_d4(A[("d4", src)])
        old = ref1["d4"] if ref1 else S[("d4", "q24")][1]
        new = S[("d4", src)][1]
        terms = [0.0] * (2 * K)
        for s, gr in G4.onept.items():
            for g in (0, 1):
                dd = new[s][g] - old[s][g]
                for k in range(K):
                    terms[g * K + k] += gr[g * K + k] * dd
        asm[q] = collections.OrderedDict(
            d3=table(lambda f, g, N: (n3[(f, g, N)] - b3[(f, g, N)]) / e3[(f, g, N)]),
            d4=table(lambda f, g, N: (n4[(f, g, N)] - b4[(f, g, N)]) / e4[(f, g, N)]),
            d4_w3=table(lambda f, g, N: (off[src][(f, g, N)] - refoff[(f, g, N)]) / e4[(f, g, N)]),
            d4_terms=table(lambda f, g, N: terms[GAUGES.index(g) * K + 5 * FUNCS.index(f) + N] / e4[(f, g, N)]))
        asm[q]["d4_full"] = {f: {g: [a + b for a, b in zip(asm[q]["d4"][f][g], asm[q]["d4_w3"][f][g])]
                                 for g in GAUGES} for f in FUNCS}
        for k in ("d3", "d4", "d4_full", "d4_terms"):
            say(quiet, "  %s %-8s %s" % (q, k, "  ".join("%s %.2g" % (f, largest(asm[q][k], (f,))) for f in FUNCS)))
    res["assembly"] = asm
    res["statistical_error_check"] = sdev
    # --------------------------------------------------------------------------------- the paired run of MPFs
    say(quiet, "the MPFs sampled again on the two tables (%d):" % len(M))
    sel = {}
    for part in ("d3", "d4"):
        sel.update(exposed(T, ledger, part))
    same_sel = sel == {r["id"]: r["cls"] for r in M}
    mp = collections.OrderedDict()
    mp["units"] = {"d3": len(M3), "d4": len(M) - len(M3)}
    mp["classes"] = {p: dict(collections.Counter(r["cls"] for r in M if (r["id"] >= BASE3) == (p == "d3")))
                     for p in ("d3", "d4")}
    mp["selection_reproduced"] = same_sel
    mp["replicas"] = sorted(set(r["R"] for r in M))
    coef = {"d3": lambda r, g: C3[r["id"]][GAUGES[g]], "d4": lambda r, g: G4.unit[r["id"]][g * K:(g + 1) * K]}
    missing = [r["id"] for r in M if (C3 if r["id"] >= BASE3 else G4.unit).get(r["id"]) is None]
    mp["without_coefficient"] = len(missing)
    sh = {}
    for part, err in (("d3", e3), ("d4", e4)):
        rr = [r for r in M if (r["id"] >= BASE3) == (part == "d3") and r["id"] not in missing]
        sh[part] = table(lambda f, g, N, rr=rr, err=err: [
            sum(coef[part](r, GAUGES.index(g))[5 * FUNCS.index(f) + N] * r["d"][GAUGES.index(g)] for r in rr)
            / err[(f, g, N)],
            math.sqrt(sum((coef[part](r, GAUGES.index(g))[5 * FUNCS.index(f) + N] * r["e"][GAUGES.index(g)]) ** 2
                          for r in rr)) / err[(f, g, N)]])
    # d4 through the lower orders of d3 (its third-order pieces: the w^(3) and the products of the w^(4)): linear in
    # the change of d3(eta), the only one the run moves (in each gauge); its error scales
    ed3 = {(gi, N): math.sqrt(sum((C3[r["id"]][g][10 + N] * r["e"][gi]) ** 2 for r in M3))
           for gi, g in enumerate(GAUGES) for N in range(5)}
    gx = GAUGES.index
    w3 = table(lambda f, g, N: [(off_mpf[(f, g, N)] - off0[(f, g, N)]) / e4[(f, g, N)],
                                abs(off_mpf[(f, g, N)] - off0[(f, g, N)]) / e4[(f, g, N)] * ed3[(gx(g), N)]
                                / abs(dw[(gx(g), 2, N)]) if dw[(gx(g), 2, N)] else 0.0])
    sh["d4_w3"] = w3
    sh["d4_full"] = {f: {g: [[a[0] + b[0], math.hypot(a[1], b[1])] for a, b in zip(sh["d4"][f][g], w3[f][g])]
                         for g in GAUGES} for f in FUNCS}
    mp["shift"] = sh
    mp["d3_other_functions_change"] = max(abs(dw[(0, fi, N)]) for fi in (0, 1) for N in range(5))
    for k in ("d3", "d4", "d4_full"):
        t = sh[k]["eta"]
        g, N = max(((g, N) for g in GAUGES for N in range(5)), key=lambda x: abs(t[x[0]][x[1]][0]))
        mp["largest_" + k] = dict(gauge=g, N=N, value=t[g][N][0], error=t[g][N][1],
                                  others=largest(sh[k], ("beta", "eta_phi2")))
        say(quiet, "  %-7s eta: largest change %s N=%d %+.4f +- %.4f of its error; beta, eta_phi2 at most %.1e" % (
            k, g, N, t[g][N][0], t[g][N][1], mp["largest_" + k]["others"]))
    # single MPFs: the largest change of d3(eta) by one, and the relative changes measured significantly
    one3 = max(((C3[r["id"]][GAUGES[g]][10 + N] * r["d"][g] / e3[("eta", GAUGES[g], N)], r["id"], g, N) for r in M3
                for g in (0, 1) for N in range(5)), key=lambda x: abs(x[0]))
    mp["single_d3_eta"] = dict(id=one3[1], gauge=GAUGES[one3[2]], N=one3[3], value=one3[0])
    rel = [(abs(r["d"][g] / r["I"][g]), r["cls"]) for r in M for g in (0, 1)
           if r["e"][g] > 0 and abs(r["d"][g]) > SIG_Z * r["e"][g] and abs(r["I"][g]) > SIG_V * r["eI"][g]]
    allrel = [abs(r["d"][g] / r["I"][g]) for r in M for g in (0, 1) if r["I"][g] and abs(r["d"][g]) > SIG_Z * r["e"][g]]
    r2 = [x for x, c in rel if c == "r2"]
    xs = [x for x, c in rel]
    mp["single_rel"] = dict(values=len(rel), median=quantile(xs, .5), p90=quantile(xs, .9), p99=quantile(xs, .99),
                            max=max(xs), r2_values=len(r2), r2_median=quantile(r2, .5), any_value_max=max(allrel),
                            any_value_count=len(allrel))
    say(quiet, "  the largest change of d3(eta) by one MPF: %d (%s, N=%d) %+.3f of its error; relative changes "
               "(|dI| > %g errors, |I| > %g errors): %d, median %.2g (r2: %.2g), 99%% %.2g, largest %.2g" % (
                   one3[1], GAUGES[one3[2]], one3[3], one3[0], SIG_Z, SIG_V, len(rel), mp["single_rel"]["median"],
                   mp["single_rel"]["r2_median"], mp["single_rel"]["p99"], mp["single_rel"]["max"]))
    res["mpf"] = mp
    # ------------------------------------------------------------------------------------ the whole sampling
    W = read_whole(data[FILES[2]])
    st = strata(T, D)
    same_st = all(st[w["id"]] == (w["kind"], w["points"], w["depth"]) for w in W)
    drawn = selection(st, (G4.onept, G4.det), G4.stat)
    same_draw = drawn == {w["id"]: w["tags"] for w in W}
    wh = collections.OrderedDict()
    wh["lines"], wh["of"] = len(W), len(D)
    wh["strata_reproduced"], wh["selection_reproduced"] = same_st, same_draw
    wh["random"] = sum(1 for w in W if w["tags"] == ["random"])
    wh["top"] = len(W) - wh["random"]
    wh["population"] = dict(collections.Counter(v[0] for v in st.values()))
    wh["points"] = [min(w["points"] for w in W), max(w["points"] for w in W)]
    wh["replicas"] = sorted(set(w["R"] for w in W))
    wh["samples_per_table"] = sum(w["W"] for w in W)
    wh["device_hours"] = sum(sum(w["dev"]) for w in W) / 3600
    wh["h025"] = comparison(W, h["d4"], "I", "e", st)
    wh["r24"] = comparison(W, S[("d4", "q24")][1], "I24", "e24", st)
    # the pulls' errors come from R replicas (the leaf side is exact): Student's t with R - 1 degrees of freedom; the
    # errors from the variance of the samples within each replica instead, and their ratio to the replicas'
    nus = [w["R"] - 1 for w in W for g in (0, 1) if w["e"][g] > 0 and h["d4"][w["id"]][g] != 0]
    wh["expected"] = expectation(nus)
    wh["within"] = comparison(W, h["d4"], "I", "ew", st)["all"]
    rat = [(w["e"][g] / w["ew"][g]) ** 2 for w in W for g in (0, 1) if w["ew"][g] > 0]
    wh["within"]["replica_over_within_var"] = dict(mean=sum(rat) / len(rat), p10=quantile(rat, .1),
                                                   p90=quantile(rat, .9))
    a = wh["h025"]["all"]
    say(quiet, "the whole sampling: %d lines of %d (%d drawn at random, %d of largest weight; strata %s, draw %s), "
               "%d to %d points, %.3g samples per table, %.2f h of device time" % (
                   len(W), len(D), wh["random"], wh["top"], "as recomputed" if same_st else "DIFFERENT",
                   "reproduced" if same_draw else "NOT reproduced", wh["points"][0], wh["points"][1],
                   wh["samples_per_table"], wh["device_hours"]))
    for name in [x for x in wh["h025"] if x != "largest_pulls"]:
        s = wh["h025"][name]
        say(quiet, "  h025 %-12s n %4d chi2/n %.3f robust %.2f max %.2f >3 %2d >4 %d mean rel %+.3e +- %.2e "
                   "(%+.1f sigma)" % (name, s["n"], s["chi2"] / s["n"], s["robust_scale"], s["max_pull"],
                                      s["beyond3"], s["beyond4"], s["mean_rel"], s["err"], s["mean_rel"] / s["err"]))
    x, y = wh["expected"], wh["within"]
    say(quiet, "  expected with errors from %s replicas (Student's t): chi2/n %.3f, robust scale %.3f, beyond 3 %.1f "
               "(Gaussian %.1f), beyond 4 %.1f (Gaussian %.1f)" % (
                   "/".join(str(r) for r in wh["replicas"]), x["chi2_n"], x["robust_scale"], x["beyond3"],
                   x["gauss_beyond3"], x["beyond4"], x["gauss_beyond4"]))
    say(quiet, "  with the errors from the variance within each replica: chi2/n %.3f, robust scale %.2f, beyond 3 "
               "%d, beyond 4 %d; (replica / within error)^2: mean %.3f, 10%%-90%% %.2f-%.2f" % (
                   y["chi2"] / y["n"], y["robust_scale"], y["beyond3"], y["beyond4"],
                   y["replica_over_within_var"]["mean"], y["replica_over_within_var"]["p10"],
                   y["replica_over_within_var"]["p90"]))
    # the exposure of d4 to a common bias of the lines with the radial table of x^2
    t44 = [s for s, d in D.items() if 44 in closure(T, leaves(d["w"]))]
    b = wh["h025"]["kind t44"]["mean_rel"]
    expo = table(lambda f, g, N: sum(G4.onept.get(s, [0.0] * (2 * K))[GAUGES.index(g) * K + 5 * FUNCS.index(f) + N]
                                     * h["d4"][s][GAUGES.index(g)] for s in t44) / e4[(f, g, N)])
    wh["t44"] = collections.OrderedDict(
        lines=len(t44), of_kind=sum(1 for s in t44 if st[s][0] == "t44"), sum_aD=expo,
        bias_eta=max(abs(b * x) for g in GAUGES for x in expo["eta"][g]),
        other_functions=max(abs(G4.onept[s][g * K + 5 * fi + N]) for s in t44 if s in G4.onept for fi in (0, 1)
                            for g in (0, 1) for N in range(5)))
    say(quiet, "  the %d lines with the radial table of x^2: a common relative bias of %+.2e changes d4(eta) by at "
               "most %.2g of its error; their largest coefficient in beta, eta_phi2: %g" % (
                   len(t44), b, wh["t44"]["bias_eta"], wh["t44"]["other_functions"]))
    # the paired change r24 - h025 against that of the radial tables
    L24 = S[("d4", "q24")][1]
    pr = [(w["d"][g] - (L24[w["id"]][g] - h["d4"][w["id"]][g])) / w["ed"][g] for w in W for g in (0, 1)
          if w["ed"][g] > 0]
    prec = sorted(w["ed"][g] / abs(w["I"][g]) for w in W for g in (0, 1) if w["ed"][g] > 0)
    pulled = sorted(w["ed"][g] / abs(w["I"][g]) for w in W for g in (0, 1) if w["ed"][g] > 0 and
                    abs((w["d"][g] - (L24[w["id"]][g] - h["d4"][w["id"]][g])) / w["ed"][g]) > 5)
    wh["paired"] = collections.OrderedDict(
        values=len(pr), chi2=sum(z * z for z in pr), max_pull=max(abs(z) for z in pr),
        precision=dict(p25=quantile(prec, .25), median=quantile(prec, .5),
                       at_most_1e7=sum(1 for x in prec if x <= 1e-7)),
        pulled=dict(values=len(pulled), median=quantile(pulled, .5), max=pulled[-1] if pulled else None))
    x = wh["paired"]
    say(quiet, "  paired r24 - h025 against the radial tables: %d values, chi2/n %.2f, largest |pull| %.1f; its "
               "relative error: median %.2g (%d of them 1e-7 or less), %.2g in the median where |pull| > 5" % (
                   len(pr), x["chi2"] / len(pr), x["max_pull"], x["precision"]["median"],
                   x["precision"]["at_most_1e7"], x["pulled"]["median"]))
    res["whole"] = wh
    # ---------------------------------------------------------------------------- the second whole sampling
    # The weighted means pool the two gauges, which share their samples: their errors are quoted times sqrt(2), as
    # if the two were fully correlated (gauge_error_factor; the same for the means of the first sampling).
    U = read_second(data[FILES[4]])
    sec = collections.OrderedDict(gauge_error_factor=math.sqrt(2.0))
    sec["leaf_as_ledger"] = max(abs(u["leaf"][g] / h[u["part"]][u["id"]][g] - 1) for u in U for g in (0, 1))
    first = {w["id"]: w for w in W}
    for name in ("d3", "t44", "pt23"):
        us = [u for u in U if name in u["groups"]]
        rows = [((u["I"][g] - l) / u["e"][g], (u["I"][g] - l) / l, u["e"][g] / abs(l))
                for u in us for g in (0, 1) for l in [h[u["part"]][u["id"]][g]]]
        s = collections.OrderedDict(lines=len(us), replicas=sorted(set(u["R"] for u in us)),
                                    samples=sum(u["W"] for u in us), new=summary(rows),
                                    expected_chi2_n=expectation([u["R"] - 1 for u in us for g in (0, 1)])["chi2_n"])
        if name != "d3":
            ws = [first[u["id"]] for u in us]
            s["first"] = summary([((w["I"][g] - l) / w["e"][g], (w["I"][g] - l) / l, w["e"][g] / abs(l))
                                  for w in ws for g in (0, 1) for l in [h["d4"][w["id"]][g]]])
            s["first_samples"] = sum(w["W"] for w in ws)
            s["of_kind"] = (sum(1 for w in ws if w["kind"] == "t44") if name == "t44" else
                            sum(1 for w in ws if w["points"] <= 3))
        # the order of the quadrature: the same samples on the extended table against its tabulated values at the
        # order of the production (q 24) and at twice it (q 48), both computed there
        s["order"] = collections.OrderedDict(
            (q, summary([((x[0] - x[k]) / x[1], (x[0] - x[k]) / x[k], x[1] / abs(x[k]))
                         for u in us for g in (0, 1) for x in [u["ext"][g]]])) for q, k in (("q24", 2), ("q48", 3)))
        sec[name] = s
        say(quiet, "the second whole sampling, %-4s: %3d lines, %.3g samples, mean rel %+.2e +- %.1e (%+.1f sigma), "
                   "chi2/n %.3f (expected %.3f)%s" % (
                       name, len(us), s["samples"], s["new"]["mean_rel"], s["new"]["err"] * math.sqrt(2.0),
                       s["new"]["mean_rel"] / (s["new"]["err"] * math.sqrt(2.0)), s["new"]["chi2"] / s["new"]["n"],
                       s["expected_chi2_n"], "" if name == "d3" else "; the first: %+.2e +- %.1e, %.3g samples" % (
                           s["first"]["mean_rel"], s["first"]["err"] * math.sqrt(2.0), s["first_samples"])))
        o = s["order"]
        say(quiet, "  on the extended table against the tabulated values at q 24 and q 48: mean rel %+.3e and %+.3e "
                   "(+- %.1e)" % (o["q24"]["mean_rel"], o["q48"]["mean_rel"], o["q48"]["err"] * math.sqrt(2.0)))
    # the exposure of d3 to a common relative bias of all its radial (one-point) integrals, of the size of the mean
    # of the second sampling of those of d3: sum of the coefficient times the value, in units of the error of d3
    C1 = d3_coefficients(ledger, onept=True)
    if set(C1) != set(h["d3"]):
        raise SystemExit("radial-tests.py: the one-point integrals of d3 are not those of its manifests")
    b3 = sec["d3"]["new"]["mean_rel"]
    expo3 = table(lambda f, g, N: sum(c[g][5 * FUNCS.index(f) + N] * h["d3"][s][GAUGES.index(g)]
                                      for s, c in C1.items()) / e3[(f, g, N)])
    sec["d3"]["bias"] = collections.OrderedDict(
        lines=len(C1), sum_cI=expo3, mean_rel=b3,
        largest=max(abs(b3 * x) for f in FUNCS for g in GAUGES for x in expo3[f][g]))
    say(quiet, "  the %d radial integrals of d3: a common relative bias of %+.2e changes d3 by at most %.2g of its "
               "error" % (len(C1), b3, sec["d3"]["bias"]["largest"]))
    res["second"] = sec
    # ------------------------------------------------------------------- the third whole sampling (d3 again)
    # The 72 radial integrals of d3 of the second sampling sampled whole once more, independently, with four times
    # its samples (data/d34-radial-third.txt.xz): the mean against the tabulated values as for the second; the two
    # runs line by line (pulls of the difference, replica errors); per line the two combined by inverse variance
    # (replica errors) and the mean of the combination; the same conventions (errors of the means times sqrt 2).
    U3 = read_second(data[FILES[5]])
    th = collections.OrderedDict()
    two = {u["id"]: u for u in U if "d3" in u["groups"]}
    th["leaf_as_second"] = all(u["id"] in two and u["leaf"] == two[u["id"]]["leaf"] and u["groups"] == ["d3"]
                               for u in U3) and len(U3) == len(two)
    rows = [((u["I"][g] - l) / u["e"][g], (u["I"][g] - l) / l, u["e"][g] / abs(l))
            for u in U3 for g in (0, 1) for l in [h["d3"][u["id"]][g]]]
    th["lines"], th["replicas"] = len(U3), sorted(set(u["R"] for u in U3))
    th["samples"] = sum(u["W"] for u in U3)
    th["gain"] = th["samples"] / sec["d3"]["samples"]
    th["new"] = summary(rows)
    th["expected_chi2_n"] = expectation([u["R"] - 1 for u in U3 for g in (0, 1)])["chi2_n"]
    z = [(u["I"][g] - two[u["id"]]["I"][g]) / math.hypot(u["e"][g], two[u["id"]]["e"][g]) for u in U3 for g in (0, 1)]
    th["pairs"] = collections.OrderedDict(values=len(z), chi2=sum(x * x for x in z), max_pull=max(abs(x) for x in z))
    comb = []
    for u in U3:
        v = two[u["id"]]
        for g in (0, 1):
            wa, wb = 1 / v["e"][g] ** 2, 1 / u["e"][g] ** 2
            I, e, l = (wa * v["I"][g] + wb * u["I"][g]) / (wa + wb), 1 / math.sqrt(wa + wb), h["d3"][u["id"]][g]
            comb.append(((I - l) / e, (I - l) / l, e / abs(l)))
    th["combined"] = summary(comb)
    res["third"] = th
    say(quiet, "the third whole sampling, d3: %d lines, %.3g samples (%.2f times the second's), mean rel %+.2e +- %.1e "
               "(%+.1f sigma); the second %+.2e +- %.1e; line by line chi2/n %.3f over %d, largest pull %.2f; "
               "combined %+.2e +- %.1e (%+.1f sigma)" % (
                   th["lines"], th["samples"], th["gain"], th["new"]["mean_rel"], th["new"]["err"] * math.sqrt(2.0),
                   th["new"]["mean_rel"] / (th["new"]["err"] * math.sqrt(2.0)), sec["d3"]["new"]["mean_rel"],
                   sec["d3"]["new"]["err"] * math.sqrt(2.0), th["pairs"]["chi2"] / th["pairs"]["values"],
                   th["pairs"]["values"], th["pairs"]["max_pull"], th["combined"]["mean_rel"],
                   th["combined"]["err"] * math.sqrt(2.0),
                   th["combined"]["mean_rel"] / (th["combined"]["err"] * math.sqrt(2.0))))
    # ---------------------------------------------------------------------------------- the order of the quadrature
    Q = read_quadrature(data[FILES[3]])
    byid = {w["id"]: w for w in W}
    qd = collections.OrderedDict()
    qd["lines"] = list(QLINES)
    qd["leaf_q24_as_ledger"] = all(Q[(i, "h025", "q24")] == h["d4"][i] for i in QLINES)
    qd["pulls"] = collections.OrderedDict()
    for i in QLINES:
        w = byid[i]
        qd["pulls"][str(i)] = {q: [(Q[(i, "r24", q)][g] - Q[(i, "h025", q)][g] - w["d"][g]) / w["ed"][g]
                                   for g in (0, 1)] for q in ("q24", "q48", "q96") if (i, "r24", q) in Q}
    qd["q24_smallest"] = min(max(abs(x) for x in p["q24"]) for p in qd["pulls"].values())
    for q in ("q48", "q96"):
        qd[q + "_largest"] = max(abs(x) for p in qd["pulls"].values() if q in p for x in p[q])
        qd[q + "_lines"] = sum(1 for p in qd["pulls"].values() if q in p)
    qd["rend80_unchanged"] = all(Q[(i, t, "rend80")] == Q[(i, t, "q24")] for i in QLINES for t in ("h025", "r24")
                                 if (i, t, "rend80") in Q)
    say(quiet, "the order of the quadrature on %d lines: |pull| of the change r24 - h025 against the whole sampling "
               "at least %.1f at q 24 (every line), at most %.1f at q 48, %.1f at q 96 (%d lines)" % (
                   len(QLINES), qd["q24_smallest"], qd["q48_largest"], qd["q96_largest"], qd["q96_lines"]))
    res["quadrature"] = qd
    if out_json:
        IN.write_json(out_json, res)
    say(quiet, "radial-tests.py: %.0f s" % (time.time() - t0))
    return res


if __name__ == "__main__":
    main(sys.argv[1:])

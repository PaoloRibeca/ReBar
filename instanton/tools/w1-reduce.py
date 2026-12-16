#!/usr/bin/env python3
# w1-reduce.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The reduction of the sampled units of the instanton ledger (instanton/ledger/README.md, 'Reduced units'): every unit
# of a list is rewritten as a linear combination of smaller sampled units (the cores, 'S') and one-point integrals
# ('Q'), with the leaf tables they need (integrators/radial).  A LEAF is a point v whose lines all go to one neighbour
# u (the parent): lines L, L_T or Y, or exactly one line R (the free sunset with its counterterm, (R f)(x) = int d^3z
# G0(z)^3 [f(x + z) - f(x)]: rebar-integrate.radial's line R), with
#   - its weight (any of the sampler's factors, its self-loops, its own leaf tables) and the factors (x - y)^2 and
#     dots with u: an l = 0 table;
#   - at most two factors (x_v - x_w)^2 or dots x_hat_v . x_hat_w with points w other than u ('far'):
#       r2:  (x_v - x_w)^2 = x_v^2 + x_w^2 - 2 x_v . x_w, three terms: v with weight x2; w with weight x2; -2 x v with
#            weight r and a dot with the parent, the dot moved to (u, w) and a factor r on w;
#       one dot: the l = 1 table of v (its weight, a dot with the parent), the dot moved to (u, w);
#       two dots (l = 2): int K w y_hat_mu y_hat_nu = A delta_mu_nu + B x_hat_mu x_hat_nu, with T_0 = 3 A + B and
#            T_2 = A + B the tables with 0 and 2 more dots with the parent: four terms, A (a . b) + B (a . x_hat)(b .
#            x_hat) contracted with the partners' directions a, b;
#     a dot (u, u) is 1;
#   - in a subG0 term (prod K - prod G0, weights 1, no self-loops), the term splits into
#       T_G (v) x [the subG0 term without v]   +   D (v) x [the term without v and its subtraction],
#     T_G the free table of v (its lines replaced by G0: rebar-integrate.radial's line G), D = T_K - T_G the difference table
#     (telescoped: lines HL = L - G0, HLT = L_T - G0, the children's D tables), so that every surviving term is a
#     plain one; a subG0 term that ends on one point vanishes (prod T_G - prod T_G); an R line is common to prod K and
#     prod G0, so that an R-held leaf is a common factor; R annihilates constants and linear functions, so that a leaf
#     of weight 1 with no tables, factors or dots with its parent held by R gives 0.
# Points held by a Y line in a subG0 term, by lines to two points (the chains), or that would carry three vector
# indices are left in the core.  The removal is repeated within every term, and points without lines are integrated
# by angular averages.  The terms of a unit whose sampled cores differ only in the tables and the factors x2, r of
# one point are merged into one core with a combined table (integrators/radial/tools/lfcombine.py's recipe).  Tables
# are identified by their definition (weight, self-loops, lines, (x - y)^2 and dot with the parent, children), so
# equal leaves of different units share one table; the new tables get ids after those of the existing plan.
# --rules 1 takes the rule as it was first run (no R-held leaves, at most one far factor or dot: the part w1 of the
# ledger); the default, 2, is the rule above (the part w1s).
#   w1-reduce.py UNITS PLAN OUTDIR [--ids a,b,...] [--rules 1|2]
# UNITS: lines 'part id key' (or the ledger's units-*.tsv when given a directory); PLAN: the existing leaf plan (T
# lines; its ids are kept).  Writes OUTDIR/plan-new.txt (the new T lines, children first, and the D lines of the
# one-point terms), recipe.txt (the combined tables), keys.txt (the new sampled units: 'nid key'), decomp.txt (per unit
# 'part id coef factors', a factor Q<k> (one-point line k) or S<k> (sampled key k), the term their product),
# units-reduced.txt (per unit whether a rule of version 2 was used), summary.txt.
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
import collections
import copy
import glob
import lzma
import os
import re
import sys
from fractions import Fraction

RATE = {"Phi": 1, "Phi2": 2, "Phi3": 3, "xdPhi": 1, "rPhi": 1, "x2": 0, "r": 0, "1": 0}
RULES = [2]                              # --rules: 1 as first run (part w1), 2 the rule as it now is (w1s)


class Tables:
    """the existing plan's tables (kept) and the new ones, by definition"""

    def __init__(self, plan):
        self.base = 0
        self.kappa = {}
        if plan:
            op = lzma.open if plan.endswith(".xz") else open
            with op(plan, "rt") as fh:
                for line in fh:
                    p = line.split()
                    if p and p[0] == "T":
                        k = int(p[1])
                        self.kappa[k] = int(p[2])
                        self.base = max(self.base, k + 1)
        self.defs = collections.OrderedDict()   # definition -> new id
        self.lines = []

    def get(self, weight, loops, lines, nr2, nd):
        """the id of the table of a leaf: weight tokens (factors and T<k> of its children), self-loops, lines to the
        parent, (x - y)^2 and dots with it"""
        kids = sorted(int(t[1:]) for t in weight if t.startswith("T"))
        fac = sorted(t for t in weight if not t.startswith("T") and t != "1")
        d = (tuple(fac) or ("1",), tuple(sorted(loops)), tuple(sorted(lines)), nr2, nd, tuple(kids))
        if d not in self.defs:
            i = self.base + len(self.defs)
            rate = sum(RATE.get(t, 0) for t in fac) + sum(self.kappa[k] for k in kids)
            decay = sum(1 for t in lines)
            kap = min(rate, decay)
            self.kappa[i] = kap
            self.defs[d] = i
            self.lines.append("T %d %d %s %s %s %d %d %s" % (i, kap, "*".join(d[0]), ",".join(d[1]) or "-",
                                                             ",".join(d[2]), nr2, nd, ",".join(map(str, kids)) or "-"))
        return self.defs[d]


class Term:
    """one product structure: points (weight tokens, self-loops), lines, r2 pairs, dots, subG0 flag, coefficient"""

    def __init__(self, key):
        n, ws, es, rr, sub, ds = key.split("|")
        self.alive = list(range(int(n)))
        self.w = {}
        for i, x in enumerate(ws.split(";")):
            self.w[i] = [t for t in x.split("*") if t != "1"]
        self.lines = []
        self.loops = collections.defaultdict(list)
        for e in (es.split(",") if es else []):
            m = re.match(r"(\d+)-(\d+)(\w+)$", e)
            a, b, t = int(m.group(1)), int(m.group(2)), m.group(3)
            if a == b:
                self.loops[a].append(t)
            else:
                self.lines.append((a, b, t))
        self.r2 = [tuple(int(x) for x in p.split("-")) for p in (rr.split(",") if rr else [])]
        self.dots = [tuple(int(x) for x in p.split(".")) for p in (ds.split(",") if ds else [])]
        self.sub = sub == "1"
        self.c = Fraction(1)
        self.q = []                      # one-point factors (weight, self-loops) of isolated points

    def key(self):
        pos = {v: i for i, v in enumerate(self.alive)}
        ws = []
        for v in self.alive:
            t = self.w[v]
            pw = sum(1 for x in t if x == "Phi")
            rest = [x for x in t if x != "Phi"]
            tok = (["Phi"] * pw if pw else []) + sorted(x for x in rest if not x.startswith("T")) + \
                sorted((x for x in rest if x.startswith("T")), key=lambda s: int(s[1:]))
            ws.append("*".join(tok) or "1")
        es = sorted(["%d-%d%s" % (min(pos[a], pos[b]), max(pos[a], pos[b]), t) for a, b, t in self.lines] +
                    ["%d-%d%s" % (pos[v], pos[v], t) for v in self.alive for t in self.loops.get(v, [])],
                    key=lambda s: (int(s.split("-")[0]), int(re.match(r"\d+", s.split("-")[1]).group()), s))
        rr = sorted("%d-%d" % (min(pos[a], pos[b]), max(pos[a], pos[b])) for a, b in self.r2)
        ds = sorted("%d.%d" % (min(pos[a], pos[b]), max(pos[a], pos[b])) for a, b in self.dots)
        return "%d|%s|%s|%s|%d|%s" % (len(self.alive), ";".join(ws), ",".join(es), ",".join(rr), 1 if self.sub else 0,
                                      ",".join(ds))


def neighbours(T, v):
    return {b if a == v else a for a, b, t in T.lines if v in (a, b)}


def candidate(T):
    """the first removable point: (v, u, far partners) or None.  A leaf's lines to its parent are L, L_T or Y lines,
    or exactly one R line; at most two far partners (r2 or dots: up to an l = 2 table); with --rules 1 no R line and
    at most one far partner"""
    for v in T.alive:
        nb = neighbours(T, v)
        if len(nb) != 1:
            continue
        u = nb.pop()
        ts = [t for a, b, t in T.lines if {a, b} == {u, v}]
        rheld = ts == ["R"] and RULES[0] >= 2
        if not rheld and any(t not in ("L", "LT") and not t.startswith("Y") for t in ts):
            continue
        far = [("r2", p) for p in T.r2 if v in p and u not in p] + [("dot", p) for p in T.dots if v in p and u not in p]
        if len(far) > (2 if RULES[0] >= 2 else 1):
            continue
        if T.sub and T.loops.get(v):
            continue
        if T.sub and any(t.startswith("Y") for t in ts):
            continue
        return v, u, far
    return None


def drop(S, v):
    S.alive.remove(v)
    S.lines = [e for e in S.lines if v not in e[:2]]
    S.r2 = [p for p in S.r2 if v not in p]
    S.dots = [p for p in S.dots if v not in p and p[0] != p[1]]


def place(T, tabs, v, u, nd_extra, add_dots, coef, mark=False):
    """v integrated out into a table on u, with nd_extra more dots with the parent and the dots add_dots added to the
    core, the coefficient multiplied by coef: the terms (a subG0 term splits into T_G x [subG0] + D x [plain]; an R
    line is common to prod K and prod G0, so that an R-held leaf of a subG0 term is a common factor)"""
    lines = [t for a, b, t in T.lines if {a, b} == {u, v}]
    nr2 = sum(1 for p in T.r2 if set(p) == {u, v})
    nd = sum(1 for p in T.dots if set(p) == {u, v}) + nd_extra
    w, loops = list(T.w[v]), T.loops.get(v, [])

    def make(ls, sub):
        S = copy.deepcopy(T)
        S.w[u] = S.w[u] + ["T%d" % tabs.get(w, loops, ls, nr2, nd)]
        S.sub = sub
        S.c *= coef
        S.dots = S.dots + [p for p in add_dots]
        if mark or ls == ["R"]:
            S.v2 = True                  # a rule of version 2 (R-held leaf, l = 2) was used
        drop(S, v)
        return S
    if lines == ["R"]:
        # R annihilates constants and linear functions: a leaf of weight 1 with no tables, no factors and no dots
        # with its parent gives 0
        if not w and nd == 0 and nr2 == 0:
            return []
        S = make(lines, T.sub)
        return [S] if not (S.sub and len(S.alive) == 1) else []
    if not T.sub:
        return [make(lines, False)]
    out = []
    G = make(["G"] * len(lines), True)
    if len(G.alive) > 1:
        out.append(G)                    # on one point the subG0 term is prod T_G - prod T_G = 0
    for i in range(len(lines)):
        out.append(make(lines[:i] + ["H" + lines[i]] + ["G"] * (len(lines) - i - 1), False))
    return out


def step(T, tabs):
    """one removal in term T: -> list of terms, or None when nothing is removable.  In a subG0 term every table already
    on a point is a common factor of prod K and prod G0 (it came from an earlier T_G split), so that a leaf's
    difference table telescopes over its lines only."""
    c = candidate(T)
    if c is None:
        return isolated(T)
    v, u, far = c
    r2s = [p for kind, p in far if kind == "r2"]
    if r2s:
        p = r2s[0]
        w = p[0] if p[1] == v else p[1]
        out = []
        for kind in ("v", "w", "x"):
            S = copy.deepcopy(T)
            S.r2.remove(p)
            if kind == "v":
                S.w[v] = S.w[v] + ["x2"]
            elif kind == "w":
                S.w[w] = S.w[w] + ["x2"]
            else:
                S.c *= -2
                S.w[v] = S.w[v] + ["r"]
                S.w[w] = S.w[w] + ["r"]
                S.dots.append((v, w))
            out.append(S)
        return out                       # the leaf goes in the next steps (with dots only)
    fd = [p for kind, p in far]
    T = copy.deepcopy(T)
    for p in fd:
        T.dots.remove(p)
    ws = [p[0] if p[1] == v else p[1] for p in fd]
    if not fd:
        return place(T, tabs, v, u, 0, [], 1)
    if len(fd) == 1:
        # l = 1: int K w y_hat_mu = x_hat_mu T_1 (the projection on the parent's direction)
        return place(T, tabs, v, u, 1, [(u, ws[0])], 1)
    # l = 2: int K w y_hat_mu y_hat_nu = A delta_mu_nu + B x_hat_mu x_hat_nu, T_0 = 3 A + B, T_2 = A + B:
    # A = (T_0 - T_2) / 2, B = (3 T_2 - T_0) / 2, contracted with x_hat_w1, x_hat_w2
    a, b = ws
    h = Fraction(1, 2)
    return (place(T, tabs, v, u, 0, [(a, b)], h, True) + place(T, tabs, v, u, 2, [(a, b)], -h, True) +
            place(T, tabs, v, u, 2, [(u, a), (u, b)], 3 * h, True) +
            place(T, tabs, v, u, 0, [(u, a), (u, b)], -h, True))


def cosavg(n):
    """the average of (x_hat_v . x_hat_w)^n over the directions of x_v"""
    return Fraction(0) if n % 2 else Fraction(1, n + 1)


def isolated(T):
    """a point without lines, tied only to one other point w by dots and at most one factor (x_v - x_w)^2: integrated
    over its direction (the average of the cosine's powers) and its radius (a one-point factor Q of the term)"""
    if len(T.alive) < 2:
        return None
    for v in T.alive:
        if any(v in e[:2] for e in T.lines):
            continue
        pr = [p for p in T.r2 if v in p]
        pd = [p for p in T.dots if v in p]
        partners = {q for p in pr + pd for q in p if q != v}
        if len(partners) > 1 or len(pr) > 1:
            continue
        n = len(pd)
        w = partners.pop() if partners else None
        loops = ",".join(sorted(T.loops.get(v, []))) or "-"

        def new(c, wv, ww):
            S = copy.deepcopy(T)
            S.c *= c
            S.q = S.q + [("*".join(sorted(T.w[v] + wv)) or "1", loops)]
            if ww:
                S.w[w] = S.w[w] + ww
            drop(S, v)
            return S
        if not pr:
            return [new(cosavg(n), [], [])] if cosavg(n) else [new(Fraction(0), [], [])]
        out = []
        for c, wv, ww in ((cosavg(n), ["x2"], []), (cosavg(n), [], ["x2"]), (-2 * cosavg(n + 1), ["r"], ["r"])):
            if c:
                out.append(new(c, wv, ww))
        return out or [new(Fraction(0), [], [])]
    return None


def reduce_unit(key, tabs):
    todo, done = [Term(key)], []
    while todo:
        X = todo.pop()
        if X.c == 0:
            continue
        r = step(X, tabs)
        if r is None:
            done.append(X)
        else:
            for Y in r:
                Y.touched = True
            todo.extend(r)
    return done


def merge(terms, recipes):
    """the sampled terms of one unit whose structures differ only in the tables and the factors x2, r of one point p,
    merged into one term with a combined table C<k> on p (coefficient 1; the table holds sum c r^n prod T); p is the
    point that leaves the fewest terms"""
    def fixed(toks):
        return sorted(t for t in toks if not t.startswith("T") and t not in ("x2", "r"))

    best = None
    for p in range(max((len(X.alive) for X in terms), default=0)):
        groups = collections.OrderedDict()
        for X in terms:
            if p >= len(X.alive):
                groups[("solo", id(X))] = [X]
                continue
            v = X.alive[p]
            Y = copy.copy(X)
            Y.w = dict(X.w)
            Y.w[v] = fixed(X.w[v]) + ["#"]
            groups.setdefault((Y.key(), tuple(X.alive), tuple(sorted(X.q))), []).append(X)
        if best is None or len(groups) < len(best[1]):
            best = (p, groups)
    if best is None:
        return []
    p, groups = best
    out = []
    for g in groups.values():
        if len(g) == 1:
            out.append(g[0])
            continue
        parts = []
        for X in g:
            v = X.alive[p]
            n = 2 * X.w[v].count("x2") + X.w[v].count("r")
            tabs_ = [t for t in X.w[v] if t.startswith("T")]
            c = X.c
            parts.append("%s %.17g%s %s" % ("-" if c < 0 else "+", float(abs(c)), " r^%d" % n if n else "",
                                         " ".join(tabs_)))
        expr = " ".join(parts)
        if expr.startswith("+ "):
            expr = expr[2:]
        if expr not in recipes:
            recipes[expr] = len(recipes)
        Z = copy.copy(g[0])
        Z.w = dict(g[0].w)
        v = Z.alive[p]
        Z.w[v] = fixed(g[0].w[v]) + ["C%d" % recipes[expr]]
        Z.c = Fraction(1)
        out.append(Z)
    return out


def main():
    units_src, plan, out = sys.argv[1], sys.argv[2], sys.argv[3]
    ids = None
    if "--rules" in sys.argv:
        RULES[0] = int(sys.argv[sys.argv.index("--rules") + 1])
        if RULES[0] not in (1, 2):
            raise SystemExit("w1-reduce: --rules 1 or 2")
    if "--ids" in sys.argv:
        ids = set(int(x) for x in sys.argv[sys.argv.index("--ids") + 1].split(","))
    os.makedirs(out, exist_ok=True)
    units = []
    if os.path.isdir(units_src):
        for f in sorted(glob.glob(os.path.join(units_src, "units-*.tsv"))):
            part = os.path.basename(os.path.dirname(f.rstrip("/")))
            for line in open(f):
                p = line.rstrip("\n").split("\t")
                if p[0] != "id":
                    units.append((part, int(p[0]), p[4]))
    else:
        for line in open(units_src):
            p = line.split()
            if p and not p[0].startswith("#"):
                units.append((p[0], int(p[1]), p[2]))
    if ids:
        units = [u for u in units if u[1] in ids]
    tabs = Tables(plan)
    recipes = collections.OrderedDict()
    keys = collections.OrderedDict()
    dlines = collections.OrderedDict()
    dec = []
    v2flag = collections.OrderedDict()
    stats = collections.Counter()
    for part, i, key in units:
        terms = reduce_unit(key, tabs)
        n0 = int(key.split("|")[0])
        if not any(getattr(X, "touched", False) for X in terms):
            stats[part, "unchanged"] += 1
            continue
        stats[part, "reduced"] += 1
        v2flag[part, i] = any(getattr(X, "v2", False) for X in terms)
        if v2flag[part, i]:
            stats[part, "using a version-2 rule"] += 1
        agg = collections.OrderedDict()
        sampled = []

        def qid(d):
            if d not in dlines:
                dlines[d] = len(dlines)
            return "Q%d" % dlines[d]
        for X in terms:
            qs = [qid(d) for d in X.q]
            if len(X.alive) == 1 and not X.sub:
                v = X.alive[0]
                qs.append(qid(("*".join(sorted(X.w[v])) or "1", ",".join(sorted(X.loops.get(v, []))) or "-")))
                f = tuple(sorted(qs))
                agg[f] = agg.get(f, 0) + X.c
            else:
                sampled.append(X)
        for X in merge(sampled, recipes):
            k = X.key()
            if k not in keys:
                keys[k] = len(keys)
            f = tuple(sorted(qid(d) for d in X.q)) + ("S%d" % keys[k],)
            agg[f] = agg.get(f, 0) + X.c
        kinds = set("S" if any(x.startswith("S") for x in f) else "Q" for f in agg if agg[f] != 0)
        stats[part, "to one-point integrals" if kinds <= {"Q"} else "with sampled cores"] += 1
        for f, c in agg.items():
            if c != 0:
                dec.append("%s %d %.17g %s" % (part, i, float(c), " ".join(f)))
        stats[part, "points before"] += n0
    with open(os.path.join(out, "plan-new.txt"), "w") as fh:
        fh.write("# w1-reduce.py: new leaf tables (ids from %d) and one-point lines\n" % tabs.base)
        fh.write("\n".join(tabs.lines) + "\n")
        for (w, l), j in dlines.items():
            fh.write("D %d %s %s\n" % (j, w, l))
    with open(os.path.join(out, "units-reduced.txt"), "w") as fh:
        fh.write("# part id v2 (1: a rule of version 2, an R-held leaf or an l = 2 table, was used)\n")
        for (p, i), f in v2flag.items():
            fh.write("%s %d %d\n" % (p, i, 1 if f else 0))
    with open(os.path.join(out, "recipe.txt"), "w") as fh:
        fh.write("# w1-reduce.py: the combined tables C<k> (lfcombine.py), T<k> the tables of plan-new.txt and of "
                 "the plan\n")
        for expr, k in recipes.items():
            fh.write("C%d = %s\n" % (k, expr))
    with open(os.path.join(out, "keys.txt"), "w") as fh:
        for k, j in keys.items():
            fh.write("%d %s\n" % (j, k))
    with open(os.path.join(out, "decomp.txt"), "w") as fh:
        fh.write("# part id coef factors (Q<k> one-point line k, S<k> sampled key k)\n" + "\n".join(dec) + "\n")
    lines = ["units: %s" % ", ".join("%s %s %d" % (p, s, n) for (p, s), n in sorted(stats.items())),
             "new tables %d (ids %d..), one-point integrals %d, sampled keys %d" % (
                 len(tabs.defs), tabs.base, len(dlines), len(keys))]
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# waveslib.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# What the tools of the integrator in partial waves share: the leaf plans of the instanton ledger (d4's
# inputs/leafplan-all.txt.xz, which d3's units use too, and the plans and recipes of the reductions w1 and w1s), the
# tables the integrator computes (leaves of one line, or of two lines without dots, no (x - y)^2, children alike), the
# keys of the triangles with a sunset (two points of weight 1 tied to each other by R alone and each by one line of the
# same kind, L or L_T, to the third) and of the plain triangles (three single lines L, L_T, no dots, (x - y)^2,
# self-loops or subtraction), and the job lines of rebar-integrate.waves-sunset and -ring with the tables of each part
# in a range of ids of its own (d3 and d4: the plan's ids; w1: + 1000000; w1s: + 2000000).  A combined table of a
# reduction's recipe (T<k> from the plan's first combined id: NAME = c T<a> [T<b> ...] + ...) is expanded into its
# terms, one job per term.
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
"""waveslib.py -- the plans, the computable tables and the job lines of the integrator in partial waves."""
import collections
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "instanton", "tools"))
import instanton_ledger as IL  # noqa: E402

OFFSET = {"d3": 0, "d4": 0, "w1": 1000000, "w1s": 2000000}
SUNSET_PARTS = ("d3", "d4", "w1", "w1s")


class Plan:
    """a leaf plan: its tables (T lines) and, for a reduction, the combined tables of its recipe"""

    def __init__(self, fn, recipe=None, offset=0):
        self.t, self.first_comb, self.offset, self.recipe = {}, None, offset, {}
        with IL.openf(fn) as fh:
            for line in fh:
                if line.startswith("#"):
                    m = re.search(r"combined tables from T(\d+)", line)
                    if m:
                        self.first_comb = int(m.group(1))
                    continue
                f = line.split()
                if not f or f[0] != "T":
                    continue
                self.t[int(f[1])] = dict(w=f[3], sl=f[4], lines=f[5], nr2=int(f[6]), nd=int(f[7]),
                                         kids=[] if f[8] == "-" else [int(x) for x in f[8].split(",")])
        if recipe:
            with IL.openf(recipe) as fh:
                for line in fh:
                    if line.startswith("#") or not line.strip():
                        continue
                    name, rhs = line.split("=", 1)
                    terms, cur = [], None
                    for x in rhs.split():
                        if x in ("+", "-"):
                            cur = [1.0 if x == "+" else -1.0, []]
                            terms.append(cur)
                            continue
                        if cur is None:
                            cur = [1.0, []]
                            terms.append(cur)
                        if x.startswith("T"):
                            cur[1].append(int(x[1:]))
                        else:
                            cur[0] *= float(x)
                    self.recipe[int(name.strip()[1:])] = terms
        self.memo = {}

    def combined(self, k):
        return self.first_comb is not None and k >= self.first_comb

    def simple(self, k, bubbles=True):
        """the table is computed in partial waves: a leaf of one line (L, LT), or with bubbles of two lines without
        dots, no (x - y)^2, its children alike"""
        key = (k, bubbles)
        if key in self.memo:
            return self.memo[key]
        t = self.t.get(k)
        ok = False
        if t is not None:
            one = t["lines"] in ("L", "LT")
            two = bubbles and t["lines"] in ("L,L", "LT,LT", "L,LT", "LT,L") and t["nd"] == 0
            ok = (one or two) and t["nr2"] == 0 and all(self.simple(c, bubbles) for c in t["kids"])
        self.memo[key] = ok
        return ok

    def why(self, k, bubbles=True):
        """why a table is not computed: the first table of its tree that is not"""
        t = self.t.get(k)
        if t is None:
            return "T%d: not in the plan" % k
        if t["lines"] not in ("L", "LT") and not (bubbles and t["lines"] in ("L,L", "LT,LT", "L,LT", "LT,L")
                                                  and t["nd"] == 0):
            return "T%d: lines %s%s" % (k, t["lines"], ", %d dots" % t["nd"] if t["nd"] else "")
        if t["nr2"]:
            return "T%d: (x - y)^2" % k
        for c in t["kids"]:
            if not self.simple(c, bubbles):
                return "T%d: its child %s" % (k, self.why(c, bubbles))
        return ""

    def terms(self, weight, bubbles=True):
        """the weight as a sum of terms [(coefficient, weight)] with every combined table expanded, or a reason
        why it is not computed"""
        out = [(1.0, [])]
        for x in weight.split("*"):
            m = re.match(r"^T(\d+)$", x)
            if not m:
                out = [(c, f + [x]) for c, f in out]
                continue
            k = int(m.group(1))
            if self.combined(k):
                rec = self.recipe.get(k - self.first_comb)
                if rec is None:
                    return None, "T%d: no recipe" % k
                for c, ts in rec:
                    for y in ts:
                        if not self.simple(y, bubbles):
                            return None, "T%d (combined): %s" % (k, self.why(y, bubbles))
                out = [(c0 * c, f + ["T%d" % (y + self.offset) for y in ts]) for c0, f in out for c, ts in rec]
            else:
                if not self.simple(k, bubbles):
                    return None, self.why(k, bubbles)
                out = [(c, f + ["T%d" % (k + self.offset)]) for c, f in out]
        return [(c, "*".join(f) or "1") for c, f in out], ""

    def closure(self, ks, out):
        """the tables ks (plan ids) with their descendants, children first"""
        for k in ks:
            if k + self.offset in out:
                continue
            self.closure(self.t[k]["kids"], out)
            out[k + self.offset] = self

    def tline(self, k):
        """the job line of table k (plan id)"""
        x = self.t[k]
        return "T %d %s %s %s %d %s" % (k + self.offset, x["w"], x["sl"], x["lines"], x["nd"],
                                        ",".join(str(c + self.offset) for c in x["kids"]) or "-")


def tables_in(weight):
    return [int(x[1:]) for x in weight.split("*") if re.match(r"^T\d+$", x)]


def plan_of(ledger, part, P, cache):
    """the plan of a part (d3 and d4 share d4's)"""
    name = "d4" if part in ("d3", "d4") else part
    if name not in cache:
        if name == "d4":
            cache[name] = Plan(os.path.join(IL.part_dir(ledger, "d4"), "inputs", "leafplan-all.txt.xz"))
        else:
            d = IL.part_dir(ledger, part)
            cache[name] = Plan(os.path.join(d, P["inputs"]["plan"]["file"]),
                               os.path.join(d, P["inputs"]["recipe"]["file"]), OFFSET[part])
    return cache[name]


def sunset(key):
    """(weight of the apex, its self-loops, line, sub) of a triangle with a sunset, else None"""
    f = key.split("|")
    if f[0] != "3" or f[3] != "" or (len(f) > 5 and f[5] != ""):
        return None
    w = f[1].split(";")
    ls = f[2].split(",")
    rr = [x for x in ls if x.endswith("R") and not x.endswith("HR")]
    if len(rr) != 1:
        return None
    m = re.match(r"^(\d)-(\d)R$", rr[0])
    a, b = int(m.group(1)), int(m.group(2))
    c = 3 - a - b
    if w[a] != "1" or w[b] != "1":
        return None
    kinds, sl = [], []
    for x in ls:
        if x == rr[0]:
            continue
        m = re.match(r"^(\d)-(\d)(L|LT|H|HT)$", x)
        if not m:
            return None
        i, j, t = int(m.group(1)), int(m.group(2)), m.group(3)
        if t in ("H", "HT"):
            if i != c or j != c:
                return None
            sl.append(t)
        elif {i, j} in ({a, c}, {b, c}):
            kinds.append(((min(i, j), max(i, j)), t))
        else:
            return None
    if len(kinds) != 2 or kinds[0][0] == kinds[1][0] or kinds[0][1] != kinds[1][1]:
        return None
    return w[c], ",".join(sl) or "-", kinds[0][1], int(f[4] or "0")


def triangle(key):
    """(weights, kernels k01 k12 k20) of a plain three-point ring of single lines, else None"""
    f = key.split("|")
    if f[0] != "3" or f[3] != "" or f[4] not in ("", "0") or (len(f) > 5 and f[5] != ""):
        return None
    ls = f[2].split(",")
    if len(ls) != 3:
        return None
    k = {}
    for x in ls:
        m = re.match(r"^(\d)-(\d)(L|LT)$", x)
        if not m:
            return None
        a, b = int(m.group(1)), int(m.group(2))
        k[(min(a, b), max(a, b))] = m.group(3)
    if set(k) != {(0, 1), (0, 2), (1, 2)}:
        return None
    return f[1].split(";"), [k[(0, 1)], k[(1, 2)], k[(0, 2)]]


def sunset_units(ledger):
    """per part of SUNSET_PARTS the triangles with a sunset among its units (d3, d4) or cores (w1, w1s):
    [(id, key, terms or None, reason, (apex weight, self-loops, line, sub))], with the plans"""
    orders = IL.load_orders(ledger)
    cache, out = {}, collections.OrderedDict()
    for part in SUNSET_PARTS:
        P = orders["parts"][part]
        plan = plan_of(ledger, part, P, cache)
        rows = []
        for u in IL.read_units(ledger, part, P["files"]):
            t = sunset(u[4])
            if t is None:
                continue
            terms, why = plan.terms(t[0])
            rows.append((u[0], u[4], terms, why, t))
        out[part] = (plan, rows)
    return out

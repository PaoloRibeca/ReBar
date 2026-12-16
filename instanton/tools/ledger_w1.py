#!/usr/bin/env python3
# ledger_w1.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The reduced units of the instanton ledger (instanton/ledger/README.md, 'Reduced units'): a part of kind w1 holds the
# sampled cores of the units of d3 and d4 in which the points held by a single line were integrated out by
# quadrature (instanton/tools/w1-reduce.py), its input 'reduction' gives every such unit as a sum of terms, coefficient
# x one-point integrals Q<k> (the part's onept file of its kernel table) x at most one core S<id> (a unit of the
# part's list), so that a reduced unit is linear in the estimates of its cores.  Here: the reduced forms, the
# estimate of a reduced unit (its value, the covariance of its two gauges, the variance of their difference and the
# unbiased square, all through its cores, which other units may share), the choice of the source of every unit of a
# part of kind d3 or d4 (its registers or the first part of its assembly's 'replace' list that holds it, never
# both), the comparison of the reduced forms with the stored units (pulls, with the tails that errors estimated from
# the replicas give them), and the rule of the integrals that vanish by symmetry (vanishes, zero_estimate: a group of
# points tied to the others by an odd number of dots only); the cores with exact values and those of the cured parts
# are taken as the part's assembly says (ledger_exact.py, ledger_cured.py).  Used by ledger-assemble.py,
# higher/gauges3.py and check L19.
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
"""ledger_w1.py -- the reduced units of the instanton ledger (parts of kind w1)."""
import collections
import math
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instanton_ledger as IL  # noqa: E402
import ledger_exact as EX  # noqa: E402
import ledger_cured as CU  # noqa: E402


def read_det(path):
    out = {}
    with IL.openf(path) as fh:
        for line in fh:
            p = line.split()
            if p and not p[0].startswith("#"):
                out[int(p[0])] = (float(p[1]), float(p[2]))
    return out


class Reduced:
    """a part of kind w1: the reduced forms of its targets' units and the estimates of its cores"""

    def __init__(self, ledger, part, zero=False, exact=False, cured=False):
        """zero: the cores whose integrals vanish by symmetry (vanishes) are taken as exactly zero; exact: the cores
        with an exact value in the part (its input exact, when its assembly says so: ledger_exact.of_part) are taken
        from it; cured: the cores listed replace in the part's cured parts (when its assembly says so:
        ledger_cured.Cured) are taken from their cured registers alone, and those listed validate keep their exact
        values with their cured registers beside them"""
        orders = IL.load_orders(ledger)
        if part not in orders["parts"]:
            raise IL.LedgerError("part %s (a source of reduced units) is not in %s" % (part, IL.orders_path(ledger)))
        P = orders["parts"][part]
        if P["kind"] != "w1":
            raise IL.LedgerError("part %s is of kind %s, not w1" % (part, P["kind"]))
        self.part, self.P = part, P
        A = P.get("assembly", {})
        self.table = A.get("table")
        self.role = A.get("role")
        rec = P.get("onept", {}).get(self.table)
        if not rec or not rec.get("present"):
            raise IL.LedgerError("part %s: no one-point file of its table %s" % (part, self.table))
        det = read_det(os.path.join(IL.part_dir(ledger, part), rec["file"]))
        units = IL.read_units(ledger, part, P["files"])
        stats = IL.Stats.read(ledger, part, P["files"], len(units))
        self.keys = {}
        for pos, u in enumerate(units):
            regs = stats.regs(pos)
            if regs:
                self.keys[u[0]] = IL.estimate(regs)
        listed = {u[0] for u in units}
        self.ktext = {u[0]: u[4] for u in units}
        self.zeroed = sorted(k for k in self.keys if vanishes(self.ktext[k])) if zero else []
        for k in self.zeroed:
            self.keys[k] = zero_estimate(self.keys[k])
        self.exact = EX.of_part(ledger, part, P, units) if exact else {}
        for k, x in self.exact.items():
            if k in self.zeroed:
                raise IL.LedgerError("part %s: core %d has an exact value and vanishes by symmetry" % (part, k))
            if k in self.keys:
                self.keys[k] = EX.estimate(self.keys[k], x)
        self.cured = CU.Cured(ledger, part, P, units) if cured and P.get("assembly", {}).get("cured") else None
        if self.cured:
            # the order of a core's sources: exact value > zero by symmetry > cured registers > its own
            self.cured.refuse(part, "that vanish by symmetry", set(self.zeroed))
            for k, c in self.cured.replace.items():
                self.keys[k] = CU.replaced(self.keys.get(k), c)
            for k, c in self.cured.validate.items():
                if k in self.exact and k in self.keys:
                    self.keys[k] = CU.validated(self.keys[k], c)
        self.forms = collections.OrderedDict()
        with IL.openf(os.path.join(IL.part_dir(ledger, part), P["inputs"]["reduction"]["file"])) as fh:
            for line in fh:
                p = line.split()
                if not p or p[0].startswith("#"):
                    continue
                u = (p[0], int(p[1]))
                c0, ks = self.forms.setdefault(u, ([0.0, 0.0], collections.OrderedDict()))
                q = [float(p[2]), float(p[2])]
                key = None
                for f in p[3:]:
                    if f[0] == "Q":
                        d = det.get(int(f[1:]))
                        if d is None:
                            raise IL.LedgerError("part %s: one-point integral %s of %s %d not in its onept-%s" % (
                                part, f, u[0], u[1], self.table))
                        q = [q[0] * d[0], q[1] * d[1]]
                    elif f[0] == "S":
                        if key is not None:
                            raise IL.LedgerError("part %s: a term of %s %d with two cores" % (part, u[0], u[1]))
                        key = int(f[1:])
                        if key not in listed:
                            raise IL.LedgerError("part %s: core %d of %s %d not in its list" % (part, key, u[0], u[1]))
                    else:
                        raise IL.LedgerError("part %s: unknown factor %s" % (part, f))
                if key is None:
                    c0[0] += q[0]
                    c0[1] += q[1]
                else:
                    a = ks.setdefault(key, [0.0, 0.0])
                    a[0] += q[0]
                    a[1] += q[1]

    def units(self, target):
        return [u[1] for u in self.forms if u[0] == target]

    def complete(self, target, uid, minreps=2):
        """every core of the unit has at least minreps complete replicas"""
        c0, ks = self.forms[(target, uid)]
        return all(k in self.keys and self.keys[k]["R"] >= minreps for k in ks)

    def estimate(self, target, uid):
        """the estimate of a reduced unit in the form of IL.estimate's, with its source and its cores: 'keys' {core:
        [a_dd, a_gd]} and 'kest' {core: the core's estimate}"""
        c0, ks = self.forms[(target, uid)]
        I = list(c0)
        C = [[0.0, 0.0], [0.0, 0.0]]
        ed2 = 0.0
        W = 0.0
        R = None
        for k, a in ks.items():
            e = self.keys[k]
            for g in (0, 1):
                I[g] += a[g] * e["I"][g]
                for h in (0, 1):
                    C[g][h] += a[g] * a[h] * e["C"][g][h]
            # a_d I_d - a_g I_g = a_g (I_d - I_g) + (a_d - a_g) I_d, with the core's own error of I_d - I_g
            dlt = a[0] - a[1]
            ed2 += a[1] * a[1] * e["ediff2"] + dlt * dlt * e["C"][0][0] + 2 * a[1] * dlt * (e["C"][0][0] - e["C"][0][1])
            W += e["N"]
            R = e["R"] if R is None else min(R, e["R"])
        U = None
        if all(self.keys[k]["U"] is not None for k in ks):
            U = []
            for g in (0, 1):
                lin = sum(a[g] * self.keys[k]["I"][g] for k, a in ks.items())
                sq = sum(a[g] * a[g] * self.keys[k]["U"][g] for k, a in ks.items())
                cross = lin * lin - sum((a[g] * self.keys[k]["I"][g]) ** 2 for k, a in ks.items())
                U.append(c0[g] * c0[g] + 2 * c0[g] * lin + cross + sq)
        R = 0 if R is None else R
        return dict(I=I, C=C, U=U, R=R, N=W, ediff2=ed2, pooled=False, source=self.part, table=self.table,
                    keys=ks, kest={k: self.keys[k] for k in ks}, ktext={k: self.ktext[k] for k in ks},
                    runs=[dict(seed="%s" % self.part, R=R, W=W, I=list(I), C=[list(C[0]), list(C[1])], ediff2=ed2)])


def sources(ledger, part, names, minreps=2, zero=False, exact=False, cured=False):
    """{unit id: Reduced} for the units of part that the parts names (in priority order) reduce: the first part that
    holds a unit's form is its source, and that form must be complete (no fallback to a later part or to the
    registers); zero: the cores that vanish by symmetry taken as zero, exact: the cores with exact values taken from
    them, cured: the cores of the cured parts taken from them (Reduced)"""
    out = collections.OrderedDict()
    for name in names:
        r = Reduced(ledger, name, zero, exact, cured)
        for uid in r.units(part):
            if uid in out:
                continue
            if not r.complete(part, uid, minreps):
                raise IL.LedgerError("part %s: unit %d has a reduced form in %s whose cores are not all sampled "
                                     "(>= %d replicas)" % (part, uid, name, minreps))
            out[uid] = r
    return out


# ------------------------------------------------------------------------------------- pulls with estimated errors
def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def _ibeta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def t_tail(t, nu):
    """P(|T| > t) for Student's t with nu degrees of freedom (the normal for nu = inf)"""
    if nu == float("inf"):
        return math.erfc(t / math.sqrt(2.0))
    return _ibeta(nu / 2.0, 0.5, nu / (nu + t * t))


def satterthwaite(parts):
    """the effective degrees of freedom of a sum of variance estimates [(variance, dof)]"""
    s = sum(v for v, n in parts)
    d = sum(v * v / n for v, n in parts if n < float("inf"))
    return s * s / d if d > 0 else float("inf")


SMALL = 1e-6


def has_r(key):
    """a key with an R line: the gauge difference of its reduced form is compared only for values above SMALL (the
    quadrature of an R-held leaf, a difference of nearly equal terms, resolves a difference of the gauges to about
    3e-10, against 2e-11 for the sampled units with dd = gd)"""
    return any(e.endswith("R") for e in key.split("|")[2].split(",") if e)


def vanishes(key):
    """a key ('n|weights|lines|r2|sub|dots') whose integral vanishes by symmetry: its points fall, by their lines, into
    groups, and a group is tied to the other points by an odd number of dots x_hat_i . x_hat_j and by nothing else
    (no factor (x_i - x_j)^2).  The weights and self-loops are radial and the lines join points of one group, so that
    every factor but those dots is invariant under the reflection of that group alone through the centre, which
    changes the sign of the integrand"""
    f = key.split("|")
    n = int(f[0])
    grp = list(range(n))

    def find(a):
        while grp[a] != a:
            grp[a] = grp[grp[a]]
            a = grp[a]
        return a
    for e in f[2].split(","):
        if e:
            a, b = e.split("-", 1)
            grp[find(int(a))] = find(int("".join(c for c in b if c.isdigit())))
    g = [find(v) for v in range(n)]
    if len(set(g)) == 1:
        return False
    if any(g[int(a)] != g[int(b)] for a, b in (p.split("-") for p in f[3].split(",") if p)):
        return False
    dots = [tuple(int(x) for x in p.split(".")) for p in (f[5].split(",") if len(f) > 5 and f[5] else [])]
    return any(sum(1 for a, b in dots if (g[a] == c) != (g[b] == c)) % 2 for c in set(g))


def zero_estimate(e):
    """the estimate of a unit or core whose integral vanishes by symmetry (vanishes): value, covariance, square and
    gauge difference exactly zero, its replicas and samples those of its registers, its sampled value kept"""
    z = dict(e)
    z.update(I=[0.0, 0.0], C=[[0.0, 0.0], [0.0, 0.0]], U=[0.0, 0.0], ediff2=0.0, pooled=False, zero=True,
             sampled=dict(I=list(e["I"]), C=[list(e["C"][0]), list(e["C"][1])]))
    return z


def sp_left(key):
    """the points of a key ('n|weights|lines|r2|sub|dots') that series-parallel steps would leave, 1 when they leave
    none to sample: a point tied to at most one other point is integrated out, one tied to exactly two others is
    contracted into a composite line between them, until neither applies.  Two points are tied by a line, a factor
    (x_i - x_j)^2 or a dot x_hat_i . x_hat_j, several ties between the same two points counting as one; self-loops
    and weights are radial and do not tie; the G0 subtraction of all the lines, telescoped, gives products of kernels
    with the same ties.  A property of the graph: these steps are counted, not made"""
    f = key.split("|")
    n = int(f[0])
    adj = {v: set() for v in range(n)}
    pairs = [e.split("-", 1) for e in f[2].split(",") if e] + [p.split("-") for p in f[3].split(",") if p] + \
        [p.split(".") for p in (f[5].split(",") if len(f) > 5 and f[5] else [])]
    for a, b in pairs:
        a, b = int(a), int("".join(c for c in b if c.isdigit()))
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    changed = True
    while changed and len(adj) > 1:
        changed = False
        for v in sorted(adj):
            if v not in adj or len(adj) == 1 or len(adj[v]) > 2:
                continue
            s = adj.pop(v)
            for u in s:
                adj[u].discard(v)
            if len(s) == 2:
                a, b = s
                adj[a].add(b)
                adj[b].add(a)
            changed = True
    return len(adj)


def compare_stored(ledger, part):
    """a part of role comparison against the stored units of its targets, on the same table: per target and form
    (one-point integrals only, or with cores) and gauge, the pulls (new - old) / sqrt(e_new^2 + e_old^2): n, mean,
    chi^2 / n, counts beyond 3 and 4, and what errors estimated from the replicas make of them for unbiased
    estimates (per unit Student's t with the Satterthwaite degrees of freedom of the two errors: E[z^2] = nu / (nu -
    2), P(|z| > 3), P(|z| > 4)); the gauge difference with the accuracy of the one-point quadrature (the
    target's rel_leaf of the value) added to its error"""
    r = Reduced(ledger, part)
    orders = IL.load_orders(ledger)
    out = collections.OrderedDict()
    worst, small = [], collections.OrderedDict()
    for target in r.P["assembly"].get("targets", []):
        T = orders["parts"][target]
        rel = float(T.get("assembly", {}).get("rel_leaf", 4.2e-6))
        units = IL.read_units(ledger, target, T["files"])
        pos = {u[0]: k for k, u in enumerate(units)}
        stats = IL.Stats.read(ledger, target, T["files"], len(units))
        acc = collections.OrderedDict()
        for uid in r.units(target):
            if not r.complete(target, uid):
                continue
            regs = stats.regs(pos[uid])
            if not regs:
                continue
            old = IL.estimate(regs)
            new = r.estimate(target, uid)
            form = "core" if new["keys"] else "onept"
            po = [(x["C"][0][0] * (x["W"] / old["N"]) ** 2, x["R"] - 1) for x in old["runs"]] \
                if len(old["runs"]) > 1 else [(old["C"][0][0], old["R"] - 1)]
            pn = [(new["keys"][k][0] ** 2 * e["C"][0][0], e["R"] - 1) for k, e in new["kest"].items()]
            nu = satterthwaite(po + pn)
            for g, gn in enumerate(("dd", "gd")):
                s2 = old["C"][g][g] + new["C"][g][g]
                if s2 <= 0:
                    continue
                z = (new["I"][g] - old["I"][g]) / math.sqrt(s2)
                a = acc.setdefault((form, gn), [0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0])
                a[0] += 1
                a[1] += z
                a[2] += z * z
                a[3] += abs(z) > 3
                a[4] += abs(z) > 4
                a[5] += nu / (nu - 2) if nu > 2 else float("nan")
                a[6] += t_tail(3.0, nu)
                a[7] += t_tail(4.0, nu)
                if abs(z) > 4:
                    worst.append((target, uid, gn, z))
            dn, do = new["I"][0] - new["I"][1], old["I"][0] - old["I"][1]
            # the one-point quadrature is accurate to rel_leaf of the value (the leaf-table systematic of the
            # assembly): where the stored unit has dd = gd to its sampling error, the reduced form's difference is
            # its quadrature's
            s2 = new["ediff2"] + old["ediff2"] + (rel * new["I"][0]) ** 2
            if s2 > 0 and abs(new["I"][0]) < SMALL and has_r(units[pos[uid]][4]):
                small[target] = small.get(target, 0) + 1
            elif s2 > 0:
                z = (dn - do) / math.sqrt(s2)
                if abs(z) > 4:
                    worst.append((target, uid, "dd-gd", z))
                a = acc.setdefault((form, "dd-gd"), [0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0])
                a[0] += 1
                a[1] += z
                a[2] += z * z
                a[3] += abs(z) > 3
                a[4] += abs(z) > 4
                a[5] += nu / (nu - 2) if nu > 2 else float("nan")
                a[6] += t_tail(3.0, nu)
                a[7] += t_tail(4.0, nu)
        for (form, gn), a in acc.items():
            n = a[0]
            out["%s|%s|%s" % (target, form, gn)] = collections.OrderedDict([
                ("n", n), ("mean", a[1] / n), ("chi2_n", a[2] / n), ("beyond3", a[3]), ("beyond4", a[4]),
                ("expected_chi2_n", a[5] / n), ("expected_beyond3", a[6]), ("expected_beyond4", a[7])])
    return out, sorted(worst, key=lambda w: -abs(w[3])), small

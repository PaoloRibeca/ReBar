#!/usr/bin/env python3
# ledger_cured.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The cured parts of the instanton ledger (instanton/ledger/README.md, 'Cured parts'): the integrals with a sunset R
# whose weights have an infinite variance with the default surrogate of the R lines (d3prod --rsurr 0) are sampled
# again with a
# surrogate that keeps it finite (integrators/mpf, d3prod --rsurr 2), into parts of their own, of kind cured, one per
# source part (d3, d4 and the parts of kind w1 of the reduced units' cores).  When the source part's assembly names
# them (assembly.cured), a key listed "replace" in a cured part's input supersedes is taken from that part's
# registers alone, never pooled with the source part's own registers, which stay in the ledger for the comparison;
# a key listed "validate" has an exact value in the source part (ledger_exact.py), which it keeps, and its cured
# registers are only compared with it.  Here: the reading of the cured parts of a source part (every key a unit of
# the source part with the same key, the roles consistent with the exact values, at least two replicas), the
# estimates of a replaced and of a validated key, and the record of an assembly: the cured estimates of the
# validated keys against their exact values, and those of the replaced keys against their stored estimates.  Used
# by ledger-assemble.py, ledger_w1.py (the cores), higher/gauges3.py and the checks L19 and L31.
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
"""ledger_cured.py -- the cured parts of the instanton ledger (parts of kind cured)."""
import collections
import math
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instanton_ledger as IL  # noqa: E402
import ledger_exact as EX  # noqa: E402

ROLES = ("replace", "validate")


def read_supersedes(path, name):
    """the lines of a supersedes file for the cured part name: {id: (role, key, source part)}; a line is 'part:id role
    new_part key reason...', '#' lines are comments"""
    out = collections.OrderedDict()
    with IL.openf(path) as fh:
        for line in fh:
            p = line.split()
            if not p or p[0].startswith("#"):
                continue
            if len(p) < 4 or ":" not in p[0] or p[1] not in ROLES:
                raise IL.LedgerError("%s: not a line of a supersedes file: %s" % (path, line.strip()))
            if p[2] != name:
                continue
            src, i = p[0].split(":", 1)
            i = int(i)
            if i in out:
                raise IL.LedgerError("%s: key %d twice for %s" % (path, i, name))
            out[i] = (p[1], p[3], src)
    return out


class Cured:
    """the cured parts that a source part's assembly names (assembly.cured): replace {id: the cured estimate}, validate
    {id: the cured estimate}, part {id: the cured part}"""

    def __init__(self, ledger, part, P, units=None, minreps=2):
        orders = IL.load_orders(ledger)
        self.names = list(P.get("assembly", {}).get("cured", []))
        self.replace, self.validate, self.part = collections.OrderedDict(), collections.OrderedDict(), {}
        if not self.names:
            return
        if units is None:
            units = IL.read_units(ledger, part, P["files"])
        keys = {u[0]: u[4] for u in units}
        exact = EX.of_part(ledger, part, P, units)
        for name in self.names:
            Q = orders["parts"].get(name)
            if Q is None:
                raise IL.LedgerError("part %s: its cured part %s is not in the ledger" % (part, name))
            if Q["kind"] != "cured" or Q.get("assembly", {}).get("of") != part:
                raise IL.LedgerError("part %s: %s is not a cured part of it (kind %s, of %s)" % (
                    part, name, Q["kind"], Q.get("assembly", {}).get("of")))
            if Q["kernel"]["sha256"] != P["kernel"]["sha256"]:
                raise IL.LedgerError("part %s: its cured part %s was sampled on another kernel table (%s, not %s)" % (
                    part, name, Q["kernel"]["sha256"][:16], P["kernel"]["sha256"][:16]))
            rec = Q.get("inputs", {}).get("supersedes")
            if not rec:
                raise IL.LedgerError("part %s: no input supersedes" % name)
            roles = read_supersedes(os.path.join(IL.part_dir(ledger, name), rec["file"]), name)
            qunits = IL.read_units(ledger, name, Q["files"])
            stats = IL.Stats.read(ledger, name, Q["files"], len(qunits))
            if set(roles) != {u[0] for u in qunits}:
                raise IL.LedgerError("part %s: its supersedes lines are not its list (%d lines, %d units)" % (
                    name, len(roles), len(qunits)))
            cnt = collections.Counter()
            for pos, u in enumerate(qunits):
                i = u[0]
                role, key, src = roles[i]
                if src != part or i not in keys or keys[i] != u[4] or key != u[4]:
                    raise IL.LedgerError("part %s: key %d is not the unit %s:%d with the same key" % (name, i, part, i))
                if i in self.part:
                    raise IL.LedgerError("part %s: key %d in two cured parts (%s, %s)" % (part, i, self.part[i], name))
                if (role == "validate") != (i in exact):
                    raise IL.LedgerError("part %s: key %d listed %s, %s exact value in %s" % (
                        name, i, role, "with an" if i in exact else "without an", part))
                regs = stats.regs(pos)
                e = IL.estimate(regs) if regs else None
                if e is None or e["R"] < minreps:
                    raise IL.LedgerError("part %s: key %d has %d complete replicas, fewer than %d" % (
                        name, i, e["R"] if e else 0, minreps))
                e["cured_part"] = name
                (self.replace if role == "replace" else self.validate)[i] = e
                self.part[i] = name
                cnt[role] += 1
            want = Q.get("assembly", {})
            for role in ROLES:
                if role in want and want[role] != cnt[role]:
                    raise IL.LedgerError("part %s: %d keys listed %s, its assembly records %d" % (
                        name, cnt[role], role, want[role]))

    def __bool__(self):
        return bool(self.names)

    def refuse(self, part, what, ids):
        """refuse replaced keys that also have another source (what: the reason, ids: the keys concerned)"""
        bad = sorted(i for i in self.replace if i in ids)
        if bad:
            raise IL.LedgerError("part %s: keys listed replace in a cured part %s, e.g. %s" % (part, what, bad[:5]))


def replaced(stored, c):
    """the estimate of a key taken from its cured registers c (instanton_ledger.estimate of the cured part): the cured
    estimate, flagged cured, with the key's estimate from its own registers kept ('stored', None without them) and
    nothing of it used"""
    z = dict(c)
    z["cured"] = True
    z["stored"] = None if stored is None else dict(I=list(stored["I"]), C=[list(stored["C"][0]), list(stored["C"][1])],
                                                   ediff2=stored["ediff2"], R=stored["R"], N=stored["N"])
    return z


def validated(e, c):
    """the estimate of a key that keeps its exact value e (ledger_exact.estimate) with its cured registers c only for
    the comparison ('cured_sample')"""
    z = dict(e)
    z["cured_sample"] = dict(I=list(c["I"]), C=[list(c["C"][0]), list(c["C"][1])], ediff2=c["ediff2"], R=c["R"],
                             N=c["N"], part=c["cured_part"])
    return z


def _items(est, part):
    """the units and the cores (of the reduced units, once each) of an assembly's estimates {id: estimate}: [(label
    'part:id', estimate)]"""
    units = [("%s:%d" % (part, i), e) for i, e in est.items()]
    cores = collections.OrderedDict()
    for e in est.values():
        for k, x in e.get("kest", {}).items():
            cores["%s:%d" % (e["source"], k)] = x
    return units, list(cores.items())


def _stats(z, sign):
    """n, chi^2, chi^2 / n, largest |z|, the mean pull signed (sign: +1 or -1 per pull), the robust scale (1.4826 x the
    median |z|) and the pulls beyond 3"""
    n = len(z)
    a = sorted(abs(t) for t in z)
    med = (a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])) if n else 0.0
    return collections.OrderedDict([
        ("n", n), ("chi2", sum(t * t for t in z)), ("chi2_n", sum(t * t for t in z) / n if n else 0.0),
        ("max_z", a[-1] if n else 0.0), ("mean_signed", sum(t * s for t, s in zip(z, sign)) / n if n else 0.0),
        ("robust_scale", 1.4826 * med), ("beyond3", sum(1 for t in a if t > 3))])


def _median(x):
    x = sorted(x)
    n = len(x)
    return (x[n // 2] if n % 2 else 0.5 * (x[n // 2 - 1] + x[n // 2])) if n else 0.0


def pull(c, x, g):
    """the pull of the cured estimate c of a validated key against its exact value x (an estimate of
    ledger_exact.estimate), gauge g: (I_cured - I_exact) / sqrt(C_cured + err_exact^2), None without an error"""
    v = c["C"][g][g] + x["exact_err"][g] ** 2
    return (c["I"][g] - x["I"][g]) / math.sqrt(v) if v > 0 else None


def record(est, part):
    """the record of the cured keys of an assembly of part (est: its estimates {id: estimate}, the cores of the
    reduced units through their 'kest'): their numbers and labels ('part:id'); per gauge the cured estimates of the
    validated keys against their exact values (pull, signed by the exact value: negative when the cured estimate is
    smaller in magnitude; the median relative deviation and relative error), their gauge difference, and every
    validated key's two pulls (by label: a key that two assemblies share is the same key); and the cured estimates of
    the replaced keys against their stored ones (pull (I_cured - I_stored) / sqrt(C_cured + C_stored), signed by the
    cured value: positive when the cured estimate is larger in magnitude)"""
    units, cores = _items(est, part)
    items = units + cores
    rec = collections.OrderedDict()
    rec["replaced"] = dict(units=sum(1 for k, e in units if e.get("cured")),
                           cores=sum(1 for k, e in cores if e.get("cured")))
    rec["validated"] = dict(units=sum(1 for k, e in units if e.get("cured_sample")),
                            cores=sum(1 for k, e in cores if e.get("cured_sample")))
    rec["keys"] = dict(replaced=[k for k, e in items if e.get("cured")],
                       validated=[k for k, e in items if e.get("cured_sample")])
    allk = [e for k, e in items if e.get("cured") or e.get("cured_sample")]
    rec["replicas_min"] = min([e["R"] if e.get("cured") else e["cured_sample"]["R"] for e in allk] or [0])
    val = [(k, e) for k, e in items if e.get("cured_sample")]
    rep = [e for k, e in items if e.get("cured") and e.get("stored")]
    for g, gn in enumerate(("dd", "gd")):
        z, s, rd, re_ = [], [], [], []
        for k, e in val:
            c = e["cured_sample"]
            t = pull(c, e, g)
            if t is not None:
                z.append(t)
                s.append(1.0 if e["I"][g] >= 0 else -1.0)
            if e["I"][g] != 0:
                rd.append(abs(c["I"][g] - e["I"][g]) / abs(e["I"][g]))
                re_.append(math.sqrt(max(c["C"][g][g], 0.0)) / abs(e["I"][g]))
        r = _stats(z, s)
        r["rel_dev_median"], r["rel_err_median"] = _median(rd), _median(re_)
        rec.setdefault("validation", collections.OrderedDict())[gn] = r
        z, s = [], []
        for e in rep:
            v = e["C"][g][g] + e["stored"]["C"][g][g]
            if v > 0:
                z.append((e["I"][g] - e["stored"]["I"][g]) / math.sqrt(v))
                s.append(1.0 if e["I"][g] >= 0 else -1.0)
        rec.setdefault("against_stored", collections.OrderedDict())[gn] = _stats(z, s)
    zd = []
    for k, e in val:
        c = e["cured_sample"]
        v = c["ediff2"] + e["exact_err"][0] ** 2 + e["exact_err"][1] ** 2
        if v > 0:
            zd.append(((c["I"][0] - c["I"][1]) - (e["I"][0] - e["I"][1])) / math.sqrt(v))
    rec["validation"]["diff"] = _stats(zd, [1.0] * len(zd))
    rec["validation"]["pulls"] = collections.OrderedDict(
        (k, [pull(e["cured_sample"], e, 0), pull(e["cured_sample"], e, 1)]) for k, e in val)
    rec["validation"]["values"] = collections.OrderedDict(
        (k, [e["I"][0], e["I"][1], e["cured_sample"]["I"][0], e["cured_sample"]["I"][1],
             math.sqrt(max(e["cured_sample"]["C"][0][0], 0.0)), math.sqrt(max(e["cured_sample"]["C"][1][1], 0.0))])
        for k, e in val)
    return rec


def note(est, names, part):
    """the line of the notes on the cured keys of an assembly of part and its record"""
    rec = record(est, part)
    v, s = rec["validation"], rec["against_stored"]
    line = ("cured parts (assembly.cured %s): %d units and %d cores taken from their cured registers alone, their own "
            "registers not used; %d units and %d cores keep their exact values, their cured registers against them: "
            "%s; the replaced keys' cured estimates against their stored ones: %s" % (
                ", ".join(names), rec["replaced"]["units"], rec["replaced"]["cores"], rec["validated"]["units"],
                rec["validated"]["cores"], "; ".join("%s n %d, chi^2/n %.3f, largest |z| %.2f, mean signed z %+.3f" % (
                    gn, v[gn]["n"], v[gn]["chi2_n"], v[gn]["max_z"], v[gn]["mean_signed"]) for gn in ("dd", "gd")),
                "; ".join("%s n %d, chi^2/n %.3f, robust scale %.2f, mean signed z %+.3f" % (
                    gn, s[gn]["n"], s[gn]["chi2_n"], s[gn]["robust_scale"], s[gn]["mean_signed"])
                    for gn in ("dd", "gd"))))
    return line, rec

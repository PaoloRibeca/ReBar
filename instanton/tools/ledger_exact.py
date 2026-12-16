#!/usr/bin/env python3
# ledger_exact.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The exact values of the instanton ledger (instanton/ledger/README.md, 'Exact values'): a part of kind d3, d4 or w1
# may hold, as its input 'exact', the values of some of its units (or cores) computed deterministically by the
# integrator in partial waves (integrators/waves: the triangles with a sunset), with their provenance and the error of
# each value; when the part's assembly says so (assembly.exact), such a unit is taken from its exact value and never
# from its registers, which stay in the ledger as the comparison.  Here: the reading of the file (every id a unit of
# the part with the same key, enforced), the estimate of an exact unit (value exact, covariance, gauge difference and
# the error of its square zero, the error of the value kept apart as a systematic, the sampled estimate kept for the
# comparison), and the pulls of the sampled estimates against the exact values.  Used by ledger-assemble.py,
# ledger_w1.py (the cores of the reduced units), higher/gauges3.py and the checks L19 and L30.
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
"""ledger_exact.py -- the exact values of the instanton ledger."""
import collections
import math
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instanton_ledger as IL  # noqa: E402


def read(path):
    """the exact values of a file (integrators/waves/tools/waves-exact.py): {id: {key, I: [dd, gd], err: [dd, gd],
    A: [dd, gd], B: [dd, gd]}} and its header lines (the provenance)"""
    vals, head = collections.OrderedDict(), []
    with IL.openf(path) as fh:
        for line in fh:
            if line.startswith("#"):
                head.append(line.rstrip("\n"))
                continue
            p = line.split()
            if not p:
                continue
            if len(p) != 10:
                raise IL.LedgerError("%s: a line of %d fields, not 10: %s" % (path, len(p), line.strip()))
            i = int(p[0])
            if i in vals:
                raise IL.LedgerError("%s: unit %d twice" % (path, i))
            x = [float(v) for v in p[2:]]
            vals[i] = dict(key=p[1], I=x[0:2], err=x[2:4], A=x[4:6], B=x[6:8])
    return vals, head


def of_part(ledger, part, P, units=None):
    """the exact values that the assembly of a part uses: {} unless assembly.exact, else those of its input 'exact',
    every id a unit of the part with the same key (units: the part's [id, cls, budget, cmax, key, ...] rows)"""
    if not P.get("assembly", {}).get("exact"):
        return {}
    rec = P.get("inputs", {}).get("exact")
    if not rec:
        raise IL.LedgerError("part %s: assembly.exact without an input 'exact'" % part)
    vals, _ = read(os.path.join(IL.part_dir(ledger, part), rec["file"]))
    if units is None:
        units = IL.read_units(ledger, part, P["files"])
    keys = {u[0]: u[4] for u in units}
    for i, x in vals.items():
        if i not in keys:
            raise IL.LedgerError("part %s: exact value of %d, which is not a unit of the part" % (part, i))
        if keys[i] != x["key"]:
            raise IL.LedgerError("part %s: exact value of %d for the key %s, the unit's is %s" % (part, i, x["key"],
                                                                                                 keys[i]))
    return vals


def estimate(e, x):
    """the estimate of a unit or core taken from its exact value x (of_part): value exact, covariance, gauge
    difference and the error of the square zero, the square the value's, the error of the value apart ('exact_err'),
    the replicas and samples those of its registers, its sampled estimate kept ('sampled') for the comparison and
    nothing of it used"""
    z = dict(e)
    z.update(I=list(x["I"]), C=[[0.0, 0.0], [0.0, 0.0]], U=[x["I"][0] ** 2, x["I"][1] ** 2], ediff2=0.0,
             pooled=False, exact=True, exact_err=list(x["err"]),
             sampled=dict(I=list(e["I"]), C=[list(e["C"][0]), list(e["C"][1])], ediff2=e["ediff2"]))
    return z


def pulls(est):
    """the sampled estimates of the exact units of an assembly (est: {id: estimate}) against their exact values: per
    gauge n, chi^2 / n, largest |pull|, the mean pull signed by the value (negative: |sampled| below |exact|), and for
    the gauge difference the same; the exact values' own errors against the sampled ones (largest ratio)"""
    items = [e for e in est.values() if e.get("exact")]
    cores = collections.OrderedDict()
    for e in est.values():
        for k, x in e.get("kest", {}).items():
            if x.get("exact"):
                cores[(e["source"], k)] = x
    rec = collections.OrderedDict(units=len(items), cores=len(cores))
    items += list(cores.values())
    for g, gn in enumerate(("dd", "gd")):
        z, zs = [], []
        for e in items:
            s = e["sampled"]
            if s["C"][g][g] > 0:
                t = (s["I"][g] - e["I"][g]) / math.sqrt(s["C"][g][g])
                z.append(t)
                zs.append(t if e["I"][g] >= 0 else -t)
        rec[gn] = dict(n=len(z), chi2_n=sum(t * t for t in z) / len(z) if z else 0.0,
                       max_z=max([abs(t) for t in z] or [0.0]), mean_signed=sum(zs) / len(zs) if zs else 0.0)
    zd = []
    for e in items:
        s = e["sampled"]
        if s["ediff2"] > 0:
            zd.append(((s["I"][0] - s["I"][1]) - (e["I"][0] - e["I"][1])) / math.sqrt(s["ediff2"]))
    rec["diff"] = dict(n=len(zd), chi2_n=sum(t * t for t in zd) / len(zd) if zd else 0.0,
                       max_z=max([abs(t) for t in zd] or [0.0]))
    ratio = [e["exact_err"][g] / math.sqrt(e["sampled"]["C"][g][g]) for e in items for g in (0, 1)
             if e["sampled"]["C"][g][g] > 0]
    rec["err_ratio_max"] = max(ratio or [0.0])
    return rec


def note(est):
    """the line of the notes on the exact units of an assembly and its record (pulls)"""
    rec = pulls(est)
    line = ("exact values (assembly.exact): %d units and %d cores taken from their exact values, their registers "
            "not used; their sampled estimates against them: %s; gauge difference n %d, chi^2/n %.3f; the exact "
            "values' errors at most %.1e of the sampled ones" % (
                rec["units"], rec["cores"], "; ".join("%s n %d, chi^2/n %.3f, largest |z| %.2f, mean signed z %+.3f" % (
                    gn, rec[gn]["n"], rec[gn]["chi2_n"], rec[gn]["max_z"], rec[gn]["mean_signed"])
                    for gn in ("dd", "gd")), rec["diff"]["n"], rec["diff"]["chi2_n"], rec["err_ratio_max"]))
    return line, rec

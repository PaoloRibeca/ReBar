#!/usr/bin/env python3
# waves-jobs.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The job files of the integrator in partial waves from the instanton ledger.
#   waves-jobs.py sunset OUT.jobs [--ledger DIR]
# the triangles with a sunset of the parts d3, d4, w1 and w1s (units of d3 and d4, cores of the reductions) whose tables
# the integrator computes: their tables (T lines, children first, each part's tables in its own range of ids) and one D
# line 'D tag weight selfloops line sub' per unit, or per term of a combined table of a reduction's recipe (tag
# part:id:k); the others are listed in the file's header with the reason (for rebar-integrate.waves-sunset; the values
# are combined by waves-exact.py, which expands the same terms).
#   waves-jobs.py rings OUT.jobs [--ledger DIR] [--max N] [--seed S]
# the plain triangles of three single lines (L, L_T; no dots, (x - y)^2, self-loops or subtraction) of d3 and d4 whose
# tables are leaves of one line: one spelling of each integral, every one without tables and at random per stratum of
# lines and tables (one, two or more) the others, N in all at most (default 300, seed 119): R lines for
# rebar-integrate.waves-ring, the validation of the sampler on integrals that both compute reliably (check L30).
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
"""waves-jobs.py -- the job files of the integrator in partial waves from the instanton ledger."""
import collections
import os
import random
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import waveslib as WL  # noqa: E402

IL = WL.IL


def sunset_jobs(ledger, out):
    found = WL.sunset_units(ledger)
    tabs, dl, skipped, counts = collections.OrderedDict(), [], [], []
    for part, (plan, rows) in found.items():
        need = []
        n = 0
        for uid, key, terms, why, t in rows:
            if terms is None:
                skipped.append("# not computable: %s:%d %s: %s" % (part, uid, key, why))
                continue
            n += 1
            for k, (c, w) in enumerate(terms):
                tag = "%s:%d" % (part, uid) if len(terms) == 1 and c == 1.0 else "%s:%d:%d" % (part, uid, k)
                dl.append("D %s %s %s %s %d" % (tag, w, t[1], t[2], t[3]))
                need += [x - plan.offset for x in WL.tables_in(w)]
        plan.closure(sorted(set(need)), tabs)
        counts.append("%s %d of %d" % (part, n, len(rows)))
    with open(out, "w") as fo:
        fo.write("# waves-jobs.py sunset: the triangles with a sunset that are computed (%s), %d D lines, %d tables\n"
                 % (", ".join(counts), len(dl), len(tabs)))
        for s in skipped:
            fo.write(s + "\n")
        for k, plan in tabs.items():
            fo.write(plan.tline(k - plan.offset) + "\n")
        for s in dl:
            fo.write(s + "\n")
    print("waves-jobs.py sunset: %s; %d D lines, %d tables, %d not computable" % (
        ", ".join(counts), len(dl), len(tabs), len(skipped)))


def ring_jobs(ledger, out, nmax, seed):
    orders = IL.load_orders(ledger)
    cache = {}
    plan = WL.plan_of(ledger, "d4", orders["parts"]["d4"], cache)
    cand, seen = [], set()
    for part in ("d3", "d4"):
        P = orders["parts"][part]
        units = IL.read_units(ledger, part, P["files"])
        stats = IL.Stats.read(ledger, part, P["files"], len(units))
        for pos, u in enumerate(units):
            t = WL.triangle(u[4])
            if t is None or not stats.regs(pos):
                continue
            w, ks = t
            tabs = [x for wp in w for x in WL.tables_in(wp)]
            if not all(plan.simple(x, bubbles=False) for x in tabs):
                continue
            # the same integral under two spellings: one of them (the first)
            spell = (tuple("*".join(sorted(x.replace("Phi2", "Phi*Phi").replace("Phi3", "Phi*Phi*Phi").split("*")))
                           for x in w), tuple(ks))
            if spell in seen:
                continue
            seen.add(spell)
            cand.append((part, u[0], w, ks, tabs))
    strata = collections.defaultdict(list)
    for c in cand:
        strata[("".join(c[3]), min(len(c[4]), 2))].append(c)
    rng = random.Random(seed)
    chosen = [c for c in cand if not c[4]]
    rest = [s for s in sorted(strata) if s[1] > 0]
    per = max(1, (nmax - len(chosen)) // max(1, len(rest)))
    for s in rest:
        lst = strata[s]
        rng.shuffle(lst)
        chosen += lst[:per]
    need = collections.OrderedDict()
    plan.closure(sorted(set(x for c in chosen for x in c[4])), need)
    with open(out, "w") as fo:
        fo.write("# waves-jobs.py rings: %d triangles of single lines (%d candidates, %d strata, seed %d), %d tables\n"
                 % (len(chosen), len(cand), len(strata), seed, len(need)))
        for k in need:
            fo.write(plan.tline(k) + "\n")
        for part, uid, w, ks, tabs in chosen:
            fo.write("R %s:%d 3 %s %s\n" % (part, uid, " ".join(w), " ".join(ks)))
    print("waves-jobs.py rings: %d triangles (%d candidates, %d without tables), %d tables" % (
        len(chosen), len(cand), sum(1 for c in cand if not c[4]), len(need)))


def main(argv):
    if len(argv) < 2 or argv[0] not in ("sunset", "rings"):
        raise SystemExit("usage: waves-jobs.py sunset OUT.jobs [--ledger DIR]\n"
                         "       waves-jobs.py rings OUT.jobs [--ledger DIR] [--max N] [--seed S]")
    mode, out = argv[0], argv[1]
    o = dict(ledger=IL.LEDGER, max="300", seed="119")
    k = 2
    while k < len(argv):
        name = argv[k].lstrip("-")
        if name not in o or k + 1 >= len(argv):
            raise SystemExit("waves-jobs.py: unknown option %s" % argv[k])
        o[name] = argv[k + 1]
        k += 2
    if mode == "sunset":
        sunset_jobs(o["ledger"], out)
    else:
        ring_jobs(o["ledger"], out, int(o["max"]), int(o["seed"]))


if __name__ == "__main__":
    main(sys.argv[1:])

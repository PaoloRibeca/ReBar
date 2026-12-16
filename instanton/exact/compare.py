#!/usr/bin/env python3
# compare.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Comparisons of the outputs of instanton/exact with the stored ones in instanton/data, for `make quick`, `make
# data` and the checks L1-L3: the exact series (a prefix of the stored ones, string for string), the ground-state
# energy of lpt (exactly, or to the 420 digits of a stored file), the d = 1 integrals, and the installation of
# recomputed data files.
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
"""compare.py -- outputs of instanton/exact against the stored data.

usage:
  compare.py series NEW.json STORED.json[.xz]     every coefficient of NEW (K orders) equals the stored one, string
                                                  for string (the stored file may have more orders)
  compare.py lpt LPT.txt REF                      E0 of lpt against REF: a .exact.txt (exact rationals, the common
                                                  orders) or a .json[.xz] (420 significant digits)
  compare.py integrals NEW.json STORED.json [--tol T]
                                                  the d = 1 integrals: equal strings (and logs), or within the
                                                  relative tolerance T (the quick mode)
  compare.py install BUILD DATA                   copies every recomputed file of BUILD to DATA if its content
                                                  differs, listing the differences
Exit status 0 if equal (or installed), 1 if not."""
import decimal
import filecmp
import json
import lzma
import os
import shutil
import subprocess
import sys
from decimal import Decimal as D
from fractions import Fraction as F

DATA_FILES = ["exact-d0-K100.json", "exact-d1.json", "integrals-d1.json"] + \
    ["exact-d1-N%d-K250.json.xz" % n for n in (0, 1, 2, 3, 4)]


def build(targets):
    """make -C instanton/exact TARGETS (FLINT_PREFIX from the environment); (ok, the tail of the log)"""
    here = os.path.dirname(os.path.abspath(__file__))
    p = subprocess.run(["make", "-C", here] + list(targets), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True)
    return p.returncode == 0, "\n".join(p.stdout.splitlines()[-6:])


def load_json(path):
    if path.endswith(".xz"):
        with lzma.open(path, "rt") as fh:
            return json.load(fh)
    with open(path) as fh:
        return json.load(fh)


def read_exact(path):
    """{name: {k: Fraction}} from 'name k p/q' lines"""
    out = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            name, k, v = line.split()
            out.setdefault(name, {})[int(k)] = F(v)
    return out


def series(new, stored):
    a, b = load_json(new), load_json(stored)
    bad, count = [], 0
    if a["N"] != b["N"]:
        bad.append("N = %s, stored %s" % (a["N"], b["N"]))
    for name, coeffs in a.items():
        if name in ("N", "K"):
            continue
        ref = b.get(name)
        if ref is None:
            bad.append("%s: not stored" % name)
            continue
        for k, v in enumerate(coeffs):
            count += 1
            if k >= len(ref) or ref[k] != v:
                bad.append("%s[%d]" % (name, k))
    print("%s: %d coefficients of N = %s (K = %s) %s %s" % (os.path.basename(new), count, a["N"], a["K"],
          "equal to those of" if not bad else "DIFFER (%s) from" % ", ".join(bad[:8]), stored))
    return not bad


def lpt(path, ref):
    mine = read_exact(path)["E0"]
    if ref.endswith(".exact.txt"):
        other = read_exact(ref)["E0"]
        ks = sorted(set(mine) & set(other))
        bad = [k for k in ks if mine[k] != other[k]]
        how = "exactly"
    else:
        other = load_json(ref)["E0"]
        ks = [k for k in sorted(mine) if k < len(other)]
        decimal.getcontext().prec = 450
        bad = []
        for k in ks:
            x = D(mine[k].numerator) / mine[k].denominator
            if abs(x - D(other[k])) > D(10) ** -418 * abs(x):
                bad.append(k)
        how = "to 418 digits"
    print("%s: E0 orders %d..%d %s %s %s" % (os.path.basename(path), ks[0], ks[-1], "equal" if not bad else
          "DIFFER (orders %s) from" % bad[:8], how, ref))
    return not bad


def integrals(new, stored, tol=None):
    a, b = load_json(new)["gauges"], load_json(stored)["gauges"]
    bad, worst = [], 0.0
    for g, ref in b.items():
        mine = a.get(g)
        if mine is None or list(mine["values"]) != list(ref["values"]):
            bad.append("%s: other keys" % g)
            continue
        for k, v in ref["values"].items():
            if tol is None:
                if mine["values"][k] != v:
                    bad.append("%s %s" % (g, k))
            else:
                x, y = D(mine["values"][k]), D(v)
                r = abs(x - y) / max(abs(y), D(1))
                worst = max(worst, float(r))
                if r > tol:
                    bad.append("%s %s (%.1e)" % (g, k, r))
        if tol is None and mine["log"] != ref["log"]:
            bad.append("%s: other log" % g)
    print("%s: the integrals of %d gauges %s %s %s" % (os.path.basename(new), len(b), "equal" if not bad else
          "DIFFER (%s) from" % ", ".join(bad[:8]), "exactly" if tol is None else
          "to %.0e (largest difference %.1e)" % (tol, worst), stored))
    return not bad


def _content(path):
    """the content of a data file, its _comment aside"""
    if path.endswith(".xz"):
        with lzma.open(path, "rb") as fh:
            return fh.read()
    d = load_json(path)
    d.pop("_comment", None)
    return d


def install(build, data):
    ok = True
    for name in DATA_FILES:
        new, old = os.path.join(build, name), os.path.join(data, name)
        if not os.path.exists(new):
            print("install: %s was not recomputed" % name)
            ok = False
            continue
        same = os.path.exists(old) and _content(new) == _content(old)
        if os.path.exists(old) and (filecmp.cmp(new, old, shallow=False) or (same and name.endswith(".xz"))):
            print("install: %s unchanged" % name)
            continue
        if same:
            print("install: %s: the same content, a new comment: refreshed" % name)
        else:
            print("install: %s DIFFERS from the stored file: replaced (compare with git diff)" % name)
        shutil.copyfile(new, old)
    return ok


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    mode, a, b = argv[:3]
    if mode == "series":
        ok = series(a, b)
    elif mode == "lpt":
        ok = lpt(a, b)
    elif mode == "integrals":
        ok = integrals(a, b, float(argv[argv.index("--tol") + 1]) if "--tol" in argv else None)
    elif mode == "install":
        ok = install(a, b)
    else:
        sys.exit(__doc__)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

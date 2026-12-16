#!/usr/bin/env python3
# leafcheck.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The leaf tables a job's list uses: every T<k> of its keys must be a table of the leaf file (RBLEAF3) with finite
# values that are not all zero (a table never built, or damaged, would otherwise go unnoticed: the keys do not
# depend on the table values).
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
"""leafcheck.py LEAF.bin LIST   (python3 >= 3.6; exit 0: every table used is there, finite and not all zero)"""
import array
import math
import re
import struct
import sys

sys.dont_write_bytecode = True


def main(argv):
    if len(argv) != 2:
        sys.stderr.write(__doc__ + "\n")
        return 1
    used = set()
    nk = 0
    for line in open(argv[1]):
        if line.startswith("#") or not line.strip():
            continue
        nk += 1
        key = line.split()[4]
        for x in re.findall(r"(?<![A-Za-z0-9])T([0-9]+)(?![0-9])", key.split("|")[1]):
            used.add(int(x))
    with open(argv[0], "rb") as fh:
        hd = fh.read(40)
        if hd[:8] != b"RBLEAF3\n":
            print("FATAL: leafcheck: %s is not an RBLEAF3 file" % argv[0])
            return 1
        n, nt, im, blk = struct.unpack("<iiii", hd[8:24])
        m = n + 1 if im > 0 else n
        bad = []
        for k in sorted(used):
            if k >= nt:
                bad.append((k, "beyond the %d tables" % nt))
                continue
            fh.seek(40 + 4 * nt + 8 * 2 * k * m)
            v = array.array("d")
            v.frombytes(fh.read(8 * 2 * m))
            if len(v) != 2 * m:
                bad.append((k, "truncated"))
            elif not all(math.isfinite(x) for x in v):
                bad.append((k, "not finite"))
            elif not any(x != 0.0 for x in v):
                bad.append((k, "all zero"))
    if bad:
        print("FATAL: leafcheck: %d of the %d tables used by %s are bad, e.g. %s" % (
            len(bad), len(used), argv[1], "; ".join("T%d %s" % b for b in bad[:5])))
        return 1
    print("leafcheck: the %d leaf tables used by the %d integrals of %s are present, finite and not zero" % (
        len(used), nk, argv[1]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

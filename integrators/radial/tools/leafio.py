#!/usr/bin/env python3
# leafio.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Readers of the leaf-table files of the sampler of the multi-point factors: leaf.h's whole-plan file (RBLEAF3, read by
# rebar-integrate.mpf-cpu and -gpu --leaf, d3prod in the packages)
# and leafbuild's part files (RBLEAFP1, one shard of a sharded build), and leaf.h's interpolation (lf_eval).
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
"""leafio.py -- load(FILE) -> dict(kind, n, ntab, im, blk, h, c, m, q, tag, ids, kappa, v: {id: array('d') of 2 m
values, gauge dd then gd}); lf_eval(T, k, r) -> (F_dd, F_gd) as leaf.h's."""
import array
import math
import struct


def load(fn):
    with open(fn, "rb") as fh:
        b = fh.read()
    if b[:8] == b"RBLEAF3\n":
        n, nt, im, blk = struct.unpack("<iiii", b[8:24])
        h, c = struct.unpack("<dd", b[24:40])
        k = array.array("i")
        k.frombytes(b[40:40 + 4 * nt])
        o = 40 + 4 * nt
        q, tag, ids, kap = None, None, list(range(nt)), list(k)
    elif b[:8] == b"RBLEAFP1":
        n, nt, im, blk, q, nk = struct.unpack("<iiiiii", b[8:32])
        h, c = struct.unpack("<dd", b[32:48])
        tag = b[48:112].split(b"\0")[0].decode()
        a = array.array("i")
        a.frombytes(b[112:112 + 8 * nk])
        ids, kap = list(a[:nk]), list(a[nk:])
        o = 112 + 8 * nk
    else:
        raise ValueError("%s: not a leaf-table file" % fn)
    m = n + 1 if im > 0 else n
    v = array.array("d")
    v.frombytes(b[o:])
    if len(v) != 2 * m * len(ids):
        raise ValueError("%s: %d values, not %d" % (fn, len(v), 2 * m * len(ids)))
    vals = {k: v[2 * m * i:2 * m * (i + 1)] for i, k in enumerate(ids)}
    return dict(kind=b[:7].decode(), n=n, ntab=nt, im=im, blk=blk, h=h, c=c, m=m, q=q, tag=tag, ids=ids,
                kappa=dict(zip(ids, kap)), v=vals)


def lf_eval(T, k, r):
    """leaf.h's lf_eval: (F_dd, F_gd) of table k at r"""
    n, im, blk, h, c = T["n"], T["im"], T["blk"], T["h"], T["c"]
    m = T["m"]
    s = (c * (math.sqrt(1 + 2 * r / c) - 1) if c > 0 else r) / h
    o, nn = 0, n
    if im > 0:
        if s < im:
            nn = im + 1
        else:
            s -= im
            o = im + 1
            nn = n - im
    if s > nn - 1:
        s = nn - 1
    i = int(s)
    if blk == 3:
        i = 3 * (i // 3) + 1
    i = 1 if i < 1 else (nn - 3 if i > nn - 3 else i)
    t = s - i
    w = (-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2, -(t + 1) * t * (t - 2) / 2,
         (t + 1) * t * (t - 1) / 6)
    v = T["v"][k]
    a = o + i - 1
    fd = sum(w[j] * v[a + j] for j in range(4))
    fg = sum(w[j] * v[m + a + j] for j in range(4))
    return fd, fg

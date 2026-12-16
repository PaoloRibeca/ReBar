#!/usr/bin/env python3
# lfcombine.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Combinations of leaf tables, and their one-point integrals (the reduced units of the instanton ledger,
# instanton/tools/w1-reduce.py).  A leaf file (leaf.h's
# RBLEAF3 format, written by leafbuild --out) holds per table k and gauge g the values F_g(r_i) = f_g(r_i) e^(kappa_k
# r_i) at the nodes r_i = r_of(i h) of two segments (split at the kernel table's edge).  A recipe line
#   NAME = c1 [r^p] T<a> T<b> ... + c2 ...           ('#' comments; T<k> a table of the file or a NAME defined above)
# defines a new table, node by node in both gauges, f_new = sum c r^p prod f (kappa 0: F = f); the new tables are
# appended to the file in the order of the recipe, so that T<ntab>, T<ntab + 1>, ... name them in the keys.  The
# products are formed at the nodes and interpolated as the file's tables are (leaf.h: cubics on blocks of 3 steps,
# never across a node of the kernel table), which differs from the interpolated product by O(h^4).
#   lfcombine.py combine IN.bin RECIPE OUT.bin       (prints the new tables' ids)
#   lfcombine.py onept FILE.bin K [K ...]           (the one-point integrals 4 pi int_0^rend r^2 f_g(r) dr of tables
#                                                   K, both gauges: exact for the interpolant, Gauss on every block)
#   lfcombine.py at FILE.bin K R [R ...]            (f_dd, f_gd of table K at the radii R, leaf.h's lf_eval)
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
import math
import re
import struct
import sys

MAGIC = b"RBLEAF3\n"


class Leaf:
    def __init__(self, path):
        with open(path, "rb") as fh:
            b = fh.read()
        if b[:8] != MAGIC:
            sys.exit("lfcombine: %s is not a RBLEAF3 file" % path)
        self.n, self.ntab, self.im, self.blk = struct.unpack_from("<4i", b, 8)
        self.h, self.c = struct.unpack_from("<2d", b, 24)
        o = 40
        self.kappa = list(struct.unpack_from("<%di" % self.ntab, b, o))
        o += 4 * self.ntab
        self.m = self.n + 1 if self.im > 0 else self.n
        nv = 2 * self.ntab * self.m
        self.v = list(struct.unpack_from("<%dd" % nv, b, o))
        if o + 8 * nv != len(b):
            sys.exit("lfcombine: %s: %d bytes, expected %d" % (path, len(b), o + 8 * nv))

    def r_of(self, s):
        return s + s * s / (2 * self.c) if self.c > 0 else s

    def radii(self):
        """the radius of each of the m stored values (the split node twice)"""
        if self.im > 0:
            return [self.r_of(j * self.h) for j in range(self.im + 1)] + \
                [self.r_of((self.im + i) * self.h) for i in range(self.n - self.im)]
        return [self.r_of(j * self.h) for j in range(self.n)]

    def table(self, k, g):
        """f_g at the stored values (kappa removed)"""
        o = (2 * k + g) * self.m
        rs = self.radii()
        return [self.v[o + j] * math.exp(-self.kappa[k] * rs[j]) for j in range(self.m)]

    def append(self, fd, fg):
        self.v.extend(fd)
        self.v.extend(fg)
        self.kappa.append(0)
        self.ntab += 1
        return self.ntab - 1

    def write(self, path):
        with open(path, "wb") as fh:
            fh.write(MAGIC)
            fh.write(struct.pack("<4i", self.n, self.ntab, self.im, self.blk))
            fh.write(struct.pack("<2d", self.h, self.c))
            fh.write(struct.pack("<%di" % self.ntab, *self.kappa))
            fh.write(struct.pack("<%dd" % len(self.v), *self.v))

    def eval(self, k, r):
        """leaf.h's lf_eval (unscaled: kappa removed)"""
        s = (self.c * (math.sqrt(1 + 2 * r / self.c) - 1) if self.c > 0 else r) / self.h
        o, nn = 0, self.n
        if self.im > 0:
            if s < self.im:
                nn = self.im + 1
            else:
                s -= self.im
                o = self.im + 1
                nn = self.n - self.im
        s = min(s, nn - 1)
        i = int(s)
        if self.blk == 3:
            i = 3 * (i // 3) + 1
        i = max(1, min(nn - 3, i))
        t = s - i
        w = (-t * (t - 1) * (t - 2) / 6, (t + 1) * (t - 1) * (t - 2) / 2, -(t + 1) * t * (t - 2) / 2,
             (t + 1) * t * (t - 1) / 6)
        out = []
        for g in (0, 1):
            a = (2 * k + g) * self.m + o + (i - 1)
            out.append(sum(w[q] * self.v[a + q] for q in range(4)) * math.exp(-self.kappa[k] * r))
        return out


def parse_expr(expr, names):
    """-> [(c, p, [table ids])]"""
    terms = []
    for t in re.split(r"\s+(?=[+-]\s)", expr.strip()):
        toks = t.replace("+ ", "+").replace("- ", "-").split()
        c, p, tabs = 1.0, 0, []
        for x in toks:
            if re.match(r"^[+-]?[0-9.]+(e[+-]?\d+)?$", x):
                c *= float(x)
            elif x in ("+", "-"):
                c *= -1.0 if x == "-" else 1.0
            elif x.startswith("r^"):
                p += int(x[2:])
            elif x == "r":
                p += 1
            elif re.match(r"^T\d+$", x):
                tabs.append(int(x[1:]))
            elif x in names:
                tabs.append(names[x])
            else:
                sys.exit("lfcombine: bad factor '%s' in '%s'" % (x, expr))
        terms.append((c, p, tabs))
    return terms


def combine(inp, recipe, outp):
    L = Leaf(inp)
    rs = L.radii()
    names = {}
    for line in open(recipe):
        line = line.split("#")[0].strip()
        if not line:
            continue
        name, expr = [x.strip() for x in line.split("=", 1)]
        new = []
        for g in (0, 1):
            cols = {}
            acc = [0.0] * L.m
            for c, p, tabs in parse_expr(expr, names):
                for k in tabs:
                    if k not in cols:
                        cols[k] = L.table(k, g)
                for j in range(L.m):
                    x = c * rs[j] ** p
                    for k in tabs:
                        x *= cols[k][j]
                    acc[j] += x
            new.append(acc)
        names[name] = L.append(new[0], new[1])
        print("%s = T%d" % (name, names[name]))
    L.write(outp)


def gauss(n):
    x, w = [], []
    for i in range(n):
        t = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, t
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * t * p1 - (k - 1) * p0) / k
            dp = n * (t * p1 - p0) / (t * t - 1)
            dt = p1 / dp
            t -= dt
            if abs(dt) < 1e-16:
                break
        x.append(0.5 * (1 + t))
        w.append(1.0 / ((1 - t * t) * dp * dp))
    return x, w


def onept(path, ks):
    """4 pi int r^2 f(r) dr over [0, r(n - 1)], exact for the interpolant: Gauss of order 8 in s on every block of 3
    steps (the interpolant is one cubic in s there; r^2 dr/ds is of degree 5)"""
    L = Leaf(path)
    gx, gw = gauss(8)
    out = []
    step = 3 if L.blk == 3 else 1
    for k in ks:
        tot = [0.0, 0.0]
        for a in range(0, L.n - 1, step):
            b = min(a + step, L.n - 1)
            for x, w in zip(gx, gw):
                s = (a + (b - a) * x) * L.h
                r = L.r_of(s)
                if L.im > 0 and abs(s / L.h - L.im) < 1e-12:
                    continue
                f = L.eval(k, r)
                jac = (b - a) * L.h * (1 + s / L.c if L.c > 0 else 1)
                for g in (0, 1):
                    tot[g] += w * jac * 4 * math.pi * r * r * f[g]
        out.append((k, tot))
    return out


def main():
    mode = sys.argv[1]
    if mode == "combine":
        combine(sys.argv[2], sys.argv[3], sys.argv[4])
    elif mode == "onept":
        for k, (d, g) in onept(sys.argv[2], [int(x) for x in sys.argv[3:]]):
            print("T%d %.17g %.17g" % (k, d, g))
    elif mode == "at":
        L = Leaf(sys.argv[2])
        k = int(sys.argv[3])
        for r in sys.argv[4:]:
            d, g = L.eval(k, float(r))
            print("T%d r %s %.17g %.17g" % (k, r, d, g))
    else:
        sys.exit("usage: lfcombine.py combine|onept|at ...")


if __name__ == "__main__":
    main()

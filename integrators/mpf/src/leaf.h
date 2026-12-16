/*
    leaf.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The radial tables of the integrated leaves: a leaf (a point whose lines
    all go to one neighbour) integrated out into a function of the radius
    of that neighbour, tabulated per gauge on a grid of the kernel tables'
    radial variable and interpolated by four-point Lagrange; the same
    operations on the device, on the emulated device and in the host
    reference.

    This program was designed and developed by the author(s),
    with the assistance of the following AI tool(s):
      2026 Claude (Anthropic).
    The final logic and implementation were reviewed and verified in
    their entirety by the author(s).

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

/* A leaf table k holds F_g(r) = f_g(r) e^(kappa_k r) at the nodes r_i = r_of(i h), i < n, of the
   variable s(r) = c (sqrt(1 + 2 r / c) - 1) of the kernel tables (kern.hpp's Table), for the gauges
   g = 0 (dd) and 1 (gd): f_g(r) = int d^3y w_g(y) prod_lines K_g(x, y), |x| = r (built by
   ../radial/src/leafbuild.cpp).  F jumps where the parent leaves the kernel table (r = rmax, node im: beyond
   it the kernels are continued, trop3p's pairtail3), so the nodes are two segments, 0 .. im (node
   im the limit from below) and im .. n - 1 (node im the limit from above), each interpolated on its
   own: m = n + 1 values per table and gauge, v[(2 k + g) m + j], j <= im the first segment, j = im
   + 1 + i' the node im + i' of the second.  im = 0: one segment, m = n.  The kernels are cubic in s
   inside each cell of the kernel table and only continuous across its nodes, so F is too: with blk
   = 3 (the step a third, or a sixth, ... of the kernel table's) every cubic is the one through the
   four nodes of its block 3j .. 3j + 3, and the blocks never straddle a node of the kernel table;
   blk = 0: the stencil i - 1 .. i + 2 around the cell, clamped at the ends.  Beyond the last node
   the value of the last node (s clamped: the Lagrange weights are then exactly 0, 0, 1, 0).  The
   file (leafbuild --out, ../radial's rebar-integrate.radial): "RBLEAF3\n", then int32 n, ntab, im, blk, double h, c, int32
   kappa[ntab], double v[2 ntab m]. */

#pragma once
#include "rbar/config.h"

#include <cmath>

RB_HDI void lf_lag4(double s, double *w) {
  w[0] = -s * (s - 1) * (s - 2) / 6;
  w[1] = (s + 1) * (s - 1) * (s - 2) / 2;
  w[2] = -(s + 1) * s * (s - 2) / 2;
  w[3] = (s + 1) * s * (s - 1) / 6;
}

// F_dd and F_gd of table k at radius r (scaled by e^(kappa_k r))
RB_HDI void lf_eval(const double *v, int n, int im, int blk, double h, double c, int k, double r,
    double *fd, double *fg) {
  const int m = im > 0 ? n + 1 : n;
  double s = (c > 0 ? c * (sqrt(1 + 2 * r / c) - 1) : r) / h;
  int o = 0, nn = n; // the segment: first value, nodes
  if (im > 0) {
    if (s < im) nn = im + 1;
    else { s -= im; o = im + 1; nn = n - im; }
  }
  if (s > nn - 1) s = nn - 1;
  int i = (int)s;
  if (blk == 3) i = 3 * (i / 3) + 1; // the block of the cell (segments of 3 j + 1 nodes)
  i = i < 1 ? 1 : i > nn - 3 ? nn - 3 : i;
  double w[4];
  lf_lag4(s - i, w);
  const double *a = v + (size_t)(2 * k) * m + o + (i - 1), *b = a + m;
  *fd = w[0] * RB_LDG(a) + w[1] * RB_LDG(a + 1) + w[2] * RB_LDG(a + 2) + w[3] * RB_LDG(a + 3);
  *fg = w[0] * RB_LDG(b) + w[1] * RB_LDG(b + 1) + w[2] * RB_LDG(b + 2) + w[3] * RB_LDG(b + 3);
}

#!/usr/bin/env python3
# fdmodel.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# A finite-dimensional model with d translational zero modes, solvable exactly, against the Faddeev-Popov factor
# of the collective coordinates: the determinant of the Faddeev-Popov matrix gives the exact integral, the
# product of its diagonal elements does not.  Prints, for d = 2 and 3 and two covariances, the O(s^2)
# coefficients of <|det C|> - 1 and <prod C_mumu> - 1 against their predictions, and the one of the replacement of
# Eqs. (59)-(60) of Malatesta, Parisi and Rizzo, Nucl. Phys. B 922 (2017) 293.
#
# The configurations are the quadratic polynomials phi_q(x) = c0 + b.x + x^T C x/2 on R^d, q = (c0, b, C) with C
# symmetric; the translation T_a: phi(x) -> phi(x + a) maps (c0, b, C) to (c0 + b.a + a^T C a/2, b + C a, C)
# (unipotent, preserving the measure), with the invariants C and w = c0 - b^T C^-1 b/2, so that any S(C, w) is
# invariant.  Exactly, without Faddeev-Popov: the change of variables (c0, b) -> (w, a), b = C a, c0 = w +
# a^T C a/2, of Jacobian |det C|, gives Z = V int dC dw |det C| exp(-S(C, w)).  The collective coordinates as in
# that reference: q_c = (w_c, 0, c 1); the zero modes chi_mu = d/da_mu T_a q_c = (0, c e_mu, 0); the gauge
# function G_mu(q, a) = <chi_mu, T_a q - q_c> = c (b + C a)_mu; the Faddeev-Popov matrix J_munu = dG_mu/da_nu =
# c C_munu.  With det J, Z = V int dC dw det C e^-S, the exact result perturbatively; with prod J_mumu, Z = V int
# dC dw prod_mu C_mumu e^-S; Eqs. (59)-(60) there: the diagonal product, with C_mumu -> c + tr(dC)/d inside the
# O(dC^2) term.  The fluctuation dC = C - c 1 is Gaussian with the O(d)-invariant covariance of the field-theory
# E_munu, <dC_mn dC_rs> = s^2 [alpha d_mn d_rs + beta (d_mr d_ns + d_ms d_nr)] (in the field theory alpha = -A/4,
# beta = +A/4); here alpha, beta > 0, so that the integral is real and convergent, and the O(s^2) coefficients
# are polynomial identities in (alpha, beta).  Tensor Gauss-Hermite quadrature, 10 points per variable.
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
"""usage: fdmodel.py

Python >= 3.6 with NumPy."""
import itertools
import numpy as np


def run(d, alpha, beta, s, c=1.0, ngh=10):
    """<|det C|> and <prod_mu C_mumu> by Gauss-Hermite quadrature"""
    # the basis of the symmetric matrices and the covariance
    idx = [(m, n) for m in range(d) for n in range(m, d)]
    k = len(idx)
    cov = np.zeros((k, k))
    for i, (m, n) in enumerate(idx):
        for j, (r, t) in enumerate(idx):
            cov[i, j] = s * s * (alpha * (m == n) * (r == t) + beta * ((m == r) * (n == t) + (m == t) * (n == r)))
    Lc = np.linalg.cholesky(cov)
    x, w = np.polynomial.hermite_e.hermegauss(ngh)
    w = w / np.sqrt(2 * np.pi)
    grids = np.array(list(itertools.product(range(ngh), repeat=k)))
    Z = x[grids]
    W = np.prod(w[grids], axis=1)
    Y = Z @ Lc.T
    Cm = np.zeros((len(W), d, d))
    for i, (m, n) in enumerate(idx):
        Cm[:, m, n] += Y[:, i]
        if m != n:
            Cm[:, n, m] += Y[:, i]
    Cm += c * np.eye(d)
    detC = np.linalg.det(Cm)
    exact = np.sum(W * np.abs(detC))
    diag = np.sum(W * np.prod(np.einsum('kii->ki', Cm), axis=1))
    return exact, diag


for d in [2, 3]:
    for (alpha, beta) in [(0.3, 0.25), (0.1, 0.4)]:
        s = 0.05
        ex, dg = run(d, alpha, beta, s)
        print("d=%d alpha=%.2f beta=%.2f s=%.2f: exact <|det C|>-1 = %.10e   diag <prod C_mm>-1 = %.10e"
              % (d, alpha, beta, s, ex - 1, dg - 1))
        print("    predictions (coefficient of s^2):  det: d(d-1)(alpha-beta)/2 = %.6f | exact/s^2 = %.6f"
              % (d * (d - 1) * (alpha - beta) / 2, (ex - 1) / s ** 2))
        print("                                       diag: d(d-1)alpha/2 = %.6f | diag/s^2 = %.6f"
              % (d * (d - 1) * alpha / 2, (dg - 1) / s ** 2))
        print("                         MPR-replaced: (d-1)(d alpha + 2 beta)/2 = %.6f"
              % ((d - 1) * (d * alpha + 2 * beta) / 2))

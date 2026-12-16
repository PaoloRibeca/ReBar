# The two-loop free energy in one, two and three dimensions

The $1/k$ coefficient of the free energy of the one-component theory ($N=1$) in $d=2$, computed by a radial code
independent of the rest of `instanton/`: written from the paper of Malatesta, Parisi and Rizzo (MPR), Nucl. Phys. B 922
(2017) 293, and from first principles only, it shares no code with [`../numerics/`](../numerics/README.md) (its own
instanton, Green functions, tails and treatment of the zero modes). It takes the dimension as an argument. In $d=1$ it
reproduces the exact diagrams of MPR's Eq. (72) and their total, $\mathcal AX=-95/72$ (the Bender–Wu coefficient); in
$d=3$ the $\mathcal AX$ of the repository at $N=1$ (check L7); in $d=2$ it gives
[`../data/free-energy-d2.json`](../data/). Check L37 runs it in the three dimensions; no other check runs this
directory.

    make                # bin/diag1, bin/sdiag, bin/sdiag_q, bin/rterm, bin/rterm2 (g++)
    make data           # the d = 2 runs and their assembly -> ../data/free-energy-d2.json.new, compared (2.5 min)
    make d1             # the d = 1 runs: the exact diagrams and 95/96 (10 s)
    make d3             # the d = 3 runs (about a minute)
    make quadrature     # S in d = 3 with the other quadrature of sdiag_q (40 s)
    make testbeds       # the closed-form d = 1 diagrams, MPR's Eq. (70), the finite-dimensional model (NumPy, 70 s)

Times on a shared 4-core workstation, one thread; the programs need less than 150 MB, `fdmodel.py` 300 MB.
Requirements: g++ with C++17 (no library); Python ≥ 3.6 with its standard library for `freeenergy.py`, and NumPy for
the three testbeds only.

| File | What it is |
|---|---|
| `inst.hpp` | the radial instanton in $d=1$, 2, 3: $\Phi(0)$ by shooting and Newton's method in long double, RK4 on the grid $r=\log(1+e^s)$ |
| `green.hpp` | the radial Green functions of $M=-\Delta+1-3\Phi^2$ and of the free operator per partial wave, as linear solutions and in Riccati form; the integrals on the grid |
| `diag1.cpp` | `diag1 D LMAX DS`: the moments of the instanton, the closed forms of (107c) and of the $l=2$ part, the coincident kernel $H=L(x,x)-G_0(0)$ in two gauges and the one-point diagrams (104), (107a), (107b) |
| `sdiag.cpp`, `sdiag_q.cpp` | `sdiag D LMAX DS`: the two-point diagram $S=\iint\Phi\Phi(L^3-G_0^3)$, its partial sums over the partial waves at the cutoffs 20 to 200; `sdiag_q`, the same with another quadrature ($d=1$, 3) |
| `rterm.cpp`, `rterm2.cpp` | the diagram $R=\int G_0^3[C(z)-C(0)]$ in $d=3$ and $d=2$ |
| `freeenergy.py` | `freeenergy.py D`: runs the programs, extrapolates $S$, assembles $\xi_{\rm ren}$ and $\mathcal AX=-\mathcal A\xi_{\rm ren}$ in both gauges (in $d=1$ the diagrams of MPR's Eq. (72)) with the table of the other treatments of the Jacobian, and writes the JSON (`../data/free-energy-d2.json` for $d=2$) |
| `d1_propcheck.py`, `d1_diagrams.py`, `fdmodel.py` | the testbeds (NumPy): MPR's propagator of Eq. (70) is the one orthogonal to the zero mode; the $d=1$ diagrams with the closed-form propagator in both gauges ($95/96$ to 12 digits); a finite-dimensional model with $d$ zero modes, solvable exactly, in which the Faddeev–Popov determinant gives the exact integral and the product of its diagonal elements does not |
| `expected/` | the outputs of the testbeds |

## The computation

Normalization, notation and mass counterterm are MPR's: the action $\int[(\nabla\phi)^2/2+\phi^2/2+g\phi^4/4+\delta
m^2\phi^2/2]$ with $g<0$ and $\delta m^2=-3gG_0(0)+6g^2K(0)$, the counterterm $c_1$, $c_2$ of the paper at $N=1$, kept
with its term in $K(0)$ in every dimension; the instanton solves $-\Delta\Phi+\Phi-\Phi^3=0$ and $\mathcal A=I_4/4$.
The two-loop coefficient of the discontinuity, renormalized, is

$$\xi_{\rm ren}=\xi-\tfrac34VG_0(0)^2=-\tfrac92(107{\rm a})-3(S+R)-\tfrac34(104)+\tfrac3{\mathcal A}(107{\rm b})
+\frac{d(d-1)}{4\mathcal A},$$

the last term that of the determinant of the Faddeev–Popov matrix of the $d$ translations, which the identity
$L\partial_\mu\partial_\nu\Phi=-\frac12x_\mu\partial_\nu\Phi$ gives in closed form ((107c) $=-d(d-2)\mathcal A/4$
cancels in it); the $1/k$ coefficient of the free energy is $\mathcal AX=-\mathcal A\xi_{\rm ren}$. In $d=1$
`freeenergy.py` assembles instead the unrenormalized diagrams of MPR's Eq. (72), $\xi+3V/16=-\frac92D_a-3D_b-\frac34
(D_c-V/4)+\frac3{\mathcal A}D_g$.

- **Grid and instanton.** $r=\log(1+e^s)$, $s$ uniform from $\log10^{-10}$ to 30 in steps `DS` (fine grid `DS`/2).
  $\Phi(0)$ is bracketed by bisection on the outcome of shooting from the origin, then $\Phi(0)$ and the amplitude of
  the tail are found by Newton's method, matching at $s=1$ the solutions integrated from both ends, RK4 in long double.
- **Green functions.** Per partial wave $G_l=u(r_<)v(r_>)/K$ from the regular and the decaying solutions (RK4 in
  $s$); for $l\ge2$ the Riccati form of their logarithmic derivatives. In the zero-mode sector $l=1$ the pseudo-inverse
  $L_\perp$ is the Richardson combination of the symmetric averages of the inverses at $\epsilon_0\pm\delta$ and
  $\epsilon_0\pm2\delta$, $\epsilon_0$ the zero eigenvalue of the discretized operator; the Gaussian gauge is
  $L_G=(M+\sum_\mu|\chi_\mu\rangle\langle\chi_\mu|)^{-1}=L_\perp+\sum_\mu|\chi_\mu\rangle\langle\chi_\mu|/\mathcal A^2$.
- **Coincident kernel.** $H(x,x)$ is summed to `LMAX`, plus a tail: in $d=3$ $N_lH_l=c_1\nu^{-2}+c_2\nu^{-4}+c_3
  \nu^{-6}$, $\nu=l+\frac12$, fitted on the last three partial waves; in $d=2$ $N_lH_l\propto l^{-3}$ from the last.
- **$S$.** Twice the triangle $r'<r$: $r$ by 10-point Gauss–Legendre on panels of 0.5 to 13 ($d=3$) or 16 ($d=2$),
  $t=r-r'$ on panels graded towards 0, then the distance $\rho=|x-y|$ ($d=3$) or the angle ($d=2$) on panels graded
  from the coincidence; the partial sums at the cutoffs $L=20\ldots200$ are extrapolated by `freeenergy.py` as
  $L^{-p}$, $p$ measured on the last three (4 in $d=2$, 2 in $d=3$).
- **$R$.** $R=\int d^dz\,G_0(z)^3[C(z)-C(0)]$ with the autocorrelation $C$ of $\Phi$ (MPR's Eq. 83b), by
  Gauss–Legendre quadrature.
- **Errors.** One-point diagrams: with twice the step and fewer partial waves (`diag1 2 60 0.004`, `diag1 3 40
  0.004`) they change by at most $7\times10^{-9}$ in $d=2$ and $10^{-9}$ in $d=3$, and $\mathcal AX$ in $d=2$ by
  $3\times10^{-8}$. $S$: the spread of the extrapolations in $L$ plus $1.1\times10^{-7}$, the change of $S$ with the
  quadrature of `sdiag_q` measured in $d=3$; the quadrature is not varied in $d=2$. The two gauges are computed on the
  same grids, and their totals agree.

## Results

| | $d=1$ | $d=2$ | $d=3$ |
|---|---|---|---|
| $\mathcal A$ | $4/3$ to $2\times10^{-10}$ | 5.850448262280 | 18.897251302547 |
| (107c) | $\mathcal A/4$ | 0 ($3\times10^{-12}$) | $-3\mathcal A/4$ to $2\times10^{-11}$ |
| $\xi_{\rm ren}$ ($d=1$: $\xi+3V/16$) | $95/96$ to $2\times10^{-10}$, both gauges | 0.4258208(4) | 0.2672690(5) |
| $\mathcal AX$ | $-95/72$ to $4\times10^{-11}$ | $-2.491243(3)$ | $-5.050650(9)$ |
| gauges $L_\perp$, $L_G$ | agree to $2\times10^{-11}$ | agree to $10^{-9}$ | agree to $10^{-8}$ |

In $d=3$ the repository's $\mathcal AX$ at $N=1$ is $-5.0506418$ ([`../generated/d1-d3.json`](../generated/), from
`../data/integrals-d3.json`): the difference, $8\times10^{-6}$, is that of $S$ ($1.4\times10^{-7}$ below the stored
$S_L$, times $3\mathcal A$); the other diagrams of $L_G$ agree with the stored ones to $3\times10^{-10}$ and $R$ to
$6\times10^{-11}$.

What the code does not establish: the one-loop prefactor and $\Omega_R$ (not recomputed); the Faddeev–Popov identity
is used perturbatively; the $d=2$ value is that of MPR's counterterm, $K(0)$ included, also in two dimensions; and in
$d=2$ the quadrature of $S$ is not varied (its allowance is the change measured in $d=3$).

## Provenance

The programs are a blind re-derivation of the two-loop result of MPR, written from MPR's paper and first principles
only. `../data/free-energy-d2.json` holds the outputs of their runs with the settings of `freeenergy.py`, which `make
data` reproduces (byte for byte with the same compiler; with another, every diagram to $10^{-9}$ and $\mathcal AX$ to
$10^{-8}$), and the totals that `freeenergy.py` assembles from them; the NumPy testbeds give the outputs of
`expected/`.

# The instanton and the integrals of $d_1$ in three dimensions

The two-loop integrals in three dimensions from which $d_1$ is assembled (`../assemble.py`), for the Letter: the
instanton $-\Delta\Phi+\Phi-\Phi^3=0$ in ball arithmetic, the 21 integrals of the two-loop expansion around it in
four gauges with their error estimates, an independently written second code, the exact identities of the
propagators, and the eigenfunction representation of the propagator of Malatesta, Parisi and Rizzo (MPR, Nucl. Phys.
B 922 (2017) 293). Normalization and mass counterterm are MPR's. The stored outputs are in [`../data/`](../data/)
(contracts in [`../README.md`](../README.md)); check L7 of [`../../checks/`](../../checks/README.md) assembles $d_1$
from them (checks L5 and L6 recompute them). The table at the top of
[`../README.md`](../README.md) says where $d_2$ to $d_4$ are computed.

    make                     # bin/integrals, bin/independent, bin/mprmethod (g++) and bin/instanton_arb (FLINT)
    make quick               # integrals quick, compared with ../data/integrals-d3.json (about 20 s)
    make data                # the full recomputation -> ../data/integrals-d3.json.new, compared (about 8 min)
    make check-identities    # the exact identities and the checks of the machinery (about 15 s)
    make FLINT_PREFIX=/opt/flint ...   # FLINT 3 elsewhere than in the system's directories

Times on a shared 4-core workstation, two threads. Requirements: g++ with C++17 (threads, no OpenMP), Python ≥ 3.6
with its standard library for `compare.py`; FLINT ≥ 3 (with GMP and MPFR; for instance conda-forge's `flint`) only for
`instanton_arb`: without it the other programs build and run, and `make data` takes the constants from the
double-precision instanton (16 digits instead of 30).

| File | What it is |
|---|---|
| `inst.hpp`, `inst.cpp` | the library, also of `../higher/eval_d3.cpp` ($d_2$), of the table of the propagators of `../tropical/` ($d_3$, $d_4$) and of `../../integrators/waves/` ($d_4$): piecewise Chebyshev functions and spectral ODE solver, the instanton, the fluctuation operators $M=-\Delta+1-3\Phi^2$ and $M_T=-\Delta+1-\Phi^2$ by partial waves with their zero modes in three treatments, the resummed kernels $H=L-G_0$, the Gel'fand–Yaglom determinants, the two-point quadrature, the momentum-space $R$ |
| `integrals.cpp` | `integrals full \| quick \| identities \| mpr`: the integrals, the identities, MPR's diagrams |
| `independent.cpp` | the second code (Riccati partial waves in $\ln r$, its own tails and zero-mode treatment; only $\Phi$ from the library) |
| `instanton_arb.cpp` | the instanton and its moments in FLINT/arb ball arithmetic, to 30 digits |
| `mprmethod.cpp` | MPR's eigenfunction representation of the propagator in the $l=1$ sector, against the library |
| `compare.py` | compares a recomputation with the stored `integrals-d3.json` (used by `make quick`, `make data` and check L5) |

## The programs

`integrals full [-t THREADS] [-c CONSTANTS] [-i INDEPENDENT] [-o FILE]` writes the 21 integrals `DH SL R H2 KP uPH F2
PH sH Q2 DHT DTT PT KT HHT HT2 uPHT F2T sT Q2T ST` (the names of `../README.md`) in the four gauges `gaussian-delta`
(the paper's), `gaussian-gaussian`, `delta-delta`, `delta-gaussian` (translations, then rotations), in the schema of
`../data/integrals-d3.json`; `CONSTANTS` (from `instanton_arb --json`) and `INDEPENDENT` (from `independent`) are
copied into it, and $s_r=1/I_2^2$ is computed from the $I_2$ of the constants. About 8 minutes on two threads, 7 of
them for the two-point integrals $S$ and $S_T$. `integrals quick` does the same with two grids, partial waves to 160
and the two-point integrals at low resolution (about 20 s); its errors are larger but honest, and every value agrees
with the stored one within the sum of the two errors (`make quick`).

`integrals identities [-o FILE]` checks, on the grid 36/24/0.25 with partial waves to 640, the identities of the
propagators on the instanton ($L\Phi$, $L\Phi^3$, $L\Delta\Phi$, $L\partial_\mu\partial_\nu\Phi$, $L_T\partial_\mu\Phi$,
pointwise), the integral identities ($\iint\Delta\Phi L\Delta\Phi=-3\mathcal A/4$,
$\langle\partial_1\Phi|L_T|\partial_1\Phi\rangle=I_2/4$, $\langle B_{\mu\nu}B_{\rho\sigma}\rangle$ and
$\langle e_2(B)\rangle$ from their $l=0$ and $l=2$ parts), the zero-mode sectors ($L\chi=\chi/\mathcal A$,
$L_\perp\chi=0$, $G_T^\perp\Phi=0$, $M_T\Phi=0$, $M_T(x^2\Phi)=-2(3\Phi+2x\cdot\nabla\Phi)$, the symmetry of
$G_T^\perp$), the identities of $u=L1$, the partial-wave sum rules
$\int r^2Vh_l=-\partial_\mu\ln D_l|_{\mu=1}-{\rm Tr}_lQ$ against Gel'fand–Yaglom determinants computed without the Green
functions, the transverse $l=0$ sector by reduction of order on its zero mode, and the resummed coincident kernels
against the plain sums to $l=640$; each against a tolerance, the exit status says whether all hold. It also prints the
renormalized one-loop determinants $\Omega_R^T=1.457129751275(32)$ and $\Omega_R^L=-10.5457401391(9)$ (MPR $-10.5459$,
Brézin and Parisi 10.544 and 1.4571; `series/largeorder.py` uses the 117 digits of `series/data/instanton-d3.json`, with
which these agree), and writes the same one-point integrals in $d=1$, which check L5 compares with
the closed forms of `../data/integrals-d1.json` (they agree to $1.4\times10^{-13}$).

`integrals mpr [-s] [-t THREADS] [-o FILE]` computes MPR's diagrams (104) $=\int H^2$, (107a) $=D_H$, (107b) $=-K_P/2$,
(107c) $=\iint\Delta\Phi L\Delta\Phi$ with their propagator of Eq. (67), $(M+\sum|\chi\rangle\langle\chi|)^{-1}$ (that
of our 21 integrals), and with the one their eigenfunction representation converges to,
$[M+(\mathcal A/n)^2\sum V|\chi\rangle\langle\chi|V]^{-1}$ (`Zm::mpr`), and
$\|\Phi\,x\cdot\nabla\Phi\|^2=59.73622976075$ for the Cauchy–Schwarz bound of the comparison with MPR; with `-s` also
the sunset $S$ of both (1 min 30 s on two threads). With the second propagator, $(104)=0.0641161218534$,
$(107a)=0.00171201345721$, $(107b)=0.858357335502$, $S=0.01309250$: neither ours nor MPR's Table III.

`mprmethod [-R RMAX] [-o FILE] H...` solves $M_0\psi=\lambda V\psi$ completely in the $l=1$ sector on finite-difference
grids of steps `H` (default 0.04 and 0.02, about 15 s) and builds the propagator from the eigenfunctions in MPR's way
(the zero-mode term diagonal in the eigenbasis) and with the block of the zero mode inverted exactly. The overlaps of
the next eigenfunctions with the zero mode are $-0.622$, $+0.436$, $-0.330$, $+0.262$, $-0.216$; after the extrapolation
in $h^2$, the first representation equals `Zm::mpr` and the second `Zm::orth` (MPR's Eq. 67) to $4\times10^{-5}$ at
$r=0.24$ and $2\times10^{-7}$ for $r\ge1$, i.e. to $3\times10^{-5}$ of their difference.

`independent [-x] [-h STEP] [-L LMAX] [-t THREADS] [-e EPS] [-o FILE]` computes the 18 one-point integrals of the
`gaussian-delta` gauge by a different method (below), about 13 s; with `-x` it adds its error estimate, the change with
twice the step and half the partial waves plus the change with half the zero-mode parameter `EPS` (22 s). Its values
agree with those of `integrals` within the sum of the two errors (at most 0.8 of it, for $F_2^T$ and $Q_2^T$, whose
error comes from `EPS`).

`instanton_arb [d] [--json]` integrates the instanton by Taylor series of order 64 in ball arithmetic (640 bits),
with $\Phi(0)$ from secant iterations on the decaying condition at $r=10$, 18, 30 and 40, and integrates the moments
$I_1\ldots I_6$, $J_1=\int x^2\Phi$, $H_3=\int x^2\Phi^3$ termwise (about 20 s). $\Phi(0)$, $I_1=I_3$, $I_2=\mathcal A$
and $I_6$ agree with the 78-digit values of Giorgini et al., PRD 110, 036003 (2024) to all 30 digits, and the
identities $I_1=I_3$, $I_2=\mathcal A$ and $H_3=J_1-2dI_1$ hold to $10^{-47}$.

## The numerical method

- **Radial functions** are piecewise Chebyshev series on panels of $[0,R]$ (the central grid has $R=36$, 24 nodes per
  panel, panels of width 0.25 near the instanton, geometric towards $r=0$). Linear radial ODEs are solved panel by
  panel by spectral integration (collocation of $y''$, integrated twice), which stays stable for the stiff equations of
  large $l$. The instanton is solved by Newton on the collocation equations, outwards from 0 and inwards from $R$
  ($\Phi=Ce^{-r}/r$ there), matched at $r=2$; it agrees with `instanton_arb` to $2\times10^{-15}$.
- **Partial waves.** For $l$ outside the zero-mode sector, $\ell_l(r,r')=g_{0,l}(r_<,r_>)a_l(r_<)b_l(r_>)/D_l$, with
  $g_{0,l}=i_l(r_<)k_l(r_>)$ evaluated from the logarithms of the modified spherical Bessel functions (any $l$ at any
  $r$) and $a=u/i_l$, $b=w/k_l$ smooth ratios solved for directly; $D_l$ is the Gel'fand–Yaglom ratio of the sector.
- **Zero modes** ($l=1$ for $M$, $l=0$ for $M_T$). From the regular and decaying solutions of $Mu=-\chi$,
  $\tilde G=[u(r_<)\chi(r_>)+\chi(r_<)w(r_>)]/N$; the delta gauge is the pseudo-inverse $G_\perp=\tilde G-c_0\chi\chi$,
  the Gaussian gauge $G_\perp+\sum|\chi\rangle\langle\chi|/\mathcal A^2$ (or $|\Phi\rangle\langle\Phi|/I_2^2$), and
  MPR's representation $PG_\perp P^T+\sum|\chi\rangle\langle\chi|/\mathcal A^2$,
  $P=1-|\chi\rangle\langle V\chi|/\langle\chi|V|\chi\rangle$.
- **Subtraction.** Per partial wave the singular part $W(r,r')e_l(r,r')$, $W=(V(r)+V(r'))/2$,
  $e_l=-\partial_{m^2}g_{0,l}$ (the partial wave of $M_0^{-2}$), is subtracted and $We^{-|x-y|}/8\pi$ added back in
  closed form: the coincident terms then fall like $(l+\frac12)^{-4}$. $H(x,x)$ is the sum to $L$ plus a fitted tail
  $c_4\nu^{-4}+c_6\nu^{-6}+c_8\nu^{-8}$ summed with Hurwitz zeta functions.
- **Two-point integrals** ($S$, $S_T$) use coordinates centred on $x$: $r=|x|$, $\rho=|x-y|$, $r'=|y|$, weight
  $8\pi^2r\rho r'$, the inner $r'$ range split at the radial breakpoints and at $r'=r$; every integrand is smooth there
  ($G_0$'s $1/\rho$ is cancelled by the measure, the kinks of $H$ are smooth in $\rho$). The partial sums at
  $L=40\ldots320$ are extrapolated as $L^{-4}$.
- **$R$** is computed in momentum space with
  $K(p)-K(0)=\frac1{16\pi^2}[1-\frac3p\arctan\frac p3-\frac12\ln(1+\frac{p^2}9)]$.
- **Errors.** One-point integrals: the largest deviation of the central value (grid 36/24/0.25, $L=320$, tail
  $c_4,c_6,c_8$) over the variants: grids 36/20/0.5 and 40/28/0.25, $L=160$ and 640, tails $c_4..c_{10}$ and
  $c_4,c_6$. Two-point integrals: the change of the last Richardson step, the difference from the previous one, the
  change of the quadrature resolution (12/12/12 to 16/16/14 points per panel) and of the grid.

The second code (`independent`) works in $s=\ln r$ with $w=r^{1/2}R$, so that every radial operator becomes
$w_{ss}=[(l+\frac12)^2+r^2(1+\epsilon-V)]w$, integrated by RK4 on $r=10^{-6}\ldots70$; for the higher partial waves,
Riccati equations for the logarithmic derivatives and their deviations from the free ones give $g_l-g_{0,l}$ without
cancellation; in the zero-mode sectors the delta-gauge pseudo-inverse is the symmetric average of the inverses at
$\epsilon_0\pm e$ (the pole of the zero mode cancels exactly), extrapolated in $e^2$; the sum over $l$ runs to 400
with a fitted tail in even powers of $1/(l+\frac12)$.

## Not here

- **$d=2$.** This library has $d=1$ and 3 only. The free energy $\mathcal A X$ of $N=1$ in $d=2$ is computed by
  the independent radial code of [`../freeenergy/`](../freeenergy/README.md), which writes
  `../data/free-energy-d2.json`.
- The assembly of the integrals into $X$, $T_1$, $w_2$, $w_4$, $w_{2p}$ and the $d_1$ is in `../` (the formulas of
  the expansion to two loops, `../formula.py`).

## Provenance

One program computes every integral of every gauge (the coincident kernels of both translation gauges once), with
the constants of `instanton_arb` to 30 digits; `independent` recomputes the 18 one-point integrals by another method,
and `mprmethod` is the program of the comparison with MPR's eigenfunction representation.

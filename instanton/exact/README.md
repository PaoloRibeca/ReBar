# The exact series in zero and one dimensions

The exact series against which the expansion around the instanton is checked: the series of the
zero-dimensional $O(N)$ model, those of the one-dimensional one (the $O(N)$ anharmonic oscillator with a constant
source) in rational arithmetic to 250 orders, the extraction of their large-order corrections, the ground-state
energy of the oscillator by logarithmic perturbation theory to 300 orders, and the $d=1$ instanton integrals in four
gauges. From them come the exact $d_1$ to $d_4$ of $d=0$ and $d=1$ that checks L4, L9, L10, L20, L22, L23 and L26 of
[`../../checks/`](../../checks/README.md) compare with. Their outputs are the stored files of [`../data/`](../data/)
that this directory owns, among them the 300-order $d=0$ series of check L22, `exact-d0-N<N>-K300-p<digits>.json.xz`,
which `make data` does not rewrite (`D0PREC=<digits> d0.py --K 300 --N <N> --json FILE`, about ten minutes per $N$);
checks L1–L3 recompute them.

## Programs

| Program | What it computes | Language |
|---|---|---|
| `d0.py` | $d=0$: $\beta$ and $\eta_{\phi^2}$ in the paper scheme, which in $d=0$ has $Z=1$, from the Gaussian moments, to order $K$, $N=0\ldots4$, in 200-digit decimal arithmetic; their ratios $r_k$ to the leading estimate of `series/largeorder.py` in $d=0$ | Python |
| `on_series.cpp` | $d=1$: $E_0$, $\Gamma_2$, $\Gamma_4$, $\Gamma_{21}$, $Z$, $\chi$, $W_4$ in $g$, and $\beta$, $\eta$, $\eta_{\phi^2}$ in $\bar u$ in the paper scheme (that of the Letter, $m^2=Z\Gamma_2$) and in the test scheme (the same with $Z=1$, where $\eta$ vanishes), exactly: Rayleigh–Schrödinger perturbation theory in the coupling and the source, in the $O(N)$ angular-momentum towers $l=0,1$ and the tower of $(a_1^\dagger)^2|0\rangle$, whose algebra, unlike that of $l=2$, is polynomial in $N$ (so that $N=0$ follows by continuation in $N$), $\partial\Gamma^{(2)}/\partial p^2$ from the resolvent, $\Gamma_{21}$ by scaling; modulo primes $p\sim2^{62}$, then Chinese remaindering and rational reconstruction, every coefficient verified modulo 16 further primes | C++17, FLINT, OpenMP |
| `n1_series.cpp` | the same for $N=1$, independently: the oscillator basis, plain rational arithmetic; its files must equal those of `on_series 1` byte for byte | C++17, FLINT |
| `cartesian.py` | $E_0$, $\chi$, $W_4$, $Z$ at low orders in the $N$-dimensional Cartesian Fock basis (no angular reduction), exactly: a check of the towers of `on_series` | Python |
| `extract.cpp` | large-order analysis in ball arithmetic (2000 bits): factorial-series fits and iterated Richardson extrapolation of $t_k=f_k/\prod_{i\le k}[-a(i+b)]\to C(1+d_1/k+\dots)$, the ratio test for $b$, and the leading amplitudes of `series/largeorder.py` transcribed to $d=1$ | C++17, FLINT |
| `exact_d1.py` | from the fits of `extract` on 250, 200 and 150 orders: $C$, $d_1\ldots d_4$ with uncertainties, the amplitude ratios, the closed forms of $d_1$, an integer-relation search → `../data/exact-d1.json` | Python |
| `lpt.cpp` | the ground-state energy of the $O(N)$ oscillator by logarithmic perturbation theory (Riccati equation in $r$, exact integers, polynomial products), a method independent of `on_series` | C++17, FLINT |
| `integrals_d1.cpp` | the $d=1$ integrals of the two-loop formulas from the closed-form Pöschl–Teller Green functions, in the gauges delta-delta, gaussian-delta, delta-gaussian1, gaussian2-gaussian2, long double, two composite Gauss–Legendre rules → `../data/integrals-d1.json` | C++17 |
| `asymptotics.py` | shared: $\pi$, $\zeta(3)$, $\Gamma$ at half-integers to any precision, the leading estimate of `series/largeorder.py` in $d=0$ and 1, the closed forms of $d_1$, Richardson and the factorial-series fit in decimal arithmetic | Python |
| `compare.py` | comparisons with the stored data (`make quick`, `make data`, the checks) and their installation | Python |
| `series.h` | shared by `on_series` and `n1_series`: the output series, their writer, the low-order checks against the $O(N)$ diagrams | C++17 |

Every program documents itself in its header. The series files are `PREFIX.exact.txt` (`name k p/q`) and
`PREFIX.json` (420 significant digits), the format of `../data/exact-d1-N<N>-K250.json.xz`.

## Running

    make                     # the programs, in bin/
    make quick               # every program in its quick mode, compared with ../data (20 s)
    make -j2 data            # recompute ../data from scratch (about 1 h 15 min on two cores)
    make clean

`make quick` runs `d0.py` to 40 orders and `on_series` to $K=40$ for $N=0\ldots4$ and requires them to equal the
first orders of the stored series string for string; `n1_series 40` must give the files of `on_series 1 40` byte for
byte; `lpt` to 150 orders must equal the $E_0$ of `on_series` exactly and the stored one to 418 digits (at $N=0$
both vanish identically); `integrals_d1 --quick` (the 16-point rule only) must agree with the stored integrals to
$10^{-15}$.

`make data` recomputes everything into `build/data` (the steps are independent targets: `make -j2 data` runs two at a
time; with `OMP_NUM_THREADS=1` they keep to two cores), writes the readable summaries `generated/d0.txt`,
`generated/exact-d1.txt` and `generated/groundstate.txt`, and copies to `../data` the files whose content differs from
the stored ones (`compare.py install`; a file equal but for its `_comment`, or an `.xz` file with the same content, is
left alone or refreshed as it says).

Variables: `FLINT_PREFIX` (where FLINT is installed, `$(FLINT_PREFIX)/include` and `$(FLINT_PREFIX)/lib`; empty: the
system's directories), `CXX`, `CXXFLAGS`, `PYTHON`, `OMP_NUM_THREADS` (threads of `on_series`, default 2).

## Times and memory

On a shared four-core workstation (one core per program unless stated):

| Step | Time | Memory |
|---|---|---|
| `d0.py --K 100` (`--K 40`) | 70 s (5 s) | small |
| `on_series N 250`, $N=0$ and $N\ge2$ (2 threads) | 9–12 min each | 140 MB |
| `on_series 1 250` (2 threads) | 1 min | 25 MB |
| `on_series N 40` | 0.4 s | 10 MB |
| `n1_series 250` (`40`) | 12.5 min (1 s) | 0.3 GB |
| `extract` on 250 (200, 150) orders, six series | 1–1.5 min (1 min, 30 s) | 35 MB |
| `exact_d1.py` | 12 s | small |
| `lpt N 300` (`150`) | 30–50 s (4 s) each | 20 MB |
| `integrals_d1` (`--quick`) | 30 s (5 s) | 10 MB |

For $N=0$ and $N\ge2$ the coefficient of order $k$ has $O(k^2)$ bits (about 90 kbit at $k=250$, against 10 kbit for
$N=1$), which is why `on_series` works modulo primes (about 1750 at $K=250$; their number is estimated from $N$ and
$K$ and raised automatically if a coefficient fails to reconstruct or to verify).

## Requirements

g++ (C++17; OpenMP for `on_series`), FLINT 3 with GMP and MPFR (e.g. conda-forge `flint`, then
`FLINT_PREFIX=$CONDA_PREFIX`) for every program but `integrals_d1`, Python ≥ 3.6 with the standard library only, GNU
make, xz.

## Provenance

The stored outputs in `../data` are those that the present programs write: `make data` reproduces them exactly
(the series string for string, the fits and integrals digit for digit).

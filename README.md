![ReBar](doc/logo/rebar-banner-animated.svg)

[![arXiv](https://img.shields.io/badge/arXiv-2610.39307-b31b1b.svg)](https://arxiv.org/abs/2610.39307)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23750241.svg)](https://doi.org/10.5281/zenodo.23750241)
[![Release](https://img.shields.io/github/v/release/PaoloRibeca/ReBar)](https://github.com/PaoloRibeca/ReBar/releases/latest)
[![Build binaries](https://github.com/PaoloRibeca/ReBar/actions/workflows/build-binaries.yml/badge.svg)](https://github.com/PaoloRibeca/ReBar/actions/workflows/build-binaries.yml)
[![Code: GPL-3.0-or-later](https://img.shields.io/badge/code-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC_BY_4.0-lightgrey.svg)](LICENSE-DATA.md)

ReBar computes quantities related to the renormalisation-group functions of $\lambda\phi^4$-like theories in fixed
dimension, to high orders and with controlled errors. So far it has been used for two computations in three dimensions:

- **The perturbative series to ten loops.** The functions $\beta$, $\eta$ and $\nu$ of the $O(N)$ model in the massive
  zero-momentum scheme, to tenth order in the coupling (eleventh for $\beta$), and, from the same integrals, those of
  the cubic, $O(n)\times O(m)$ and $U(n)\times U(m)$ models. Once resummed, the series give the critical exponents of the
  universality classes of these models, among them the Ising model, the XY model, the Heisenberg model and polymers,
  independently of the $\varepsilon$ expansion, the conformal bootstrap and lattice simulations
  ([`papers/ten-loop/`](papers/ten-loop/), [arXiv:2610.39307](https://arxiv.org/abs/2610.39307)).
- **The large-order behaviour to five loops around the instanton.** The first four corrections, $d_1$ to $d_4$, to the
  asymptotic growth of the coefficients of $\beta$, $\eta$ and $\eta_{\phi^2}$ of the $O(N)$ model, which are then joined
  to the ten-loop series ([`instanton/`](instanton/README.md), [`papers/letter/`](papers/letter/README.md),
  [arXiv:2612.22268](https://arxiv.org/abs/2612.22268)).

Both follow the same path. A theory is described by a file; its Feynman graphs are generated with their exact weights;
each graph becomes one or more finite integrals, which are sampled on GPUs and CPUs; the results of all the runs are pooled
in a ledger, from which the numbers of the papers are generated. The claims of the papers have their checks in
[`checks/`](checks/README.md).

**Status (16 December 2026): version 0.6.0**, which adds the expansion around the instanton and its Letter. Version 0.5.0
of 27 November 2026 ([doi:10.5281/zenodo.24531675](https://doi.org/10.5281/zenodo.24531675)) added the cubic,
$O(n)\times O(m)$ and $U(n)\times U(m)$ models; the first public version, 0.4.3 of 29 October 2026
([doi:10.5281/zenodo.23750242](https://doi.org/10.5281/zenodo.23750242)), had the series of the $O(N)$ model. **The papers
built on ReBar are listed in [`papers/`](papers/README.md)**, with their PDFs, sources and checks.

## Results so far

### The series of the $O(N)$ model

The series were taken to six and seven loops by Baker, Nickel, Meiron and collaborators
([1976](https://doi.org/10.1103/PhysRevLett.36.1351), [1978](https://doi.org/10.1103/PhysRevB.17.1365) and unpublished
work to 1991), and to $\bar u^8$ by Phi4tools (Sberveglieri and Spada,
[JHEP 05 (2024) 073](https://doi.org/10.1007/JHEP05%282024%29073), [arXiv:2311.12576](https://arxiv.org/abs/2311.12576)).
ReBar recomputes the known orders, makes the eighth more precise, and adds the ninth and tenth orders of all three
functions and the eleventh of $\beta$.

Order sums at $N = 1$ (Ising), and the coefficients they give in the coupling $\bar u = (N+8)\,u/6$, where $u = g/8\pi$
($\bar u$ is Phi4tools' $\tilde u$):

| Sum | Value | Gives | Previously |
|---|---|---|---|
| $B_8$ | 30.46986(8) | coefficient of $\bar u^9$ in $\beta$: −2.366420(6) | unknown |
| $H_8$ | 0.03750774(17) | coefficient of $\bar u^8$ in $\eta$: 0.002910571(13) | about 120 times less precise |
| $C_8$ | 2.07019(2) | coefficient of $\bar u^8$ in $\nu$: −0.0317869(4) | about 4 times less precise |
| $H_9$ | 0.0984527(10) | coefficient of $\bar u^9$ in $\eta$: −0.00510339(5) | unknown |
| $C_9$ | 5.85907(6) | coefficient of $\bar u^9$ in $\nu$: 0.0613316(8) | unknown |
| $B_9$ | 92.2771(9) | coefficient of $\bar u^{10}$ in $\beta$: 4.78115(5) | unknown |
| $H_{10}$ | 0.287945(4) | coefficient of $\bar u^{10}$ in $\eta$: 0.00995358(14) | unknown |
| $C_{10}$ | 17.9586(5) | coefficient of $\bar u^{10}$ in $\nu$: −0.127571(5) | unknown |
| $B_{10}$ | 300.555(3) | coefficient of $\bar u^{11}$ in $\beta$: −10.38718(12) | unknown |
| $B_7$, $H_7$, $C_7$ | 10.91763(3), 0.01455003(7), 0.801114(4) | the seventh order of $\beta$, $\eta$, $\nu$ | about 1.5, 11 and 3 times less precise |

The errors are one standard deviation, statistical, and the replica ensembles at six and seven loops and the comparison
of each merged run with the pool of the runs before it confirm them (checks N7 and N5). The ten-loop paper's
Supplemental Material is this repository: [`SUPPLEMENTAL.md`](SUPPLEMENTAL.md) says where each of its items is, among
them the coefficients at $N = 0$ to $4$ with their covariance (`series/generated/`). The pooled per-graph statistics
behind every number are in [`ledger/`](ledger/), the campaigns that made the runs are listed in
[`results/`](results/README.md), and the paper that presents them is
[arXiv:2610.39307](https://arxiv.org/abs/2610.39307) ([PDF](papers/ten-loop/main.pdf)). Normalisations are in
[`doc/CONVENTIONS.md`](doc/CONVENTIONS.md).

### The corrections to the large-order behaviour

The coefficient of order $k$ of each function grows as its leading asymptotic form times
$1+d_1/k+d_2/k^2+d_3/k^3+d_4/k^4+\dots$. At $N=1$ (Table I of the Letter):

| Function | $d_1$ | $d_2$ | $d_3$ | $d_4$ |
|---|---|---|---|---|
| $\beta$ | 4.9548 | −49.068(4) | 9.3(2) | −180(30) |
| $\eta_{\phi^2}$ | 1.6828 | −39.955(4) | 100.0(2) | −610(20) |
| $\eta$ | −1.3061 | −29.920(4) | 68.6(4) | −700(200) |

The corrections at $N=0$ to 4, with their errors, are stored in [`instanton/`](instanton/README.md): $d_1$ in
`instanton/generated/d1-d3.json`, $d_2$ in `instanton/generated/d2-d3.json`, $d_3$ in `instanton/data/d3-leaf-d3.json`
and $d_4$ in `instanton/data/d4-d3.json`, with every term of $d_4$ printed in `instanton/generated/d4-ledger.txt`. The
Letter quotes those of $N=0$ to 3 in its Table I ([`papers/letter/`](papers/letter/README.md)); its numbers are written
from these files, and check L38 verifies them.

## How it works

- **Graphs.** `topologies`, the graph generator, which derives from the one of the author's ([J. Stat. Mech. (2006)
  P02007](https://doi.org/10.1088/1742-5468/2006/02/P02007)) and grows the graphs by vertex insertion, produces the 1PI
  $\Gamma^{(2)}$ and $\Gamma^{(4)}$ graphs: 26 540 four-point graphs at eight loops and 1 593 254 at ten, and 9 184
  two-point graphs without self-loops at nine and 59 614 at ten. Every list is checked against exact zero-dimensional
  sum rules ([`graphs/`](graphs/README.md)).
- **$\bar R$ at zero momentum.** Through the
  [Callan](https://doi.org/10.1103/PhysRevD.2.1541)–[Symanzik](https://doi.org/10.1007/BF01649434) equation, every order
  of $\beta$, $\eta$, $\eta_{\phi^2}$ and $\nu$ is a sum of zero-momentum integrals. [Zimmermann's forest
  formula](https://doi.org/10.1007/BF01645676) subtracts each integrand ($\bar R$), so each integral is finite by
  itself: there is no series reversion and no large cancellation between graphs. The forest terms are expanded into
  products of Kirchhoff polynomials of 2-connected blocks, and terms that cancel exactly drop out algebraically.
- **One kernel for every graph.** The host turns each graph into a small program of such blocks. A single generic kernel
  evaluates any such program in double precision. Its source is shared by CPUs (OpenMP) and NVIDIA GPUs (CUDA), and it
  draws [Philox](https://doi.org/10.1145/2063384.2063405) counter-based random numbers with one key per graph
  ([`integrators/tropical/`](integrators/tropical/README.md)).
- **Tropical sampling.** Points are drawn [Hepp sector](https://doi.org/10.1007/BF01773358) by Hepp sector from a
  forest-aware tropical density ([Borinsky's algorithm](https://doi.org/10.4171/aihpd/158)). The samples of an order are
  shared among its graphs by [Neyman allocation](https://doi.org/10.2307/2342192) on the measured device time.
- **A pooled ledger.** The per-graph statistics of every run are kept and pooled exactly, since runs with different
  seeds are independent. The coefficient tables, and the paper's, are regenerated from the pool
  ([`doc/LEDGER.md`](doc/LEDGER.md)).

## Layout

The code is in three layers with a narrow interface between them: a **theory**, described by a file, gives the graphs
with their exact coefficients; a **transformation** is a symbolic manipulation of those graphs, such as the
renormalization; an **integrator** turns graphs into numbers with errors. The programs are named after their layer:
`rebar-forge.*` for the first, `rebar-integrate.*` for the third.

| Directory | What it holds |
|---|---|
| [`theories/`](theories/README.md) | A theory as data: the file of the $\phi^4$ theory of this computation and the files of the index structure of $O(N)$, of the cubic, $O(n)\times O(m)$ and $U(n)\times U(m)$ models; `rebar-forge.graphs`, which generates the graphs of a correlation function with their weights from such a file, and the name of a graph that does not depend on the theory |
| [`transformations/`](transformations/README.md) | Rules that turn a list of graphs into another: the renormalization of $\phi^4$ at zero momentum as data (the parts, their subtractions and how they combine in forests), the replacement of a one-loop bubble by a new kind of line, and `rebar-temper.forests` and `rebar-temper.graphs`, which apply such a file to a list |
| [`graphs/`](graphs/README.md) | The graph generator `topologies` (2026, derived from the 2003 one) for any list of vertex valences. The reference lists of 1PI $\Gamma^{(2)}$ and $\Gamma^{(4)}$ graphs to ten loops ($\Gamma^{(2)}$ without self-loops also at eleven), and their zero-dimensional checks |
| [`integrators/tropical/`](integrators/tropical/README.md) | The integrator of the ten-loop series, `rebar-integrate.tropical-cpu` and `rebar-integrate.tropical-gpu` (`rebar_cpu` and `rebar_gpu` before version 0.5.0): the forest-subtracted integrands, the tropical sampler, the CPU and CUDA back-ends, the production drivers, and the validation against exact values and Phi4tools |
| [`instanton/`](instanton/README.md) | The expansion around the instanton to five loops, which gives the corrections $d_1$ to $d_4$ to the large-order behaviour: the generators of its terms, the exact checks in zero and one dimensions, the integrals in three dimensions, the instanton ledger of the sampled integrals of $d_3$ and $d_4$, and the program that writes the numbers of the Letter |
| [`integrators/mpf/`](integrators/mpf/README.md), [`integrators/radial/`](integrators/radial/README.md), [`integrators/waves/`](integrators/waves/README.md) | The integrators of the expansion around the instanton: the GPU sampler of the multi-point factors of $d_3$ and $d_4$, the radial quadrature of the leaf tables and of the one-point integrals, and the deterministic integrator in partial waves of the triangles with a sunset |
| [`series/`](series/) | The ledger tools: `rebar-refine.sh` produces a contribution and `rebar-merge.py` validates and pools it. From the ledger, `make -C series` derives the order sums $B_L$, $H_L$, $C_L$ as polynomials in $N$, the coefficients of $\beta$, $\eta$, $\eta_{\phi^2}$ and $\nu$ with their correlated errors, and the paper's tables |
| [`groups/`](groups/README.md) | Other symmetry groups from the same integrals: the tensor weights of every class of the ledger in the cubic, $O(n)\times O(m)$ and $U(n)\times U(m)$ models, counted exactly in $N$ by `rebar-forge.groups` from the files of `theories/groups/`, and their RG functions with errors (`make -C groups`): the cubic model to ten loops, $O(n)\times O(2)$ and $O(n)\times O(3)$ to ten (their ten-loop four-point sums made on a CPU cluster and kept in `results/checks/groups/orders/`), $U(n)\times U(m)$ to ten (from its sums with $n$ and $m$ symbolic, made on a CPU cluster and kept in `results/checks/groups/gsums/`); the resummation of the cubic model and of the other models. A model with two couplings is data, a group file and a model file (`groups/models/`), with the general route of the engine (`groups/gsums.py`) and the exact interpolation of the classes too large for it (`groups/interp.py`) |
| [`ledger/`](ledger/) | The pooled Monte Carlo statistics of every graph class. `orders.json` holds the per-order sums, errors and status, and a manifest entry for every run. `<kind><L>/weights-*.tsv` holds the weight polynomials as exact fractions, `<kind><L>/stats-*.tsv` the per-class statistics merged over all the runs, whose size does not grow with their number, and `seeds.json` every seed used. The runs themselves are archived outside git, as received (`ledger-archive/`, too large for the repository and not distributed with it), and the ledger is rebuilt from them, the registers bit for bit and the statistics of the orders within $10^{-9}$ relative ([`doc/LEDGER.md`](doc/LEDGER.md)) |
| [`results/`](results/README.md) | What the computing campaigns produced besides the per-class statistics: dated snapshots of the series and tables that `make -C series` derives from the ledger (`coefficients/`), and the reference data and inputs of the checks (`checks/`). The campaigns' reports, logs and environment records are kept outside the public repository |
| [`checks/`](checks/README.md) | The reproducibility checks: one script per claim of the papers (G1–G8 graphs and theories, I1–I6 integrands and transformations, N1–N8 numerics, S1–S5 and S7 series and ledger, T1–T10 other groups, L4–L38 (28 checks) the expansion around the instanton and the Letter), run by `make -C checks` |
| `papers/` | The papers, one directory each with the REVTeX 4.2 bundle they share in `papers/tex/`, listed with their status, PDFs and checks in [`papers/README.md`](papers/README.md): `papers/ten-loop/` (the ten-loop paper) and `papers/letter/` (the Letter on the corrections to the large-order behaviour); their numbers are generated from the data and their claims cite their checks |
| [`releases/`](releases/README.md), [`tools/`](tools/) | The versioning and packaging of the binary releases, and the scripts that build and publish them |
| [`doc/`](doc/) | [`CONVENTIONS.md`](doc/CONVENTIONS.md) (normalisations and relations), [`LEDGER.md`](doc/LEDGER.md) (the ledger: format, pooling, validation, refinement) and `logo/` (the banner and the icon) |

Some files name parts that are not in this release; nothing in it needs them, and the checks pass without them
(`checks/REPORT.md` holds the last run of each in this tree).

## Quick start

The README of each paper says how to reproduce it, from the stored data or by computing its integrals again:

- the ten-loop paper: [`papers/ten-loop/README.md`](papers/ten-loop/README.md);
- the Letter on the corrections to the large-order behaviour: [`papers/letter/README.md`](papers/letter/README.md).

For instance, in the case of the ten-loop paper, its numbers, tables and PDF are rebuilt from the stored statistics of
the integrals by

    make -C series            # the series of the O(N) model, the exponents and the tables
    make -C groups            # the models with two couplings (about 10 CPU-hours the first time)
    make -C papers/ten-loop   # the paper, main.pdf

and new runs are added to those statistics by

    make -C graphs check                        # the graph generator; the lists through 8 loops, checked (a few minutes)
    make -C integrators/tropical VARIANTS=e20   # the integrator, for CPUs and, with a CUDA toolkit, for GPUs
    series/rebar-refine.sh --bin integrators/tropical/bin/rebar-integrate.tropical-gpu-e20 --seconds 14400   # four hours on the order that needs it most

Binary releases for x86-64 Linux (the integrator for CPUs and for NVIDIA GPUs, the generator and the graph lists)
are attached to the [releases](https://github.com/PaoloRibeca/ReBar/releases) of this repository;
[`releases/README.md`](releases/README.md) says how they are made and versioned.

Requirements for building from source:

- Linux, GNU make, bash, and a C++17 compiler with OpenMP (g++ 7 to 16 tested).
- Python ≥ 3.6, standard library only.
- For `instanton/numerics/` and `instanton/exact/` only, which compute stored data again, the FLINT library
  (version 3).
- For the papers, `pdflatex` and `bibtex`, with `latexmk` for the ten-loop paper, `mpost` and `epstopdf` for the Letter.
- For GPUs, an NVIDIA driver and CUDA 12.x. The default target is sm_90 (H100, H200); `CUDA_ARCH="80 90"` adds A100.
  The production drivers, the self-tests and the troubleshooting notes are in
  [`integrators/tropical/README.md`](integrators/tropical/README.md).

## Reproducing the checks

Every claim of the papers that a script can verify has its check. The ten-loop paper cites them in the text, as
"[check G2]", and lists them in its appendix "Reproducibility"; for the Letter, its
[README](papers/letter/README.md) gives the checks behind each statement of the End Matter. The scripts are in
[`checks/`](checks/README.md), one per claim:

    make -C checks              # run them all and write checks/REPORT.md
    make -C checks quick        # only the checks that take about a minute or less
    python3 checks/run.py G2    # one check

They cover:

- **the graph lists and their weights** (G1–G5): canonical forms and counts, the zero-dimensional sum rules, the
  comparison with Phi4tools' lists and with the weights of the 2003 code;
- **the theories as data** (G6–G8): the weights, the group factors and the lists themselves from the files of `theories/`;
- **the integrands** (I1–I6): the forest expansion against a 100-digit evaluation, the vanishing graphs, the
  [Whitney twins](https://doi.org/10.2307/2371127), the class cache, the kinds of integrand against the renormalization
  rules, the programs of the transformations against both;
- **the numerics** (N1–N8): the Philox known answers, GPUs against the CPU, the exact two-loop sums, the agreement with
  Phi4tools at three to seven loops, the consistency of independent contributions to a class, the absence of round-off
  bias, the scatter of independent replicas at six and seven loops, the round-off of the classes of $H_4$;
- **the series** (S1–S5, S7): the Callan–Symanzik algebra, the regeneration of every generated number of the ten-loop
  paper from the ledger, the large-order test, the second route through the bare vertex functions at the ninth and tenth
  orders, the large-$N$ limit, the merge gate of the ledger;
- **the other symmetry groups** (T1–T10): the tensor weights, the comparison with the published series of the cubic,
  $O(n)\times O(m)$ and $U(n)\times U(m)$ models, the resummations;
- **the expansion around the instanton and the Letter** (the L checks): the exact corrections in zero and one
  dimensions, the generation of the terms, the gauges of the translations, the instanton ledger and its integrators, and
  the numbers, tables and figure of the Letter.

Each prints the numbers it obtains and ends with `PASS` or `FAIL`, or with `SKIP` when the machine lacks what it needs; it
then verifies the stored outputs of the run that had it, in [`results/`](results/README.md).

They need what the quick start needs: Python ≥ 3.6 with the standard library, the graph tools and the CPU build of
the integrator. A GPU is needed only for the live part of N2, the Python package `mpmath` only for the live part of
I1, `numpy` and `scipy` only for L35, and the archives of the runs, which are not in the repository, only for the
replays of N5, S7 and L19 and for parts of L24 and L31. With Python 3.12 or later, whose `sum()` is compensated, S2,
T5 and L7, which compare regenerated files byte for byte, find differences in the last digits: run these three with
Python 3.6 to 3.11.

## Contributing computing time

ReBar is designed so that anyone can add to the computation, in the spirit of
[SETI@home](https://setiathome.berkeley.edu/):

1. **Run.** On a machine with a GPU, or with only a CPU, run `series/rebar-refine.sh` for some hours. It picks the
   open order with the largest relative error, unless you name one. It spends the time on the graphs whose pooled
   errors need it most, using a seed that the ledger has never used. It checkpoints every 15 minutes, so an
   interrupted run is still a valid contribution.
2. **Send.** It writes the run to `ledger/<kind><L>/runs/<id>.json`, outside git, and merges it into your copy of the
   ledger. Send that file to the maintainer, or open a pull request with the ledger files the merge changed and the run
   file attached or linked: every merged run is kept in the archive (`ledger-archive/`, too large for the repository and
   not distributed with it).
3. **Merge.** The maintainer re-runs `series/rebar-merge.py`, which validates the run before archiving and pooling it:
   - the list checksum and the classes;
   - the seed, which must be fresh, because the same seed gives the same samples;
   - a known build, whose devices passed their start-up self-test;
   - no non-finite samples;
   - statistical consistency with the pool.

   A contribution that fails is returned with the report. [`CONTRIBUTING.md`](CONTRIBUTING.md) has the details.

## Citing

Please cite the paper that presents the results you use, and the repository for the code and the data:

- **The method and the series**: P. Ribeca, *Ten-loop fixed-dimension renormalization-group functions of
  three-dimensional φ⁴ theories with O(N), cubic, O(n)×O(m) and U(n)×U(m) symmetry from distributed GPU-accelerated
  parametric integration* (2026), [arXiv:2610.39307](https://arxiv.org/abs/2610.39307).
- **The corrections to the large-order behaviour**: P. Ribeca, L. T. Giorgini, U. D. Jentschura, E. M. Malatesta, T.
  Rizzo, G. Parisi and J. Zinn-Justin, *From Instanton Fluctuations to High-Order Perturbation Theory in Three
  Dimensions* (2026), [arXiv:2612.22268](https://arxiv.org/abs/2612.22268).
- **The code, the graph lists and the ledgers**: this repository, with its version (GitHub shows
  [`CITATION.cff`](CITATION.cff) as "Cite this repository"). The releases are archived at Zenodo:
  - all the versions: [doi:10.5281/zenodo.23750241](https://doi.org/10.5281/zenodo.23750241), which resolves to the
    latest one archived;
  - version 0.5.0: [doi:10.5281/zenodo.24531675](https://doi.org/10.5281/zenodo.24531675);
  - version 0.4.3: [doi:10.5281/zenodo.23750242](https://doi.org/10.5281/zenodo.23750242).

The papers, with their status, are listed in [`papers/README.md`](papers/README.md).

## Credits and licence

The generator `topologies` derives from the one Paolo Ribeca wrote during his PhD (Università di Genova and Université
Paris XI, thesis defended in 2003), as described in [J. Stat. Mech. (2006)
P02007](https://doi.org/10.1088/1742-5468/2006/02/P02007). Unless stated otherwise in the files themselves, the
code and data of this repository were produced in 2026 by Paolo Ribeca with the assistance of Claude (Anthropic).

The code is free software under the GNU General Public License v3.0 or later ([`LICENSE`](LICENSE)). The data (the graph
lists, the ledger, the results and the generated tables) and the documentation, the logo included, are under the
Creative Commons Attribution 4.0 International licence ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); the
papers are under the licences of their preprints, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)
([`LICENSE-DATA.md`](LICENSE-DATA.md)); the FeynCAD macros of `papers/feyncad/` are under the GNU GPL v2 or later, as
their header says. Third-party files keep their own licences: REVTeX and `longtable.sty` (version
4.11 of the LaTeX tools, with which the papers are built) in `papers/tex/` are under the LPPL 1.3c, and the files taken
from [Phi4tools](https://arxiv.org/abs/2311.12576) (in `integrators/tropical/data/lists/` and
`results/checks/phi4tools/`) are under its MIT licence, whose notice is next to them (`LICENSE-Phi4tools.txt`).

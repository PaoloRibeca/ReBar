# groups — other symmetry groups from the same integrals

The RG functions of quartic theories other than $O(N)$ from the ledger's integrals, with every class of the ledger
weighted by its tensor factor in the theory with two couplings: the cubic model to ten loops (at $N=0$ the randomly
diluted Ising model), the frustrated $O(n)\times O(2)$ and $O(n)\times O(3)$ models to ten, their ten-loop four-point
order made on a CPU cluster, and the $U(n)\times U(m)$ model of a complex matrix field to ten, at $m=2$, 3, 4, 6 from
its sums with $n$ and $m$ symbolic made on a CPU cluster; the resummation of the cubic model, the pseudo-$\varepsilon$ series of the marginal $n^+(m,3)$ of
$U(n)\times U(m)$, and the resummation of $U(n)\times U(2)$ and $O(n)\times O(2)$ at the fixed points of the paper. A
theory with two couplings is data: a group file (`../theories/groups/`) and a model file (`models/<model>.json`,
below); the same programs serve every model.

    make -C groups              # the sums (build/), generated/*, ../papers/ten-loop/generated/groups*.tex
    make -C groups tables       # generated/* and the paper's files from the stored sums (seconds)
    make -C groups resummation  # the resummation of the cubic model (about 20 minutes on four cores)
    make -C groups pseudoeps    # the pseudo-epsilon series of U(n) x U(m) with its errors (a few minutes)
    make -C groups fixedpoints  # the resummation of the other models (about 6.8 CPU-hours, once)
    make -C groups MODEL-full   # adds the orders "optional" of a model file (the paper's have none)
    make -C groups counters     # the check of the engine: the sums again by the hard-wired counters, compared
    make -C groups check        # the checks T1-T10 (../checks/)
    make -C groups MODELS=mymodel sums tables   # another model (generated/mymodel-*), by the general route

Requirements: Python ≥ 3.6 with its standard library, GNU make and bash, and g++ with C++17 and OpenMP. `THREADS`
sets the OpenMP threads of the counts (default 4).

## Why the integrals carry over

A class of the ledger holds the $\bar R$-subtracted integral $I_G$ of one graph (or of Whitney twins, never merged in
the production ledger) and its weight $S_G\,T_G(N)$. The forest subtraction of `integrators/tropical/src/build.cpp` applies the
Taylor operators to each subgraph's own integrand, with no projected vertex: every forest term carries the full
tensor $T_G$ of the graph, and the symmetry factor and the $O(N)$ factor never enter the integrand. Summed over the
graphs of an order, the counterterms are the symmetrised subgraph tensors, which lie in the span of the invariant
tensors; the two-point parts are proportional to $\delta_{ab}$ (Schur's lemma) and the insertions of $\tfrac12\phi^2$
are singlets. So for any theory with a quartic vertex $g_{abcd}=8\pi\sum_i u_i E^{(i)}_{abcd}$ whose field is an
absolutely irreducible representation, with one mass and a singlet $\phi^2$, the integrals are the same and only the
weights change; also for a complex field in an irreducible representation (the $n\times m$ matrix of $U(n)\times U(m)$),
whose real components commute with multiplication by $i$ but have $\delta_{ab}$ as their only symmetric invariant with
two indices. The Callan–Symanzik relations of the ledger ([`../doc/CONVENTIONS.md`](../doc/CONVENTIONS.md)) hold
componentwise:

$$
\eta=\frac{2h}{1+h},\qquad \beta_{u_i}=-u_i+2\eta\,u_i+(2-\eta)\,\tilde b_i,\qquad \eta_{\phi^2}=-(2-\eta)\,c,\qquad
\frac1\nu=(2-\eta)(1-c),
$$

with $\tilde b_i$ the projection on $E^{(i)}$ of $\sum_L(-1)^{L+1}B_L$, and $h$, $c$ as for $O(N)$ with the weight of
$\delta_{ab}$.

## The models

| Model file | Vertex ($u$, $v=g/8\pi$) | Couplings of the literature | Orders | Group file (engine); counter (check) |
|---|---|---|---|---|
| `cubic`: cubic, $N$ components | $u\,S_{abcd}+v\,\delta_{abcd}$, $S=(\delta_{ab}\delta_{cd}+\delta_{ac}\delta_{bd}+\delta_{ad}\delta_{bc})/3$ | $\bar u=(N+8)u/6$, $\bar v=3v/2$ (Carmona, Pelissetto and Vicari 2000; Phi4tools) | b1–b10, h2–h10, c1–c10: $\beta$ to $\bar u^{11}$, $\eta$, $\eta_{\phi^2}$, $\nu$ to 10 loops | `../theories/groups/cubic.json`; `src/cubic.cpp` |
| `onm`: $O(n)\times O(2)$, $n$ spin components | $u\,E_u+v\,E_v$, $E_u=S$ of $O(2n)$, $E_v=B-E_u$ (Pelissetto, Rossi and Vicari 2001) | $\bar u=(2n+8)u/6$, $\bar v=3v/2$ | b1–b10, h2–h10, c1–c10: $\beta$ to degree 11, $\eta$, $\eta_{\phi^2}$ to 10 loops; b10 stored (below) | `../theories/groups/OnxOm.json` ($m=2$); `src/onm.cpp` |
| `onm3`: $O(n)\times O(3)$ | as `onm` with $m=3$ | $\bar u=(3n+8)u/6$, $\bar v=3v/2$, the layout of PRV | b1–b10, h2–h10, c1–c10, as `onm` | `OnxOm.json` ($m=3$); the counts of `src/onm.cpp`, which takes any $m$ |
| `unum2`, `unum3`, `unum4`, `unum6`: $U(n)\times U(m)$, $m=2$, 3, 4, 6, a complex $n\times m$ matrix | $u\,E_u+v\,E_v$ from $(\mathrm{Tr}\,\Phi^\dagger\Phi)^2$ and $\mathrm{Tr}\,(\Phi^\dagger\Phi)^2$ | $\bar u=(mn+4)u/3$ (that of $O(2mn)$), $\bar v=(m^2+4)v/3$: at $n=m$ those of Butti, Pelissetto and Vicari 2003 (BPV03; below); the layout of PRV | b1–b10, h2–h10, c1–c10: $\beta$ to degree 11, $\eta$, $\eta_{\phi^2}$, $\nu$ to 10 loops, from the stored general sums | `UnxUm.json` ($n$, $m$ symbolic; the cluster run below) |

All are the paper's (`PAPERMODELS`, the default of `MODELS` in the Makefile); the paper's files are written when all
of them are made. The sums of `onm3` are made as those of `onm`, by the engine with the counts of the counter
`src/onm.cpp` (`--set m=3 --model onm`), with the exact checks of every class ($v=0$ and $n=1$; b9 about 5 CPU-hours,
0.4 GB per thread); the ten-loop four-point order (b10) of both was made in this form on a CPU cluster and is stored
in [`../results/checks/groups/orders/`](../results/checks/README.md) (below), from which `make` takes it; those of the
four `unum` models come from the general sums of `UnxUm.json` with $n$ and $m$
symbolic stored in [`../results/checks/groups/gsums/UnxUm/`](../results/checks/README.md) (below), which
`gsums.py order` turns into the sums at fixed $m$ in seconds: the engine does not run for them.

## Model files

A model file, `models/<model>.json`, says everything that `rg.py`, `gsums.py`, `interp.py`, `literature.py` and the
Makefile need about a theory with two couplings; a new model is a group file and a model file, and no code:

| Key | What it holds |
|---|---|
| `name`, `title`, `statement` | the name (that of the file, of `build/<model>/` and of `generated/<model>-*`), the title of the tables, a free description |
| `group` | the group file, in `../theories/groups/` |
| `fixed` | the values of the symbols fixed for the tables (`{"m": 2}`): given to the engine as `--set`, or applied by `gsums.py order` to general sums made with them free |
| `variable`, `values` | the dimension that stays a variable (the polynomials in $N$ of the tables: `N` for cubic, `n` for the others) and its values for the tables at fixed $N$ |
| `couplings` | the two couplings, in the order $u$, $v$ of the sums ($u^{V-k}v^k$) |
| `normalisation` | $k$, $R$ (expressions in the variable and the fixed symbols) and $k_v$: $\bar u=k\,u$, $\bar v=k_v v$; `rg.py` checks that $\rho=Rk$ and $k_v$ are numbers, so that every entry is a polynomial in $N$ |
| `tables` | per table (`bu`, `bv`, `ephi`, `et`, `nu`) its function ($\beta_{\bar u}$, $\beta_{\bar v}$, $\eta$, $\eta_{\phi^2}$, $\nu$), the shift $(d_i,d_j)$, the power $r$ of $R$ and the first total degree $n_0$: entry $(i,j)=R^{r-i}[\bar u^{i+d_i}\bar v^{j+d_j}]F$ for $i+j\ge n_0$, that is $\rho^{r-i}k_v^{s_v-d_j-j}$ (with $s_v=1$ for $\beta_{\bar v}$) times the coefficient in $u$, $v$; and the name printed above the table |
| `orders` | the orders that `rg.py` reads when present (`b1-b10 h2-h10 c1-c10`) |
| `make` | `production` (the orders of `make sums`), `optional` (those of `make MODEL-full`), `counter` (the hard-wired counter of the model, whose route makes its sums: `cubic`, `onm` for `onm` and `onm3`) |
| `symmetric` | two dimensions that the model exchanges ($n\leftrightarrow m$), which halves the runs of `interp.py` |
| `literature` | the published series to compare with (`literature.py`, `../results/checks/groups/`); those of $U(n)\times U(m)$, which `literature.py` cannot express, are read by `unum.py` (below) |

The conventions that differed between the two models of the paper are data now: the cubic `bu` has the shift
$(1,0)$ ($\beta_{\bar u}=\bar u\sum b^{(u)}_{ij}\bar u^i\bar v^j$), that of $O(n)\times O(2)$ $r=1$, $n_0=2$
($\beta_{\bar u}=-\bar u+\sum b^{(u)}_{ij}\bar u^i\bar v^j$); its `bv` has $n_0=1$.

## The general route

Any group file gives the sums of an order through its general sums, without a counter:

    build/rebar-forge.groups GROUPFILE [--set m=M] --classes TABLE --order b9 --gsums b9.part.json [--lines A-B,...]
    python3 interp.py batch b9.part.json TABLE b9.gsums.json --model MODEL [--procs P --mem MB]
    python3 gsums.py order b9.gsums.json build/MODEL/b9.json --model MODEL

The engine writes, per structure $t$ of the basis and monomial $e$ of its coefficient in all the free symbols of the
file, $\sum_G S_G I_G c_G(t,e)$ and $\sum_G S_G^2\,\mathrm{err}_G^2\,c_G(q)\,c_G(q')$, accumulated in long double in
table order as the counters' sums are, with the values given to `--set`, the lines read and the classes that failed
(out of memory included: such a class fails alone). `--lines` reads chosen lines of the table, so that an order can
be split into chunks run in parallel (on a cluster, say); `gsums.py merge` adds the partial files of disjoint
sets of classes (compensated sums; it refuses another group, `--set`, order or a class summed twice) and `gsums.py
info` lists them. `interp.py batch` computes the failed classes (below) and merges them in. `gsums.py order` fixes
the symbols that the model fixes and writes the sums in the form of the counters' (`index` $[t,k,j]$, the full
covariance), from which `rg.py` makes the tables. The Makefile chains the three for a model without a counter
(`build/<model>/<order>.part.json`, `.gsums.json`, `.json`); general sums made elsewhere enter as `.part.json`.
General sums kept in the repository, with every symbol of the group file free and no class failed, are
`../results/checks/groups/gsums/<group>/<order>.json.xz` (`<group>` the name of the group file): for every model of
that group file without a counter, `make` turns them into `build/<model>/<order>.json` by `gsums.py order` directly,
and runs the engine only for the orders not stored. There is one such set, `UnxUm/`, below. An order of a model with
a counter made elsewhere by the engine in the form of its counter (`--model`, every class checked) is kept as
`../results/checks/groups/orders/<model>/<order>.json.xz`: `gsums.py stored` checks it (the order, the counter and
the value of $m$ of the model, no class failed, every class passing every exact check) and unpacks it as
`build/<model>/<order>.json`, and the engine runs only for the orders not stored (b10 of `onm` and `onm3`, below).

**Interpolation of a class** (`interp.py`). A class too large for the engine with $n$ and $m$ symbolic (a state
carries a box of loop counts per coefficient: at ten loops a few percent of the classes need more than 1.5 GB, and
some more than 6 GB) is computed exactly from runs with the dimensions fixed: a dimension enters the factor only
through the closed strands of its space, at most $\nu(G)$ of them, $\nu(G)\le L$ the largest number of
edge-disjoint cycles of the graph (computed for every class), so $\nu(G)+1$ values per dimension (0, 1, −1, 2, …)
determine the polynomial; with the $n\leftrightarrow m$ symmetry of the model only half the grid is run,
$(\nu+1)(\nu+2)/2$ runs, plus one off the grid that checks the result (and the symmetry). The bound is the degree
itself in $U(n)\times U(m)$: on all the 3860 classes of b5–b7, h6, c6 the highest power of $n$ and of $m$ is
$\nu(G)$, so a smaller grid would not do. Each run has the states of the symbolic one but no box. If a run is out of
memory, the couplings are fixed too (mode `all`, $u=1$ and $V+1$ values of $v$): about a third of the memory, $V+1$
times the runs. Runs go `--procs` at a time, each under `--mem` MB; everything is kept in a work directory, so that
an interrupted batch resumes. Measured on three classes of $U(n)\times U(m)$ of the kind that needs more than 6 GB
with $n$, $m$ symbolic, A = `ee12|ee3|456|789|789|789|789||||` (b9), B = `ee12|e34|e56|457|89|67|89|AA|9A|A||` and
C = `ee12|ee3|345|67|89A|89A|89A|89A||||` (b10), one thread, 1.5 GB per run, a loaded machine, CPU time:

| Class | $L$, $\nu$ | Runs | Per run | Per class |
|---|---|---|---|---|
| A | 9, 4 | 16 | 15 s, 0.76 GB | 4 min |
| B | 10, 6 | 29 | 7.5 s, 0.28 GB | 3.6 min |
| C, mode `num` | 10, 5 | 22 | about 40 s and 2.3 GB (estimated from A: over 1.5 GB) | about 15 min |
| C, mode `all` | 10, 5 | 253 | 34 s, 0.58 GB | about 2.2 hours |

A agrees term by term with an earlier interpolation on a 12 x 12 grid (146 runs).

The weights are computed exactly, as polynomials in $N$ (in $n$ for a fixed number of flavours $m=2$), by the generic
engine `build/rebar-forge.groups` (`src/strands.h`, the C++ counterpart of `../theories/strands.py`) from the group files, which
write every vertex as a sum of patterns of the index strands: a frontier (transfer-matrix) computation over the
vertices in an order of small cut, whose state is the set partition of the open strand ends of every index space and
carries a polynomial in the couplings and the dimension, exact (integers, redone on 128 bits if 64 overflow). The
coefficients of the structures of the basis ($S$ and $\delta_{abcd}$, $E_u$ and $E_v$, $\delta_{ab}$) are turned into
the counts of the two hard-wired counters, which are kept as its checks: `src/cubic.cpp` (each vertex one of three
pairings or the star $\delta_{abcd}$, the state the set partition of the cut lines and the legs) and `src/onm.cpp` (each
vertex a pair of pairings, the state a pair of perfect matchings, spin and flavour), independent of the group files;
`make counters` computes every order again with them (`build/groupweights`) and compares the sums byte for byte, and
check T7 does so for the low orders. Every class is checked exactly, by the functions of the counters applied to the
engine's counts: at $v=0$ its weight is the ledger's $O(N)$ weight polynomial (that of $O(2n)$); the cubic weights obey
the $N=1$ count and the $N=2$ symmetry $(u,v)\to(u+3v/2,-v)$ of Carmona, Pelissetto and Vicari (their eq. 2.18); the
$O(n)\times O(m)$ weights at $n=1$, where $E_v$ vanishes, are $u^V$ times the $O(m)$ weight. The sums of an order are
accumulated in the order of the class table by the same code in both programs (`src/tensors.cpp`), so that the
engine and the counters write the same files.

The $O(n)\times O(2)$ counts at nine loops (b9) were made by the engine alone (13 November 2026: 166,047 classes in 5.3
CPU-hours, 0.4 GB per thread; the counter needs about three times the memory, more than this machine had: it was stopped by the system at 2.3 GB). Every
class passes the exact checks, and the same order computed with $m=3$ gives at $n=2$ the entries of $m=2$ at $n=3$
to $10^{-14}$. The $O(n)\times O(3)$ counts were made in the same way (`onm3`: 13 November 2026, b9 in 5 CPU-hours),
every class passing the exact checks. The counts at ten loops (b10) of both were made by the engine on a CPU cluster
(below); `make` takes them from the repository.

**$U(n)\times U(m)$, on a cluster.** With $n$ and $m$ symbolic a state of the engine carries a box of loop counts of
both per coefficient, and the widest ten-loop class of `UnxUm.json` needs about 56 GB: beyond a workstation.
The general sums of every class of b1–b10, h2–h10, c1–c10 (1,686,674 classes) were made on a CPU cluster on 14
November 2026 by a package of this engine (`rebar-unum-gsums-2026-11-13b.tar`: `src/` and the class tables of
`build/classes/`, every order split into chunks of classes run as single-threaded processes under a memory cap of 4
GB, the classes out of memory redone one by one under a larger cap, the partial sums added by `gsums.py merge`): 191
CPU core-hours, 182 of them for b10, and no class failed. The engine of the package is that of `src/` but for the
header of `--gsums`, which records the values of `--set` since (none were given); its group file and its class
tables are byte for byte those of this repository. The sums are kept, xz-compressed (2.5 MB; 17 MB as JSON), in
[`../results/checks/groups/gsums/UnxUm/`](../results/checks/README.md), with `summary.txt` (per order the chunks,
classes, failed classes, CPU and wall time, largest memory and components, as the package wrote it), `SHA256SUMS` (of
the stored files) and `received.sha256` (of the files as received, of the class tables they sum over, of the group
file, of the package and of the archive of its results); check T9 verifies all of them, the number of classes of
every order against the ledger, and, when `build/classes/` is there, the class tables. They are the sums of the
ledger of 10 November 2026: a ledger with other integrals needs them made again.

**$O(n)\times O(2)$ and $O(n)\times O(3)$ at ten loops, on a cluster.** The b10 of `onm` and `onm3` (1,377,678
classes) was made on a CPU cluster on 26 and 27 November 2026 by a package of this engine
(`rebar-onm-checked-2026-11-26.tar`: `src/`, `OnxOm.json` and the class tables of `build/classes/`), run as the
Makefile runs it (`--set m=2` or `m=3 --model onm --sums`) on 563 chunks of classes, each a single-threaded process
under a memory cap of 4 GB, the 13 chunks with a class out of memory run again whole under 12 GB, and the files of
the chunks added component by component in double precision (`math.fsum`) with their counts of the exact checks:
about 43 core-hours per model, the largest process 4.0 GB; no class failed, and every class passes both exact checks
($v=0$ and $n=1$). The engine of the package is that of `src/` but for the header of `--gsums`, which it did not use;
its group file and its class tables are byte for byte those of this repository. The two order files are kept as
received, xz-compressed (0.3 MB each; 1.3 MB as JSON), in `../results/checks/groups/orders/onm/` and `onm3/`, each with
`summary.txt` (per order the chunks, classes, failed classes, chunks run twice, CPU time, largest memory and the
checks, as the package wrote it), `SHA256SUMS` and `received.sha256` (as for `UnxUm/`); check T9 verifies them. The
same run made b9 again, with the same components, classes and checks as `build/<model>/b9.json`, its sums equal to
$1.2\times10^{-14}$ (relative, entry by entry) and its covariance to $2\times10^{-16}$ of its largest entry (the
chunks are added in double precision, one run of the engine accumulates in long double); and the general sums of b9
and b10 made independently on the cluster the same day (the package `rebar-onm-gsums-2026-11-26.tar`, `--gsums` with
$m$ fixed) give through `gsums.py order` the same sums, to $1.3\times10^{-14}$, and covariances, to $2\times10^{-16}$
of the largest entry. Added from chunks, the stored orders cannot equal one run of the
counters byte for byte: `make counters` leaves them out. They are the sums of the ledger of 10 November 2026.

**Cost** of the stored run, made by the counters (3 November 2026, the shared 4-core workstation, busy with other
jobs: load 7–11):

| Step | Wall | CPU | Memory |
|---|---|---|---|
| class tables of all the orders (`classes.py`, from the ledger) | 6 min | 3 min | 0.2 GB |
| cubic b1–b10 (`THREADS=4`), of which b10 | 47 min, 43 min | 86 min | 0.8 GB |
| cubic h2–h10, c1–c10 (2 threads) | 2 min | 4 min | 0.1 GB |
| $O(n)\times O(2)$ b1–b7, h2–h9, c1–c9 (2 threads) | 4 min | 3 min | 0.4 GB |
| $O(n)\times O(2)$ b8 and c10 (2 threads) | 22 min | 40 min | 1.7 GB |
| $O(n)\times O(2)$ h10 (1 thread) | 23 min | 12 min | 0.8 GB |
| sums, coefficients and the paper's files (`make tables`) | 12 s | 12 s | — |
| the resummation of the cubic model (`make resummation`, `THREADS=4` worker processes) | 20 min | 46 min | 0.1 GB |
| the resummation of the other models (`make fixedpoints`, with $O(n)\times O(m)$ to ten loops; 27 November 2026, two worker processes, beside other jobs, load 2–7; the control of the grid, the test of the groups and eta and nu at every selected point included) | 222 min | 407 min | 0.03 GB |

In all about 10.1 CPU-hours (6.8 of them for the resummation of the other models); on an idle machine the cubic b10 takes about 31 minutes on four threads.

The engine, which makes the sums now, writes the same files (every order compared: cubic b1–b8, h2–h10, c1–c10;
$O(n)\times O(2)$ b1–b7, h2–h9, c1–c9). It is slower for the cubic model, whose counter is the simplest, and close to
the counter for $O(n)\times O(2)$, with less memory (11 November, one thread, load 3–6, the same classes): cubic b8 38
s against 22 s, h9 and c9 6.6 and 8.7 s against 3.0 and 3.5 s; $O(n)\times O(2)$ b7 67–84 s against 52 s, 0.11 GB
against 0.24 GB, b8 (every twentieth class, among them the one with the most states) 38 s against 34 s, 0.26 GB
against 0.78 GB. From these ratios a complete run with the engine should take about 4 CPU-hours, most of it for the
cubic b10 (an estimate: the cubic b9 and b10 and the $O(n)\times O(2)$ b8, h10 and c10 were not run in full with
the engine). The engine's run that made the sums of `build/` (12 November 2026 for `cubic` and `onm`, the `onm` b9 13
November, `onm3` 15 November) took, in the time of its threads, 2.3 core-hours for the cubic model (b10 33 minutes
on four threads), 6.4 for $O(n)\times O(2)$ and 6.3 for $O(n)\times O(3)$ without b10 (b9 5.3 and 5.0): the line of
every order of its logs is in [`../results/checks/groups/weights-cost.tsv`](../results/checks/README.md), from which
`paper.py` writes the costs that the paper quotes (with those of the cluster runs, from their `summary.txt`).

## Layout

| Path | What it is |
|---|---|
| `src/` | two programs (C++17, OpenMP). `strands`, the engine that makes the sums: `strands.h`, `strands.cpp` (the group files, exact rationals and Laurent polynomials, the transfer, the projection on the bases), `strands_main.cpp` (the group factor of one graph, or the class table of an order in, its counts, exact checks and sums out). `groupweights`, the hard-wired counters that check it: `cubic.cpp`, `onm.cpp` (the two counters, their exact checks and weights, which the engine uses too), `main.cpp` (its driver). Shared: `tensors.h`, `tensors.cpp` (graphs from Nickel indices, the vertex order, exact rationals, the class tables, the order's sums as polynomials in $N$ with their covariance) |
| `classes.py` | the class tables from the ledger (`series/rebar_ledger.py`): Nickel index, exact weight fractions, integral and error of every class; the exact orders $B_1$, $C_1$ (not in the ledger) and $B_2$, $H_2$, $C_2$ with their exact integrals |
| `models/` | the model files (above): `cubic.json`, `onm.json`, `onm3.json`, `unum2.json`, `unum3.json`, `unum4.json`, `unum6.json` |
| `rg.py` | the sums at fixed $N$ with their covariances, the Callan–Symanzik relations with two couplings, the coefficients with their errors (exact first-order propagation) and as polynomials in $N$, for the model of a model file; also a library (`load_model`, `load_sums`, `sums_at`, `series`, `coefficients`) and the variables of the models for the Makefile (`build/models.mk`) |
| `gsums.py` | the general sums of the engine: `merge` (partial files of disjoint classes), `info`, `order` (the symbols fixed, the sums of `rg.py`); `stored` (an order file kept in the repository, checked and unpacked) |
| `interp.py` | a class as an exact polynomial in its dimensions from runs with them fixed (`class`), and the failed classes of general sums so computed and merged (`batch`) |
| `literature.py` | the published series (`../results/checks/groups/`, listed in the model files) and the comparison with ours |
| `unum.py` | $U(n)\times U(m)$ (above): the published series of `../results/checks/groups/unum-literature.json`, the map of the couplings, the comparison, the identities between our series, the pseudo-$\varepsilon$ series of $n^+(m,3)$ (`generated/unum-pseudoeps.{json,txt}`) |
| `resummation.py` | the resummation of the cubic model (below): `generated/cubic-resummation.{json,txt}` |
| `fixedpoints.py` | the resummation of the other models at any point of the plane (below): `generated/fixedpoints.{json,txt}` |
| `paper.py` | `../papers/ten-loop/generated/groups.tex` (macros), `groupsnc.tex`, `groupsres.tex` and `groupspe.tex` (table bodies); with `fixedpoints`, `groupsfp.tex` (macros), `groupsfpfig.tex` (the body of the figure) and `groupsfptab.tex` (the body of the table of the fixed points that the text names) |
| `build/` | not in git: the binaries `strands` and `groupweights`, the class tables (`classes/`, 270 MB), the sums of every order (`<model>/<order>.json`, polynomials in $N$ with the full covariance, and the log of the count; for the general route also `<order>.part.json`, `<order>.gsums.json` and the work of `interp.py`, `<order>.interp/`), those of the counters (`counters/`, from `make counters`) and `models.mk`. The sums are remade when the class tables change: the engine, the group files and the model files are order-only prerequisites, so that a new binary or an edited file does not by itself remake them (`make -B`, or removing them, does) |
| `generated/` | in git: `<group>-sums.json`, `<group>-coefficients.{json,txt}` of the seven models, `cubic-resummation.{json,txt}`, `unum-pseudoeps.{json,txt}`, `fixedpoints.{json,txt}`, `paper.txt` |
| `../results/checks/groups/` | in git: the published series (`*.tsv`, `unum-literature.json`), the cost of the weights made on the workstation (`weights-cost.tsv`) and the general sums of $U(n)\times U(m)$ made on the cluster (`gsums/UnxUm/`), and the ten-loop orders of $O(n)\times O(2)$ and $O(n)\times O(3)$ made on the cluster (`orders/onm/`, `orders/onm3/`) |

## Generated files

`generated/<group>-sums.json`: per order its kind, loops, vertices, classes and the counts of the exact checks
passed and failed; `poly`, the central sums as polynomials in $N$ (`index` $[t,k,j]$, `sum`: the coefficient of
$N^j$ of projection $t$ at $u^{V-k}v^k$); `entries` $[t,k]$ and, at every $N$ of the tables (cubic $N=0$–4,
$O(n)\times O(2)$ $n=1,2,3,4,6,8$), `at`: the sums and their covariance (upper triangle, row by row). These are the
inputs of a resummation: the orders are independent, and every draw of the sums of every order from its Gaussian
(`rg.draw`) gives one set of coefficients through `rg.series`.

`generated/<group>-coefficients.json` (and `.txt`, readable): the tables in the normalisation of the literature, at
every $N$ with their errors (`N`) and as polynomials in $N$ (`poly`, central values),

| Table | Cubic (CPV, Phi4tools), entry $(i,j)$ | $O(n)\times O(2)$ (PRV), entry $(i,j)$ |
|---|---|---|
| `bu` | $R_N^{-i}\,[\bar u^{i+1}\bar v^j]\,\beta_{\bar u}$ | $R_{2n}^{1-i}\,[\bar u^{i}\bar v^j]\,\beta_{\bar u}$, $i+j\ge2$ |
| `bv` | $R_N^{-i}\,[\bar u^{i}\bar v^{j+1}]\,\beta_{\bar v}$ | $R_{2n}^{-i}\,[\bar u^{i}\bar v^{j+1}]\,\beta_{\bar v}$, $i+j\ge1$ |
| `ephi`, `et`, `nu` | $R_N^{-i}\,[\bar u^{i}\bar v^j]$ of $\eta$, $\eta_{\phi^2}$ ($=\eta_t$ of CPV), $\nu$ | the same with $R_{2n}$ |

with $R_N=9/(N+8)$; every entry is a polynomial in $N$. The errors are statistical, to first order, from the
covariance of the sums of every order. $O(n)\times O(3)$ has the layout of $O(n)\times O(2)$ with $R_{3n}=9/(3n+8)$,
$U(n)\times U(m)$ that of PRV with $R=9/(2mn+8)$ and $\bar v=(m^2+4)v/3$ (below), at $n=1$, 2, 3, 4, 6, 8.
`generated/unum-pseudoeps.{json,txt}`: the pseudo-$\varepsilon$ series of $n^+(m,3)$, $m=2$, 3, 4, with their errors
(below). `generated/fixedpoints.{json,txt}`: the resummation of the other models (below). `generated/paper.txt`
echoes what `paper.py` wrote (not in its mode `fixedpoints`).

## $U(n)\times U(m)$

`unum.py` compares the series with the literature, checks the identities between our series, and makes the
pseudo-$\varepsilon$ series; its docstring gives every choice.

**Couplings.** In `UnxUm.json` the legs of the vertex are $(\Phi^\dagger,\Phi,\Phi^\dagger,\Phi)$ and $E_u=\tfrac13(\delta^a_P
\delta^i_P+\delta^a_Q\delta^i_Q)$, $E_v=\tfrac13(\delta^a_P\delta^i_Q+\delta^a_Q\delta^i_P)$, $P$, $Q$ the two pairings of a
$\Phi^\dagger$ with a $\Phi$, with the coefficients of the real components $\Phi=(\phi_1+i\phi_2)/\sqrt2$: on them
$\Gamma^{(4)}=8\pi m\,(u\,E_u+v\,E_v)$, $E_u$ the $S$ of $O(2mn)$. With $\delta/\delta\Phi=(\delta/\delta\phi_1-i\,\delta/
\delta\phi_2)/\sqrt2$ the pairing of two $\Phi^\dagger$ vanishes and a $\Phi^\dagger$–$\Phi$ pairing counts once, so that on
$(\Phi^\dagger_a,\Phi^\dagger_b,\Phi_c,\Phi_d)$ $\Gamma^{(4)}=(16\pi/3)\,m\,(u\,U+v\,V)$, with $U$, $V$ the form factors of
Butti, Pelissetto and Vicari (BPV03, their Eq. (3.4)): their couplings are $16\pi\bar u/(4+N^2)=(16\pi/3)u$, that is
$\bar u=(N^2+4)u/3$ and $\bar v=(N^2+4)v/3$ at $n=m=N$. The model files keep $\bar u=(mn+4)u/3$ for every $n$ (the
normalisation of $O(2mn)$) and $\bar v=(m^2+4)v/3$, a number at fixed $m$ (`rg.py` needs $R\,k$ and $k_v$ to be
numbers); Pelissetto and Vicari 2013 (PV13) use BPV03's at $N=2$, and $n^+(m,3)$ does not depend on them. The map
reproduces exactly all the one- and two-loop terms of BPV03 (check T9).

**$U(2)\times U(2)=O(4)\times O(2)$** (Basile, Pelissetto and Vicari 2005). With $\Phi=\sum_\mu z_\mu e_\mu$,
$e_\mu=(1,i\sigma_1,i\sigma_2,i\sigma_3)/\sqrt2$, $\mathrm{Tr}\,(\Phi^\dagger\Phi)^2=(\bar z z)^2-|zz|^2/2$; in the
real $4\times2$ matrix $\psi=\sqrt2(\mathrm{Re}\,z,\mathrm{Im}\,z)$ of `OnxOm.json`, $E_v$ of $U(2)\times U(2)$ is
$E_u/2-E_v$ of $O(4)\times O(2)$: $u_O=u+v/2$, $v_O=-v$, so $\beta_u=\beta_{u_O}+\beta_{v_O}/2$, $\beta_v=-\beta_{v_O}$ and
$F(u,v)=F_O(u+v/2,-v)$ for $\eta$, $\eta_{\phi^2}$, $\nu$. The two series, from the same integrals with exact weights
by two paths of the engine (the complex field summed over its arrangements, the real matrix), agree to rounding.

**The literature** (`../results/checks/groups/unum-literature.json`, every number read by a script from the LaTeX
source of the arXiv version, as typeset; their rounding, half a unit of the last digit, is the error, one unit for
PV13, which truncates): BPV03, $\beta_{\bar u}$, $\beta_{\bar v}$ of $U(N)\times U(N)$ to six loops as polynomials in $N$
(Eqs. (3.8), (3.9), Tables 1, 2) and at $N=4$ (Table 3, the same series typeset again); PV13, $\eta$ and $\eta_t$
($=\eta_{\phi^2}$) of $U(2)\times U(2)$ to six loops (Eqs. (A1), (A2)); Calabrese and Parruccini 2004 (CP04), the
pseudo-$\varepsilon$ series of $n^+(m,3)$, $m=2$, 3, 4, to $\tau^5$ (Eq. (17)), from the six-loop $\beta$ functions
of BPV03 for any $n$, $m$, never published. The coefficient of $\bar u\bar v^4$ in $\eta$ of PV13, printed
$+0.000956991$, has the opposite sign in our $U(2)\times U(2)$ and $O(4)\times O(2)$ series, with the same modulus: a
misprint, flagged in the file.

**Pseudo-$\varepsilon$.** The linear terms of both $\beta$ functions are multiplied by $\tau$, $u=\tau x$, $v=\tau y$,
and the fixed point and the $n$ at which the two fixed points $U^\pm$ meet (the determinant of the stability matrix
vanishes) are found order by order in $\tau$, from $n_0=5m+2\sqrt6\sqrt{m^2-1}$ (CP04); $\beta$ to degree $D$ gives
$n^+$ to $\tau^{D-2}$, here $\tau^9$. The input is $\beta_u$, $\beta_v$ as polynomials in $n$ (`rg.series` on the
polynomial sums). The errors come from 200 draws (seed 2026) of the sums of every order from the Gaussian of their
polynomial components (the covariance of `build/<model>/<order>.json`, factorised once per order after scaling to unit
variances, its null directions dropped), each giving its $c_k$: their standard deviation.

## The randomly diluted Ising model

It is the cubic model with $N\to0$ (replicas of an Ising spin; $u<0$, minus the variance of the disorder). At $M=1$
the $MN$ model of Pelissetto and Vicari 2000 (PV00) is the cubic one, and its couplings, $u=(16\pi/3)R_{MN}\bar u$,
$v=(16\pi/3)R_M\bar v$, $R_K=9/(8+K)$, are those of the cubic tables: `cubic-coefficients.json` at $N=0$ are its
series. PV00's six-loop tables (polynomials in $M$ and $N$, every term as typeset) are
`../results/checks/groups/pv-mn.tsv`, with the power of $M$ of each term in the column `factor` (1 at $M=1$); at
$M=1$ they equal those of CPV, typeset separately, within their rounding (check T9).

## Resummation of the cubic model

`resummation.py` resums the series of `rg.py` with the method of `../series/resum.py` (the Borel–Leroy transform with
conformal mapping, the same grid of $b$ and $\alpha$, the same criteria and errors), extended to two couplings as by
Carmona, Pelissetto and Vicari: every function is resummed along the ray $\bar v=z\bar u$ through the point, as a
series in $\bar u$, with their singularity $a(z)=a\,(R_N+z)$ ($z\ge0$). It finds the cubic fixed point (one
$(b,\alpha)$ for both $\beta$ functions), the eigenvalues $\omega_1>\omega_2$ of the stability matrix, $\eta$ and $\nu$,
at $N=2$, 3, 4 and $N\to\infty$; $\omega_2$ at the $O(N)$ fixed point and the marginal $N_c$; the Ising fixed point;
$\nu$ and $\eta$ at the cubic fixed point minus those at the $O(3)$ one; all at six to ten loops, with statistical
errors from 200 draws of the sums. Three exact controls: at $N=2$ the cubic fixed point is the Ising one mapped by
$(\bar u,\bar v)\to(\bar u+5\bar v/3,-\bar v)$; at the Ising fixed point $\omega_2=3-2/\nu_I$; for $N\to\infty$,
$\nu=\nu_I/(1-\alpha_I)$ and $\omega_2=\alpha_I/\nu_I$. As a cross-check, it applies also the procedure of Carmona,
Pelissetto and Vicari (averages over boxes of parameters) at six and ten loops. The docstring gives every choice.

## Resummation of the other models

`fixedpoints.py` resums the series of a model file at any point $(\bar u,\bar v)$ of the plane, with the procedure and
the code of `resummation.py` (the grid, the Newton method, the selection, the errors): a function at a point is the
value at $g=1$ of the series in $g$ of $F(g\bar u,g\bar v)$, whose Borel transform has its leading singularity at
$g=-1/A$, $A=(8\pi/A_{\rm inst})\max(q_1,q_2)$, $q_1$, $q_2$ the extreme effective quartic couplings of the vertex:
$u+v$ and $u+v/\min(n,m)$ for $U(n)\times U(m)$ (Butti, Pelissetto and Vicari, at $n=m$), $u$ and $u+v(1/\min(n,m)-1)$
for $O(n)\times O(m)$ (Pelissetto, Rossi and Vicari at $m=2$), $u+v$ and $u+v/N$ for the cubic model, where for
$\bar u>0$ it is the resummation of `resummation.py` along rays (Parruccini 2003 gives the singularity of
$O(n)\times O(m)$ for any $m$). Borel summable where $\rho=q_{\min}/q_{\max}\ge0$; the leading singularity is still
mapped for $-1<\rho<0$; nothing is resummed beyond. At the fixed points of the paper's figure (`SERIES`: $O(n)\times
O(2)$, the chiral points at $n=2$ to 8 and those with $\bar v<0$ at $n=2$ to 7; $O(n)\times O(3)$ with $\bar v<0$ at
$n=3$, 4, 5, 6, 8 and the zeros with $\bar v>0$ of $n=6$, 8; $U(2)\times U(2)$ on both sides, the point of Pelissetto
and Vicari 2013 with $\bar v>0$; $U(4)$, $U(6)$, $U(8)\times U(2)$; $U(3)\times U(3)$ with $\bar v<0$; $U(4)$, $U(6)$,
$U(8)\times U(3)$), at six to ten loops: the fixed point selected as for the cubic model, from the point
selected at the closest lower order (where there is none, from the published six-loop point, else from the centre of
the window, which is centred on the point at the first order where it appears), $\omega_1$, $\omega_2$, $\rho$, and
$\eta$, $\nu$ at every order where a point is selected (outside the summable region given for completeness, with
errors that can reach the size of the values; where the selection from
that start finds nothing, it is repeated from the mean of the zeros of the share); the share, the fraction of the 169
pairs $(b,\alpha)$ with integer $b$ and $\alpha$ at which the resummed $\beta$ functions have, at full truncation, a
common zero in the window whose stability matrix has both eigenvalues positive. The share does not depend on where a
search happens to start: at each pair the Newton method (abandoned outside the window enlarged by a quarter) is tried
from the point of the lower order, then, until one converges, from the zero found at the neighbouring pair
(continuation in the parameters), from the mean of the zeros of the previous order, from every cell of a $12\times12$
grid over the window in which both $\beta$ functions change sign (144 cells: more starts than the sixteen of the
exploration, and only where a zero is bracketed), and from the zeros of the neighbouring pairs again until no pair is
added. The stored run shows the shares converged in this: on seven series at every order (the point of Pelissetto and
Vicari, the chiral points of $O(2)$, $O(3)$, $O(6)$ and $O(8)\times O(2)$, $O(2)\times O(2)$ and $U(2)\times U(2)$ with
$\bar v<0$), the shares with grids of $18\times18$ and $24\times24$ cells, and with the window enlarged by half (with the
groups of its zeros: two fixed points in a window would show as a second stable zero at the same pair), are stored and
checked by T10. Two more blocks of the stored run, made from its series (`fixedpoints.py extra` adds them to a
stored run and leaves the rest as it was): `grid25`, the control of the grid of the parameters, the share of the
point of Pelissetto and Vicari and of the chiral points of $O(2)\times O(2)$ and $O(8)\times O(2)$ at every order
on the 625 pairs of the half-integer grid of the selection, by the same rule from the same starts in the same
window; and `apart`, at every order whose zeros fall into separate groups in the window, the pairs with stable
zeros in two groups (none: no share counts two fixed points). The mean of the zeros is kept, and the zeros
themselves for the point of Pelissetto and
Vicari; $n^+(2,3)$ from `unum-pseudoeps.json` by the recipe of Calabrese and Parruccini (Padé approximants at
$\tau=1$), with the statistical error from the draws of `unum.py pseudo` (the same draws, which need `build/unum2/`);
and four controls: $\bar v=0$ against the stored $O(N)$ points of the cubic run, $U(2)\times U(2)$ against
$O(4)\times O(2)$, the stored cubic fixed point, $O(2)\times O(3)$ against $O(3)\times O(2)$. No statistical draws for
the fixed points. The docstring gives every choice.

## Checks

The claims are checked by the T family of [`../checks/`](../checks/README.md):

| Id | What it shows |
|---|---|
| T1 | the weights are exact: at $v=0$ the ledger's $O(N)$ weights, the $N=1$, $N=2$ and $n=1$ identities, again in Python from the counts and against a brute-force contraction of the small classes; the sums of the orders it recomputes equal the stored ones; the stored run has no failed class |
| T2 | the one- and two-loop terms of CPV and PRV exactly; $v=0$ gives $O(N)$ ($O(2n)$) and $u=0$ Ising through the single-coupling algebra of `series/`; CPV's $N=1$ and $N=2$ identities; the polynomials in $N$ |
| T3 | agreement with CPV and PRV at three to five loops; at six loops CPV's $\beta$ is shifted from ours as it is from Phi4tools' |
| T4 | agreement with Phi4tools ($\beta$ to seven loops, $\eta$ and $\eta_{\phi^2}$ to eight); two misprints of its Table 4 |
| T5 | the generated files regenerated byte for byte, every model and the paper's seven files |
| T6 | the resummation: the exact controls ($N=2$, Ising, $N\to\infty$), the six-loop analysis of CPV with their procedure, the stored numbers |
| T7 | the engine: the group factors of `../theories/strands.py` (every class to five loops with four group files, the colour factors of SU($N$) and QED), and on b1–b6, h2–h6, c1–c6 the counts, the exact checks and the sums of the hard-wired counters, byte for byte |
| T8 | the general route: the general sums through `gsums.py order` equal the sums of the counters (b1–b6, h2–h6, c1–c6, cubic and $O(n)\times O(2)$, also with $m$ free) and give the same coefficients; `interp.py` reproduces the symbolic factor of every class it is tried on, exactly (modes `num`, `sym`, `all`; $U(n)\times U(m)$, $O(n)\times O(m)$, cubic); classes left out or out of memory, added back by `interp.py batch`, merge into the sums of the whole order |
| T9 | the other models: the stored general sums of $U(n)\times U(m)$ are those of the cluster run over every class of the ledger (checksums, classes, none failed), and so are the stored ten-loop orders of $O(n)\times O(2)$ and $O(n)\times O(3)$ (checksums, classes, none failed, every class passing both exact checks); the series of $U(n)\times U(m)$ and $O(n)\times O(3)$ obey their limits ($v=0$: $O(2mn)$, $O(3n)$; $n=1$: $O(2m)$ with $u+v$, PRV's factor $N-1$); agreement with BPV03 at three to five loops (the six-loop shift reported), with PV13 to six loops (one sign misprint), with CP04's pseudo-$\varepsilon$ series to its digits; $U(2)\times U(2)=O(4)\times O(2)$ and $O(2)\times O(3)=O(3)\times O(2)$ coefficient by coefficient; PV00's dilute Ising series against CPV's and our cubic ones at $N=0$; the exact checks of every class of $O(n)\times O(3)$ |
| T10 | the resummation of the other models: the controls ($\bar v=0$ against the cubic run and the paper's $O(N)$ values, $U(2)\times U(2)=O(4)\times O(2)$, $O(2)\times O(3)=O(3)\times O(2)$, the stored cubic point), every series of the figure in the stored run, started by the rule of the text; the stored table of the convergence of the shares in the starts and of the window, the control of the grid (one share on the 625 pairs live) and the test of the groups; the six-loop point of PV13 and its share, the share of $O(2)\times O(2)$ chiral at six loops with the finer scan, the points of $U(8)\times U(2)$ and $O(8)\times O(2)$ live; the statements of the paper on the stored run (stable in the order inside the summable region; shares falling outside, one growing; $n^+(2,3)$), every macro of `groupsfp.tex` |

## References

* J. M. Carmona, A. Pelissetto and E. Vicari, *The N-component Ginzburg–Landau Hamiltonian with cubic anisotropy: a
  six-loop study*, Phys. Rev. B 61 (2000) 15136, arXiv:cond-mat/9912115 (CPV).
* A. Pelissetto, P. Rossi and E. Vicari, *The critical behavior of frustrated spin models with noncollinear order*,
  Phys. Rev. B 63 (2001) 140414(R), arXiv:cond-mat/0007389 (PRV).
* G. Sberveglieri and G. Spada, *Phi4tools: compilation of Feynman diagrams for Landau–Ginzburg–Wilson theories*,
  JHEP 05 (2024) 073, arXiv:2311.12576 (Phi4tools).
* L. Ts. Adzhemyan, E. V. Ivanova, M. V. Kompaniets, A. Kudlis and A. I. Sokolov, *Six-loop ε expansion study of
  three-dimensional n-vector model with cubic anisotropy*, Nucl. Phys. B 940 (2019) 332, arXiv:1901.02754.
* S. M. Chester et al., *Bootstrapping Heisenberg magnets and their cubic instability*, Phys. Rev. D 104 (2021) 105013,
  arXiv:2011.14647.
* M. Hasenbusch, *Cubic fixed point in three dimensions: Monte Carlo simulations of the φ⁴ model on the simple cubic
  lattice*, Phys. Rev. B 107 (2023) 024409, arXiv:2211.16170.
* A. Pelissetto and E. Vicari, *Randomly dilute spin models: a six-loop field-theoretic study*, Phys. Rev. B 62 (2000)
  6393, arXiv:cond-mat/0002402 (PV00).
* R. D. Pisarski and F. Wilczek, *Remarks on the chiral phase transition in chromodynamics*, Phys. Rev. D 29 (1984) 338.
* A. Butti, A. Pelissetto and E. Vicari, *On the nature of the finite-temperature transition in QCD*, JHEP 08 (2003)
  029, arXiv:hep-ph/0307036 (BPV03).
* P. Calabrese and P. Parruccini, *Five-loop epsilon expansion for U(n) × U(m) models: finite-temperature phase
  transition in light QCD*, JHEP 05 (2004) 018, arXiv:hep-ph/0403140 (CP04).
* F. Basile, A. Pelissetto and E. Vicari, *The finite-temperature chiral transition in QCD with adjoint fermions*,
  JHEP 02 (2005) 044, arXiv:hep-th/0412026 (the map of $U(2)\times U(2)$ onto $O(4)\times O(2)$, in a footnote).
* A. Pelissetto and E. Vicari, *Relevance of the axial anomaly at the finite-temperature chiral transition in QCD*,
  Phys. Rev. D 88 (2013) 105018, arXiv:1309.5446 (PV13).
* L. Ts. Adzhemyan, E. V. Ivanova, M. V. Kompaniets, A. Kudlis and A. I. Sokolov, *Six-loop ε expansion of
  three-dimensional U(n) × U(m) models*, Nucl. Phys. B 975 (2022) 115680, arXiv:2104.12195.

# The integrator of the radial integrals of d3 and d4

The deterministic evaluation, in $d=3$, of the radial integrals of the expansion around the instanton that enter the
corrections $d_3$ and $d_4$. A *leaf* (a
point whose lines all go to one neighbour) is integrated out, by Gauss-Legendre quadrature on panels with the kernels
of the device program of [`../mpf/`](../mpf/README.md), into a radial function of its neighbour, tabulated per gauge
on a grid of $r$: the *leaf tables*, children first, which the sampler of the multi-point factors reads (`--leaf`);
and the integrals whose points reduce to one (the *one-point integrals*) are computed whole. Both translation gauges
(delta-delta, gaussian-delta) come from the same quadrature. What it accepts, refuses and returns is declared in
[`kinds.json`](kinds.json). Its outputs are the leaf bundle of every run of the instanton ledger and the ledger's
one-point integrals, `onept-*.txt.xz` of [`../../instanton/ledger/`](../../instanton/ledger/); the check is L24 of
[`../../checks/`](../../checks/), with `../mpf`. Like the rest of the expansion around the instanton, it is published
with the Letter, [`../../papers/letter/`](../../papers/letter/README.md).

    make                     # bin/rebar-integrate.radial (seconds)
    make -C ../../instanton/tropical table   # the kernel table of every run, build/s3-h025.bin (SHA-256 b6d86d4b... with the libm of the runs)
    bin/rebar-integrate.radial --tab TABLE --plan PLAN --q 24 --out LEAF --det ONEPT   # alone, it lists the options

`make info` prints the configuration; the program goes to `bin/` (`BIN`), which git ignores. The program includes the
kernels, the kernel table's reader and the interpolation of the leaf tables from [`../mpf/src`](../mpf/src/)
(`d3dev.h`, `kern.hpp`, `leaf.h`; `MPF`), and Philox and its configuration from
[`../tropical/include/rbar`](../tropical/include/) (`RBAR_INC`): token for token the files the CPU package compiled.
It is built with `-O2` and without `-march=native`, as the package built it (`LEAFFLAGS`).

The packages called the program `leafbuild`, the name it prints in its messages; the build makes `bin/leafbuild` a
link to `bin/rebar-integrate.radial`.

| Path | Content |
|---|---|
| `src/leafbuild.cpp` | The leaf tables of a plan (`T` lines, children first) and its one-point integrals (`D` lines): `rebar-integrate.radial --tab TABLE --plan PLAN --q 24 --out FILE --det FILE`, or sharded over a CPU cluster (`--ids`, `--have`, `--part`) |
| `plans/leafplan-d3.txt` | The one-point integrals of $d_3$ (2262 `D` lines, ids 3000000 + the $d_3$ id) on $d_4$'s tables; the global plan of $d_4$ (10483 tables, 30439 one-point integrals) is [`../../instanton/ledger/d4/inputs/leafplan-all.txt.xz`](../../instanton/ledger/d4/inputs/) |
| `tools/subplan.py`, `leafio.py`, `leafcmp.py` | A self-contained sub-plan (chosen tables with their descendants, renumbered, and the `D` lines on them); reading leaf files; comparing two of them table by table |
| `tools/lfcombine.py` | The combined tables of a reduction's recipe (`NAME = c r^p T<a> T<b> ... + ...`, node by node in both gauges), appended to a leaf file; the one-point integrals of tables and their values at given radii |
| `validation/node-*` | The node check of the CPU package: 9 tables of levels 1-4 and 40 one-point integrals of $d_4$'s plan (`node-plan.txt`), as built on the author's workstation (`node-ref.bin`, `node-ref-det.txt`, `node-ref-speed.txt`) |
| `kinds.json` | The declaration of the integrator (format `rebar-integrator 1`, as [`../tropical/kinds.json`](../tropical/kinds.json)): the plans it accepts, the tables, the gauges, the options, what it refuses |
| `IMPORTED.sha256` | The SHA-256 of every file above that came from a package (all but this README, `kinds.json` and the Makefile), as published: `sha256sum -c IMPORTED.sha256`. Their code is that of the packages (`rbar-d4leaf-cpu-2026-11-04`; `plans/leafplan-d3.txt` from `rbar-d4trop-gpu-eta-2026-11-06`; `tools/lfcombine.py` from `rbar-w1leaf2-cpu-2026-11-19`; `src/leafbuild.cpp` is the latter's with the lines it added laid out to the house conventions, the same tokens); in `src/leafbuild.cpp`, `plans/leafplan-d3.txt`, `validation/node-ref-det.txt`, `validation/node-plan.txt`, `tools/lfcombine.py` and `tools/leafio.py` the comments, and in `src/leafbuild.cpp` a message, were rewritten before publication, so their hashes differ from the packages' `PACKAGE.sha256`. The headers of `../mpf/src` are in `../mpf/IMPORTED.sha256` |

A plan line `T id kappa weight selfloops lines nr2 ndot children` is a table: its leaf's weight and self-loops, its
lines to the neighbour, the powers of $(x-y)^2$ and $\hat x\cdot\hat y$, and its own leaves (earlier tables); the table
holds $F_g=f_g\,e^{\kappa r}$. A line `D id weight selfloops` is a one-point integral, whose weight may hold tables
`T<k>`. The one-point file has a line `id I_dd I_gd` per `D` line.

## The runs

The leaf bundle of every run, `leafbundle-d4leaf-q24` (`764f2a53...`: the 10483 tables and the one-point integrals of
$d_4$ and $d_3$), was built on the CPU nodes of a cluster by the package `rbar-d4leaf-cpu-2026-11-04` (`a82d8714...`),
level by level of the plan's tree, at Gauss order 24 on a grid of step $h/3$ of the kernel table of step $h=0.025$
(`../../instanton/tropical`'s `table 3 160 177 0.025 65 OUT --c 1`); the one-point integrals on the finer kernel
tables (the ledger's `onept-h0125`, `onept-h00625`, `onept-a129`) by `rbar-d4leaf-tab-cpu-2026-11-05` (`1b695b0f...`)
with the same `leafbuild.cpp`. The records of these runs are in the instanton ledger (`orders.json`: `bundle`,
`cpu_package`, `leaf_package`); [`../mpf/README.md`](../mpf/README.md) lists every package.

The reduced units of the ledger (its parts `w1`, `w1s` and their comparisons `w1-h025`, `w1s-h025`;
[`../../instanton/ledger/README.md`](../../instanton/ledger/README.md), 'Reduced units') read leaf tables of their own:
the plans of the two reductions (`instanton/tools/w1-reduce.py`, `w1-plan.py`; the parts' `inputs/w1-plan.txt.xz`,
`w1-recipe.txt.xz` and `w1s-...`), built by `rbar-w1leaf-cpu-2026-11-19` and `rbar-w1leaf2-cpu-2026-11-19` on the kernel
table extended to $r=24$ (`make -C ../../instanton/tropical table-r24`, `build/s3-h025-r24.bin`, SHA-256 `5e5f910b...`)
and on the kernel table of the runs (`build/s3-h025.bin`), the combined tables of the recipe appended by
`tools/lfcombine.py`; their one-point integrals are the parts' `onept-r24.txt.xz` and `onept-h025.txt.xz`. These plans
add the weight `r` (the tables of $l=1$, a dot with the neighbour), the lines `HL`, `HLT` (`L` and `L_T` minus the free
propagator: the leaves of the subG0 terms) and the line `R` (the free sunset with its counterterm, applied as
$(Rf)(x)=\int d^3z\,G_0(z)^3[f(x+z)-f(x)]$, by a quadrature of the shell around $x$ minus its value at $x$); check L29
tests them on known answers.

## Validation

Check L24 builds tables 0, 1, 2 of the global plan and every one-point integral of $d_4$ and $d_3$ on them (33 + 33),
which reproduce the ledger's values bitwise but for the last bits of two (relative 2.5e-15), and table 2 the
workstation's reference (`validation/node-ref.bin`) bitwise (the check accepts 1e-12 relative: another compiler or
libm changes the last bits); with `REBAR_L24_FULL=1` also the node check of
`validation/` (its 9 tables and 40 one-point integrals, against the reference and the ledger). The sampler of
`../mpf` then runs on these tables.

What it cannot redo on a workstation: the whole leaf bundle (10483 tables, about 18 CPU-hours on a cluster; the bundle
itself, 161 MB of tables, is not distributed).

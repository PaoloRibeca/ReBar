# The integrator of the multi-point factors of d3 and d4

The Monte Carlo evaluation, in $d=3$, of the *multi-point factors* (MPFs) of the fourth correction $d_4$ and of the
second computation of $d_3$, with leaf integration: connected integrands of 2 to 8 points, sampled in replicas
(independent runs of the same integral) by the tropical sampler (Hepp sectors of a free surrogate graph rooted at the
centre of the instanton, the propagators from the table of their partial-wave sums), after every *leaf* (a point whose
lines all go to one neighbour) has been integrated out by quadrature into a radial table of its neighbour, by
[`../radial/`](../radial/README.md). Both translation gauges (delta-delta, gaussian-delta) come from the same samples.
What it accepts, refuses and returns is declared in [`kinds.json`](kinds.json). The runs are parts of the instanton
ledger, [`../../instanton/ledger/`](../../instanton/ledger/) (d3, d4, the reduced units w1 and w1s with their companions
on the kernel table of the runs, and the cured parts), assembled by
[`../../instanton/tools/ledger-assemble.py`](../../instanton/tools/); the checks are L19 (the ledger) and L24 (this
program and `../radial`) of [`../../checks/`](../../checks/). Like the rest of the expansion around the instanton, it is
published with the Letter, [`../../papers/letter/`](../../papers/letter/README.md).

The sampler of [`../../instanton/tropical/`](../../instanton/tropical/) made the first computation of $d_3$ (its runs
in [`../../instanton/data/`](../../instanton/data/), its checks L12, L13, L15 to L17). The host reference and the
device program here are that sampler's, extended: 8 points, 20 surrogate lines and 6 mixture components on the
device, a compact subset table, classes adapted in host batches of
bounded memory (`--hostmem`), and the leaf tables (`--leaf`, read by the device program, the emulated device and the
host reference alike).

## The surrogate of the sunset (`--rsurr`)

An R line (the sunset $G_0^3$ with its counterterm, between an *anchor* and a *mover*; the integrand takes it in its
symmetric form about the anchor) is one free line, $1/\rho$, in the default surrogate, which the sunset's
$1/\rho^3$ dominates wherever the mover meets another point tied to it: the weights of the keys with an R line have
a tail of index 1.25 to 2 (1.1 to 1.7 measured), an infinite
variance. `--rsurr K` changes the surrogate of the keys with an R line, and nothing else:

| K | The surrogate of an R line | Tail index of the weights |
|---|---|---|
| 0 (default) | one line | 1.25-2 (infinite variance) |
| 1 | two lines between anchor and mover | 1.5-3 |
| 2 | two lines, and a line from the anchor to every other point tied to the mover by a line of the integrand; in a subtracted (subG0) term the artificial root line at the anchor instead of vertex 0 | 3 (finite variance, infinite fourth moment) |

The surrogate is built on the host (`trop3p.cpp`'s `surrogates()`, which the driver shares) and reaches the device as
the class's lines and subset table, so that the device program (`d3dev.h`, `cuda/d3cuda.cu`) is unchanged; the lines
grow by 2 to 4 per key (at most 14 of the device's 20) and a subG0 term keeps one mixture component per distinct pair
of points of the integrand.  With K > 0 the driver records the option: the settings line of `results.txt` ends in `,
R: rsurr K` (what the ledger's merge compares with a part's `sampler`), a new `state.txt` starts with the line `#
d3prod state; settings: ...`, `run.log` says it, and a state file of another surrogate is refused.  With K = 0 nothing
is written and nothing differs: the programs reproduce the earlier ones, bit for bit on the machine that recorded the
reference and to the round-off of the libm (within 1e-12 relative) on another (check L24).  The integrals with a
sunset of $d_3$ and $d_4$ were sampled again with K = 2 into the ledger's cured parts
([`../../instanton/ledger/README.md`](../../instanton/ledger/README.md), 'Cured parts').

    make                     # bin/rebar-integrate.mpf-cpu (emulated device), bin/rebar-integrate.mpf-ref (reference)
    make -C ../../instanton/tropical table   # the kernel table of the runs, build/s3-h025.bin (SHA-256 b6d86d4b... with the libm of the runs)
    make -C ../../instanton/tropical table-r24   # its extension to r = 24, of the runs of the reduced units
    make -C ../radial        # bin/rebar-integrate.radial, the leaf tables and the one-point integrals (seconds)
    make gpu                 # bin/rebar-integrate.mpf-gpu (CUDA; NVCC, HOSTCXX, CUDA_ARCH = 90, MINBLOCKS = 4)
    python3 -I -B ../../checks/L24_mpf_sampler.py     # the check (REBAR_L24_FULL=1: more of everything)

`make info` prints the configuration; the products go to `bin/` and `build/` (`BIN`, `BUILD`), which git ignores. Philox
and its configuration come from [`../tropical/include/rbar`](../tropical/include/) (`RBAR_INC`: the integrator of the
ten-loop series, `integrators/tropical`, not `instanton/tropical`), byte for byte the `include/rbar` of the packages.

## The names of the programs

The packages that made the runs called the programs by other names, which the programs still print in their logs
(`d3prod: ...` in `run.log`). The build makes those names links to the present programs, so that the commands of
the packages and of the logs still run:

| Name in the packages | In the repository | What it is |
|---|---|---|
| `d3prod` | `rebar-integrate.mpf-cpu` | the production driver, the device emulated on the host |
| `d3prod-gpu` (`-mb4`, `-mb8`: `TAG`) | `rebar-integrate.mpf-gpu` | the same with the CUDA device program |
| `trop3p` | `rebar-integrate.mpf-ref` | the host reference |

The leaf builder `leafbuild` is [`../radial/`](../radial/README.md)'s `rebar-integrate.radial`.

| Path | Content |
|---|---|
| `src/trop3p.cpp` | The host reference: the sampler and the integrand in $d=3$ with the kernel table and the leaf tables, every feature of the lists; a program of its own (`rebar-integrate.mpf-ref KEYS OUT --d 3 --tab TABLE [--leaf FILE] [options]`) |
| `src/d3dev.h`, `src/leaf.h` | The device program and the interpolation of the leaf tables (the same operations in the same order, compiled by nvcc with `--fmad=false` and on the host as an emulated device); `../radial` compiles them too |
| `src/d3prod.cpp`, `backend.h`, `emu.cpp`, `emu_impl.h`, `cuda_stub.cpp`, `cuda/d3cuda.cu` | The production driver (`rebar-integrate.mpf-cpu --list FILE --tab TABLE [--leaf FILE] [options]`; alone it lists the options): start-up self-test of every class (device against the host reference's `sample()` per sample, bitwise on the emulated device), refcheck, rounds of replicas checkpointed class by class (`OUT/state.txt`) and resumable, plan files, rate probe |
| `src/kern.hpp` | The propagators $L$, $L_T$ of the $d=3$ instanton from the kernel table (built by `../../instanton/tropical`'s `table`); `../radial` compiles it too |
| `tools/leafcheck.py` | The tables a list uses are in a leaf file, finite and not zero (run before every job) |
| `kinds.json` | The declaration of the integrator (format `rebar-integrator 1`, as [`../tropical/kinds.json`](../tropical/kinds.json)): the units and keys it accepts, the tables, the gauges, the options, what it refuses |
| `validation/rsurr0-states.txt` | The state lines of check L24's runs (d) and (e) made by the programs before the option `--rsurr` (the sources of `rbar-d4trop-gpu-eta-2026-11-06` and `rbar-w1core-gpu-2026-11-19`) on the emulated device of the machine that recorded it: the reference against which L24 shows that the option off changes nothing |
| `IMPORTED.sha256` | The SHA-256 of every file above that came from a package (all but this README, `kinds.json`, the Makefile and `validation/`): `sha256sum -c IMPORTED.sha256` |

The key of a unit is that of `../../instanton/tropical` (`n|weights|lines|r2|sub|dots`), with leaf tables among the
weights: a factor `T<k>` is table k of the global leaf plan. A list line is `id class samples cmax key`, the samples
being those of all the replicas.

## The runs and the packages that made them

The programs were sent to the GPU and CPU clusters as self-contained packages, each with a `PACKAGE.sha256` that every
job checked before anything else (`package: PACKAGE.sha256 OK` in every `launch.log`). The sources here and in
`../radial` are those packages' code (`d3prod.cpp` and `trop3p.cpp` from `rbar-d4sunset-gpu-2026-11-21`, which adds to
them the option `--rsurr`, off by default; the device program and `leafcheck.py` from `rbar-d4trop-gpu-eta-2026-11-06`,
whose `d3prod.cpp` is the sunset package's without the option, as is the `trop3p.cpp` of `rbar-w1core-gpu-2026-11-19`,
which adds to the eta package's one weight, `r` (the leaf tables of $l=1$ of the reduced units); `leafbuild` and the
other tools and the validation data of `../radial` from `rbar-d4leaf-cpu-2026-11-04`, whose `src/d3dev.h`, `kern.hpp`
and `leaf.h` are those here; `../radial/plans/leafplan-d3.txt` is the eta package's `manifest/leafplan-d3.txt`;
`../radial/src/leafbuild.cpp` is the program of `rbar-w1leaf2-cpu-2026-11-19` with the lines it adds laid out to the
house conventions, token for token the same code). `IMPORTED.sha256` holds the SHA-256 of the files as published. Their
code is that of the packages below; in sixteen files (every source here but `tools/leafcheck.py`, and `../radial`'s
`src/leafbuild.cpp`, `plans/leafplan-d3.txt`, `validation/node-ref-det.txt`, `validation/node-plan.txt`,
`tools/lfcombine.py`, `tools/leafio.py`) the comments, and in three of them (`src/d3prod.cpp`, `src/trop3p.cpp`,
`../radial/src/leafbuild.cpp`) a few messages, were rewritten before publication, so their hashes differ from the
packages' `PACKAGE.sha256`.

| Package (tarball SHA-256) | What it ran | The sources here |
|---|---|---|
| `rbar-d4trop-gpu-pilot-2026-11-03` (`0444113...`) | the H200 pilot of $d_4$ | `src/`, `cuda/` and `include/rbar` were frozen here |
| `rbar-d4trop-gpu-prod-2026-11-04` (`978760a2...`) | `20261105-d4-seed2001` (63143 MPFs, replicas 0-31, four H200s) and `20261105-d3-seed1001` (2030 MPFs, replicas 0-31) | the pilot's, unchanged (`IMPORTED.sha256` of the package) |
| `rbar-d4trop-gpu-eta-2026-11-06` (`b6cb2cef...`) | `20261106-d4-seed4001`, `-seed6001`, `20261108-d4-seed8001`, `-seed10001` (the 2755 MPFs that carry the error of $d_4(\eta)$, 16 replicas each, replicas 32-95) | the production's: `src/`, `cuda/`, `include/` and the Makefile byte for byte |
| `rbar-d4trop-gpu-table-2026-11-05` (`478e14c2...`) | the paired kernel-table run (seed 3001) of `../../instanton/ledger/d4/tablecorr-d4.txt.xz` | not here: its `d3prod.cpp` adds to the self-test a digest of each class's samples (host side, 24 lines) and a `ktabcheck.cpp`; the device program is the same |
| `rbar-d4leaf-cpu-2026-11-04` (`a82d8714...`) | the leaf bundle `leafbundle-d4leaf-q24` (`764f2a53...`, every run's): the 10483 tables and the one-point integrals of $d_4$ (30439) and $d_3$ (2262), the ledger's `onept-h025.txt.xz` | `../radial`: `src/leafbuild.cpp` (`acdc5acc...`: the pilot's builder, its numerical code unchanged, with the sharded build), `tools/`, `validation/` |
| `rbar-d4leaf-tab-cpu-2026-11-05` (`1b695b0f...`) | the bundles on the finer kernel tables, the ledger's `onept-h0125`, `onept-h00625`, `onept-a129` | the same `leafbuild.cpp` |
| `rbar-d3eta-gpu-2026-11-18` (`959f2fbf...`) | `20261118-d3-seed70001` (877 MPFs of $d_3$, replicas 32-47) | none: the sources here come from the packages above and below |
| `rbar-w1leaf-cpu-2026-11-19` (`9b5ffbdc...`) | the leaf tables (4496) and one-point integrals (12020) of the first reduction of the ledger's units, on the kernel table extended to $r=24$ and on the production's: the ledger's parts `w1`, `w1-h025` (`onept-r24`, `onept-h025`) | its `leafbuild.cpp` builds the weight `r` and the lines `HL`, `HLT`; `rbar-w1leaf2-cpu-2026-11-19`'s builds them bitwise alike |
| `rbar-w1leaf2-cpu-2026-11-19` (`349f320d...`) | the same for the second reduction (6791 tables, 11633 one-point integrals; parts `w1s`, `w1s-h025`) | `../radial/src/leafbuild.cpp` (the line `R` added; laid out as above), `../radial/tools/lfcombine.py` |
| `rbar-w1core-gpu-2026-11-19` (`597aa630...`) | `20261119-w1-seed80001` and `20261119-w1-h025-seed80001` (the 7991 cores of the first reduction, replicas 0-7, on the two kernel tables with the same samples) | `src/trop3p.cpp` (the weight `r`) |
| `rbar-w1core2-gpu-2026-11-19` (`78e3f794...`) | `20261119-w1s-seed81001` and `20261119-w1s-h025-seed81001` (the 1376 cores of the second, likewise) | the same `trop3p.cpp` |
| `rbar-d4prec-gpu-2026-11-20` (`9d20149a...`) | `20261120-d4-seed90001` (6381 MPFs of $d_4$, replicas 96-111), `20261120-w1-seed91001` and `20261120-w1s-seed92001` (96 and 19 cores of the two reductions, replicas 8-23, on the kernel table extended to $r=24$) | `src/` and `cuda/` byte for byte |
| `rbar-d3gdiff-gpu-2026-11-20` (`f09e8716...`) | `20261120-d3-seed93001` (628 MPFs of $d_3$, replicas 48-63) and `20261120-w1-seed94001` (108 cores of the first reduction, replicas 24-39, on the extended table) | `src/` and `cuda/` byte for byte |
| `rbar-d4sunset-gpu-2026-11-21` (`f366057d...`) | the four runs of the cured parts `d4-rsurr2`, `d3-rsurr2`, `w1-rsurr2`, `w1s-rsurr2` (the 424 integrals with a sunset R, `--rsurr 2`, replicas 112-127, 64-79, 40-55, 24-39) | `src/d3prod.cpp`, `src/trop3p.cpp` (the option `--rsurr`); every other file byte for byte |
| `rbar-d4refine-gpu-2026-11-22` (`a89b2bb1...`) | `20261122-d4-seed100001` (15332 MPFs of $d_4$, the keys in their most reduced form, replicas 128-143) and `20261123-w1-seed102001` (2823 cores of the first reduction, replicas 56-71) | none: the sources here come from the packages above |

The production tarball that ran is `978760a2...`, which the ledger's `orders.json` records: its `tools/bundle.sh`
prints the "kappa and size OK" of the jobs' `launch.log`.

The runs used the kernel table of step $h=0.025$ (`../../instanton/tropical`'s `table 3 160 177 0.025 65 OUT --c 1`,
the table of every run of $d_2$ and $d_3$), the sampler settings `mode A mu 0.4 soft 0.5 adapt 3 lamcap 1, subG0:
subnu artv 0 mart 1`, the leaf tables at Gauss order 24 on a grid of step $h/3$, and replica r of unit i the Philox
key of (SEED + r, FNV-1a of its key). On the H200s, `d3prod-gpu` ran every class after its start-up self-test (1024
samples per class against the host reference, within the GPU's libm), with a refcheck of every 16th unit; the device
program was compiled with nvcc 12.1 for sm_90 (`MINBLOCKS` 4 and 8, the faster chosen by a rate probe).

## Validation

Check L24 verifies the hashes of the two `IMPORTED.sha256`, builds the programs of this directory and of
`../radial`, and then, on a workstation:

- builds tables 0, 1, 2 of the global plan with `rebar-integrate.radial` and every one-point integral of $d_4$ and
  $d_3$ on them (33 + 33), which reproduce the ledger's values (built on the CPU nodes of the runs) bitwise but for the
  last bits of two (relative 2.5e-15), and table 2 the workstation's reference bitwise (the check accepts 1e-12
  relative: another compiler or libm changes the last bits); with `REBAR_L24_FULL=1` also
  the node check of `../radial/validation/`;
- runs `rebar-integrate.mpf-cpu` on the emulated device, with those tables, on one MPF of every class of both lists
  that needs no other table (the start-up self-test and the refcheck: bitwise equal to the host reference);
- reruns replica 0 of nine MPFs of the production runs of $d_4$ and $d_3$ with their seed and samples: the state
  lines equal the H200's in the archive of the runs (outside git) to about 1e-14 relative (the GPU's libm), the
  counts exactly;
- samples ten MPFs with light tails afresh, with independent seeds, and compares the estimates with the ledger's;
- with the option off: the state lines of the last two runs, every field but the device and wall seconds, against
  those of the programs before the option (`validation/rsurr0-states.txt`, recorded on one machine from
  the sources of `rbar-d4trop-gpu-eta-2026-11-06` and `rbar-w1core-gpu-2026-11-19`): bitwise there, within 1e-12
  elsewhere (another libm changes the last bits only);
- with `--rsurr 2`: the start-up self-test of the MPFs of the third item, bitwise against the host reference with the
  cured surrogate, and the refcheck; the settings recorded (`results.txt`, the `#` line of `state.txt`) and a state of
  the other surrogate refused; four triangles with a sunset whose exact values the ledger holds (8 replicas of
  $2\times10^5$ samples) within five standard deviations and 2% of their values.

The emulated device runs of the order of 1e5 samples per second on two threads of a busy workstation, against 1.5e8
to 4e8 on an H200 (the rate probes of the runs).

What it cannot redo on a workstation: the GPU build (`make gpu` needs nvcc, its ptxas numbers are in the packages'
logs).

## Not imported

The packages' launchers, submission and merge scripts, run summaries and plans, and their validation scripts and
logs are not distributed. Of their data, the ledger keeps the lists of the runs and the global plan in
[`../../instanton/ledger/*/inputs/`](../../instanton/ledger/), and `../../instanton/tropical` rebuilds the kernel table
(bit for bit with the libm of the runs, to the last bits with another); the arithmetic of their assemblers (`d3asm.py`,
`d4asm.py`) is that of [`../../instanton/tools/ledger-assemble.py`](../../instanton/tools/).

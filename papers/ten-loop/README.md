# Ten-loop fixed-dimension renormalization-group functions of three-dimensional φ⁴ theories with O(N), cubic, O(n)×O(m) and U(n)×U(m) symmetry from distributed GPU-accelerated parametric integration

By P. Ribeca. The paper presents the method, the series of $\beta$, $\eta$ and $\nu$ of the $O(N)$ model to tenth order
(eleventh for $\beta$) with those of the cubic, $O(n)\times O(m)$ and $U(n)\times U(m)$ models, and the critical
exponents that they give.

**Status: [arXiv:2610.39307](https://arxiv.org/abs/2610.39307).** `main.pdf` is the build of these sources. This
repository is the paper's Supplemental Material: [`../../SUPPLEMENTAL.md`](../../SUPPLEMENTAL.md) says where each item is.

## Layout

| Path | Content |
|---|---|
| `main.tex`, `sections/` | The paper (`main-onecolumn.tex`: a single-column layout) |
| `generated/` | The numbers, the tables and the bodies of the figures, written by [`../../series/`](../../series/README.md) and, the files `groups*.tex`, by [`../../groups/`](../../groups/README.md); do not edit by hand |
| `references.bib` | The bibliography |
| `Makefile`, `latexmkrc` | Build, with [`../tex/`](../tex/) on the search path |
| `arxiv.sh` | Assembles the package of the sources for arXiv |

## Reproducing the paper from the stored data

The statistics of every graph are in the [ledger](../../ledger/README.md). From the root of the repository:

    make -C series            # generated/: the series of the O(N) model, the exponents, the tables and the figures (5 minutes)
    make -C groups            # generated/groups*.tex: the models with two couplings (about 10 CPU-hours the first time)
    make -C papers/ten-loop   # main.pdf (latexmk)

`make` rebuilds only what is older than its sources. The files are stored in the repository, so each step can be run
without the ones before it.

## Computing the integrals again

The ledger grows with every run, and a new run needs only a few commands:

    make -C graphs check                        # the generator; the lists through 8 loops, regenerated and checked
    make -C integrators/tropical VARIANTS=e20   # the integrator, with a CUDA toolkit also for GPUs
    series/rebar-refine.sh --bin integrators/tropical/bin/rebar-integrate.tropical-gpu-e20 --seconds 14400
    make -C series                              # the series with the new run

`rebar-refine.sh` spends the time given, here four hours, on the order that needs it most, and merges the run into the
ledger; `--order b8` names an order, and `rebar-integrate.tropical-cpu-e20` runs on the CPU. The build `e20`, for
integrands of up to 20 lines, is the one that ten loops need. How the ledger pools and validates the runs is in
[`../../doc/LEDGER.md`](../../doc/LEDGER.md), and how to send one in [`../../CONTRIBUTING.md`](../../CONTRIBUTING.md).

## Checks

The text cites the checks of its claims as "[check G2]", and the appendix "Reproducibility" lists them; they are the
checks G, I, N, S and T of [`../../checks/`](../../checks/README.md). S2, S4 and T5 regenerate the files of `generated/` and
compare them with the stored ones:

    python3 checks/run.py S2 S4 T5

Python 3.12 and later, whose `sum()` is compensated, change the last digits of some of these files: for a comparison byte for
byte use Python 3.6 to 3.11.

# From Instanton Fluctuations to High-Order Perturbation Theory in Three Dimensions

By P. Ribeca, L. T. Giorgini, U. D. Jentschura, E. M. Malatesta, T. Rizzo, G. Parisi and J. Zinn-Justin (REVTeX 4.2).
The Letter reports the first four corrections to the large-order behaviour of the renormalization-group functions β, η
and η_φ² of the three-dimensional O(N) model, computed by an expansion around the instanton to five loops, and joins
them to the ten-loop series of [`../ten-loop/`](../ten-loop/).

**Status: [arXiv:2612.22268](https://arxiv.org/abs/2612.22268).** `main.pdf` is the build of these sources.

## Layout

| Path | Content |
|---|---|
| `main.tex` | The Letter, with its End Matter |
| `generated/` | The numbers and tables of the text (`values.tex`, `tableone.tex`, `tabletwo.tex`) and the body of Fig. 2 (`ratiosfig.tex`), written by [`../../instanton/letter.py`](../../instanton/letter.py) from the data of [`../../instanton/`](../../instanton/); do not edit by hand |
| `figures/contractions.mp` | Fig. 1, in MetaPost |
| `references.bib` | The bibliography |
| `Makefile` | Build, with [`../tex/`](../tex/) on the search path |

## Building and checking

From the root of the repository the Letter is rebuilt from the stored data in five steps
([`../../instanton/README.md`](../../instanton/README.md) says how long each takes and where every number is stored):

    make -C instanton generated/d1-d3.json   # d1, from the stored integrals in d = 3
    make -C instanton ledger                 # d3 and d4 assembled again from the instanton ledger
    make -C instanton higher                 # d2 and the continuations of the ratios with d1 to d4
    make -C instanton letter                 # generated/: the numbers, the rows of Tables I and II, the body of Fig. 2
    make -C papers/letter                    # main.pdf (pdflatex, bibtex, MetaPost with ../feyncad, epstopdf)

The check [`../../checks/L38_letter.py`](../../checks/L38_letter.py) regenerates `generated/` and compares it byte for
byte, verifies that every generated number is used and that no number is typed in the text, and recomputes the
statements of the text on the corrections and the continuations.

## The checks of the End Matter

The paragraph "Checks" of the End Matter, statement by statement:

| Statement | Data | Checks |
|---|---|---|
| The assembly reproduces the exact corrections in zero dimensions, as rational numbers | `instanton/data/exact-d0-*.json*` | L9 ($d_1$ to $d_3$), L22 ($d_4$) |
| ... and those of the one-dimensional model, from its perturbative series, to about $10^{-15}$ | `instanton/data/exact-d1*.json*`, `integrals-d1.json`, `d3-integrals-d1.txt.xz`, `d4-integrals-d1.txt.xz` | L4 ($d_1$), L10 ($d_1$ to $d_3$), L23 ($d_4$), L26 (the assembly) |
| The third correction was sampled twice | `instanton/generated/d3-d3.json` (the first sampling, `instanton/tropical/`), `instanton/data/d3-leaf-d3.json` (the second, the instanton ledger) | L12, L19 |
| ... and takes the same value in four gauges of the translations | `instanton/generated/d3-gauges.json` | L27 |
| The fourth correction, with independent samples of part of its multi-point integrals | `instanton/data/d4-d3.json`, `instanton/ledger/d4/` (seven runs) | L19 |
| The numbers, the tables and Fig. 2 | `generated/` | L38 |

The determinants were computed independently in two ways: one by our program
`../../instanton/numerics/integrals.cpp`, and one by L. T. Giorgini and U. D. Jentschura, using their own code. The
results of their computation are stored in `../../series/data/instanton-d3.json`.

# Supplemental Material

This repository is the Supplemental Material of the paper *Ten-loop fixed-dimension renormalization-group
functions of three-dimensional φ⁴ theories with O(N), cubic, O(n)×O(m) and U(n)×U(m) symmetry from distributed GPU-accelerated parametric integration* (P. Ribeca;
[arXiv:2610.39307](https://arxiv.org/abs/2610.39307), [PDF](papers/ten-loop/main.pdf)). This file says where each item listed in the paper's appendix "Data and code
availability" is. Everything here is regenerated from the ledger by `make -C series`, and check S2 verifies that
the paper's numbers are what the ledger gives ([`checks/`](checks/README.md)).

## The numbers

| What | File | Format |
|---|---|---|
| The coefficients of $\beta$, $\eta$, $\eta_{\phi^2}$ and $\nu$ in $\bar u$ at $N = 0$–4, with their errors | [`series/generated/coefficients.json`](series/generated/coefficients.json) | JSON; a readable summary in `coefficients.txt` |
| The numerator polynomials $p_{X,k}(N)$ of the paper's Eq. (7), with the covariance of all their coefficients | [`series/generated/polynomials.json`](series/generated/polynomials.json), [`polynomials.tsv`](series/generated/polynomials.tsv) | JSON and TSV; dated copy in [`results/coefficients/2026-10-18/`](results/coefficients/2026-10-18/README.md), which describes the format |
| The per-order sums $B_L$, $H_L$, $C_L$ at $N = 1$ and as polynomials in $N$, with their errors and the record of every run | [`ledger/orders.json`](ledger/orders.json) | JSON ([`doc/LEDGER.md`](doc/LEDGER.md)) |
| The pooled statistics of every graph class | [`ledger/<kind><L>/`](ledger/README.md) | TSV: `stats-*.tsv` (registers), `weights-*.tsv` (exact weights) |
| The resummed exponents, with the parameter scans and the benchmarks with their sources | [`series/generated/resum.txt`](series/generated/resum.txt), [`papers/ten-loop/generated/exponents.tex`](papers/ten-loop/generated/exponents.tex) | text, LaTeX macros |
| Route B: the bare sums at eight and nine vertices and the comparison with route A | [`results/checks/routeb/runs/`](results/checks/README.md), [`papers/ten-loop/generated/routes.tex`](papers/ten-loop/generated/routes.tex) | the six runs (xz-compressed JSON); the comparison as LaTeX macros and the body of Table XV |
| Route B at ten vertices, for the tenth order | [`results/checks/routeb10/runs/`](results/checks/README.md) | the three sums merged from their 32 shards (xz-compressed JSON) |
| The large-order test and the large-$N$ test | [`series/generated/largeorder.txt`](series/generated/largeorder.txt), [`series/generated/polynomials.txt`](series/generated/polynomials.txt) | text |
| The models with two couplings (cubic, at $N=0$ the randomly diluted Ising model; $O(n)\times O(2)$, $O(n)\times O(3)$; $U(n)\times U(m)$ at $m=2$, 3, 4, 6): the per-order sums with their covariances, the coefficients with their errors at fixed $N$ and as polynomials in $N$ | [`groups/generated/`](groups/README.md) | JSON (`<group>-sums.json`, `<group>-coefficients.json`); readable tables in `<group>-coefficients.txt` |
| The resummation of the cubic model: fixed points, stability matrices, exponents, $N_c$, the exact controls and the procedure of Carmona, Pelissetto and Vicari | [`groups/generated/cubic-resummation.json`](groups/generated/cubic-resummation.json), [`cubic-resummation.txt`](groups/generated/cubic-resummation.txt) | JSON and text (`make -C groups resummation`) |
| The pseudo-$\varepsilon$ series of $n^+(m,3)$ of $U(n)\times U(m)$, $m=2$, 3, 4, with their errors | [`groups/generated/unum-pseudoeps.json`](groups/generated/unum-pseudoeps.json), [`unum-pseudoeps.txt`](groups/generated/unum-pseudoeps.txt) | JSON and text (`make -C groups pseudoeps`) |
| The resummation of $U(n)\times U(m)$ and $O(n)\times O(m)$ at the fixed points of the paper's figure ($m=2$, 3): positions, stability matrices, $\eta$ and $\nu$ at every selected point, shares (with the tests of their convergence in the starts, of the window and of the grid of the parameters, and of the groups of their zeros), $n^+(2,3)$, the controls | [`groups/generated/fixedpoints.json`](groups/generated/fixedpoints.json), [`fixedpoints.txt`](groups/generated/fixedpoints.txt) | JSON and text (`make -C groups fixedpoints`) |
| The sums of the weights of $U(n)\times U(m)$ with $n$ and $m$ symbolic, every class, as made on a CPU cluster, with the summary of the run and the checksums | [`results/checks/groups/gsums/UnxUm/`](results/checks/README.md) | xz-compressed JSON (`groups/gsums.py`) |
| The ten-loop four-point sums of $O(n)\times O(2)$ and $O(n)\times O(3)$, every class with its exact checks, as made on a CPU cluster, with the summary of the run and the checksums | [`results/checks/groups/orders/`](results/checks/README.md) | xz-compressed JSON (`groups/gsums.py stored`) |
| The published series compared with ours: the cubic, $O(n)\times O(2)$, $U(n)\times U(m)$ and dilute Ising models | [`results/checks/groups/`](results/checks/README.md) | TSV, and JSON for $U(n)\times U(m)$ |
| Every table body and number of the paper | [`papers/ten-loop/generated/`](papers/ten-loop/generated/) | LaTeX macros, written by `make -C series` (`groups*.tex` by `make -C groups`, `largeorderfig.tex` a stored copy from the companion paper on the large-order behaviour) |

## The items of the paper's appendix

1. **Graph lists**: [`graphs/lists/`](graphs/README.md) (the generator's output, $\Gamma^{(4)}$ and $\Gamma^{(2)}$ to
   ten loops, with self-loops for the checks, and $\Gamma^{(2)}$ without self-loops at eleven) and
   [`integrators/tropical/data/lists/`](integrators/tropical/data/lists/README.md) (the Nickel lists the integrator reads, with weights and
   flags). The $O(N)$ polynomials of the classes are in the ledger (`weights-*.tsv`). The lists taken from Phi4tools
   carry its MIT licence notice (`LICENSE-Phi4tools.txt`).
2. **Per-class results**: [`ledger/`](ledger/README.md) (format 3: [`doc/LEDGER.md`](doc/LEDGER.md)). The output of
   every run as received (about 1 GB) is too large for the repository and is not distributed with it;
   `series/rebar-merge.py --replay` rebuilds the ledger from it, the registers bit for bit and the statistics of the
   orders within $10^{-9}$ relative (another Python or libm moves their last digits).
3. **Run records**: [`results/checks/`](results/README.md) (the reference data and inputs of the checks, among them
   the route-B runs and the tables of the replica ensembles), [`results/coefficients/`](results/README.md) (dated
   snapshots of the derived series). The complete records of the campaigns (reports, logs, environment records) are
   kept outside the public repository.
4. **Series**: [`series/`](series/README.md): the tools that validate and pool the runs and derive everything above.
5. **Other symmetry groups**: [`groups/`](groups/README.md): the tensor weights of every class for the cubic,
   $O(n)\times O(2)$, $O(n)\times O(3)$ and $U(n)\times U(m)$ models (`rebar-forge.groups`, C++17 and OpenMP, checked by
   `groupweights`), their RG functions, the resummation of the cubic and of the other models and the
   pseudo-$\varepsilon$ series of $U(n)\times U(m)$, `make -C groups`; the sums of $U(n)\times U(m)$ made on a CPU cluster are in
   [`results/checks/groups/gsums/`](results/checks/README.md), the ten-loop four-point sums of $O(n)\times O(2)$ and
   $O(n)\times O(3)$ made on a CPU cluster in [`results/checks/groups/orders/`](results/checks/README.md).
6. **Large order**: the paper's figure of the large-order ratios is the figure of $\beta$ of the companion paper on
   the large-order behaviour, stored as data in `papers/ten-loop/generated/largeorderfig.tex`; the program that
   computes it, `largeorderfig.py` of [`instanton/`](instanton/README.md), is public with the Letter on the same
   corrections ([`papers/letter/`](papers/letter/README.md)).
7. **Theories**: [`theories/`](theories/README.md) and [`transformations/`](transformations/README.md): the rules of the
   theory and the index structure of the models as files, the graph generator and the program of the group factors
   that read them, and the rules of the subtractions as data.
8. **Checks**: [`checks/`](checks/README.md): one script per claim of the paper, `make -C checks`; the last results
   in [`checks/REPORT.md`](checks/REPORT.md).
9. **Code**: [`integrators/tropical/`](integrators/tropical/README.md) (the integrator, C++17 and CUDA from one source, with its
   self-tests; its CPU golden references are in [`results/checks/golden-cpu/`](results/checks/README.md)) and
   [`graphs/`](graphs/README.md) (the graph generator and the list tools).

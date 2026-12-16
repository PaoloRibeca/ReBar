# The GPU sampler of the four-loop integrals of d3, and the table of the propagators

This is the first sampler, which made the first computation of $d_3$ (`../generated/d3-d3.json`). The sampler of
$d_4$, which also computed $d_3$ again with leaf tables, is [`../../integrators/mpf/`](../../integrators/mpf/README.md)
with [`../../integrators/radial/`](../../integrators/radial/README.md), and the Letter quotes that second $d_3$
(`../data/d3-leaf-d3.json`, assembled from the ledger). This directory also builds the table of the propagators that
every integrator of $d_3$ and $d_4$ reads (`build/s3-h025.bin`, and `build/s3-h025-r24.bin` for the reduced units of
the ledger); checks L12, L13, L15 to L17 and L36 run its programs or read its lists, and checks L24, L29 and L30 build
its table.

The Monte Carlo evaluation, in $d=3$, of the four-loop integrals around the instanton (relative order $t^3$; $s^3$ in
the Letter) that enter the third correction $d_3$: 404 multi-point integrals of three to six points (6 to 15
dimensions), those whose skeleton (the graph without its leaves and with its two-valent points contracted) has at least
three points, and 3888 low-point ones, the multi-point factors of the integrals whose skeleton has one or two points,
which may also carry Y lines (three propagators between two points minus their free part), R lines (the sunset with its
counterterm), factors $(x_i-x_j)^2$ and $\hat x_i\cdot\hat x_j$, and self-loops $H=L-G_0$. Each is sampled in 32
replicas by a tropical sampler (Hepp sectors of a free surrogate graph rooted at the centre of the instanton, the
propagators from a table of their partial-wave sums). Both translation gauges (delta-delta, gaussian-delta) come from
the same samples, so that the gauge check $d_3(\mathrm{dd})-d_3(\mathrm{gd})=0$ has the small error of a difference. The
runs of November 2026 (H200 GPUs) are stored in [`../data/`](../data/) and assembled by
[`../higher/d3.py`](../higher/d3.py); the checks are L12 (the totals) and L13 (this program) of
[`../../checks/`](../../checks/).

    make                 # bin/d3prod (emulated device), bin/trop3p (host reference), build/s3-h025.bin (table, 2 s)
    make table-r24       # build/s3-h025-r24.bin: the same table extended to r = 24 (241 nodes), of the reduced units of the ledger
    make gpu             # bin/d3prod-gpu (CUDA; NVCC, HOSTCXX, CUDA_ARCH = 90, MINBLOCKS = 4)
    make package         # build/rbar-d3trop-gpu.tar.gz: the self-contained package for a GPU cluster

| Path | Content |
|---|---|
| `src/trop3p.cpp` | The host reference: the sampler and the integrand (d = 1 with the closed-form Poeschl-Teller kernels, d = 3 with the table), every feature of the two lists; a program of its own (`trop3p KEYS OUT [options]`) |
| `src/d3dev.h` | The device program (the same operations in the same order, compiled by nvcc with `--fmad=false` and on the host as an emulated device) |
| `src/d3prod.cpp`, `backend.h`, `emu.cpp`, `emu_impl.h`, `cuda_stub.cpp`, `cuda/d3cuda.cu` | The production driver: start-up self-test (device against `trop3p` per sample, bitwise on the emulated device), refcheck, rounds of replicas checkpointed class by class (`OUT/prod/state.txt`), Neyman re-plan, resumption |
| `src/kern.hpp`, `src/table.cpp` | The propagators $L$, $L_T$ of the $d=3$ instanton from a table of $R_2=L-G_0-WK_2-H_s$ on $(r,r',\sin\theta/2)$, built by `table` from the partial waves of [`../numerics/inst.cpp`](../numerics/) (`table 3 160 177 0.025 65 OUT --c 1`; SHA-256 `b6d86d4b...` with the libm of the runs, the table of the runs) |
| `lists/prod.txt`, `lists/low.txt`, `lists/pilot.txt` | The integrals the GPUs ran (id, class, prior samples, largest coefficient, key `n|weights|lines|r2|sub|dots`), from the manifests `../data/d3-manifest-*.json.xz`; `pilot.txt` (id, class, samples, key, without the largest coefficient: `d3prod` does not read it), the 15 integrals of the first GPU run, whose outputs for the 11 integrals of $d_2$ are `../data/d2-multipoint-gpu-d3.txt.xz` |
| `tools/merge.py` | The summary of one multi-point run (per integral and class; the totals are `../higher/d3.py`'s) |
| `tools/manifest.py`, `lowlist.py`, `lowdet.py`, `lowplan.py` | How the manifests, the deterministic part (`../data/d3-det.json`) and the prior allocation were made: from the regrouped term list (`../higher/generate.py regroup`; `REBAR_TERMS`, default `../generated/higher`), the quadrature of the one-point factors and radial moments (`../higher/eval_d3`, jobs written by `lowlist.py job` and `lowdet.py job`) and the priors of the allocation (`tools/priors/`: the variances measured on CPU for the integrals of `lists/pilot.txt`, the cost model, and $d_3$ at $w^{(3)}=0$ with its sensitivities, `sens3-d3.txt`); the outputs go to `REBAR_TROPICAL_OUT` (default this directory: `manifest/`, `lists/`, `cpu/`, `det.json`). Check L16 rebuilds the manifests and `d3-det.json` this way; `lowplan.py` needs an emulated pilot run |
| `d3prod-launch.sh`, `d3low-launch.sh`, `*.sbatch` | The launchers on a GPU node, run from the unpacked package of `make package` (they check its `PACKAGE.sha256`): build, rate probe of the variants, production, results tarball |

The key of an integral: `n` points; weights per point (`1`, `Phi`, `xdPhi` = $r\Phi'$, `x2` = $r^2$, `rPhi`, products
with `*`); lines `i-jT` with T = `L`, `LT` (and `H`, `HT` self-loops, `Y<abc>`, `R` in the low list); `r2` pairs;
`sub` (1: $\prod K-\prod G_0$); `dots` ($\hat x_i\cdot\hat x_j$ factors).

## Validation

The check L13 builds everything here, holds the table to that of the GPU runs (by its fingerprint, within $10^{-15}$ of
the largest entry of each part: another libm changes the last bits of some entries; bitwise, with the SHA-256 above,
with the libm of the runs), runs the emulated device on a sample of both lists (with `REBAR_L13_FULL=1` on all 4292
integrals: the start-up self-test, per-sample weights and Hepp-sector hashes bitwise equal to `trop3p`'s, and the
refcheck) and compares `trop3p` in $d=1$ with the exact values of the same integrals (`../higher/eval2_d1.cpp`). Check
L17 compares `trop3p` in $d=3$ with the deterministic quadrature on 39 components of $d_2$ (three loops) that carry
every feature of the four-loop integrals ($\chi^2$ = 101.5/96 and 71.6/92; the runs are stored in
`../data/d3-sampler-quadrature.txt.xz`, and a quarter of them is recomputed); check L16 rebuilds the manifests and the
deterministic part with `tools/`. The nvcc host pass was also compared with the emulated device; on the H200s every run
passed its start-up self-test against the host reference. The table is also that of the Monte Carlo integrals of $d_2$
(`../higher/qmc.cpp`, which compiles `src/kern.hpp`, check L15) and the input of the integrators of $d_4$,
[`../../integrators/mpf/`](../../integrators/mpf/README.md), this sampler with leaf tables, and
[`../../integrators/radial/`](../../integrators/radial/README.md) (checks L24 and L29) and
[`../../integrators/waves/`](../../integrators/waves/README.md) (check L30).

## Running on a GPU cluster

`make package`, copy `build/rbar-d3trop-gpu.tar.gz`, then on the cluster (`CUDA_MODULE`, `NVCC`, `HOSTCXX` as the
site needs):

    tar xzf rbar-d3trop-gpu.tar.gz && cd rbar-d3trop-gpu
    sed "s/@PART@/<gpu partition>/; s|@GRES@|gpu:nvidia_h200:1|" d3low.sbatch > j.sbatch    # the low-point chain; d3prod.sbatch: multi-point
    id=$(FIRST=0 LAST=4 SCALE=0.25 OUTDIR=out-0 sbatch --parsable --export=ALL j.sbatch)
    for k in 0 1 2 3 4 5 6; do FIRST=$((4 + 4 * k)) LAST=$((8 + 4 * k)) PLAN=out-0/prod/plan.txt \
      OUTDIR=out-$((k + 1)) sbatch --export=ALL --dependency=afterok:$id j.sbatch; done

Each job leaves `OUT/*-results.tar.gz`; their `prod/state.txt`, in the order of the jobs, are the stored runs
(`## <run>` and the file, `xz -9`) of `../data/d3-gpu-multipoint.txt.xz` and `d3-gpu-low.txt.xz`. The runs of
November 2026, on H200s: multi-point, five jobs (7.7 hours of device time, 6.8e12 samples); low-point, a first job of
replicas 0-3 at a quarter of the prior and seven of 4 replicas each (12.9 hours of device time, 1.06e13 samples).
The table of step $h=0.025$ is that of every run. The change of each integral when the table is refined to the
continuum was measured on 2026-11-02 by a separate package, `rbar-d3trop-gpu-table-2026-11-02` (the device program
of `d3prod` unchanged, with several tables in device memory, and a driver `d3tab`, kept outside the repository): every
integral of $d_2$ and $d_3$ sampled again, with the same keys and samples, on the tables of steps $h$, $h/2$, $h/4$
and of step $h$ with twice the angular nodes, in four jobs of one H200 each. The merged result is
`../data/d3-gpu-table.txt.xz`, with its provenance in the header; `../higher/d2.py` and `d3.py` add the correction
to every integral, and check L18 rebuilds its totals.

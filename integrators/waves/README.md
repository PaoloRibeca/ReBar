# The deterministic integrator in partial waves

The deterministic evaluation, in $d=3$, of multi-point integrals of the expansion around the instanton whose kernels are
diagonal in the angular momentum $l$: rings of points joined by single propagators ($L$, $L_T$: the $\Delta_{\rm L}$,
$\Delta_{\rm T}$ of the Letter), with radial weights and leaf tables, and the triangles with a sunset, two points of
weight 1 tied to each other by the sunset $R$ and each by a line $\mathcal L$ ($L$ or $L_T$) to a third point $x$, whose
two points give the line dressed with the sunset at coincidence, $D(x)=(\mathcal LR\mathcal L)(x,x)$. Every kernel is
invariant under a common rotation, $K(x,y)=\sum_l\frac{2l+1}{4\pi}K_l(r,r')P_l(\hat x\cdot\hat y)$, and the radial
kernels of [`../../instanton/numerics`](../../instanton/numerics/) (`inst.cpp`, `Fluct`: the same as for the integrals
of $d_1$ to $d_3$) are semiseparable, $K_l(r,r')=g_{0,l}(r_<,r_>)\sum_tc_ta_t(r_<)b_t(r_>)$, so that a ring splits into
the orderings of its radii, in each of which the nested integral is a chain of cumulative integrals scaled by powers of
the free functions $i_l$, solved by spectral integration panel by panel ($i_l$ and $k_l$ are never formed, so that any
$l$ is safe). $R$ is translation invariant, $R(p)=B(p)-B(0)$, $B$ the free sunset bubble, and its partial waves are
distributions: $D$ is computed in momentum space, $D(r)=\frac1{2\pi^2}\int p^2dp\,R(p)\sum_l(2l+1)U_l(r,p)^2$ with the
plane-wave responses $U_l=\mathcal L_l\,j_l(p\,\cdot)$, only localized sources ever integrated on the grid; its free
part is $D_0=-\ln(4/3)/(128\pi^3)$, its first order in the potential is done in position space through the spectral form
of the sunset, $R(p)=-\frac1{16\pi^2}\int_9^\infty ds\,\sigma(s)\,p^2/(s(s+p^2))$, $\sigma=(\sqrt s-3)/(2\sqrt s)$, and
the rest, which falls like $p^{-8}\ln p$, is integrated to $p\le P$.

Its outputs are the exact values of the triangles with a sunset of the instanton ledger, which replace their sampled
estimates in $d_3$, $d_4$ and the reduced units (the ledger's parts d3, d4 and w1;
[`../../instanton/ledger/README.md`](../../instanton/ledger/README.md), 'Exact values'); its check is L30 of
[`../../checks/`](../../checks/). Like the rest of the expansion around the instanton, it is published with the
Letter, [`../../papers/letter/`](../../papers/letter/README.md).

    make                                     # bin/rebar-integrate.waves-sunset, -ring, -check (a minute)
    tools/waves-jobs.py sunset JOBS          # the jobs of the triangles with a sunset, from the ledger
    bin/rebar-integrate.waves-sunset OUT -P 60 -f 8 -t 1 -j JOBS RES_A     # resolution A (about 25 minutes)
    bin/rebar-integrate.waves-sunset OUT -P 40 -f 6 -t 1 -j JOBS RES_B     # resolution B (about 10 minutes)
    tools/waves-exact.py JOBS RES_A RES_B DIR                              # DIR/exact-sunset-PART.txt per part

`make info` prints the configuration; the programs go to `bin/` (`BIN`), which git ignores. A program run without
arguments lists its options. The exact values are taken from A, with the error of each value, per gauge, the larger of
A's own (the change of its $p$ integral from $3P/4$ to $P$) and $|A-B|$; one thread per run makes the results the same
byte for byte on every run (`-t` splits the $p$ nodes, and the order of the sums with them).

| Path | Content |
|---|---|
| `src/pw.hpp` | The setup (the instanton, the kernels of $M$ and $M_T$ per partial wave, the free functions at the nodes), the kernels' terms per gauge, the scaled cumulative integrals, the apply $K_lf$, the ring of $n$ points in partial wave $l$, the tails in $l$ (fits in powers of $l+1/2$, summed with Hurwitz zeta functions) |
| `src/jobs.hpp` | The job lines: the coincident kernels $H(x,x)$, the radial weights ($\Phi^k$, $x^2$, $r\Phi'$, $r\Phi$, $r$, $H$, $H_T$ and tables), the leaf tables of one line and of two lines without dots (the bubbles) |
| `src/sunset.cpp` | `rebar-integrate.waves-sunset`: $D(x)$ for $L_\perp$ (dd), $L_{\rm orth}$ (gd) and $L_T$, the integrals $\int d^3x\,w\,D$ of the triangles with a sunset (`D` lines), the rings of two points with a dressed line (`E` lines), two points tied by $R$ alone (`Q` lines) |
| `src/ring.cpp` | `rebar-integrate.waves-ring`: rings of single lines (`R` lines) and one-point integrals (`P` lines), the sum over $l$ with its tail |
| `src/check.cpp` | `rebar-integrate.waves-check`: the known answers of the foundations (`free`: the free functions against `__float128`; `kern`: the kernels against Gel'fand--Yaglom, the table of the propagators and the stored integrals of $H$; `grid`: two radial grids; `brute`: one partial wave of a ring against brute-force quadrature; `apply`: $K_lf$ against a direct quadrature and against `Fluct::apply`) |
| `src/leafbin.hpp` | The stored leaf tables (`../mpf/src/leaf.h`'s format), read whole, for `-T` of the rings |
| `tools/waveslib.py`, `waves-jobs.py`, `waves-exact.py` | The ledger's plans and the tables computed here, the job files (`sunset`; `rings`: the validation sample of check L30), the exact values per part with their provenance |

A job file has `T id weight selfloops line ndot children` lines (a leaf table, children first), `D tag weight
selfloops line sub` (a triangle with a sunset: the apex's weight and self-loops, the line `L` or `LT`, `sub 1` for
$D-D_0$), `R tag n w_0 .. w_n-1 k_0 .. k_n-1` (a ring) and `P tag weight selfloops` (a one-point integral); a result
line is `tag g value err tail S`, per gauge (0 dd, 1 gd). The tables of a part are numbered by its own plan: those of
d3 and d4 by d4's plan, those of w1 and w1s from 1000000 and 2000000; a weight with a combined table of a reduction's
recipe is a sum of jobs, one per term (`tag:k`).

What the integrator computes, and what it does not: tables of one line (recursively) and bubbles closed at a leaf, rings
of single lines and the dressed line $D$. Products of kernels inside a chain (the triangle with a doubled side), the
lines $Y$, the free propagator $G_0$ and the subtracted $H=L-G_0$ as lines of a table, and $R$ inside a table are not
diagonal in $l$ or not built: the triangles with a sunset whose tables hold them stay sampled (`waves-jobs.py sunset`
lists them with the reason).

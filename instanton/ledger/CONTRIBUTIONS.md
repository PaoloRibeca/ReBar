# The contributions of the instanton ledger

Written by `instanton/paper.py` from `instanton/generated/instanton-runs.json`
(`tools/ledger-assemble.py --runs`): do not edit by hand. Check L19 recomputes every number in it from the
registers.

Per contribution to the parts d3 and d4 (those of the parts derived from them, the reduced units and the cured
parts, are in `orders.json`): the part, the multi-point factors (MPFs) it covers, its replicas per MPF, its
samples, its device time on H200 GPUs, and the merge test against the contributions before it on the MPFs they
share, the chi^2 per MPF of the pulls of the two estimates, in the delta and in the Gaussian gauge of the
translations.

| Contribution | Part | MPFs | Replicas | Samples | Hours | chi^2/n (delta, Gaussian) |
|---|---|---:|---:|---:|---:|---|
| `20261105-d3-seed1001` | d3 | 2030 (all) | 32 | 1.92e+12 | 1.7 | - |
| `20261118-d3-seed70001` | d3 | 877 | 16 | 5.67e+12 | 5.1 | 1.06, 1.04 |
| `20261120-d3-seed93001` | d3 | 628 | 16 | 2.81e+13 | 19.7 | 1.04, 1.00 |
| `20261105-d4-seed2001` | d4 | 63143 (all) | 32 | 6.02e+12 | 8.5 | - |
| `20261106-d4-seed4001` | d4 | 2755 | 16 | 2.22e+12 | 3.9 | 1.05, 1.03 |
| `20261106-d4-seed6001` | d4 | 2755 | 16 | 2.22e+12 | 3.9 | 1.03, 1.06 |
| `20261108-d4-seed8001` | d4 | 2755 | 16 | 2.22e+12 | 3.9 | 1.02, 1.06 |
| `20261108-d4-seed10001` | d4 | 2755 | 16 | 2.22e+12 | 3.9 | 1.11, 1.09 |
| `20261120-d4-seed90001` | d4 | 6381 | 16 | 1.33e+13 | 16.7 | 1.03, 1.03 |
| `20261122-d4-seed100001` | d4 | 15332 | 16 | 6.43e+13 | 78.1 | 1.06, 1.06 |

Totals: d3, 3 contributions, 3.57e+13 samples, 26.5 hours; d4, 7 contributions, 9.25e+13 samples, 118.9 hours.

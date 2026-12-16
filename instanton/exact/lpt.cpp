/*
    lpt.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The ground-state energy of the O(N) anharmonic oscillator H = -(1/2)
    nabla^2 + (1/2) r^2 + (g/24) r^4 to order g^K, exactly, by
    logarithmic perturbation theory in the radial variable: a method
    independent of on_series.cpp, whose E0 it must reproduce. With psi =
    exp(-W(r)), y = W' satisfies the Riccati equation
      y^2 - y' - (N-1) y/r = r^2 + 8 nu r^4 - 2E,   nu = g/96,
    and with y = r + sum_k nu^k w_k, w_k = r P_k(r^2), P_k = sum_(j=0)^k
    c_(k,j) s^j, order k reads
      2 c_(m-1) - (2m+N) c_m = R_m   (m = 1..k+1, c_(k+1) = 0),
      2 E_k = N c_0,
    where R(s) = -s sum_(i=1)^(k-1) P_i(s) P_(k-i)(s) + 8 delta_(k1) s^2.
    The c_(k,j) and 2 E_k are integers in nu (every division by 2 is
    checked to be exact); the products are polynomial products (FLINT
    fmpz_poly), so that 300 orders take less than a minute. At N = 0, E0 vanishes
    identically, as in on_series.

    usage:
      lpt N K
    prints "E0 k p/q", the coefficient of g^k (k = 0..K), as on_series's
    .exact.txt does. Exit status 0, 1 on bad usage, 2 if a division is
    not exact. K = 300: 30 to 50 s per N.

    This program was designed and developed by the author(s),
    with the assistance of the following AI tool(s):
      2026 Claude (Anthropic).
    The final logic and implementation were reviewed and verified in
    their entirety by the author(s).

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

#include <flint/flint.h>
#include <flint/fmpq.h>
#include <flint/fmpz.h>
#include <flint/fmpz_poly.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char **argv) {
  if (argc != 3 || atol(argv[1]) < 0 || atol(argv[2]) < 1) {
    fprintf(stderr, "usage: lpt N K   (N >= 0, K >= 1)\n");
    return 1;
  }
  const slong n = atol(argv[1]), K = atol(argv[2]);
  std::vector<fmpz_poly_struct> p(K + 1);
  for (auto &x : p) fmpz_poly_init(&x);
  fmpz_poly_t s, t;
  fmpz_poly_init(s);
  fmpz_poly_init(t);
  fmpz_t r, c, d;
  fmpz_init(r);
  fmpz_init(c);
  fmpz_init(d);
  fmpq_t e;
  fmpq_init(e);
  printf("# O(%ld) anharmonic oscillator, ground-state energy by logarithmic perturbation theory, "
    "K = %ld\n", (long)n, (long)K);
  printf("E0 0 %ld%s\n", (long)(n % 2 ? n : n / 2), n % 2 ? "/2" : "");
  for (slong k = 1; k <= K; k++) {
    // s = sum_(i=1)^(k-1) P_i P_(k-i)
    fmpz_poly_zero(s);
    for (slong i = 1; 2 * i < k; i++) {
      fmpz_poly_mul(t, &p[i], &p[k - i]);
      fmpz_poly_add(s, s, t);
    }
    fmpz_poly_scalar_mul_ui(s, s, 2);
    if (k % 2 == 0) {
      fmpz_poly_sqr(t, &p[k / 2]);
      fmpz_poly_add(s, s, t);
    }
    // R_m = -[s^(m-1)] s (+ 8 at m = 2 for k = 1); solve from the top: c_k = R_(k+1)/2,
    // c_(m-1) = (R_m + (2m+N) c_m)/2
    fmpz_zero(c);
    for (slong m = k + 1; m >= 1; m--) {
      fmpz_poly_get_coeff_fmpz(r, s, m - 1);
      fmpz_neg(r, r);
      if (k == 1 && m == 2) fmpz_add_ui(r, r, 8);
      fmpz_mul_ui(d, c, 2 * m + n);
      fmpz_add(d, d, r);
      if (!fmpz_divisible_si(d, 2)) {
        fprintf(stderr, "lpt: order %ld, m = %ld: the division by 2 is not exact\n", (long)k,
          (long)m);
        return 2;
      }
      fmpz_divexact_ui(c, d, 2);
      fmpz_poly_set_coeff_fmpz(&p[k], m - 1, c);
    }
    // E_k in g = (2 E_k in nu)/(2 96^k), 2 E_k = N c_0
    fmpz_mul_ui(r, c, n);
    fmpz_set_ui(d, 96);
    fmpz_pow_ui(d, d, k);
    fmpz_mul_ui(d, d, 2);
    fmpq_set_fmpz_frac(e, r, d);
    char *str = fmpq_get_str(nullptr, 10, e);
    printf("E0 %ld %s\n", (long)k, str);
    flint_free(str);
  }
  fflush(stdout);
  for (auto &x : p) fmpz_poly_clear(&x);
  fmpz_poly_clear(s);
  fmpz_poly_clear(t);
  fmpz_clear(r);
  fmpz_clear(c);
  fmpz_clear(d);
  fmpq_clear(e);
  return 0;
}

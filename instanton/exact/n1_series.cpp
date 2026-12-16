/*
    n1_series.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The series of on_series.cpp for N = 1, the anharmonic oscillator H =
    p^2/2 + x^2/2 + (g/24) x^4 - h x (m0 = 1), computed independently:
    in the oscillator basis, in plain rational arithmetic (FLINT fmpq),
    and with the series algebra over the rationals. Its output must equal
    that of on_series 1 K byte for byte.

    Basis. The unnormalized oscillator states |n) = (a+)^n |0): a+|n) =
    |n+1), a|n) = n|n-1), H0|n) = (n + 1/2)|n), (n|m) = n! delta_nm, X = a
    + a+ = sqrt(2) x, X|n) = |n+1) + n|n-1), W = x^4/24 = X^4/96, so that
    every component is rational.
    Rayleigh-Schroedinger with intermediate normalization psi_0 = 1:
      E^(k) = (W psi^(k-1))_0,
      n psi^(k)_n = -(W psi^(k-1))_n + sum_(j=1)^(k-1) E^(j) psi^(k-j)_n
    (n >= 2 even). In the odd sector, where H - E0 is invertible order by
    order, u1 = (H - E0)^-1 X psi and u2 = (H - E0)^-1 u1; in the even
    sector the reduced resolvent of b = X u1, (H - E0) w = b - beta psi
    with w_0 = 0, which fixes beta^(k) = b^(k)_0 - (W w^(k-1))_0 (=
    <psi|b>/<psi|psi>, checked). Then, with Npsi = <psi|psi>,
      S1 = <X psi|u1>,  S2 = <u1|u1>,  S3 = <u1|u2>,
      S4 = <b|w> - beta <psi|w>,
    and Gamma2, Z, W4, Gamma4, Gamma21, beta, eta and eta_phi2 as in
    on_series.cpp, with nk = 3/8.

    usage:
      n1_series K PREFIX
    writes PREFIX.exact.txt and PREFIX.json (series.h). Exit status 0, 1
    on bad usage or output, 2 if a check fails. K = 250: 12.5 minutes on
    one core, 0.3 GB; K = 40: about 1 s.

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

#include <flint/fmpq_vec.h>
#include <flint/fmpz.h>
#include <flint/fmpz_vec.h>
#include <cstdlib>
#include <string>
#include <vector>
#include "series.h"

static slong g_k;
static fmpz *g_fact; // n!
static std::vector<fmpq *> g_e; // g_e[k]: the coefficient of g^k of the energy

typedef std::vector<fmpq *> Orders; // a vector-valued series: one basis vector per order
static slong len_psi(slong k) { return 4 * k + 1; }
static slong len_odd(slong k) { return 4 * k + 2; }
static slong len_even(slong k) { return 4 * k + 3; }

// y[0..n] = X v[0..n-1]: (X v)_m = v_(m-1) + (m+1) v_(m+1).
static void apply_x(fmpq *y, const fmpq *v, slong n) {
  fmpq_t t;
  fmpq_init(t);
  for (slong m = 0; m <= n; m++) {
    if (m >= 1) fmpq_set(y + m, v + m - 1); else fmpq_zero(y + m);
    if (m + 1 < n && !fmpq_is_zero(v + m + 1)) {
      fmpq_mul_ui(t, v + m + 1, m + 1);
      fmpq_add(y + m, y + m, t);
    }
  }
  fmpq_clear(t);
}
// W v = X^4 v/96, of length n + 4.
static fmpq *apply_w(const fmpq *v, slong n) {
  fmpq *a = _fmpq_vec_init(n + 1), *b = _fmpq_vec_init(n + 2), *c = _fmpq_vec_init(n + 3),
    *y = _fmpq_vec_init(n + 4);
  apply_x(a, v, n);
  apply_x(b, a, n + 1);
  apply_x(c, b, n + 2);
  apply_x(y, c, n + 3);
  fmpz_t d;
  fmpz_init_set_ui(d, 96);
  for (slong m = 0; m < n + 4; m++) fmpq_div_fmpz(y + m, y + m, d);
  fmpz_clear(d);
  _fmpq_vec_clear(a, n + 1);
  _fmpq_vec_clear(b, n + 2);
  _fmpq_vec_clear(c, n + 3);
  return y;
}
// (a|b) = sum_n a_n b_n n!, over n = par, par + 2, ...
static void ip(fmpq_t r, const fmpq *a, slong na, const fmpq *b, slong nb, int par) {
  fmpq_t t;
  fmpq_init(t);
  fmpq_zero(r);
  const slong n = na < nb ? na : nb;
  for (slong i = par; i < n; i += 2) {
    if (fmpq_is_zero(a + i) || fmpq_is_zero(b + i)) continue;
    fmpq_mul(t, a + i, b + i);
    fmpq_mul_fmpz(t, t, g_fact + i);
    fmpq_add(r, r, t);
  }
  fmpq_clear(t);
}
// The Cauchy product S_k = sum_j (A^(j)|B^(k-j)), k = 0..K, as a polynomial; sym: A = B.
static void cauchy(fmpq_poly_t s, const Orders &a, slong (*la)(slong), const Orders &b,
    slong (*lb)(slong), int par, bool sym) {
  fmpq_t t, c;
  fmpq_init(t);
  fmpq_init(c);
  fmpq_poly_zero(s);
  for (slong k = 0; k <= g_k; k++) {
    fmpq_zero(c);
    for (slong j = 0; sym ? 2 * j < k : j <= k; j++) {
      ip(t, a[j], la(j), b[k - j], lb(k - j), par);
      fmpq_add(c, c, t);
    }
    if (sym) {
      fmpq_add(c, c, c);
      if (k % 2 == 0) {
        ip(t, a[k / 2], la(k / 2), b[k / 2], lb(k / 2), par);
        fmpq_add(c, c, t);
      }
    }
    fmpq_poly_set_coeff_fmpq(s, k, c);
  }
  fmpq_clear(t);
  fmpq_clear(c);
}
// (H - E0) U = SRC in the odd sector.
static void solve_odd(Orders &u, const Orders &src) {
  fmpq_t s;
  fmpq_init(s);
  fmpz_t nn;
  fmpz_init(nn);
  for (slong k = 0; k <= g_k; k++) {
    const slong len = len_odd(k);
    u[k] = _fmpq_vec_init(len);
    fmpq *wu = k >= 1 ? apply_w(u[k - 1], len_odd(k - 1)) : nullptr; // length 4k+2
    for (slong n = 1; n < len; n += 2) {
      fmpq_set(s, src[k] + n);
      if (wu) fmpq_sub(s, s, wu + n);
      for (slong j = 1; j <= k; j++)
        if (n < len_odd(k - j)) fmpq_addmul(s, g_e[j], u[k - j] + n);
      fmpz_set_si(nn, n);
      fmpq_div_fmpz(u[k] + n, s, nn);
    }
    if (wu) _fmpq_vec_clear(wu, len_odd(k - 1) + 4);
  }
  fmpz_clear(nn);
  fmpq_clear(s);
}

// r = s x dp/dx
static void x_der(fmpq_poly_t r, const fmpq_poly_t p, slong len, slong s) {
  fmpq_t c;
  fmpq_init(c);
  fmpq_poly_zero(r);
  for (slong k = 1; k < len; k++) {
    fmpq_poly_get_coeff_fmpq(c, p, k);
    fmpq_mul_si(c, c, s * k);
    fmpq_poly_set_coeff_fmpq(r, k, c);
  }
  fmpq_clear(c);
}
// beta, eta and eta_phi2 in ubar (length len) from Gamma2, Gamma4, Gamma21 and Z in g.
static void rg(fmpq_poly_t beta, fmpq_poly_t eta, fmpq_poly_t eta_phi2, const fmpq_poly_t g2,
    const fmpq_poly_t g4, const fmpq_poly_t g21, const fmpq_poly_t z, slong len) {
  fmpq_poly_t m2, mi, mi3, xg, ug, gx, u, bx, xu, t, lz;
  fmpq_poly_struct *all[] = {m2, mi, mi3, xg, ug, gx, u, bx, xu, t, lz};
  for (auto p : all) fmpq_poly_init(p);
  fmpq_t nk;
  fmpq_init(nk);
  fmpq_set_si(nk, 3, 8);
  fmpq_poly_mullow(m2, z, g2, len); // m^2 = Z Gamma2
  fmpq_poly_invsqrt_series(mi, m2, len); // 1/m
  fmpq_poly_mullow(t, mi, mi, len);
  fmpq_poly_mullow(mi3, t, mi, len); // 1/m^3
  fmpq_poly_shift_left(xg, mi3, 1);
  fmpq_poly_truncate(xg, len); // x = g/m^3
  fmpq_poly_mullow(t, z, z, len);
  fmpq_poly_mullow(ug, t, g4, len);
  fmpq_poly_mullow(t, ug, mi3, len);
  fmpq_poly_scalar_mul_fmpq(ug, t, nk); // ubar(g) = nk Z^2 Gamma4/m^3
  fmpq_poly_revert_series(gx, xg, len); // g(x)
  fmpq_poly_compose_series(u, ug, gx, len); // ubar(x)
  fmpq_poly_revert_series(xu, u, len); // x(ubar)
  x_der(bx, u, len, -3);
  fmpq_poly_compose_series(beta, bx, xu, len);
  fmpq_poly_compose_series(t, z, gx, len);
  fmpq_poly_log_series(lz, t, len);
  x_der(bx, lz, len, -3);
  fmpq_poly_compose_series(eta, bx, xu, len);
  fmpq_poly_compose_series(t, g21, gx, len);
  fmpq_poly_log_series(lz, t, len);
  x_der(bx, lz, len, 3);
  fmpq_poly_compose_series(eta_phi2, bx, xu, len);
  for (auto p : all) fmpq_poly_clear(p);
  fmpq_clear(nk);
}

int main(int argc, char **argv) {
  if (argc != 3 || atol(argv[1]) < 4) {
    fprintf(stderr, "usage: n1_series K PREFIX   (K >= 4)\n");
    return 1;
  }
  seconds();
  g_k = atol(argv[1]);
  const std::string prefix = argv[2];
  const slong K = g_k, nmax = 4 * K + 16;
  g_fact = _fmpz_vec_init(nmax);
  fmpz_one(g_fact);
  for (slong n = 1; n < nmax; n++) fmpz_mul_ui(g_fact + n, g_fact + n - 1, n);
  printf("# anharmonic oscillator (N = 1), K = %ld: oscillator basis, rational arithmetic\n",
    (long)K);
  // Ground state.
  Orders psi(K + 1);
  g_e.resize(K + 2);
  for (auto &e : g_e) e = _fmpq_vec_init(1);
  fmpq_set_si(g_e[0], 1, 2);
  fmpq_t s;
  fmpq_init(s);
  fmpz_t nn;
  fmpz_init(nn);
  psi[0] = _fmpq_vec_init(len_psi(0));
  fmpq_one(psi[0]);
  for (slong k = 1; k <= K + 1; k++) {
    fmpq *wp = apply_w(psi[k - 1], len_psi(k - 1)); // length 4k+1
    fmpq_set(g_e[k], wp);
    if (k <= K) {
      psi[k] = _fmpq_vec_init(len_psi(k));
      for (slong n = 2; n < len_psi(k); n += 2) {
        fmpq_neg(s, wp + n);
        for (slong j = 1; j < k; j++)
          if (n < len_psi(k - j)) fmpq_addmul(s, g_e[j], psi[k - j] + n);
        fmpz_set_si(nn, n);
        fmpq_div_fmpz(psi[k] + n, s, nn);
      }
    }
    _fmpq_vec_clear(wp, len_psi(k - 1) + 4);
  }
  printf("# psi done (%.1f s)\n", seconds());
  fflush(stdout);
  // Odd sector: u1, u2.
  Orders xpsi(K + 1), u1(K + 1), u2(K + 1), b(K + 1), w(K + 1);
  for (slong k = 0; k <= K; k++) {
    xpsi[k] = _fmpq_vec_init(len_odd(k));
    apply_x(xpsi[k], psi[k], len_psi(k));
  }
  solve_odd(u1, xpsi);
  solve_odd(u2, u1);
  printf("# u1, u2 done (%.1f s)\n", seconds());
  fflush(stdout);
  // Even sector: w, the reduced resolvent of b = X u1.
  Orders beta(K + 1);
  for (slong k = 0; k <= K; k++) {
    b[k] = _fmpq_vec_init(len_even(k));
    apply_x(b[k], u1[k], len_odd(k));
  }
  for (slong k = 0; k <= K; k++) {
    const slong len = len_even(k);
    w[k] = _fmpq_vec_init(len);
    beta[k] = _fmpq_vec_init(1);
    fmpq *ww = k >= 1 ? apply_w(w[k - 1], len_even(k - 1)) : nullptr; // length 4k+3
    fmpq_set(beta[k], b[k]);
    if (ww) fmpq_sub(beta[k], beta[k], ww);
    for (slong n = 2; n < len; n += 2) {
      fmpq_set(s, b[k] + n);
      for (slong j = 0; j <= k; j++)
        if (n < len_psi(k - j)) fmpq_submul(s, beta[j], psi[k - j] + n);
      if (ww) fmpq_sub(s, s, ww + n);
      for (slong j = 1; j <= k; j++)
        if (n < len_even(k - j)) fmpq_addmul(s, g_e[j], w[k - j] + n);
      fmpz_set_si(nn, n);
      fmpq_div_fmpz(w[k] + n, s, nn);
    }
    if (ww) _fmpq_vec_clear(ww, len_even(k - 1) + 4);
  }
  printf("# w done (%.1f s)\n", seconds());
  fflush(stdout);
  // Inner products and the functions of g.
  const slong len = K + 1;
  fmpq_poly_t pn, p1, p2, p3, pt, pp, pbeta, ppb, q, r, one, eta_test;
  fmpq_poly_struct *all[] = {pn, p1, p2, p3, pt, pp, pbeta, ppb, q, r, one, eta_test};
  for (auto p : all) fmpq_poly_init(p);
  cauchy(pn, psi, len_psi, psi, len_psi, 0, true);
  cauchy(p1, xpsi, len_odd, u1, len_odd, 1, false);
  cauchy(p2, u1, len_odd, u1, len_odd, 1, true);
  cauchy(p3, u1, len_odd, u2, len_odd, 1, false);
  cauchy(pt, b, len_even, w, len_even, 0, false);
  cauchy(pp, psi, len_psi, w, len_even, 0, false);
  cauchy(ppb, psi, len_psi, b, len_even, 0, false);
  printf("# inner products done (%.1f s)\n", seconds());
  fflush(stdout);
  for (slong k = 0; k <= K; k++) fmpq_poly_set_coeff_fmpq(pbeta, k, beta[k]);
  Output o(1, K);
  for (slong k = 0; k <= K + 1; k++) fmpq_poly_set_coeff_fmpq(o.s[S_E0], k, g_e[k]);
  fmpq_poly_mullow(q, pbeta, pn, len);
  int bad = !report("beta Npsi = <psi|b>", fmpq_poly_equal(q, ppb));
  fmpq_poly_struct *g2 = o.s[S_GAMMA2], *g4 = o.s[S_GAMMA4], *g21 = o.s[S_GAMMA21], *z = o.s[S_Z],
    *w4 = o.s[S_W4];
  fmpq_poly_inv_series(q, p1, len);
  fmpq_poly_mullow(g2, pn, q, len); // Gamma2 = Npsi/S1
  fmpq_poly_inv_series(o.s[S_CHI], g2, len); // chi = S1/Npsi
  fmpq_poly_mullow(q, pn, p3, len);
  fmpq_poly_inv_series(r, q, len);
  fmpq_poly_mullow(q, p1, p1, len);
  fmpq_poly_mullow(z, q, r, len); // Z = S1^2/(Npsi S3)
  fmpq_poly_mullow(q, pbeta, pp, len);
  fmpq_poly_sub(pt, pt, q); // S4 = <b|w> - beta <psi|w>
  fmpq_poly_inv_series(r, pn, len);
  fmpq_poly_mullow(w4, pt, r, len);
  fmpq_poly_mullow(q, p2, p1, len);
  fmpq_poly_mullow(q, q, r, len);
  fmpq_poly_mullow(q, q, r, len);
  fmpq_poly_sub(w4, w4, q);
  fmpq_poly_scalar_mul_si(w4, w4, 6); // W4 = 6 (S4/Npsi - S2 S1/Npsi^2)
  fmpq_poly_mullow(q, g2, g2, len);
  fmpq_poly_mullow(q, q, q, len);
  fmpq_poly_mullow(g4, w4, q, len);
  fmpq_poly_neg(g4, g4); // Gamma4 = -W4 Gamma2^4
  fmpq_t c;
  fmpq_init(c);
  // Gamma21_k = (1 - 3k/2) Gamma2_k
  for (slong k = 0; k < len; k++) {
    fmpq_poly_get_coeff_fmpq(c, g2, k);
    fmpq_mul_si(c, c, 2 - 3 * k);
    fmpq_div_fmpz(c, c, g_fact + 2);
    fmpq_poly_set_coeff_fmpq(g21, k, c);
  }
  fmpq_clear(c);
  fmpq_poly_one(one);
  rg(o.s[S_BETA_PAPER], o.s[S_ETA_PAPER], o.s[S_ETA_PHI2_PAPER], g2, g4, g21, z, len);
  rg(o.s[S_BETA_TEST], eta_test, o.s[S_ETA_PHI2_TEST], g2, g4, g21, one, len);
  printf("# beta, eta, eta_phi2 done (%.1f s)\n", seconds());
  bad += !report("eta test = 0", fmpq_poly_is_zero(eta_test));
  bad += check_low_orders(o);
  printf("# %d check(s) FAILED\n", bad);
  if (!write_output(o, prefix)) return 1;
  printf("# total %.1f s\n", seconds());
  return bad ? 2 : 0;
}

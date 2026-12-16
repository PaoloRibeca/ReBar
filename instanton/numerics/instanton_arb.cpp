/*
    instanton_arb.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The instanton, Phi'' + (d-1)/r Phi' = Phi - Phi^3, and its moments in
    FLINT/arb ball arithmetic, independently of inst.cpp:
      instanton_arb [d] [--json]
    prints Phi(0), the constant C of the asymptotic form Phi = C k_0(r),
    the moments I_k = int d^dx Phi^k (k = 1..6), J1 = int x^2 Phi, H3 =
    int x^2 Phi^3, the identities I1 = I3, I2 = (4 - d) I4/4 and H3 = J1
    - 2 d I1 and a table of Phi and Phi' (d = 3 or 1; default 3); with
    --json, writes instead the JSON object of the constants of
    ../data/integrals-d3.json, to 30 significant digits.

    The equation is integrated by Taylor series (order 64, step 0.1; the
    even series at r = 0). Phi(0) is found by secant iterations on D(r_e)
    = Phi' + (1 + 1/r) Phi (d = 3) or Phi' + Phi (d = 1), which vanishes
    on the decaying solution, in four stages, r_e = 10, 18, 30, 40, each
    starting within the linear regime of the previous one. The moments
    integrate the Taylor polynomials termwise up to r = 40, the tail C k_0
    beyond it analytically. Working precision 640 bits; every printed
    digit is checked against the radius of its ball.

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

#include <flint/arb.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static const slong PREC = 640;
static const int NORD = 64;
static const double HSTEP = 0.1;
static const double REND = 40;
static int g_d = 3;

// Vector of arb_t with automatic cleanup.
struct ArbVec {
  arb_ptr v;
  slong n;
  explicit ArbVec(slong n_) : v(_arb_vec_init(n_)), n(n_) {}
  ~ArbVec() { _arb_vec_clear(v, n); }
  arb_ptr operator[](slong i) { return v + i; }
};

// One arb_t with automatic cleanup.
struct Arb {
  arb_t x;
  Arb() { arb_init(x); }
  ~Arb() { arb_clear(x); }
  operator arb_ptr() { return x; }
};

// Taylor coefficients c[0..NORD] of the solution around r0 > 0 from c[0] = Phi(r0), c[1] =
// Phi'(r0); at r0 = 0 the even series from c[0] = Phi(0).
static void taylor(ArbVec &c, const arb_t r0) {
  Arb t, u;
  if (arb_is_zero(r0)) {
    // Phi = sum a_k r^(2k): a_(k+1) (2k+2)(2k+d) = e_k, e the series of Phi - Phi^3 in r^2.
    for (int k = 1; k <= NORD; ++k) arb_zero(c[k]);
    int K = NORD / 2;
    ArbVec a(K + 1), s2(K + 1), s3(K + 1);
    arb_set(a[0], c[0]);
    for (int k = 0; k < K; ++k) {
      arb_zero(s2[k]);
      for (int j = 0; j <= k; ++j) arb_addmul(s2[k], a[j], a[k - j], PREC);
      arb_zero(s3[k]);
      for (int j = 0; j <= k; ++j) arb_addmul(s3[k], s2[j], a[k - j], PREC);
      arb_sub(t, a[k], s3[k], PREC);
      arb_div_ui(a[k + 1], t, (2 * k + 2) * (2 * k + g_d), PREC);
    }
    for (int k = 0; k <= K; ++k) arb_set(c[2 * k], a[k]);
    return;
  }
  // r c'' + (d-1) c' = r e: c_(n+2) = [r0 e_n + e_(n-1) - (n+1)(n+d-1) c_(n+1)] / (r0 (n+1)(n+2)).
  ArbVec sq(NORD + 1), cu(NORD + 1), e(NORD + 1);
  for (int n = 0; n + 2 <= NORD; ++n) {
    arb_zero(sq[n]);
    for (int j = 0; j <= n; ++j) arb_addmul(sq[n], c[j], c[n - j], PREC);
    arb_zero(cu[n]);
    for (int j = 0; j <= n; ++j) arb_addmul(cu[n], sq[j], c[n - j], PREC);
    arb_sub(e[n], c[n], cu[n], PREC);
    arb_mul(t, r0, e[n], PREC);
    if (n > 0) arb_add(t, t, e[n - 1], PREC);
    arb_mul_ui(u, c[n + 1], (n + 1) * (n + g_d - 1), PREC);
    arb_sub(t, t, u, PREC);
    arb_mul_ui(u, r0, (n + 1) * (n + 2), PREC);
    arb_div(c[n + 2], t, u, PREC);
  }
}

// Value and derivative of the series at h.
static void evalser(ArbVec &c, const arb_t h, arb_t v, arb_t dv) {
  arb_zero(v);
  arb_zero(dv);
  for (int n = NORD; n >= 0; --n) {
    arb_mul(v, v, h, PREC);
    arb_add(v, v, c[n], PREC);
  }
  for (int n = NORD; n >= 1; --n) {
    arb_mul(dv, dv, h, PREC);
    arb_addmul_ui(dv, c[n], n, PREC);
  }
}

// Integrates from 0 to re with Phi(0) = p; returns D(re) = Phi' + (1 + 1/r) Phi (d = 3) or Phi' +
// Phi (d = 1) in out.
static void shoot(const arb_t p, double re, arb_t out) {
  ArbVec c(NORD + 1);
  Arb r0, h, v, dv, f;
  arb_set_d(h, HSTEP);
  arb_zero(r0);
  arb_set(v, p);
  arb_zero(dv);
  int steps = (int)(re / HSTEP + 0.5);
  for (int s = 0; s < steps; ++s) {
    arb_set(c[0], v);
    arb_set(c[1], dv);
    taylor(c, r0);
    evalser(c, h, v, dv);
    arb_add(r0, r0, h, PREC);
  }
  if (g_d == 3) {
    arb_inv(f, r0, PREC);
    arb_add_ui(f, f, 1, PREC);
  } else {
    arb_one(f);
  }
  arb_mul(f, f, v, PREC);
  arb_add(out, dv, f, PREC);
}

// int_R^inf r^n e^(-a r) dr = e^(-a R) sum_j n!/(n-j)! R^(n-j) / a^(j+1).
static void exp_tail(arb_t out, int n, int a, const arb_t R) {
  Arb t, term, e;
  arb_zero(out);
  for (int j = 0; j <= n; ++j) {
    arb_pow_ui(term, R, n - j, PREC);
    for (int q = 0; q < j; ++q) arb_mul_ui(term, term, n - q, PREC);
    arb_set_ui(t, a);
    arb_pow_ui(t, t, j + 1, PREC);
    arb_div(term, term, t, PREC);
    arb_add(out, out, term, PREC);
  }
  arb_mul_si(e, R, -a, PREC);
  arb_exp(e, e, PREC);
  arb_mul(out, out, e, PREC);
}

// A decimal string of x with ndig significant digits, or "" if the ball is not that precise.
static std::string digits(const arb_t x, slong ndig) {
  if (arb_rel_accuracy_bits(x) < (slong)(ndig * 3.33) + 4) return "";
  char *s = arb_get_str(x, ndig, ARB_STR_NO_RADIUS);
  std::string out(s);
  flint_free(s);
  return out;
}

static void print_arb(const char *name, const arb_t x, slong ndig) {
  printf("%s = ", name);
  arb_printn(x, ndig, 0);
  printf("\n");
}

int main(int argc, char **argv) {
  bool json = false;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--json"))
      json = true;
    else
      g_d = atoi(argv[i]);
  }
  if (g_d != 1 && g_d != 3) {
    fprintf(stderr, "usage: instanton_arb [d] [--json]   (d = 1 or 3)\n");
    return 2;
  }
  // Phi(0) by secant iterations in four stages.
  Arb p0, p1, f0, f1, t, u;
  double guess = g_d == 3 ? 4.3373876799770059 : 1.4142135623730951;
  arb_set_d(p0, guess);
  arb_set_d(p1, guess * (1 + 1e-14));
  const double stages[4] = {10, 18, 30, REND}, pert[4] = {1e-30, 1e-50, 1e-70, 1e-90};
  for (int st = 0; st < 4; ++st) {
    shoot(p0, stages[st], f0);
    for (int it = 0; it < 12; ++it) {
      shoot(p1, stages[st], f1);
      // p2 = p1 - f1 (p1 - p0) / (f1 - f0).
      arb_sub(t, p1, p0, PREC);
      arb_sub(u, f1, f0, PREC);
      if (arb_contains_zero(u)) break;
      arb_mul(t, t, f1, PREC);
      arb_div(t, t, u, PREC);
      arb_set(p0, p1);
      arb_set(f0, f1);
      arb_sub(p1, p1, t, PREC);
      arb_get_mid_arb(p1, p1);
      arf_t a;
      arf_init(a);
      arb_get_abs_ubound_arf(a, t, PREC);
      double dd = arf_get_d(a, ARF_RND_UP);
      arf_clear(a);
      if (!json) fprintf(stderr, "stage r_e = %g, iteration %d: |dp| = %.3e\n", stages[st], it, dd);
      if (dd < 1e-150) break;
    }
    // The next stage starts from the best value and a second point at its expected accuracy.
    arb_set(p0, p1);
    arb_set_d(t, pert[st]);
    arb_mul(t, t, p0, PREC);
    arb_add(p1, p0, t, PREC);
  }
  // Final pass: integrate to REND, accumulating int r^(d-1+p) Phi^k (p = 0, 2), and print a table.
  ArbVec c(NORD + 1), pw(NORD + 1), tmp(NORD + 1), mom(7), xmom(7), rp(NORD + 4), bin(NORD + 4);
  Arb r0, h, v, dv, s, hp, cinf;
  arb_set_d(h, HSTEP);
  arb_zero(r0);
  arb_set(v, p0);
  arb_zero(dv);
  for (int k = 0; k <= 6; ++k) {
    arb_zero(mom[k]);
    arb_zero(xmom[k]);
  }
  int steps = (int)(REND / HSTEP + 0.5);
  if (!json) printf("table: r Phi(r) Phi'(r)\n");
  for (int st = 0; st <= steps; ++st) {
    double rr = st * HSTEP;
    if (!json && st % 5 == 0 && (rr <= 10.01 || st % 50 == 0)) {
      printf("%5.2f ", rr);
      arb_printn(v, 30, 0);
      printf(" ");
      arb_printn(dv, 30, 0);
      printf("\n");
    }
    if (st == steps) break;
    arb_set(c[0], v);
    arb_set(c[1], dv);
    taylor(c, r0);
    // Powers pw = c^k of the series and int_0^h (r0 + t)^e pw(t) dt, e = d - 1 + p, with (r0 + t)^e
    // = sum_j binom(e, j) r0^(e-j) t^j.
    for (int n = 0; n <= NORD; ++n) arb_set(pw[n], c[n]);
    for (int k = 1; k <= 6; ++k) {
      if (k > 1) {
        for (int n = 0; n <= NORD; ++n) {
          arb_zero(tmp[n]);
          for (int j = 0; j <= n; ++j) arb_addmul(tmp[n], pw[j], c[n - j], PREC);
        }
        for (int n = 0; n <= NORD; ++n) arb_set(pw[n], tmp[n]);
      }
      for (int p : {0, 2}) {
        int e = g_d - 1 + p;
        for (int j = 0; j <= e; ++j) {
          arb_pow_ui(bin[j], r0, e - j, PREC);
          arb_bin_uiui(t, e, j, PREC);
          arb_mul(bin[j], bin[j], t, PREC);
        }
        arb_zero(s);
        arb_one(hp);
        for (int n = 0; n <= NORD + e; ++n) {
          arb_mul(hp, hp, h, PREC);
          arb_zero(t);
          for (int j = 0; j <= e; ++j)
            if (n - j >= 0 && n - j <= NORD) arb_addmul(t, bin[j], pw[n - j], PREC);
          arb_mul(t, t, hp, PREC);
          arb_div_ui(t, t, n + 1, PREC);
          arb_add(s, s, t, PREC);
        }
        arb_add(p ? xmom[k] : mom[k], p ? xmom[k] : mom[k], s, PREC);
      }
    }
    evalser(c, h, v, dv);
    arb_add(r0, r0, h, PREC);
  }
  // C from Phi(REND) = C k_0(REND) (corrections e^-80 relative); the tails beyond REND of the
  // moments with k <= 2, Phi^k = C^k e^(-k r) / r^((d-1) k / 2) (those with k >= 3 are below
  // e^-120).
  arb_neg(t, r0);
  arb_exp(t, t, PREC);
  if (g_d == 3) arb_div(t, t, r0, PREC);
  arb_div(cinf, v, t, PREC);
  for (int k = 1; k <= 2; ++k)
    for (int p : {0, 2}) {
      int n = g_d - 1 + p - (g_d == 3 ? k : 0);
      exp_tail(t, n, k, r0);
      arb_pow_ui(u, cinf, k, PREC);
      arb_mul(t, t, u, PREC);
      arb_add(p ? xmom[k] : mom[k], p ? xmom[k] : mom[k], t, PREC);
    }
  Arb om, A, J1, H3;
  if (g_d == 3) {
    arb_const_pi(om, PREC);
    arb_mul_ui(om, om, 4, PREC);
  } else {
    arb_set_ui(om, 2);
  }
  for (int k = 1; k <= 6; ++k) {
    arb_mul(mom[k], mom[k], om, PREC);
    arb_mul(xmom[k], xmom[k], om, PREC);
  }
  arb_mul_2exp_si(A, mom[4], -2);
  arb_set(J1, xmom[1]);
  arb_set(H3, xmom[3]);
  if (json) {
    const char *names[8] = {"Phi0", "I1", "I2", "A", "I4", "I6", "J1", "H3"};
    arb_srcptr vals[8] = {p0, mom[1], mom[2], A, mom[4], mom[6], J1, H3};
    printf("{");
    for (int k = 0; k < 8; ++k) {
      std::string d = digits(vals[k], 30);
      if (d.empty()) {
        fprintf(stderr, "instanton_arb: %s is not known to 30 digits\n", names[k]);
        return 1;
      }
      printf("%s\"%s\": \"%s\"", k ? ", " : "", names[k], d.c_str());
    }
    printf("}\n");
    return 0;
  }
  printf("d = %d\n", g_d);
  print_arb("Phi(0)", p0, 45);
  print_arb("C", cinf, 30);
  for (int k = 1; k <= 6; ++k) {
    char name[8];
    snprintf(name, sizeof name, "I%d", k);
    print_arb(name, mom[k], 32);
  }
  print_arb("A = I4/4", A, 32);
  arb_mul_ui(t, mom[4], 3, PREC);
  arb_mul_2exp_si(t, t, -1);
  print_arb("6 A (the action in the coupling g0/4!)", t, 32);
  print_arb("J1 = int x^2 Phi", J1, 32);
  print_arb("H3 = int x^2 Phi^3", H3, 32);
  print_arb("K2 = int x^2 Phi^2", xmom[2], 32);
  arb_sub(t, mom[1], mom[3], PREC);
  print_arb("I1 - I3", t, 5);
  arb_mul_ui(u, mom[4], 4 - g_d, PREC);
  arb_mul_2exp_si(u, u, -2);
  arb_sub(t, mom[2], u, PREC);
  print_arb("I2 - (4 - d) I4/4", t, 5);
  arb_mul_ui(u, mom[1], 2 * g_d, PREC);
  arb_sub(u, J1, u, PREC);
  arb_sub(t, H3, u, PREC);
  print_arb("H3 - (J1 - 2 d I1)", t, 5);
  return 0;
}

/*
    series.h -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Shared code of on_series.cpp and n1_series.cpp, the exact series of
    the one-dimensional O(N) model: the twelve output series, their
    writer, the exact low-order checks against the O(N) Feynman diagrams,
    and a clock. The files are PREFIX.exact.txt, one "name k p/q" line per
    coefficient, and PREFIX.json, {"N": N, "K": K, name: [coefficients]},
    the coefficients as decimal strings with 420 significant digits (from
    2000-bit balls), the coefficient of g^k or ubar^k at index k: the
    format of instanton/data/exact-d1-N<N>-K<K>.json.xz.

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

#pragma once
#include <flint/flint.h>
#include <flint/arb.h>
#include <flint/fmpq.h>
#include <flint/fmpq_poly.h>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

// The output series, in the order of the files. E0 has K + 2 coefficients (orders 0..K+1), the
// others K + 1; eta in the test scheme vanishes identically and is checked, not written.
enum {
  S_E0, S_GAMMA2, S_GAMMA4, S_GAMMA21, S_Z, S_CHI, S_W4, S_BETA_PAPER, S_ETA_PAPER,
  S_ETA_PHI2_PAPER, S_BETA_TEST, S_ETA_PHI2_TEST, NSERIES
};
static const char *const SERIES_NAMES[NSERIES] = {"E0", "Gamma2", "Gamma4", "Gamma21", "Z", "chi",
  "W4", "beta_paper", "eta_paper", "eta_phi2_paper", "beta_test", "eta_phi2_test"};

struct Output {
  slong n, k;
  fmpq_poly_t s[NSERIES];
  Output(slong n_, slong k_) : n(n_), k(k_) {
    for (auto &p : s) fmpq_poly_init(p);
  }
  ~Output() {
    for (auto &p : s) fmpq_poly_clear(p);
  }
  Output(const Output &) = delete;
  Output &operator=(const Output &) = delete;
  slong length(int i) const { return i == S_E0 ? k + 2 : k + 1; }
};

// Seconds since the first call.
inline double seconds() {
  static const auto t0 = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// One line of the checks; returns ok.
inline bool report(const char *what, bool ok) {
  printf("  check %-62s %s\n", what, ok ? "OK" : "FAILED");
  return ok;
}

// The first coefficients of p against want (rationals as strings).
inline bool check_coeffs(const char *what, const fmpq_poly_t p,
    const std::vector<std::string> &want) {
  fmpq_t c, w;
  fmpq_init(c);
  fmpq_init(w);
  bool ok = true;
  for (size_t k = 0; k < want.size(); k++) {
    fmpq_poly_get_coeff_fmpq(c, p, k);
    fmpq_set_str(w, want[k].c_str(), 10);
    ok = ok && fmpq_equal(c, w);
  }
  fmpq_clear(c);
  fmpq_clear(w);
  return report(what, ok);
}

inline std::string frac(slong p, slong q) {
  fmpq_t r;
  fmpq_init(r);
  fmpq_set_si(r, p, q);
  char *s = fmpq_get_str(nullptr, 10, r);
  std::string out(s);
  flint_free(s);
  fmpq_clear(r);
  return out;
}

// The low orders against the O(N) Feynman diagrams of d = 1 (tadpole, cactus, sunset, bubble) and,
// for N = 1, against Bender and Wu's ground-state energy; returns the number of failures.
inline int check_low_orders(const Output &o) {
  const slong n = o.n, n2 = o.n + 2, n8 = o.n + 8;
  int bad = 0;
  printf("low orders (coefficients of g^k or ubar^k, k = 0, 1, ...):\n");
  for (int i = 0; i < NSERIES; i++) {
    printf("  %-15s", SERIES_NAMES[i]);
    fmpq_t c;
    fmpq_init(c);
    for (slong k = 0; k < 5 && k < o.length(i); k++) {
      fmpq_poly_get_coeff_fmpq(c, o.s[i], k);
      char *s = fmpq_get_str(nullptr, 10, c);
      printf(" %s", s);
      flint_free(s);
    }
    fmpq_clear(c);
    printf("\n");
  }
  bad += !check_coeffs("E0 = N/2 + N(N+2) g/96", o.s[S_E0], {frac(n, 2), frac(n * n2, 96)});
  if (n == 1)
    bad += !check_coeffs("E0 (N = 1) = Bender-Wu to g^4", o.s[S_E0],
      {"1/2", "1/32", "-7/1536", "37/24576", "-10295/14155776"});
  bad += !check_coeffs("Gamma2 = 1 + (N+2) g/12 - [(N+2)^2/288 + (N+2)/216] g^2", o.s[S_GAMMA2],
    {"1", frac(n2, 12), frac(-(3 * n2 * n2 + 4 * n2), 864)});
  bad += !check_coeffs("Gamma4 = g - (N+8) g^2/24 (bubble)", o.s[S_GAMMA4],
    {"0", "1", frac(-n8, 24)});
  bad += !check_coeffs("Gamma21 = 1 - (N+2) g/24 + ...", o.s[S_GAMMA21], {"1", frac(-n2, 24)});
  bad += !check_coeffs("Z = 1 - (N+2) g^2/1944 (sunset)", o.s[S_Z], {"1", "0", frac(-n2, 1944)});
  bad += !check_coeffs("beta test = -3u + 3u^2 - 28(5N+22)/(3(N+8)^2) u^3", o.s[S_BETA_TEST],
    {"0", "-3", "3", frac(-28 * (5 * n + 22), 3 * n8 * n8)});
  bad += !check_coeffs("beta paper = -3u + 3u^2 + ...", o.s[S_BETA_PAPER], {"0", "-3", "3"});
  bad += !check_coeffs("eta paper = 16(N+2)/(9(N+8)^2) u^2 + ...", o.s[S_ETA_PAPER],
    {"0", "0", frac(16 * n2, 9 * n8 * n8)});
  bad += !check_coeffs("eta_phi2 paper = -3(N+2)/(N+8) u + ...", o.s[S_ETA_PHI2_PAPER],
    {"0", frac(-3 * n2, n8)});
  bad += !check_coeffs("eta_phi2 test = -3(N+2)/(N+8) u + ...", o.s[S_ETA_PHI2_TEST],
    {"0", frac(-3 * n2, n8)});
  // Scheme transport at two loops (any d): beta_3 paper - beta_3 test = 2 eta_2.
  fmpq_t bp, bt, e2;
  fmpq_init(bp);
  fmpq_init(bt);
  fmpq_init(e2);
  fmpq_poly_get_coeff_fmpq(bp, o.s[S_BETA_PAPER], 3);
  fmpq_poly_get_coeff_fmpq(bt, o.s[S_BETA_TEST], 3);
  fmpq_poly_get_coeff_fmpq(e2, o.s[S_ETA_PAPER], 2);
  fmpq_sub(bp, bp, bt);
  fmpq_mul_si(e2, e2, 2);
  bad += !report("beta_3 paper - beta_3 test = 2 eta_2", fmpq_equal(bp, e2));
  fmpq_clear(bp);
  fmpq_clear(bt);
  fmpq_clear(e2);
  return bad;
}

// Writes PREFIX.exact.txt and PREFIX.json; returns false if a file cannot be written.
inline bool write_output(const Output &o, const std::string &prefix) {
  FILE *fx = fopen((prefix + ".exact.txt").c_str(), "w");
  FILE *fj = fopen((prefix + ".json").c_str(), "w");
  if (!fx || !fj) {
    fprintf(stderr, "%s: cannot write %s.exact.txt or %s.json\n", __func__, prefix.c_str(),
      prefix.c_str());
    return false;
  }
  fprintf(fj, "{\n \"N\": %ld,\n \"K\": %ld,\n", (long)o.n, (long)o.k);
  fmpq_t c;
  fmpq_init(c);
  arb_t z;
  arb_init(z);
  for (int i = 0; i < NSERIES; i++) {
    fprintf(fj, " \"%s\": [", SERIES_NAMES[i]);
    for (slong k = 0; k < o.length(i); k++) {
      fmpq_poly_get_coeff_fmpq(c, o.s[i], k);
      char *s = fmpq_get_str(nullptr, 10, c);
      fprintf(fx, "%s %ld %s\n", SERIES_NAMES[i], (long)k, s);
      flint_free(s);
      arb_set_fmpq(z, c, 2000);
      char *d = arb_get_str(z, 420, ARB_STR_NO_RADIUS);
      fprintf(fj, "%s\"%s\"", k ? ", " : "", d);
      flint_free(d);
    }
    fprintf(fj, "]%s\n", i == NSERIES - 1 ? "" : ",");
  }
  fprintf(fj, "}\n");
  arb_clear(z);
  fmpq_clear(c);
  bool ok = !ferror(fx) && !ferror(fj);
  ok = (fclose(fx) == 0) && ok;
  ok = (fclose(fj) == 0) && ok;
  if (!ok) fprintf(stderr, "%s: error writing %s.*\n", __func__, prefix.c_str());
  return ok;
}

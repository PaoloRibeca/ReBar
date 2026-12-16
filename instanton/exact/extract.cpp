/*
    extract.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Large-order analysis, in ball arithmetic (FLINT arb), of the exact
    series written by on_series, n1_series or lpt. For a series f_k (the
    coefficient of ubar^k, or of g^k for E0) and the constants a, b,
      t_k = f_k / prod_(i=1)^k [-a (i + b)]
          = f_k / [(-a)^k Gamma(k+b+1)/Gamma(b+1)]
          -> C (1 + d1/k + d2/k^2 + ...),
    so that C = c Gamma(b+1), with c the amplitude of the paper's ratios
    r_k = f_k/(c (-a)^k Gamma(k+b+1)) = 1 + d1/k + ..., and the same d_i.
    Defaults: a = 1/(A nk) = 3/(N+8) (A = 8, nk = (N+8)/24), b = (N+4)/2
    for beta and eta_phi2, b = (N+2)/2 for eta; for E0 a = 1/8 and b =
    N/2 - 1 (exactly C = -6^(N/2)/pi and d1 = -(21N^2+54N+20)/72; E0,
    which vanishes identically at N = 0, is left out there).
    Fits on the windows [kend-m, kend]:
      factorial series (default): t_k = sum_(j=0)^m e_j phi_j(k), phi_j(k)
        = Gamma(k+b+1-j)/Gamma(k+b+1), the natural basis of a Borel
        singularity, for kend = K, K-10 and m = 30, 40, ..., 80, 100,
        120; C = e_0, and d_n follows from re-expanding phi_j in 1/k;
      iterated Richardson (--richardson M,...): C from the Richardson
        extrapolation of order m of t_k at k = K-m, then d1 from that of
        k (t_k/C - 1), d2 from k (k (t_k/C - 1) - d1), ...
    Also the ratio test b_k = -f_k/(a f_(k-1)) - k, extrapolated, and the
    leading amplitude of series/largeorder.py transcribed to d = 1 (A =
    8, I1 = sqrt(2) pi, I4 = 16/3, I6 = 128/15, the renormalized
    longitudinal determinant DBAR1 = e^6/5, the transverse one DBAR13 =
    e^2/3, H3 = int x^2 Phi^3 = 2 sqrt(2) (pi^3/8 - pi)):
      c_beta = 3 nk e^(-nk A) dzs(4) ff(4),
      c_eta_phi2 = (9/2) e^(-nk A) dzs(2) ff(2),
      c_eta = -18 e^(-nk A) dzs(2) H3 I1,
      dzs(e) = -(1/2pi) A^(-(N+e)/2) dz kk(e),  ff(e) = -(sqrt(6) I1)^e,
      kk(e) = pi^(N/2) e!/((e/2)! 2^(e-1) Gamma((N+e)/2)),
      dz = (2A/pi)^(N/2) DBAR1^(-1/2) DBAR13^(-(N-1)/2) (I6/I4 - 1)^(1/2),
    and c = -6^(N/2)/(pi Gamma(N/2)) for E0, compared with the amplitude
    of the factorial-series fit at kend = K, m = 80 (50 if K < 160).

    usage:
      extract [--richardson M,...] [--prec BITS] FILE K N [NAME:b[:a] ...]
    reads FILE ("name k p/q" lines, k = 0..), analyses the orders 1..K of
    every NAME (default beta_paper, eta_phi2_paper, eta_paper, beta_test,
    eta_phi2_test and E0, with the defaults above) at BITS bits (default
    2000) and prints, besides comments,
      ratio NAME m b_K(m)
      fit NAME kend m C rad d1 rad d2 rad d3 rad d4 rad
      rich NAME kend m C d1 d2 d3
      amplitude NAME c c/c(largeorder)-1
    (midpoints with 45 digits, radii %.3e). K = 250, the six default
    series: about 1.5 minutes.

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
#include <flint/arb.h>
#include <flint/arb_mat.h>
#include <flint/fmpq.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

static slong g_prec = 2000;
static const slong ND = 4; // corrections d1..d4

struct Seq {
  std::vector<arb_struct> v;
  explicit Seq(slong n) : v(n) {
    for (auto &x : v) arb_init(&x);
  }
  ~Seq() {
    for (auto &x : v) arb_clear(&x);
  }
  Seq(const Seq &) = delete;
  Seq &operator=(const Seq &) = delete;
  arb_ptr operator[](slong k) { return &v[k]; }
};

static std::string str(const arb_t x, slong digits, ulong flags) {
  char *s = arb_get_str(x, digits, flags);
  std::string r(s);
  flint_free(s);
  return r;
}

// r = the Richardson extrapolation of order m of s from s[k0..k0+m].
static void richardson(arb_t r, Seq &s, slong k0, slong m) {
  arb_t t;
  arb_init(t);
  fmpz_t f;
  fmpz_init(f);
  arb_zero(r);
  // sum_j (-1)^(j+m) (k0+j)^m s_(k0+j) binom(m, j), over m!
  for (slong j = 0; j <= m; j++) {
    arb_set_ui(t, k0 + j);
    arb_pow_ui(t, t, m, g_prec);
    arb_mul(t, t, s[k0 + j], g_prec);
    fmpz_bin_uiui(f, m, j);
    arb_mul_fmpz(t, t, f, g_prec);
    if ((j + m) % 2) arb_sub(r, r, t, g_prec); else arb_add(r, r, t, g_prec);
  }
  fmpz_fac_ui(f, m);
  arb_div_fmpz(r, r, f, g_prec);
  arb_clear(t);
  fmpz_clear(f);
}

// Iterated Richardson on [kend-m, kend]: out[0] = C, out[1] = d1, ..., out[nd].
static void extract_richardson(std::vector<arb_struct> &out, Seq &t, slong kend, slong m,
    slong nd) {
  const slong k0 = kend - m;
  Seq u(kend + 1);
  arb_t d;
  arb_init(d);
  richardson(&out[0], t, k0, m);
  // u_k = k (t_k/C - 1)
  for (slong k = k0; k <= kend; k++) {
    arb_div(u[k], t[k], &out[0], g_prec);
    arb_sub_ui(u[k], u[k], 1, g_prec);
    arb_mul_ui(u[k], u[k], k, g_prec);
  }
  for (slong i = 1; i <= nd; i++) {
    richardson(d, u, k0, m);
    arb_set(&out[i], d);
    for (slong k = k0; k <= kend; k++) {
      arb_sub(u[k], u[k], d, g_prec);
      arb_mul_ui(u[k], u[k], k, g_prec);
    }
  }
  arb_clear(d);
}

// Factorial-series fit on [kend-m, kend]: t_k = sum_(j=0)^m e_j phi_j(k), phi_j(k) =
// 1/((k+b)(k+b-1)...(k+b-j+1)). C = e_0 and, as phi_j(k) = k^-j prod_(i<j) 1/(1 + (b-i)/k),
// d_n = sum_(j=1)^n (e_j/e_0) [k^-(n-j)] prod_(i<j) 1/(1 + (b-i)/k). Returns false (and no fit) if
// the system is too ill-conditioned for the working precision.
static bool extract_factorial(std::vector<arb_struct> &out, Seq &t, slong kend, slong m,
    const fmpq_t b) {
  const slong k0 = kend - m;
  arb_mat_t mat, x, rhs;
  arb_mat_init(mat, m + 1, m + 1);
  arb_mat_init(x, m + 1, 1);
  arb_mat_init(rhs, m + 1, 1);
  arb_t y, bb;
  arb_init(y);
  arb_init(bb);
  arb_set_fmpq(bb, b, g_prec);
  for (slong r = 0; r <= m; r++) {
    arb_one(arb_mat_entry(mat, r, 0));
    // phi_j = phi_(j-1)/(k + b - j + 1)
    for (slong j = 1; j <= m; j++) {
      arb_add_si(y, bb, k0 + r - j + 1, g_prec);
      arb_div(arb_mat_entry(mat, r, j), arb_mat_entry(mat, r, j - 1), y, g_prec);
    }
    arb_set(arb_mat_entry(rhs, r, 0), t[k0 + r]);
  }
  const bool ok = arb_mat_solve(x, mat, rhs, g_prec);
  if (ok) {
    arb_set(&out[0], arb_mat_entry(x, 0, 0));
    std::vector<arb_struct> eps(ND + 1);
    for (auto &e : eps) arb_init(&e);
    for (slong j = 1; j <= ND && j <= m; j++)
      arb_div(&eps[j], arb_mat_entry(x, j, 0), &out[0], g_prec);
    // P_j(y) = prod_(i<j) 1/(1 + (b-i) y), coefficients up to y^ND
    std::vector<std::vector<arb_struct>> p(ND + 1, std::vector<arb_struct>(ND + 1));
    for (auto &row : p)
      for (auto &c : row) arb_init(&c);
    arb_one(&p[0][0]);
    arb_t s, pw;
    arb_init(s);
    arb_init(pw);
    for (slong j = 1; j <= ND; j++) {
      // c = b - (j-1); 1/(1 + c y) = sum_n (-c)^n y^n
      arb_sub_si(y, bb, j - 1, g_prec);
      arb_neg(y, y);
      for (slong n = 0; n <= ND; n++) {
        arb_zero(s);
        arb_one(pw);
        for (slong l = n; l >= 0; l--) {
          arb_addmul(s, &p[j - 1][l], pw, g_prec);
          arb_mul(pw, pw, y, g_prec);
        }
        arb_set(&p[j][n], s);
      }
    }
    for (slong n = 1; n <= ND; n++) {
      arb_zero(&out[n]);
      for (slong j = 1; j <= n && j <= m; j++) arb_addmul(&out[n], &eps[j], &p[j][n - j], g_prec);
    }
    arb_clear(s);
    arb_clear(pw);
    for (auto &row : p)
      for (auto &c : row) arb_clear(&c);
    for (auto &e : eps) arb_clear(&e);
  }
  arb_mat_clear(mat);
  arb_mat_clear(x);
  arb_mat_clear(rhs);
  arb_clear(y);
  arb_clear(bb);
  return ok;
}

// The leading amplitudes c of largeorder.py at d = 1 (see the header): c_beta, c_eta_phi2, c_eta,
// c_E0.
struct Amplitudes {
  arb_t beta, eta_phi2, eta, e0;
  explicit Amplitudes(slong n) {
    arb_init(beta);
    arb_init(eta_phi2);
    arb_init(eta);
    arb_init(e0);
    const slong p = g_prec;
    arb_t pi, tmp, ex, a8, nk, i1, dz, dbar1, dbar13, d4, d2, f4, f2, h3;
    arb_struct *all[] = {pi, tmp, ex, a8, nk, i1, dz, dbar1, dbar13, d4, d2, f4, f2, h3};
    for (auto x : all) arb_init(x);
    arb_const_pi(pi, p);
    arb_set_ui(a8, 8);
    arb_set_si(nk, n + 8);
    arb_div_ui(nk, nk, 24, p);
    arb_sqrt_ui(i1, 2, p);
    arb_mul(i1, i1, pi, p); // I1 = sqrt(2) pi
    arb_set_ui(dbar1, 6);
    arb_exp(dbar1, dbar1, p);
    arb_div_ui(dbar1, dbar1, 5, p); // e^6/5
    arb_set_ui(dbar13, 2);
    arb_exp(dbar13, dbar13, p);
    arb_div_ui(dbar13, dbar13, 3, p); // e^2/3
    // dz = (2A/pi)^(N/2) DBAR1^(-1/2) DBAR13^(-(N-1)/2) (I6/I4 - 1)^(1/2), I6/I4 - 1 = 3/5
    arb_mul_ui(tmp, a8, 2, p);
    arb_div(tmp, tmp, pi, p);
    pow_q(dz, tmp, n, 2);
    pow_q(tmp, dbar1, -1, 2);
    arb_mul(dz, dz, tmp, p);
    pow_q(tmp, dbar13, -(n - 1), 2);
    arb_mul(dz, dz, tmp, p);
    arb_set_ui(tmp, 3);
    arb_div_ui(tmp, tmp, 5, p);
    arb_sqrt(tmp, tmp, p);
    arb_mul(dz, dz, tmp, p);
    dzs(d4, 4, n, a8, dz, pi);
    dzs(d2, 2, n, a8, dz, pi);
    // ff(e) = -(sqrt(6) I1)^e, e^(-nk A)
    arb_mul(ex, nk, a8, p);
    arb_neg(ex, ex);
    arb_exp(ex, ex, p);
    arb_sqrt_ui(tmp, 6, p);
    arb_mul(tmp, tmp, i1, p);
    arb_pow_ui(f4, tmp, 4, p);
    arb_neg(f4, f4);
    arb_pow_ui(f2, tmp, 2, p);
    arb_neg(f2, f2);
    // beta: (4-d) nk e^(-nk A) dzs(4) ff(4); eta_phi2: ((4-d)^2/2) e^(-nk A) dzs(2) ff(2);
    // eta: -(4-d) e^(-nk A) dzs(2) (6 H3 I1/d)
    arb_mul(beta, nk, ex, p);
    arb_mul(beta, beta, d4, p);
    arb_mul(beta, beta, f4, p);
    arb_mul_ui(beta, beta, 3, p);
    arb_mul(eta_phi2, ex, d2, p);
    arb_mul(eta_phi2, eta_phi2, f2, p);
    arb_mul_ui(eta_phi2, eta_phi2, 9, p);
    arb_div_ui(eta_phi2, eta_phi2, 2, p);
    arb_pow_ui(h3, pi, 3, p);
    arb_div_ui(h3, h3, 8, p);
    arb_sub(h3, h3, pi, p);
    arb_sqrt_ui(tmp, 2, p);
    arb_mul(h3, h3, tmp, p);
    arb_mul_ui(h3, h3, 2, p);
    arb_mul(eta, ex, d2, p);
    arb_mul(eta, eta, h3, p);
    arb_mul(eta, eta, i1, p);
    arb_mul_si(eta, eta, -18, p);
    // E0: -6^(N/2)/(pi Gamma(N/2)), 0 at N = 0
    arb_set_ui(tmp, 6);
    pow_q(e0, tmp, n, 2);
    arb_div(e0, e0, pi, p);
    arb_set_si(tmp, n);
    arb_div_ui(tmp, tmp, 2, p);
    if (n > 0) {
      arb_gamma(tmp, tmp, p);
      arb_div(e0, e0, tmp, p);
    } else {
      arb_zero(e0);
    }
    arb_neg(e0, e0);
    for (auto x : all) arb_clear(x);
  }
  ~Amplitudes() {
    arb_clear(beta);
    arb_clear(eta_phi2);
    arb_clear(eta);
    arb_clear(e0);
  }
  Amplitudes(const Amplitudes &) = delete;
  Amplitudes &operator=(const Amplitudes &) = delete;
  // r = x^(num/den)
  static void pow_q(arb_t r, const arb_t x, slong num, slong den) {
    arb_t e;
    arb_init(e);
    arb_set_si(e, num);
    arb_div_si(e, e, den, g_prec);
    arb_pow(r, x, e, g_prec);
    arb_clear(e);
  }
  // r = dzs(e) = -(1/2pi) A^(-(N+e)/2) dz kk(e)
  static void dzs(arb_t r, slong e, slong n, const arb_t a8, const arb_t dz, const arb_t pi) {
    arb_t t, g;
    arb_init(t);
    arb_init(g);
    pow_q(r, a8, -(n + e), 2);
    arb_mul(r, r, dz, g_prec);
    arb_div(r, r, pi, g_prec);
    arb_div_si(r, r, -2, g_prec);
    pow_q(t, pi, n, 2);
    arb_mul(r, r, t, g_prec);
    arb_set_si(g, n + e);
    arb_div_ui(g, g, 2, g_prec);
    arb_gamma(g, g, g_prec);
    arb_div(r, r, g, g_prec);
    slong f = 1, h = 1;
    for (slong i = 2; i <= e; i++) f *= i;
    for (slong i = 2; i <= e / 2; i++) h *= i;
    arb_mul_si(r, r, f, g_prec);
    arb_div_si(r, r, h << (e - 1), g_prec);
    arb_clear(t);
    arb_clear(g);
  }
  // The amplitude of a series, by the prefix of its name; nullptr if none.
  const arb_struct *of(const std::string &name) const {
    if (name.compare(0, 8, "eta_phi2") == 0) return eta_phi2;
    if (name.compare(0, 4, "beta") == 0) return beta;
    if (name.compare(0, 4, "eta_") == 0) return eta;
    if (name == "E0") return e0;
    return nullptr;
  }
};

// Reads "name k p/q" lines into data[name][k]; returns false on a malformed line or an unreadable
// file.
static bool load(const char *path, std::map<std::string, std::vector<std::string>> &data,
    std::string &err) {
  std::ifstream in(path);
  if (!in) {
    err = "cannot open the file";
    return false;
  }
  std::string line, name, value;
  long k;
  for (long ln = 1; std::getline(in, line); ln++) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream is(line);
    if (!(is >> name >> k >> value) || k < 0) {
      err = "line " + std::to_string(ln) + ": not 'name k p/q'";
      return false;
    }
    auto &v = data[name];
    if ((long)v.size() <= k) v.resize(k + 1);
    v[k] = value;
  }
  return true;
}

static std::vector<slong> parse_list(const std::string &s) {
  std::vector<slong> out;
  std::istringstream is(s);
  std::string tok;
  while (std::getline(is, tok, ',')) out.push_back(atol(tok.c_str()));
  return out;
}

int main(int argc, char **argv) {
  const char *usage =
    "usage: extract [--richardson M,...] [--prec BITS] FILE K N [NAME:b[:a] ...]\n";
  std::vector<slong> rich_m;
  int a = 1;
  for (; a + 1 < argc && argv[a][0] == '-'; a += 2) {
    if (!strcmp(argv[a], "--richardson")) rich_m = parse_list(argv[a + 1]);
    else if (!strcmp(argv[a], "--prec")) g_prec = atol(argv[a + 1]);
    else break;
  }
  if (argc - a < 3 || argv[a][0] == '-') {
    fprintf(stderr, "%s", usage);
    return 1;
  }
  std::map<std::string, std::vector<std::string>> data;
  std::string err;
  if (!load(argv[a], data, err)) {
    fprintf(stderr, "extract: %s: %s\n", argv[a], err.c_str());
    return 1;
  }
  const slong K = atol(argv[a + 1]), n = atol(argv[a + 2]);
  std::vector<std::string> specs(argv + a + 3, argv + argc);
  const std::string sa = "3/" + std::to_string(n + 8), sb = std::to_string(n + 4) + "/2",
    se = std::to_string(n + 2) + "/2", s0 = std::to_string(n - 2) + "/2";
  if (specs.empty()) {
    specs = {"beta_paper:" + sb, "eta_phi2_paper:" + sb, "eta_paper:" + se, "beta_test:" + sb,
      "eta_phi2_test:" + sb};
    if (n > 0) specs.push_back("E0:" + s0 + ":1/8");
  }
  for (auto &sp : specs)
    if (sp == "E0") sp = "E0:" + s0 + ":1/8";
  const Amplitudes amp(n);
  printf("# N = %ld, K = %ld, %ld bits; amplitudes of largeorder.py at d = 1 (DBAR13 = e^2/3): "
    "c_beta = %s, c_eta_phi2 = %s, c_eta = %s; E0: c = -6^(N/2)/(pi Gamma(N/2)) = %s\n", (long)n,
    (long)K, (long)g_prec, str(amp.beta, 30, 0).c_str(), str(amp.eta_phi2, 30, 0).c_str(),
    str(amp.eta, 30, 0).c_str(), str(amp.e0, 30, 0).c_str());
  fmpq_t qa, qb, f, fp, nrm, q;
  fmpq *qs[] = {qa, qb, f, fp, nrm, q};
  for (auto x : qs) fmpq_init(x);
  fmpq_set_si(q, -(21 * n * n + 54 * n + 20), 72);
  char *e0d1 = fmpq_get_str(nullptr, 10, q);
  printf("# E0: exact d1 = -(21N^2+54N+20)/72 = %s\n", e0d1);
  flint_free(e0d1);
  std::vector<arb_struct> out(ND + 1);
  for (auto &x : out) arb_init(&x);
  arb_t r, gb, cc;
  arb_init(r);
  arb_init(gb);
  arb_init(cc);
  for (const auto &sp : specs) {
    const size_t c1 = sp.find(':');
    const std::string name = sp.substr(0, c1);
    std::string bs = c1 == std::string::npos ? sb : sp.substr(c1 + 1), as = sa;
    if (bs.find(':') != std::string::npos) {
      as = bs.substr(bs.find(':') + 1);
      bs = bs.substr(0, bs.find(':'));
    }
    if (fmpq_set_str(qb, bs.c_str(), 10) || fmpq_set_str(qa, as.c_str(), 10)) {
      fprintf(stderr, "extract: %s: bad a or b\n", sp.c_str());
      return 1;
    }
    const auto &raw = data[name];
    if ((slong)raw.size() < K + 1) {
      fprintf(stderr, "extract: %s: %s has only %ld orders\n", argv[a], name.c_str(),
        (long)raw.size());
      return 1;
    }
    printf("# %s: a = %s, b = %s\n", name.c_str(), as.c_str(), bs.c_str());
    Seq t(K + 1), bk(K + 1);
    fmpq_one(nrm);
    fmpq_zero(fp);
    for (slong k = 1; k <= K; k++) {
      if (fmpq_set_str(f, raw[k].c_str(), 10)) {
        fprintf(stderr, "extract: %s: %s[%ld] is not a rational\n", argv[a], name.c_str(), (long)k);
        return 1;
      }
      // nrm = prod_(i<=k) -a (i + b); t_k = f_k/nrm
      fmpq_set_si(q, k, 1);
      fmpq_add(q, q, qb);
      fmpq_mul(q, q, qa);
      fmpq_neg(q, q);
      if (fmpq_is_zero(q)) {
        fprintf(stderr, "extract: %s: a (k + b) vanishes at k = %ld\n", sp.c_str(), (long)k);
        return 1;
      }
      fmpq_mul(nrm, nrm, q);
      fmpq_div(q, f, nrm);
      arb_set_fmpq(t[k], q, g_prec);
      // b_k = -f_k/(a f_(k-1)) - k
      if (k >= 2 && !fmpq_is_zero(fp)) {
        fmpq_div(q, f, fp);
        fmpq_div(q, q, qa);
        fmpq_neg(q, q);
        fmpq_sub_si(q, q, k);
        arb_set_fmpq(bk[k], q, g_prec);
      }
      fmpq_set(fp, f);
    }
    for (slong m : {4, 8, 16, 32}) {
      if (m > K - 3) continue;
      richardson(r, bk, K - m, m);
      printf("ratio %s %ld %s\n", name.c_str(), (long)m, str(r, 15, 0).c_str());
    }
    if (!rich_m.empty()) {
      for (slong m : rich_m) {
        if (m > K - 2) continue;
        extract_richardson(out, t, K, m, 3);
        printf("rich %s %ld %ld", name.c_str(), (long)K, (long)m);
        for (slong i = 0; i <= 3; i++) printf(" %s", str(&out[i], 40, ARB_STR_NO_RADIUS).c_str());
        printf("\n");
      }
      continue;
    }
    for (slong kend : {K, K - 10})
      for (slong m : {30, 40, 50, 60, 70, 80, 100, 120}) {
        if (m > kend - 10) continue;
        if (!extract_factorial(out, t, kend, m, qb)) {
          printf("# %s kend = %ld, m = %ld: the factorial-series system is singular at this "
            "precision\n", name.c_str(), (long)kend, (long)m);
          continue;
        }
        printf("fit %s %ld %ld", name.c_str(), (long)kend, (long)m);
        for (slong i = 0; i <= ND; i++)
          printf(" %s %.3e", str(&out[i], 45, ARB_STR_NO_RADIUS).c_str(),
            mag_get_d(arb_radref(&out[i])));
        printf("\n");
      }
    // The amplitude c = C/Gamma(b+1) against largeorder.py.
    const slong mbest = K >= 160 ? 80 : 50;
    if (!extract_factorial(out, t, K, mbest, qb)) continue;
    arb_set_fmpq(gb, qb, g_prec);
    arb_add_ui(gb, gb, 1, g_prec);
    arb_gamma(gb, gb, g_prec);
    arb_div(cc, &out[0], gb, g_prec);
    printf("amplitude %s %s", name.c_str(), str(cc, 30, 0).c_str());
    if (const arb_struct *ca = amp.of(name)) {
      arb_div(cc, cc, ca, g_prec);
      arb_sub_ui(cc, cc, 1, g_prec);
      printf(" %s", str(cc, 5, 0).c_str());
    }
    printf("\n");
    fflush(stdout);
  }
  arb_clear(r);
  arb_clear(gb);
  arb_clear(cc);
  for (auto &x : out) arb_clear(&x);
  for (auto x : qs) fmpq_clear(x);
  return 0;
}

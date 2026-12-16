/*
    on_series.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Exact perturbative series of the one-dimensional O(N) phi^4 theory,
    the O(N) anharmonic oscillator
      H = -(1/2) nabla^2 + (1/2) x.x + (g/24) (x.x)^2 - h x_1   (m0 = 1)
    with a constant source h, to order g^K: the ground-state energy E0,
    the zero-momentum vertex functions Gamma2, Gamma4 (= Gamma4_1111),
    Gamma21 = dGamma2/dm0^2 and Z = 1/(dGamma^(2)/dp^2)(0), the
    susceptibility chi and W4 in the bare coupling g, and beta, eta and
    eta_phi2 in ubar, in the paper scheme (m^2 = Z Gamma2, ubar = nk Z^2
    Gamma4/m^3, nk = (N+8)/24, the d = 1 bubble 1/4 times (N+8)/6) and in
    the test scheme (the same with Z = 1, where eta vanishes).

    Basis. The su(1,1) towers of O(N) angular momentum l = 0 and 1, and a
    third one, A, with K+ = a+.a+/2 and the unnormalized states
      |n;0) = (K+)^n |0>,  |n;1) = (K+)^n a1+ |0>,
      |n;A) = (K+)^n (a1+)^2 |0>.
    With s = l + N/2 (and s = 2 + N/2 in A),
      (x.x)|n) = |n+1) + (s + 2n)|n) + n (s + n - 1)|n-1)   (+ |n;0) in A),
      (H0 - N/2)|n) = (l + 2n)|n)   (l = 2 in A),
      (n;l|n;l) = n! (s)_n,  (n+1;0|n;A) = (n+1)! (1 + N/2)_n,
      (n;A|n;A) = 2 n! (1 + N/2)_n (N + 3n + 2)/(N + 2),
    the other products vanishing, and the source, X1 = a1 + a1+ = sqrt(2)
    x1, couples the towers as
      X1|n;0) = |n;1) + n|n-1;1),  X1|n;1) = |n;0) + |n;A) + n|n-1;A),
    so that every component is rational (for N = 1, |n;0) = 2^-n |2n),
    |n;1) = 2^-n |2n+1) in the oscillator basis of n1_series.cpp). The
    tower A is not irreducible, |n;A) = |n;2) + (2/N)|n+1;0) with |n;2) the
    l = 2 tower (of norm 2 (N-1)/N n! (2 + N/2)_n), but its algebra is
    polynomial in N, apart from a 1/(N + 2): the results, rational
    functions of N regular at N = 0, follow for N = 0 (by continuation in
    N) from the same arithmetic as for N >= 1, and N = 1 needs no special
    case. At N = 0, E0 vanishes identically (every vacuum diagram has a
    closed O(N) loop).

    Rayleigh-Schroedinger perturbation theory with intermediate
    normalization, W = (x.x)^2/24: the ground state psi (l = 0), E^(k) = (W
    psi^(k-1))_0; u1 = (H - E0)^-1 X1 psi and u2 = (H - E0)^-1 u1 (l = 1,
    gap 1 + 2n); b = X1 u1 = b0 + bA (b0 = u1 in l = 0, bA in A), and w =
    w0 + wA, (H - E0) w = b - beta psi: wA = (H - E0)^-1 bA in A (gap 2 +
    2n), and w0, in l = 0, the reduced resolvent of b0 minus the l = 0 part
    of W wA, with the gauge w0_0 = 0, whose multiplier is beta =
    <psi|b>/<psi|psi> (checked). With Npsi = <psi|psi>, S1 = <X1 psi|u1>,
    S2 = <u1|u1>, S3 = <u1|u2> and S4 = <b|w> - beta <psi|w>,
      Gamma2 = Npsi/S1,  Z = S1^2/(Npsi S3),
      W4 = 6 (S4/Npsi - S2 S1/Npsi^2),  Gamma4 = -W4 Gamma2^4,
      Gamma21 = Gamma2 - (3/2) g dGamma2/dg,
    and, with x = g/m^3 and m d/dm = -3 x d/dx at fixed bare g,
      beta = -3 x dubar/dx,  eta = -3 x d ln Z/dx,
      eta_phi2 = 3 x d ln Gamma21/dx,
    composed with x(ubar).

    Arithmetic. For N = 0 and N >= 2 the coefficient of order k carries
    O(k^2) bits (the gaps l + 2n leave primes up to about 4k in the
    denominators; for N = 1 they cancel), so that rational arithmetic would
    cost about K^6 time and K^4 memory. The recursions and the series
    algebra (inverse, inverse square root, reversion, composition,
    logarithm) are therefore run modulo primes p ~ 2^62 (every denominator
    met is a product of primes < 4K + 32 and of N + 2 and N + 8, so no such
    p divides one), and every coefficient is rebuilt by Chinese
    remaindering and rational reconstruction from NP primes, then verified
    modulo NV further primes: a wrong reconstruction survives that with
    probability about 2^(-62 NV). NP is estimated from N and K (at K = 250,
    about 1750 for N = 0 and N >= 2, and 200 for N = 1) and raised by a
    quarter, reusing the residues, until every coefficient is reconstructed
    and verified. Internal checks at every prime: component 0 of the w0
    equation vanishes, beta Npsi = <psi|b>, and eta = 0 in the test scheme;
    the low orders are compared exactly with the O(N) Feynman diagrams.

    usage:
      on_series [-p NP] [-v NV] N K PREFIX
    writes PREFIX.exact.txt and PREFIX.json (series.h); -p fixes the
    number of primes (no retries), -v sets NV (default 16). The primes
    are spread over OMP_NUM_THREADS threads. Exit status 0, 1 on bad
    usage or output, 2 if a check fails or a reconstruction does not
    verify. K = 250: 9-12 minutes per N = 0 or N >= 2 on two threads, about
    a minute for N = 1, 140 MB.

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
#include <flint/nmod.h>
#include <flint/nmod_poly.h>
#include <flint/nmod_vec.h>
#include <flint/ulong_extras.h>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "series.h"

typedef std::vector<ulong> Vec;
typedef std::vector<Vec> Orders;

static slong g_k, g_n;

static int omp_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

// Everything that depends on the prime: the field, small inverses, the (x.x) coefficients and the
// norms of the towers l = 0, 1 and A (index 2), the products (n+1;0|n;A), the energy.
struct Field {
  nmod_t m;
  Vec inv;
  ulong inv24, nk;
  Vec a[3], b[3], norm[3], cross;
  Vec e;
  explicit Field(ulong p) {
    nmod_init(&m, p);
    const slong imax = 4 * g_k + 32, nmax = 2 * g_k + 8;
    inv.assign(imax, 0);
    for (slong i = 1; i < imax; i++) inv[i] = n_invmod(i, p);
    inv24 = inv[24];
    nk = q(g_n + 8, 24);
    for (int l = 0; l < 3; l++) {
      const ulong s = q(2 * l + g_n, 2);
      a[l].resize(nmax);
      b[l].resize(nmax);
      norm[l].resize(nmax);
      for (slong i = 0; i < nmax; i++) {
        a[l][i] = nmod_add(s, nmod_set_ui(2 * i, m), m);
        b[l][i] = nmod_mul(nmod_set_ui(i + 1, m), nmod_add(s, nmod_set_ui(i, m), m), m);
      }
      if (l < 2) {
        // (n;l|n;l) = n (s + n - 1) (n-1;l|n-1;l)
        norm[l][0] = 1;
        for (slong i = 1; i < nmax; i++)
          norm[l][i] = nmod_mul(norm[l][i - 1], nmod_mul(i, nmod_add(s, nmod_set_ui(i - 1, m), m),
            m), m);
      }
    }
    // A: (n;A|n;A) = 2 (n;1|n;1) (N + 3n + 2)/(N + 2) and (n+1;0|n;A) = (n+1) (n;1|n;1)
    const ulong c = q(2, g_n + 2);
    cross.resize(nmax);
    for (slong i = 0; i < nmax; i++) {
      norm[2][i] = nmod_mul(nmod_mul(norm[1][i], nmod_set_ui(g_n + 3 * i + 2, m), m), c, m);
      cross[i] = nmod_mul(norm[1][i], nmod_set_ui(i + 1, m), m);
    }
  }
  // num/den mod p (den > 0 and small)
  ulong q(slong num, slong den) const {
    ulong r = num >= 0 ? nmod_set_ui(num, m) : nmod_neg(nmod_set_ui(-num, m), m);
    return nmod_mul(r, n_invmod(den, m.n), m);
  }
};

// sum_i a_i b_i mod p: the products (< 2^125 for p < 2^62.5) are summed in 128 bits, reduced every
// 8 terms.
static ulong dot(const ulong *a, const ulong *b, slong n, const nmod_t &m) {
  ulong r = 0;
  for (slong i = 0; i < n;) {
    unsigned __int128 acc = r;
    for (slong j = 0; j < 8 && i < n; j++, i++) acc += (unsigned __int128)a[i] * b[i];
    r = n_ll_mod_preinv((ulong)(acc >> 64), (ulong)acc, m.n, m.ninv);
  }
  return r;
}

// y = (x.x) v in tower l (2: A, without its part in l = 0): y_m = v_(m-1) + (s + 2m) v_m +
// (m+1)(s+m) v_(m+1).
static Vec r2(const Field &f, const Vec &v, int l) {
  const slong n = v.size();
  Vec y(n + 1, 0);
  for (slong i = 0; i <= n; i++) {
    ulong t = i >= 1 ? v[i - 1] : 0;
    if (i < n) t = nmod_add(t, nmod_mul(f.a[l][i], v[i], f.m), f.m);
    if (i + 1 < n) t = nmod_add(t, nmod_mul(f.b[l][i], v[i + 1], f.m), f.m);
    y[i] = t;
  }
  return y;
}
// W v in tower l (2: A, the part in A).
static Vec w_op(const Field &f, const Vec &v, int l) {
  Vec y = r2(f, r2(f, v, l), l);
  _nmod_vec_scalar_mul_nmod(y.data(), y.data(), y.size(), f.inv24, f.m);
  return y;
}
// The part in l = 0 of W v for v in A: as (x.x)|n;A) has the component |n;0), it is [(x.x) v (in
// A) + (x.x) v (in l = 0)]/24.
static Vec w_leak(const Field &f, const Vec &v) {
  Vec y = r2(f, v, 2);
  const Vec z = r2(f, v, 0);
  _nmod_vec_add(y.data(), y.data(), z.data(), y.size(), f.m);
  _nmod_vec_scalar_mul_nmod(y.data(), y.data(), y.size(), f.inv24, f.m);
  return y;
}
// X1 from tower 0 to 1, and the part in A of X1 from tower 1: y_m = v_m + (m+1) v_(m+1).
static Vec x_up(const Field &f, const Vec &v) {
  const slong n = v.size();
  Vec y(n);
  for (slong i = 0; i < n; i++)
    y[i] = i + 1 < n ? nmod_add(v[i], nmod_mul(i + 1, v[i + 1], f.m), f.m) : v[i];
  return y;
}
// acc += c v (over the common length)
static void axpy(Vec &acc, ulong c, const Vec &v, const nmod_t &m) {
  const slong n = FLINT_MIN((slong)acc.size(), (slong)v.size());
  if (c) _nmod_vec_scalar_addmul_nmod(acc.data(), v.data(), n, c, m);
}
// (H - E0) U = SRC in tower l = 1 or 2 (A, the part in A; gap l + 2n), order by order.
static Orders solve_gap(const Field &f, const Orders &src, int l) {
  Orders u(g_k + 1);
  for (slong k = 0; k <= g_k; k++) {
    Vec acc = src[k];
    if (k) axpy(acc, nmod_neg(1, f.m), w_op(f, u[k - 1], l), f.m);
    for (slong j = 1; j <= k; j++) axpy(acc, f.e[j], u[k - j], f.m);
    for (slong i = 0; i < (slong)acc.size(); i++) acc[i] = nmod_mul(acc[i], f.inv[l + 2 * i], f.m);
    u[k] = acc;
  }
  return u;
}
// The bras (A^(j)|, as their products with the states |n;l) of tower l = 0 or 1.
static Orders bra(const Field &f, const Orders &a, int l) {
  Orders r(a.size());
  for (size_t j = 0; j < a.size(); j++) {
    r[j].resize(a[j].size());
    for (size_t i = 0; i < a[j].size(); i++) r[j][i] = nmod_mul(a[j][i], f.norm[l][i], f.m);
  }
  return r;
}
// The bras of A0 + AA (in l = 0 and A; AA null if absent), as their products R0 with the states
// |n;0) and RA with the |n;A): R0_m = A0_m (m;0|m;0) + AA_(m-1) (m;0|m-1;A), RA_n = AA_n (n;A|n;A)
// + A0_(n+1) (n+1;0|n;A).
static void bra_0a(const Field &f, const Orders &a0, const Orders *aa, Orders &r0, Orders &ra) {
  r0.assign(a0.size(), Vec());
  ra.assign(a0.size(), Vec());
  const Vec none;
  for (size_t j = 0; j < a0.size(); j++) {
    const Vec &x = a0[j], &y = aa ? (*aa)[j] : none;
    const slong nx = x.size(), ny = y.size();
    Vec &u = r0[j], &v = ra[j];
    u.assign(FLINT_MAX(nx, ny + 1), 0);
    v.assign(FLINT_MAX(ny, nx - 1), 0);
    for (slong i = 0; i < nx; i++) u[i] = nmod_mul(x[i], f.norm[0][i], f.m);
    for (slong i = 0; i < ny; i++) {
      u[i + 1] = nmod_add(u[i + 1], nmod_mul(y[i], f.cross[i], f.m), f.m);
      v[i] = nmod_mul(y[i], f.norm[2][i], f.m);
    }
    for (slong i = 0; i + 1 < nx; i++)
      v[i] = nmod_add(v[i], nmod_mul(x[i + 1], f.cross[i], f.m), f.m);
  }
}
// S_k = sum_j (R^(j)|B^(k-j)), the bras R from bra or bra_0a; with S, adds to it.
static Vec cauchy(const Field &f, const Orders &r, const Orders &b, Vec s = Vec()) {
  if (s.empty()) s.assign(g_k + 1, 0);
  for (slong j = 0; j <= g_k; j++)
    for (slong k = j; k <= g_k; k++) {
      const slong n = FLINT_MIN((slong)r[j].size(), (slong)b[k - j].size());
      s[k] = nmod_add(s[k], dot(r[j].data(), b[k - j].data(), n, f.m), f.m);
    }
  return s;
}

// Series algebra (nmod_poly).
struct Poly {
  nmod_poly_t p;
  explicit Poly(ulong n) { nmod_poly_init(p, n); }
  ~Poly() { nmod_poly_clear(p); }
  Poly(const Poly &) = delete;
  Poly &operator=(const Poly &) = delete;
};
static void from_vec(nmod_poly_t p, const Vec &v, slong len) {
  nmod_poly_zero(p);
  for (slong k = 0; k < len && k < (slong)v.size(); k++) nmod_poly_set_coeff_ui(p, k, v[k]);
}
// r = s x dp/dx
static void x_der(nmod_poly_t r, const nmod_poly_t p, slong len, slong s, const nmod_t &m) {
  nmod_poly_zero(r);
  for (slong k = 1; k < len; k++) {
    const ulong c = s >= 0 ? nmod_set_ui(s * k, m) : nmod_neg(nmod_set_ui(-s * k, m), m);
    nmod_poly_set_coeff_ui(r, k, nmod_mul(nmod_poly_get_coeff_ui(p, k), c, m));
  }
}
// beta, eta and eta_phi2 in ubar (length len) from Gamma2, Gamma4, Gamma21 and Z in g.
static void rg(const Field &f, nmod_poly_t beta, nmod_poly_t eta, nmod_poly_t eta_phi2,
    const nmod_poly_t g2, const nmod_poly_t g4, const nmod_poly_t g21, const nmod_poly_t z,
    slong len) {
  const ulong p = f.m.n;
  Poly m2(p), mi(p), mi3(p), xg(p), ug(p), gx(p), u(p), bx(p), xu(p), t(p), lz(p);
  nmod_poly_mullow(m2.p, z, g2, len); // m^2 = Z Gamma2
  nmod_poly_invsqrt_series(mi.p, m2.p, len); // 1/m
  nmod_poly_mullow(t.p, mi.p, mi.p, len);
  nmod_poly_mullow(mi3.p, t.p, mi.p, len); // 1/m^3
  nmod_poly_shift_left(xg.p, mi3.p, 1);
  nmod_poly_truncate(xg.p, len); // x = g/m^3
  nmod_poly_mullow(t.p, z, z, len);
  nmod_poly_mullow(ug.p, t.p, g4, len);
  nmod_poly_mullow(t.p, ug.p, mi3.p, len);
  nmod_poly_scalar_mul_nmod(ug.p, t.p, f.nk); // ubar(g) = nk Z^2 Gamma4/m^3
  nmod_poly_revert_series(gx.p, xg.p, len); // g(x)
  nmod_poly_compose_series(u.p, ug.p, gx.p, len); // ubar(x)
  nmod_poly_revert_series(xu.p, u.p, len); // x(ubar)
  x_der(bx.p, u.p, len, -3, f.m);
  nmod_poly_compose_series(beta, bx.p, xu.p, len);
  nmod_poly_compose_series(t.p, z, gx.p, len);
  nmod_poly_log_series(lz.p, t.p, len);
  x_der(bx.p, lz.p, len, -3, f.m);
  nmod_poly_compose_series(eta, bx.p, xu.p, len);
  nmod_poly_compose_series(t.p, g21, gx.p, len);
  nmod_poly_log_series(lz.p, t.p, len);
  x_der(bx.p, lz.p, len, 3, f.m);
  nmod_poly_compose_series(eta_phi2, bx.p, xu.p, len);
}

// All the output series modulo p, in out[series][k]; returns the internal consistency.
static bool run_prime(ulong p, std::vector<Vec> &out) {
  Field f(p);
  const nmod_t &m = f.m;
  const slong K = g_k;
  // Ground state (l = 0).
  Orders psi(K + 1);
  f.e.assign(K + 2, 0);
  f.e[0] = f.q(g_n, 2);
  psi[0] = Vec(1, 1);
  for (slong k = 1; k <= K + 1; k++) {
    const Vec wp = w_op(f, psi[k - 1], 0); // length 2k+1
    f.e[k] = wp[0];
    if (k > K) break;
    Vec acc(2 * k + 1);
    for (slong i = 0; i < 2 * k + 1; i++) acc[i] = nmod_neg(wp[i], m);
    for (slong j = 1; j < k; j++) axpy(acc, f.e[j], psi[k - j], m);
    acc[0] = 0;
    for (slong i = 1; i < 2 * k + 1; i++) acc[i] = nmod_mul(acc[i], f.inv[2 * i], m);
    psi[k] = acc;
  }
  // l = 1: u1, u2; then b = X1 u1 = b0 + bA, b0 = u1 in l = 0, bA in A.
  Orders xpsi(K + 1), ba(K + 1), w0(K + 1);
  for (slong k = 0; k <= K; k++) xpsi[k] = x_up(f, psi[k]);
  const Orders u1 = solve_gap(f, xpsi, 1), u2 = solve_gap(f, u1, 1);
  const Orders &b0 = u1;
  for (slong k = 0; k <= K; k++) ba[k] = x_up(f, u1[k]);
  // A: wA (gap 2 + 2n); l = 0: the reduced resolvent of b0 minus the part in l = 0 of W wA, gauge
  // w0_0 = 0; beta^(k) makes component 0 of the equation vanish.
  const Orders wa = solve_gap(f, ba, 2);
  bool ok0 = true;
  Vec beta(K + 1);
  for (slong k = 0; k <= K; k++) {
    Vec ww = k ? w_op(f, w0[k - 1], 0) : Vec();
    if (k) axpy(ww, 1, w_leak(f, wa[k - 1]), m);
    beta[k] = k ? nmod_sub(b0[k][0], ww[0], m) : b0[k][0];
    Vec acc = b0[k];
    for (slong j = 0; j <= k; j++) axpy(acc, nmod_neg(beta[j], m), psi[k - j], m);
    if (k) axpy(acc, nmod_neg(1, m), ww, m);
    for (slong j = 1; j <= k; j++) axpy(acc, f.e[j], w0[k - j], m);
    ok0 = ok0 && acc[0] == 0;
    acc[0] = 0;
    for (slong i = 1; i < (slong)acc.size(); i++) acc[i] = nmod_mul(acc[i], f.inv[2 * i], m);
    w0[k] = acc;
  }
  // Inner products and the functions of g: <b|w>, <psi|w>, <psi|b> with the products across l = 0
  // and A.
  Orders rp0, rpa, rb0, rba;
  bra_0a(f, psi, nullptr, rp0, rpa);
  bra_0a(f, b0, &ba, rb0, rba);
  const Orders ru1 = bra(f, u1, 1);
  const Vec npsi = cauchy(f, rp0, psi), s1 = cauchy(f, bra(f, xpsi, 1), u1),
    s2 = cauchy(f, ru1, u1), s3 = cauchy(f, ru1, u2), tb = cauchy(f, rba, wa, cauchy(f, rb0, w0)),
    pw = cauchy(f, rpa, wa, cauchy(f, rp0, w0)), pb = cauchy(f, rpa, ba, cauchy(f, rp0, b0));
  const slong len = K + 1;
  Poly pn(p), p1(p), p2(p), p3(p), pt(p), pp(p), pbeta(p), ppb(p), g2(p), g4(p), g21(p), z(p),
    s4(p), w4(p), chi(p), one(p), q(p), r(p);
  from_vec(pn.p, npsi, len);
  from_vec(p1.p, s1, len);
  from_vec(p2.p, s2, len);
  from_vec(p3.p, s3, len);
  from_vec(pt.p, tb, len);
  from_vec(pp.p, pw, len);
  from_vec(pbeta.p, beta, len);
  from_vec(ppb.p, pb, len);
  nmod_poly_mullow(q.p, pbeta.p, pn.p, len);
  const bool okb = nmod_poly_equal(q.p, ppb.p); // beta Npsi = <psi|b>
  nmod_poly_inv_series(q.p, p1.p, len);
  nmod_poly_mullow(g2.p, pn.p, q.p, len); // Gamma2 = Npsi/S1
  nmod_poly_inv_series(chi.p, g2.p, len);
  nmod_poly_mullow(q.p, pn.p, p3.p, len);
  nmod_poly_inv_series(r.p, q.p, len);
  nmod_poly_mullow(q.p, p1.p, p1.p, len);
  nmod_poly_mullow(z.p, q.p, r.p, len); // Z = S1^2/(Npsi S3)
  nmod_poly_mullow(q.p, pbeta.p, pp.p, len);
  nmod_poly_sub(s4.p, pt.p, q.p); // S4 = <b|w> - beta <psi|w>
  nmod_poly_inv_series(r.p, pn.p, len);
  nmod_poly_mullow(w4.p, s4.p, r.p, len);
  nmod_poly_mullow(q.p, p2.p, p1.p, len);
  nmod_poly_mullow(q.p, q.p, r.p, len);
  nmod_poly_mullow(q.p, q.p, r.p, len);
  nmod_poly_sub(w4.p, w4.p, q.p);
  nmod_poly_scalar_mul_nmod(w4.p, w4.p, 6); // W4 = 6 (S4/Npsi - S2 S1/Npsi^2)
  nmod_poly_mullow(q.p, g2.p, g2.p, len);
  nmod_poly_mullow(q.p, q.p, q.p, len);
  nmod_poly_mullow(g4.p, w4.p, q.p, len);
  nmod_poly_neg(g4.p, g4.p); // Gamma4 = -W4 Gamma2^4
  nmod_poly_zero(g21.p);
  // Gamma21_k = (1 - 3k/2) Gamma2_k
  for (slong k = 0; k < len; k++)
    nmod_poly_set_coeff_ui(g21.p, k,
      nmod_mul(nmod_poly_get_coeff_ui(g2.p, k), f.q(2 - 3 * k, 2), m));
  nmod_poly_one(one.p);
  Poly beta_p(p), eta_p(p), eta_phi2_p(p), beta_t(p), eta_t(p), eta_phi2_t(p);
  rg(f, beta_p.p, eta_p.p, eta_phi2_p.p, g2.p, g4.p, g21.p, z.p, len);
  rg(f, beta_t.p, eta_t.p, eta_phi2_t.p, g2.p, g4.p, g21.p, one.p, len);
  const bool okt = nmod_poly_is_zero(eta_t.p);
  const nmod_poly_struct *res[NSERIES] = {nullptr, g2.p, g4.p, g21.p, z.p, chi.p, w4.p, beta_p.p,
    eta_p.p, eta_phi2_p.p, beta_t.p, eta_phi2_t.p};
  out.assign(NSERIES, Vec());
  out[S_E0] = f.e;
  for (int s = 1; s < NSERIES; s++) {
    out[s].assign(len, 0);
    for (slong k = 0; k < len; k++) out[s][k] = nmod_poly_get_coeff_ui(res[s], k);
  }
  return ok0 && okb && okt;
}

// A number of primes that suffices with a margin: the largest coefficient has about 40 K bits
// (numerator and denominator) for N = 1 and 1.45 K^2 for N = 0 and N >= 2.
static slong estimate_primes(slong n, slong k) {
  const double bits = n == 1 ? 40.0 * k : 1.45 * k * k + 12.0 * k;
  return (slong)(1.15 * bits / 62) + 16;
}

int main(int argc, char **argv) {
  const char *usage = "usage: on_series [-p NP] [-v NV] N K PREFIX\n";
  slong np_fixed = 0, nv = 16;
  int a = 1;
  for (; a < argc && argv[a][0] == '-' && argv[a][1]; a += 2) {
    if (a + 1 >= argc || (strcmp(argv[a], "-p") && strcmp(argv[a], "-v"))) {
      fprintf(stderr, "%s", usage);
      return 1;
    }
    (argv[a][1] == 'p' ? np_fixed : nv) = atol(argv[a + 1]);
  }
  if (argc - a != 3 || nv < 1) {
    fprintf(stderr, "%s", usage);
    return 1;
  }
  g_n = atol(argv[a]);
  g_k = atol(argv[a + 1]);
  const std::string prefix = argv[a + 2];
  if (g_n < 0 || g_k < 4) {
    fprintf(stderr, "on_series: N >= 0 and K >= 4 are needed\n");
    return 1;
  }
  seconds();
  slong np = np_fixed > 0 ? np_fixed : estimate_primes(g_n, g_k);
  printf("# O(%ld) anharmonic oscillator, K = %ld: multimodular, %ld primes (%ld bits) + %ld "
    "verification primes, %d threads\n", (long)g_n, (long)g_k, (long)np, (long)(62 * np), (long)nv,
    omp_threads());
  fflush(stdout);
  std::vector<ulong> primes;
  std::vector<std::vector<Vec>> res; // res[prime][series][k]
  slong total = 0;
  for (int s = 0; s < NSERIES; s++) total += s == S_E0 ? g_k + 2 : g_k + 1;
  fmpq *coef = _fmpq_vec_init(total);
  std::vector<int> ser(total);
  std::vector<slong> ord(total);
  for (slong i = 0, s = 0; s < NSERIES; s++)
    for (slong k = 0; k < (s == S_E0 ? g_k + 2 : g_k + 1); k++, i++) {
      ser[i] = s;
      ord[i] = k;
    }
  bool consistent = true;
  for (;;) {
    // Residues for the primes not done yet.
    const slong have = primes.size(), need = np + nv;
    ulong p = have ? primes.back() : UWORD(1) << 62;
    while ((slong)primes.size() < need) primes.push_back(p = n_nextprime(p, 1));
    res.resize(need);
    slong done = 0, bad = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : bad)
    for (slong i = have; i < need; i++) {
      if (!run_prime(primes[i], res[i])) bad++;
#pragma omp critical
      {
        if (++done % 100 == 0) {
          printf("#   %ld primes done (%.1f s)\n", (long)(have + done), seconds());
          fflush(stdout);
        }
      }
    }
    consistent = consistent && !bad;
    printf("# residues done (%.1f s); internal consistency (w0 component 0, beta Npsi = <psi|b>, "
      "eta test = 0): %s\n", seconds(), bad ? "FAILED" : "OK");
    // Chinese remaindering, rational reconstruction, verification.
    fmpz_comb_t comb;
    fmpz_comb_init(comb, primes.data(), np);
    fmpz_t mod;
    fmpz_init_set_ui(mod, 1);
    for (slong i = 0; i < np; i++) fmpz_mul_ui(mod, mod, primes[i]);
    slong nfail = 0, nverr = 0, maxbits = 0, maxat = 0;
#pragma omp parallel reduction(+ : nfail, nverr)
    {
      fmpz_comb_temp_t temp;
      fmpz_comb_temp_init(temp, comb);
      fmpz_t c;
      fmpz_init(c);
      std::vector<ulong> r(np);
      slong mb = 0, ma = 0;
#pragma omp for schedule(dynamic, 16)
      for (slong i = 0; i < total; i++) {
        for (slong j = 0; j < np; j++) r[j] = res[j][ser[i]][ord[i]];
        fmpz_multi_CRT_ui(c, r.data(), comb, temp, 0);
        if (fmpz_sgn(c) < 0) fmpz_add(c, c, mod);
        if (!fmpq_reconstruct_fmpz(coef + i, c, mod)) {
          nfail++;
          continue;
        }
        const slong bits = fmpz_bits(fmpq_numref(coef + i)) + fmpz_bits(fmpq_denref(coef + i));
        if (bits > mb) {
          mb = bits;
          ma = i;
        }
        // num = den r mod q for every verification prime q
        for (slong j = np; j < np + nv; j++) {
          const ulong qq = primes[j], nm = fmpz_fdiv_ui(fmpq_numref(coef + i), qq),
            dn = fmpz_fdiv_ui(fmpq_denref(coef + i), qq);
          if (nm != (ulong)((unsigned __int128)dn * res[j][ser[i]][ord[i]] % qq)) {
            nverr++;
            break;
          }
        }
      }
#pragma omp critical
      {
        if (mb > maxbits) {
          maxbits = mb;
          maxat = ma;
        }
      }
      fmpz_clear(c);
      fmpz_comb_temp_clear(temp);
    }
    printf("# reconstruction done (%.1f s): %ld failures, %ld verification mismatches; largest "
      "coefficient %s[%ld] with %ld bits (numerator + denominator) against a modulus of %ld bits\n",
      seconds(), (long)nfail, (long)nverr, SERIES_NAMES[ser[maxat]], (long)ord[maxat],
      (long)maxbits, (long)fmpz_bits(mod));
    fflush(stdout);
    fmpz_clear(mod);
    fmpz_comb_clear(comb);
    if (!nfail && !nverr) break;
    if (np_fixed > 0) {
      printf("# RESULT NOT VALID: too few primes (-p %ld)\n", (long)np_fixed);
      return 2;
    }
    np += np / 4 + 8;
    printf("# raising the number of primes to %ld\n", (long)np);
  }
  Output o(g_n, g_k);
  for (slong i = 0; i < total; i++) fmpq_poly_set_coeff_fmpq(o.s[ser[i]], ord[i], coef + i);
  _fmpq_vec_clear(coef, total);
  printf("# all %ld coefficients reconstructed and verified modulo %ld further primes\n",
    (long)total, (long)nv);
  int bad = !report("internal consistency at every prime", consistent);
  bad += check_low_orders(o);
  printf("# %d check(s) FAILED\n", bad);
  if (!write_output(o, prefix)) return 1;
  printf("# total %.1f s\n", seconds());
  return bad ? 2 : 0;
}

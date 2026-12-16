/*
    inst.hpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Numerical machinery for loop computations around the instanton of the
    phi^4 theory, in the normalization of Malatesta, Parisi and Rizzo
    (-Delta Phi + Phi - Phi^3 = 0), in d = 3 and, as a check, d = 1.
    Every radial function lives on a Grid of panels as a piecewise
    Chebyshev series (PFun); linear radial ODEs are solved panel by panel
    by spectral integration (collocation of y'' at first-kind Chebyshev
    nodes), which stays stable when the equation is stiff. The
    fluctuation operators M = -Delta + 1 - cv Phi^2 (cv = 3: longitudinal,
    zero modes d_mu Phi in l = 1; cv = 1: transverse, zero mode Phi in
    l = 0) are handled per partial wave l: the radial Green function is
      ell_l(r, r') = g0_l(r<, r>) sum_k coef_k A_k(r<) B_k(r>),
    with g0_l = i_l(r<) k_l(r>) the free one and A_k, B_k smooth ratios to
    i_l and k_l, so that no exponential growth or decay is ever stored. In
    the zero-mode sector the operator is inverted in one of three ways
    (Zm): the exact inverse of M + sum |chi><chi| (the Gaussian gauge),
    the L2 pseudo-inverse (the delta gauge), or the M0-orthogonal
    construction of the eigenfunction representation of Malatesta, Parisi
    and Rizzo. The kernels H = L - G0 are resummed over l with their
    singular part, W(r, r') e^-|x-y| / (8 pi), W = (V(r) + V(r'))/2,
    subtracted per partial wave and added back in closed form, so that the
    coincident terms fall like l^-4; the tail in l is fitted and summed
    with Hurwitz zeta functions. Integrals over x and y in d = 3 use
    coordinates centred on x, in which every integrand is smooth. Its
    validation and the programs of this directory are described in
    README.md; ../higher/eval_d3.cpp, the table of the propagators of
    ../tropical and ../../integrators/waves use it too.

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
#include <functional>
#include <vector>

namespace inst {
// Quadrature.
// Gauss-Legendre nodes (ascending) and weights on [-1, 1].
void gauss_legendre(int n, std::vector<double> &x, std::vector<double> &w);
// Composite Gauss-Legendre on the panels edges[i]..edges[i+1], n nodes each.
void composite_gl(const std::vector<double> &edges, int n, std::vector<double> &x,
    std::vector<double> &w);
// Panels.
// Grid: radial panels [edges[p], edges[p+1]] on [0, R], n first-kind Chebyshev nodes per panel (the
// collocation points; never r = 0). Node j of panel p has global index p * n + j.
struct Grid {
  std::vector<double> edges;
  int n = 20;
  int np() const { return (int)edges.size() - 1; }
  int nn() const { return np() * n; }
  double rmax() const { return edges.back(); }
  int panel(double r) const;
  double node(int p, int j) const;
  std::vector<double> nodes() const;
  // Standard layout: [0, h] split geometrically into ngeo + 1 panels (h/2^ngeo, ..., h/2, h), then
  // width h up to 8, 2 h up to 16, 4 h up to R.
  static Grid make(double R = 36., int n = 20, double h = 0.5, int ngeo = 4);
};
// PFun: piecewise Chebyshev series on a Grid (any number of coefficients per panel). Evaluation
// clamps r to [0, R]: beyond R a function keeps its value at R (right for the ratio functions,
// whose potential term vanishes there; quantities with a known tail, such as Phi, add it
// themselves).
struct PFun {
  const Grid *g = nullptr;
  std::vector<std::vector<double>> c;
  double operator()(double r) const;
  double d1(double r) const;
  double d2(double r) const;
  // Cumulative integral: dir > 0 int_0^r, dir < 0 int_r^R.
  PFun cumint(int dir) const;
  double integral() const;
  std::vector<double> at_nodes() const;
  static PFun from_nodes(const Grid &g, const std::vector<double> &v);
  static PFun from(const Grid &g, const std::function<double(double)> &f);
};
// Bank: many PFuns on one grid, evaluated together (the Chebyshev polynomials are computed once).
struct Bank {
  const Grid *g = nullptr;
  int m = 0, nf = 0;
  std::vector<double> data;
  void build(const Grid &grid, const std::vector<const PFun *> &fs);
  void eval(double r, double *out) const;
};
// Linear ODE y'' + p y' + q y = f, with p, q, f given at the grid nodes, solved panel by panel.
// dir > 0: y(0) = y0, y'(0) = y1, outwards; dir < 0: y(R) = y0, y'(R) = y1, inwards.
PFun solve_ivp(const Grid &g, const std::vector<double> &p, const std::vector<double> &q,
    const std::vector<double> &f, double y0, double y1, int dir);
// First-order linear ODE y' + P y = F (P, F at the grid nodes), panel by panel by spectral
// integration: dir > 0: y(0) = y0, outwards; dir < 0: y(R) = y0, inwards (the composite kernels
// L w L of higher/eval_d3.cpp).
PFun solve_first(const Grid &g, const std::vector<double> &P, const std::vector<double> &F,
    double y0, int dir);
// Free radial solutions of -Delta + 1 in sector l (d = 3: modified spherical Bessel functions, i_0
// = sinh r / r, k_0 = e^-r / r; d = 1: l = 0 even, i = cosh r, l = 1 odd, i = sinh r, k = e^-r),
// normalized to r^(d-1) (i k' - i' k) = -1, so that g0_l(r, r') = i_l(r<) k_l(r>). Returns, for l =
// 0..L: li = ln i_l, lk = ln k_l, yu = i_l'/i_l, yw = k_l'/k_l (arrays of size L + 1). The
// logarithms of i_l come from a backward continued fraction, those of k_l from the forward
// recurrence, so that any l works at any r.
void free_logs(int d, double r, int L, double *li, double *lk, double *yu, double *yw);
// Angular factor: K(x, y) = sum_l kappa_l P_l(cos theta) k_l(r, r'); d = 3: (2 l + 1)/(4 pi), d =
// 1: 1/2 with P_l(z) = z^l, z = sign(x y).
double kappa(int d, int l);
// Degeneracy of sector l (2 l + 1 in d = 3, 1 in d = 1) and solid angle Omega_d (4 pi, 2).
double degeneracy(int d, int l);
double solid_angle(int d);
// Free propagator G0(rho) and the kernel of M0^-2 (d = 3: e^-rho/(4 pi rho), e^-rho/(8 pi); d = 1:
// e^-rho/2, (1 + rho) e^-rho/4).
double g0_kernel(int d, double rho);
double g0sq_kernel(int d, double rho);
// Instanton: Phi on the grid (two-sided collocation: Newton on the nonlinear equation outwards from
// 0 and inwards from R, matched at r = 2 by Newton on (Phi(0), C)); Phi = C k_0(r) beyond R.
class Instanton {
 public:
  Instanton(int d, const Grid &g, double rmatch = 2.);
  int d;
  const Grid *g;
  double phi0 = 0, cinf = 0;
  PFun phi;
  double operator()(double r) const;
  double d1(double r) const;
  double d2(double r) const;
  // Laplacian Phi'' + (d-1) Phi'/r = Phi - Phi^3.
  double lap(double r) const;
  // Omega_d int r^(d-1+p) Phi^k dr (I_k for p = 0, J_1 for k = 1 and p = 2; tail beyond R
  // included).
  double moment(int k, int p = 0) const;
  double a() const { return moment(4) / 4; }
};
// Zero-mode treatments: orth = exact inverse of M + sum_m |chi_m><chi_m| (the Gaussian gauge,
// Eq. 67 of Malatesta, Parisi and Rizzo); perp = the L2 pseudo-inverse alone (the delta gauge: orth
// without the rank term sum_m |chi_m><chi_m| / A^2); mpr = the M0-orthogonal construction (the
// inverse of M + c M0 |chi><chi| M0, which is what the eigenfunction representation of their Eqs.
// 38, 75-78 and 91-92 converges to). The coincident kernels and the two-point sums compute orth and
// mpr; perp subtracts the rank term, sum_m chi_m(x) chi_m(y) / A^2 = Phi'(r) Phi'(r') z / A^2 for
// the translations in d = 3.
enum class Zm { orth, mpr, perp };
// Separable term coef * A(r<) * B(r>) of a radial kernel divided by g0_l.
struct Term {
  double coef;
  int ia, ib;
};
// Fluctuation operator M = -Delta + 1 - cv Phi^2 with partial waves l = 0..lmax; lzm is the sector
// of the zero modes (1 for cv = 3, translations; 0 for cv = 1, the rotation Phi itself).
class Fluct {
 public:
  Fluct(const Instanton &in, double cv, int lzm, int lmax);
  const Instanton *in;
  const Grid *g;
  int d, lmax, lzm;
  double cv;
  // Potential V = cv Phi^2.
  double pot(double r) const;
  // Zero-mode sector data: chi (radial), its norm nchi = int r^(d-1) chi^2, the full-space norm
  // afull = nchi / kappa_lzm (= A = I_4/4 for the translations, I_2 for the rotation), cmpr =
  // <chi|V|chi> (radial), c0 = <chi|G chi>/nchi^2 and bmpr = <V chi|G_perp V chi> (radial).
  PFun chi;
  double nchi = 0, afull = 0, c0 = 0, cmpr = 0, bmpr = 0;
  // Radial kernel ell_l(r, r'), h_l = ell_l - g0_l, and g0_l.
  double ell(int l, double r, double rp, Zm zm) const;
  double hpw(int l, double r, double rp, Zm zm) const;
  double g0pw(int l, double r, double rp) const;
  // Radial inverse in sector l: (M_l^-1 src)(r) = int_0^R ell_l(r, s) src(s) s^(d-1) ds (at l = 0,
  // 1 by integrals of the unscaled i_l and k_l; from l = 2, where k_l s^(d-1) is not smooth at the
  // origin, of the scaled ones).
  PFun apply(int l, const PFun &src, Zm zm) const;
  // The same with the free kernel g0_l.
  PFun apply_free(int l, const PFun &src) const;
  // Per-l terms at coincidence: t[l] = kappa_l (h_l - W e_l)(r, r) for l = 0..L (orth and mpr;
  // sub = false: without the subtraction of the singular part).
  void hcoinc_terms(double r, int L, bool sub, double *t_orth, double *t_mpr) const;
  // H(x, x) at r in the treatment zm: the partial sums to L (sub: with the singular part resummed)
  // plus the tail beyond L, fitted on L/2..L as sum_j c_j nu^-pw_j (nu = l + 1/2) and summed with
  // Hurwitz zeta functions (pw empty: no tail; d = 1 has no tail).
  double hcoinc(double r, int L, Zm zm, const std::vector<double> &pw, bool sub = true) const;
  // The same at the grid nodes, as a PFun.
  PFun hcoinc_pfun(Zm zm, int L, const std::vector<double> &pw) const;
  // Rank term of the zero-mode sector in full space, P_lzm(z) chi(x) chi(y) / afull^2 with the true
  // tails of chi (Phi Phi / I2^2 for the rotations; z Phi' Phi' / A^2 for the translations): orth =
  // perp + rank.
  double rank_full(double r, double rp, double z) const;
  // Radial data.
  std::vector<PFun> funs;
  std::vector<std::vector<Term>> terms_orth, terms_mpr, terms_perp;
  const std::vector<Term> &terms(int l, Zm zm) const;
  Bank bank;
  std::vector<double> dl;
  // Per-radius cache for the batched kernel evaluation.
  struct Cache {
    double r = -1;
    std::vector<double> li, lk, yu, yw, f;
  };
  void fill(double r, int L, Cache &c) const;
  // Fill a cache from another one at the same radius, evaluating only this operator's radial
  // functions (the free functions do not depend on the potential).
  void fill_from(const Cache &src, Cache &c) const;
  // Per-l terms kappa-less h_l - W e_l of both treatments between the radii of cl <= cg.
  void combine(const Cache &cl, const Cache &cg, int L, bool sub, double *h_orth,
      double *h_mpr) const;
  double wsub(double r, double rp) const;
};
// Gel'fand-Yaglom: per sector l, lnd[l] = ln |det'(1 - Q_l)| (the zero mode removed by the
// derivative in mu of det(1 - mu Q_l) at mu = 1), trq[l] = Tr Q_l = int r^(d-1) V g0_l(r, r) dr,
// sign = sign of det'(1 - Q). ln |Omega_R| = sum_l deg_l (lnd[l] + trq[l]).
struct Gy {
  std::vector<double> lnd, trq;
  double sign = 1;
};
Gy gelfand_yaglom(const Instanton &in, double cv, int lzm, int lmax);
// D_l(mu) = det(1 - mu Q_l) for M0 - mu cv Phi^2 by Gel'fand-Yaglom in sector l (no zero-mode
// removal; independent of Fluct).
double gy_mu(const Instanton &in, double cv, int l, double mu);
// Hurwitz zeta function zeta(s, a) (a >= 1, s > 1; Euler-Maclaurin), and the least-squares fit
// y_i = sum_j c_j nu_i^-p_j.
double hzeta(double s, double a);
std::vector<double> fit_powers(const std::vector<double> &nu, const std::vector<double> &y,
    const std::vector<double> &p);
// Richardson extrapolation of v(L), v(2L) with v(L) = v + c/L^p.
double richardson(double vl, double v2l, double p);
// Full-space integral Omega_d int_0^R r^(d-1) f(r) dr on the grid (no tail).
double radint(const Grid &g, int d, const std::function<double(double)> &f);
// Integrals over x, y in d = 3 in coordinates centred on x: x = r e_z, y = x + rho n; the inner
// variable is r' = |y| in [|r - rho|, r + rho] (dc = r' dr'/(r rho)), split at the breakpoints rpb
// and at r' = r, nrp Gauss points per piece; weights include 8 pi^2 r rho r'. Every integrand is
// then smooth: the singularity of G0 is cancelled by the measure, the |x-y| kinks of H are smooth
// in rho, and the structure of the radial functions is resolved in r'. Points carry z = cos(angle
// between x and y).
struct XYPoint {
  double r, rp, z, rho, w;
};
std::vector<XYPoint> xy_points(const std::vector<double> &redges, int nr,
    const std::vector<double> &rhoedges, int nrho, const std::vector<double> &rpb, int nrp);
// Two-point quadrature points in d = 1: x = s r, y = s z r' (s = +-1, z = +-1) with r, r' on
// composite Gauss-Legendre panels (r' split at r, where the kernels have their |x - y| kink);
// weights 2 w_r w_r' (both signs s), rho = |r - z r'|.
std::vector<XYPoint> x1_points(const std::vector<double> &edges, int n);
// Two-point integrals with the kernels of several operators at once. At every point the integrand
// f receives G0 and, for each operator k, the partial sums h[k][j] of H in the treatment zm (orth
// or mpr) at the cutoffs Ls[j] (sub: singular part resummed); it adds its contributions (the
// weight q.w is the caller's) to acc[0..nacc). The points are split among nthreads threads; returns
// the sums.
using XYMulti =
    std::function<void(const XYPoint &q, double g0, const double *const *h, double *acc)>;
std::vector<double> xy_multi(const std::vector<const Fluct *> &fs, const std::vector<XYPoint> &pts,
    const std::vector<int> &Ls, bool sub, int nacc, const XYMulti &f, int nthreads = 1,
    Zm zm = Zm::orth);
// Momentum space (d = 3): Fourier transform of a radial function (tailc: f = tailc e^-r / r
// beyond R), and K(p) - K(0) of the zero-momentum-subtracted sunset in closed form, (1/(16 pi^2))
// [1 - (3/p) atan(p/3) - ln(1 + p^2/9)/2].
double fourier3(const PFun &f, double p, double tailc = 0);
double kdiff(double p);
// Transverse zero-mode sector by reduction of order (independent of Fluct): for M_T = -Delta + 1 -
// Phi^2, l = 0, whose zero mode is Phi, (M_T (Phi y))(r) = -(r^(d-1) Phi^2 y')' / (r^(d-1) Phi), so
// that v = G_T^perp src = Phi y with r^(d-1) Phi^2 y' = int_r^inf s^(d-1) Phi P src (P = 1 - |Phi>
// <Phi| / I2) and <Phi|v> = 0. beta: src = beta Phi beyond R (0 if src decays faster); returns v on
// the grid and, through yR and ypinf, its continuation beyond R, Phi(r) (yR + ypinf (r - R)).
PFun pinv0_ro(const Instanton &in, const std::function<double(double)> &src, double beta,
    double &yR, double &ypinf);
} // namespace inst

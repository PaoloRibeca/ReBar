/*
    inst.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    Implementation of inst.hpp.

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

#include "inst.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <thread>

namespace inst {
static void die(const char *where, const char *what) {
  fprintf(stderr, "inst::%s: %s\n", where, what);
  exit(1);
}
void gauss_legendre(int n, std::vector<double> &x, std::vector<double> &w) {
  x.assign(n, 0);
  w.assign(n, 0);
  for (int i = 0; i < (n + 1) / 2; ++i) {
    double z = std::cos(M_PI * (i + 0.75) / (n + 0.5)), p1 = 0, p2 = 0, pp = 0;
    for (int it = 0; it < 100; ++it) {
      p1 = 1;
      p2 = 0;
      for (int j = 1; j <= n; ++j) {
        double p3 = p2;
        p2 = p1;
        p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1);
      double dz = p1 / pp;
      z -= dz;
      if (std::fabs(dz) < 1e-17) break;
    }
    p1 = 1;
    p2 = 0;
    for (int j = 1; j <= n; ++j) {
      double p3 = p2;
      p2 = p1;
      p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
    }
    pp = n * (z * p1 - p2) / (z * z - 1);
    x[i] = -z;
    x[n - 1 - i] = z;
    w[i] = w[n - 1 - i] = 2 / ((1 - z * z) * pp * pp);
  }
  if (n % 2) x[n / 2] = 0;
}
void composite_gl(const std::vector<double> &edges, int n, std::vector<double> &x,
    std::vector<double> &w) {
  std::vector<double> gx, gw;
  gauss_legendre(n, gx, gw);
  x.clear();
  w.clear();
  for (size_t p = 0; p + 1 < edges.size(); ++p) {
    double a = edges[p], b = edges[p + 1], s = (b - a) / 2, m = (a + b) / 2;
    for (int j = 0; j < n; ++j) {
      x.push_back(m + s * gx[j]);
      w.push_back(s * gw[j]);
    }
  }
}
// Chebyshev series.
// Clenshaw evaluation of sum_k c_k T_k(x), k < m.
static double cheb_eval(const double *c, int m, double x) {
  double b1 = 0, b2 = 0;
  for (int k = m - 1; k >= 1; --k) {
    double b0 = c[k] + 2 * x * b1 - b2;
    b2 = b1;
    b1 = b0;
  }
  return c[0] + x * b1 - b2;
}
// Antiderivative: F (m + 1 coefficients) of c (m), with F(x0) = 0.
static void cheb_int(const double *c, int m, double *F, double x0) {
  auto cc = [&](int k) { return k < m ? c[k] : 0.; };
  for (int k = 0; k <= m; ++k) F[k] = 0;
  if (m >= 1) F[1] = cc(0) - cc(2) / 2;
  for (int k = 2; k <= m; ++k) F[k] = (cc(k - 1) - cc(k + 1)) / (2 * k);
  double s = 0, t = 1;
  for (int k = 1; k <= m; ++k) {
    t = (k == 1) ? x0 : t * x0;
    s += F[k] * t;
  }
  F[0] = -s;
}
// Derivative: d (m coefficients, last zero) of c (m).
static void cheb_der(const double *c, int m, double *d) {
  for (int k = 0; k < m; ++k) d[k] = 0;
  if (m < 2) return;
  d[m - 2] = 2 * (m - 1) * c[m - 1];
  for (int k = m - 3; k >= 0; --k) d[k] = d[k + 2] + 2 * (k + 1) * c[k + 1];
  d[0] /= 2;
}
// Reference data for n first-kind nodes: values -> coefficients, and the matrices of single and
// double integration from x0 = -1 ([0]) or x0 = +1 ([1]), values at the nodes -> values at the
// nodes.
struct ChebRef {
  int n;
  std::vector<double> xi, v2c, j1[2], j2[2], wq;
};
static const ChebRef &cheb_ref(int n) {
  static std::map<int, ChebRef> cache;
  static std::mutex mtx;
  std::lock_guard<std::mutex> lock(mtx);
  auto it = cache.find(n);
  if (it != cache.end()) return it->second;
  ChebRef R;
  R.n = n;
  R.xi.resize(n);
  R.v2c.assign(n * n, 0);
  for (int j = 0; j < n; ++j) R.xi[j] = -std::cos(M_PI * (2 * j + 1) / (2. * n));
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < n; ++j) {
      double th = M_PI - M_PI * (2 * j + 1) / (2. * n);
      R.v2c[k * n + j] = (k == 0 ? 1. : 2.) / n * std::cos(k * th);
    }
  R.wq.assign(n, 0);
  for (int j = 0; j < n; ++j)
    for (int k = 0; k < n; k += 2) R.wq[j] += R.v2c[k * n + j] * 2. / (1. - k * k);
  for (int s = 0; s < 2; ++s) {
    double x0 = s ? 1. : -1.;
    R.j1[s].assign(n * n, 0);
    R.j2[s].assign(n * n, 0);
    std::vector<double> c(n), F(n + 1), G(n + 2);
    for (int j = 0; j < n; ++j) {
      for (int k = 0; k < n; ++k) c[k] = R.v2c[k * n + j];
      cheb_int(c.data(), n, F.data(), x0);
      cheb_int(F.data(), n + 1, G.data(), x0);
      for (int i = 0; i < n; ++i) {
        R.j1[s][i * n + j] = cheb_eval(F.data(), n + 1, R.xi[i]);
        R.j2[s][i * n + j] = cheb_eval(G.data(), n + 2, R.xi[i]);
      }
    }
  }
  return cache.emplace(n, R).first->second;
}
// Dense LU solve with partial pivoting (A is n x n row-major, overwritten; b overwritten by x).
static void lu_solve(std::vector<double> &A, std::vector<double> &b, int n) {
  for (int k = 0; k < n; ++k) {
    int piv = k;
    for (int i = k + 1; i < n; ++i)
      if (std::fabs(A[i * n + k]) > std::fabs(A[piv * n + k])) piv = i;
    if (A[piv * n + k] == 0) die("lu_solve", "singular matrix");
    if (piv != k) {
      for (int j = 0; j < n; ++j) std::swap(A[k * n + j], A[piv * n + j]);
      std::swap(b[k], b[piv]);
    }
    for (int i = k + 1; i < n; ++i) {
      double f = A[i * n + k] / A[k * n + k];
      if (f == 0) continue;
      for (int j = k + 1; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
      b[i] -= f * b[k];
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    double s = b[i];
    for (int j = i + 1; j < n; ++j) s -= A[i * n + j] * b[j];
    b[i] = s / A[i * n + i];
  }
}
// Grid.
int Grid::panel(double r) const {
  int p = (int)(std::upper_bound(edges.begin(), edges.end(), r) - edges.begin()) - 1;
  return std::max(0, std::min(np() - 1, p));
}
double Grid::node(int p, int j) const {
  const ChebRef &R = cheb_ref(n);
  double a = edges[p], b = edges[p + 1];
  return (a + b) / 2 + (b - a) / 2 * R.xi[j];
}
std::vector<double> Grid::nodes() const {
  std::vector<double> v(nn());
  for (int p = 0; p < np(); ++p)
    for (int j = 0; j < n; ++j) v[p * n + j] = node(p, j);
  return v;
}
Grid Grid::make(double R, int n, double h, int ngeo) {
  Grid g;
  g.n = n;
  double r = h;
  g.edges.push_back(0);
  for (int k = ngeo; k >= 1; --k) g.edges.push_back(h / (1 << k));
  g.edges.push_back(h);
  while (r < R - 1e-12) {
    double w = r < 8 - 1e-12 ? h : r < 16 - 1e-12 ? 2 * h : 4 * h;
    r = std::min(R, r + w);
    g.edges.push_back(r);
  }
  return g;
}
// PFun.
static void locate(const Grid &g, double r, int &p, double &xi) {
  r = std::max(0., std::min(g.rmax(), r));
  p = g.panel(r);
  double a = g.edges[p], b = g.edges[p + 1];
  xi = std::max(-1., std::min(1., (2 * r - a - b) / (b - a)));
}
double PFun::operator()(double r) const {
  int p;
  double xi;
  locate(*g, r, p, xi);
  return cheb_eval(c[p].data(), (int)c[p].size(), xi);
}
double PFun::d1(double r) const {
  int p;
  double xi;
  locate(*g, r, p, xi);
  int m = (int)c[p].size();
  std::vector<double> d(m);
  cheb_der(c[p].data(), m, d.data());
  return cheb_eval(d.data(), m, xi) * 2 / (g->edges[p + 1] - g->edges[p]);
}
double PFun::d2(double r) const {
  int p;
  double xi;
  locate(*g, r, p, xi);
  int m = (int)c[p].size();
  std::vector<double> d(m), e(m);
  cheb_der(c[p].data(), m, d.data());
  cheb_der(d.data(), m, e.data());
  double s = 2 / (g->edges[p + 1] - g->edges[p]);
  return cheb_eval(e.data(), m, xi) * s * s;
}
PFun PFun::cumint(int dir) const {
  PFun F;
  F.g = g;
  F.c.resize(c.size());
  int np = g->np();
  double run = 0;
  for (int k = 0; k < np; ++k) {
    int p = dir > 0 ? k : np - 1 - k;
    int m = (int)c[p].size();
    double s = (g->edges[p + 1] - g->edges[p]) / 2;
    std::vector<double> I(m + 1);
    cheb_int(c[p].data(), m, I.data(), dir > 0 ? -1. : 1.);
    for (auto &v : I) v *= dir > 0 ? s : -s;
    I[0] += run;
    run = cheb_eval(I.data(), m + 1, dir > 0 ? 1. : -1.);
    F.c[p] = I;
  }
  return F;
}
double PFun::integral() const {
  double t = 0;
  for (int p = 0; p < g->np(); ++p) {
    double s = (g->edges[p + 1] - g->edges[p]) / 2;
    for (size_t k = 0; k < c[p].size(); k += 2) t += s * c[p][k] * 2. / (1. - (double)k * k);
  }
  return t;
}
std::vector<double> PFun::at_nodes() const {
  const ChebRef &R = cheb_ref(g->n);
  std::vector<double> v(g->nn());
  for (int p = 0; p < g->np(); ++p)
    for (int j = 0; j < g->n; ++j)
      v[p * g->n + j] = cheb_eval(c[p].data(), (int)c[p].size(), R.xi[j]);
  return v;
}
PFun PFun::from_nodes(const Grid &g, const std::vector<double> &v) {
  const ChebRef &R = cheb_ref(g.n);
  int n = g.n;
  PFun f;
  f.g = &g;
  f.c.assign(g.np(), std::vector<double>(n, 0));
  for (int p = 0; p < g.np(); ++p)
    for (int k = 0; k < n; ++k) {
      double s = 0;
      for (int j = 0; j < n; ++j) s += R.v2c[k * n + j] * v[p * n + j];
      f.c[p][k] = s;
    }
  return f;
}
PFun PFun::from(const Grid &g, const std::function<double(double)> &fn) {
  std::vector<double> x = g.nodes(), v(x.size());
  for (size_t i = 0; i < x.size(); ++i) v[i] = fn(x[i]);
  return from_nodes(g, v);
}
// Bank.
void Bank::build(const Grid &grid, const std::vector<const PFun *> &fs) {
  g = &grid;
  nf = (int)fs.size();
  m = 0;
  for (auto f : fs)
    for (auto &cp : f->c) m = std::max(m, (int)cp.size());
  int np = g->np();
  data.assign((size_t)np * nf * m, 0);
  for (int p = 0; p < np; ++p)
    for (int f = 0; f < nf; ++f) {
      const std::vector<double> &cp = fs[f]->c[p];
      for (size_t k = 0; k < cp.size(); ++k) data[((size_t)p * nf + f) * m + k] = cp[k];
    }
}
void Bank::eval(double r, double *out) const {
  int p;
  double xi;
  locate(*g, r, p, xi);
  std::vector<double> T(m);
  T[0] = 1;
  if (m > 1) T[1] = xi;
  for (int k = 2; k < m; ++k) T[k] = 2 * xi * T[k - 1] - T[k - 2];
  const double *d = &data[(size_t)p * nf * m];
  for (int f = 0; f < nf; ++f) {
    double s = 0;
    const double *df = d + (size_t)f * m;
    for (int k = 0; k < m; ++k) s += df[k] * T[k];
    out[f] = s;
  }
}
// Linear IVP by spectral integration.
// One panel: given the start values (y0, y1) at x0 = -1 (s = 0) or +1 (s = 1), solves for sigma =
// y'' at the nodes, returns the n + 2 coefficients of y and the values (y, y') at the other end.
static void panel_ivp(const Grid &g, int p, int s, const double *pc, const double *qc,
    const double *fc, double y0, double y1, std::vector<double> &Y, double &ye0, double &ye1) {
  const ChebRef &R = cheb_ref(g.n);
  int n = g.n;
  double a = g.edges[p], b = g.edges[p + 1], h = (b - a) / 2, x0 = s ? 1. : -1., r0 = s ? b : a;
  std::vector<double> A(n * n), rhs(n);
  const std::vector<double> &J1 = R.j1[s], &J2 = R.j2[s];
  for (int i = 0; i < n; ++i) {
    double ri = g.node(p, i);
    for (int j = 0; j < n; ++j)
      A[i * n + j] = (i == j) + pc[i] * h * J1[i * n + j] + qc[i] * h * h * J2[i * n + j];
    rhs[i] = fc[i] - pc[i] * y1 - qc[i] * (y0 + y1 * (ri - r0));
  }
  lu_solve(A, rhs, n);
  std::vector<double> c(n), F(n + 1);
  for (int k = 0; k < n; ++k) {
    double t = 0;
    for (int j = 0; j < n; ++j) t += R.v2c[k * n + j] * rhs[j];
    c[k] = t;
  }
  cheb_int(c.data(), n, F.data(), x0);
  Y.assign(n + 2, 0);
  cheb_int(F.data(), n + 1, Y.data(), x0);
  for (auto &v : Y) v *= h * h;
  Y[0] += y0 - y1 * h * x0;
  Y[1] += y1 * h;
  ye0 = cheb_eval(Y.data(), n + 2, -x0);
  ye1 = y1 + h * cheb_eval(F.data(), n + 1, -x0);
}
PFun solve_ivp(const Grid &g, const std::vector<double> &p, const std::vector<double> &q,
    const std::vector<double> &f, double y0, double y1, int dir) {
  PFun y;
  y.g = &g;
  y.c.resize(g.np());
  int np = g.np(), n = g.n;
  for (int k = 0; k < np; ++k) {
    int pp = dir > 0 ? k : np - 1 - k;
    panel_ivp(g, pp, dir > 0 ? 0 : 1, &p[pp * n], &q[pp * n], &f[pp * n], y0, y1, y.c[pp], y0, y1);
  }
  return y;
}
// First-order linear ODE y' + P y = F, panel by panel by spectral integration (inst.hpp).
PFun solve_first(const Grid &g, const std::vector<double> &P, const std::vector<double> &F,
    double y0, int dir) {
  const ChebRef &R = cheb_ref(g.n);
  int n = g.n, np = g.np();
  PFun y;
  y.g = &g;
  y.c.resize(np);
  double ys = y0;
  std::vector<double> A(n * n), b(n);
  for (int k = 0; k < np; ++k) {
    int p = dir > 0 ? k : np - 1 - k, s = dir > 0 ? 0 : 1;
    double h = (g.edges[p + 1] - g.edges[p]) / 2;
    const std::vector<double> &J1 = R.j1[s];
    const double *Pp = &P[p * n], *Fp = &F[p * n];
    for (int i = 0; i < n; ++i) {
      double t = 0;
      for (int j = 0; j < n; ++j) {
        A[i * n + j] = (i == j) + h * J1[i * n + j] * Pp[j];
        t += J1[i * n + j] * Fp[j];
      }
      b[i] = ys + h * t;
    }
    lu_solve(A, b, n);
    double q = 0;
    for (int j = 0; j < n; ++j) q += R.wq[j] * (Fp[j] - Pp[j] * b[j]);
    ys += (dir > 0 ? h : -h) * q;
    y.c[p].assign(n, 0);
    for (int kk = 0; kk < n; ++kk) {
      double t = 0;
      for (int j = 0; j < n; ++j) t += R.v2c[kk * n + j] * b[j];
      y.c[p][kk] = t;
    }
  }
  return y;
}
// Free functions.
static double ln_sinhc(double r) {
  if (r < 0.5) {
    double x = r * r, s = 0, t = 1;
    // sinh r / r - 1 = sum_k x^k/(2k+1)!
    double f = 1;
    for (int k = 1; k <= 9; ++k) {
      f *= (2. * k) * (2. * k + 1);
      t *= x;
      s += t / f;
    }
    return std::log1p(s);
  }
  if (r < 20) return std::log(std::sinh(r) / r);
  return r - std::log(2 * r) + std::log1p(-std::exp(-2 * r));
}
void free_logs(int d, double r, int L, double *li, double *lk, double *yu, double *yw) {
  if (d == 1) {
    double e2 = std::exp(-2 * r);
    li[0] = r + std::log1p(e2) - M_LN2;
    yu[0] = std::tanh(r);
    lk[0] = -r;
    yw[0] = -1;
    if (L >= 1) {
      li[1] = std::log(r) + ln_sinhc(r);
      yu[1] = 1 / std::tanh(r);
      lk[1] = -r;
      yw[1] = -1;
    }
    return;
  }
  double rho = 1 + 1 / r;
  lk[0] = -r - std::log(r);
  yw[0] = -rho;
  for (int l = 1; l <= L; ++l) {
    lk[l] = lk[l - 1] + std::log(rho);
    rho = 1 / rho + (2 * l + 1) / r;
    yw[l] = l / r - rho;
  }
  int top = std::max(L, (int)(2 * r)) + 40;
  double nu = top + 1.5, tau = r / (nu + std::sqrt(nu * nu + r * r));
  thread_local std::vector<double> t;
  t.resize(L + 1);
  for (int l = top; l >= 1; --l) {
    tau = 1 / (tau + (2 * l + 1) / r);
    if (l - 1 <= L) t[l - 1] = tau;
  }
  li[0] = ln_sinhc(r);
  yu[0] = t[0];
  for (int l = 1; l <= L; ++l) {
    li[l] = li[l - 1] + std::log(t[l - 1]);
    yu[l] = l / r + t[l];
  }
}
double kappa(int d, int l) {
  return d == 3 ? (2 * l + 1) / (4 * M_PI) : 0.5;
}
double degeneracy(int d, int l) {
  return d == 3 ? 2 * l + 1 : 1;
}
double solid_angle(int d) {
  return d == 3 ? 4 * M_PI : 2;
}
double g0_kernel(int d, double rho) {
  return d == 3 ? std::exp(-rho) / (4 * M_PI * rho) : std::exp(-rho) / 2;
}
double g0sq_kernel(int d, double rho) {
  return d == 3 ? std::exp(-rho) / (8 * M_PI) : (1 + rho) * std::exp(-rho) / 4;
}
// Instanton.
static double k0(int d, double r) {
  return d == 3 ? std::exp(-r) / r : std::exp(-r);
}
static double k0p(int d, double r) {
  return d == 3 ? -std::exp(-r) * (1 / r + 1 / (r * r)) : -std::exp(-r);
}
// Nonlinear panel solve of y'' + (d-1)/r y' - y + y^3 = 0 by Newton on sigma = y''.
static void panel_nl(const Grid &g, int d, int p, int s, double y0, double y1,
    std::vector<double> &Y, double &ye0, double &ye1) {
  const ChebRef &R = cheb_ref(g.n);
  int n = g.n;
  double a = g.edges[p], b = g.edges[p + 1], h = (b - a) / 2, x0 = s ? 1. : -1., r0 = s ? b : a;
  const std::vector<double> &J1 = R.j1[s], &J2 = R.j2[s];
  std::vector<double> sig(n), y(n), yp(n), ri(n), A(n * n), res(n);
  for (int i = 0; i < n; ++i) ri[i] = g.node(p, i);
  double s0 = (r0 > 0 ? -(d - 1) * y1 / r0 : 0) + y0 - y0 * y0 * y0;
  if (r0 == 0) s0 /= d;
  for (int i = 0; i < n; ++i) sig[i] = s0;
  for (int it = 0; it < 60; ++it) {
    for (int i = 0; i < n; ++i) {
      double t1 = 0, t2 = 0;
      for (int j = 0; j < n; ++j) {
        t1 += J1[i * n + j] * sig[j];
        t2 += J2[i * n + j] * sig[j];
      }
      yp[i] = y1 + h * t1;
      y[i] = y0 + y1 * (ri[i] - r0) + h * h * t2;
    }
    double big = 0, dmax = 0;
    for (int i = 0; i < n; ++i) {
      double pc = (d - 1) / ri[i], qc = -1 + 3 * y[i] * y[i];
      res[i] = sig[i] + pc * yp[i] - y[i] + y[i] * y[i] * y[i];
      for (int j = 0; j < n; ++j)
        A[i * n + j] = (i == j) + pc * h * J1[i * n + j] + qc * h * h * J2[i * n + j];
      big = std::max(big, std::fabs(sig[i]));
    }
    lu_solve(A, res, n);
    for (int i = 0; i < n; ++i) {
      sig[i] -= res[i];
      dmax = std::max(dmax, std::fabs(res[i]));
    }
    if (dmax <= 1e-15 * (1 + big)) break;
  }
  std::vector<double> c(n), F(n + 1);
  for (int k = 0; k < n; ++k) {
    double t = 0;
    for (int j = 0; j < n; ++j) t += R.v2c[k * n + j] * sig[j];
    c[k] = t;
  }
  cheb_int(c.data(), n, F.data(), x0);
  Y.assign(n + 2, 0);
  cheb_int(F.data(), n + 1, Y.data(), x0);
  for (auto &v : Y) v *= h * h;
  Y[0] += y0 - y1 * h * x0;
  Y[1] += y1 * h;
  ye0 = cheb_eval(Y.data(), n + 2, -x0);
  ye1 = y1 + h * cheb_eval(F.data(), n + 1, -x0);
}
Instanton::Instanton(int d_, const Grid &g_, double rmatch) : d(d_), g(&g_) {
  int np = g->np(), pm = 0;
  for (int p = 0; p <= np; ++p)
    if (std::fabs(g->edges[p] - rmatch) < std::fabs(g->edges[pm] - rmatch)) pm = p;
  double R = g->rmax();
  phi.g = g;
  phi.c.resize(np);
  auto out = [&](double p0, double &v, double &dv, bool keep) {
    double y0 = p0, y1 = 0;
    std::vector<double> Y;
    for (int p = 0; p < pm; ++p) {
      panel_nl(*g, d, p, 0, y0, y1, Y, y0, y1);
      if (keep) phi.c[p] = Y;
    }
    v = y0;
    dv = y1;
  };
  auto in = [&](double C, double &v, double &dv, bool keep) {
    double y0 = C * k0(d, R), y1 = C * k0p(d, R);
    std::vector<double> Y;
    for (int p = np - 1; p >= pm; --p) {
      panel_nl(*g, d, p, 1, y0, y1, Y, y0, y1);
      if (keep) phi.c[p] = Y;
    }
    v = y0;
    dv = y1;
  };
  double p0 = d == 3 ? 4.3373877 : std::sqrt(2.), C, vo, dvo, vi, dvi;
  out(p0, vo, dvo, false);
  in(1, vi, dvi, false);
  C = vo / vi;
  for (int it = 0; it < 40; ++it) {
    out(p0, vo, dvo, false);
    in(C, vi, dvi, false);
    double f1 = vo - vi, f2 = dvo - dvi;
    double hp = 1e-7 * p0, hc = 1e-7 * C, a1, a2, b1, b2;
    out(p0 + hp, a1, a2, false);
    in(C + hc, b1, b2, false);
    double j11 = (a1 - vo) / hp, j21 = (a2 - dvo) / hp, j12 = -(b1 - vi) / hc;
    double j22 = -(b2 - dvi) / hc, det = j11 * j22 - j12 * j21;
    double dp = (f1 * j22 - f2 * j12) / det, dc = (j11 * f2 - j21 * f1) / det;
    p0 -= dp;
    C -= dc;
    if (std::fabs(dp) < 1e-16 * p0 && std::fabs(dc) < 1e-15 * std::fabs(C)) break;
  }
  out(p0, vo, dvo, true);
  in(C, vi, dvi, true);
  phi0 = p0;
  cinf = C;
}
double Instanton::operator()(double r) const {
  return r <= g->rmax() ? phi(r) : cinf * k0(d, r);
}
double Instanton::d1(double r) const {
  return r <= g->rmax() ? phi.d1(r) : cinf * k0p(d, r);
}
double Instanton::d2(double r) const {
  double f = (*this)(r);
  if (r < 1e-8) return (f - f * f * f) / d;
  return -(d - 1) * d1(r) / r + f - f * f * f;
}
double Instanton::lap(double r) const {
  double f = (*this)(r);
  return f - f * f * f;
}
double Instanton::moment(int k, int p) const {
  std::vector<double> x, w;
  composite_gl(g->edges, g->n + 8, x, w);
  double s = 0;
  for (size_t i = 0; i < x.size(); ++i)
    s += w[i] * std::pow(x[i], d - 1 + p) * std::pow((*this)(x[i]), k);
  std::vector<double> te = {g->rmax(), g->rmax() + 5, g->rmax() + 15, g->rmax() + 40};
  composite_gl(te, 30, x, w);
  for (size_t i = 0; i < x.size(); ++i)
    s += w[i] * std::pow(x[i], d - 1 + p) * std::pow((*this)(x[i]), k);
  return solid_angle(d) * s;
}
// Fluctuation operator.
// Smallest radius at which kernels are evaluated (the free functions are singular at r = 0; every
// kernel is smooth there, and the shift costs O(1e-10)).
static const double RMIN = 1e-5;
double Fluct::pot(double r) const {
  double f = (*in)(r);
  return cv * f * f;
}
double Fluct::wsub(double r, double rp) const {
  return (pot(r) + pot(rp)) / 2;
}
static void node_logs(int d, const std::vector<double> &x, int L, std::vector<double> &LI,
    std::vector<double> &LK, std::vector<double> &YU, std::vector<double> &YW) {
  size_t nn = x.size(), m = L + 1;
  LI.resize(nn * m);
  LK.resize(nn * m);
  YU.resize(nn * m);
  YW.resize(nn * m);
  for (size_t i = 0; i < nn; ++i)
    free_logs(d, x[i], L, &LI[i * m], &LK[i * m], &YU[i * m], &YW[i * m]);
}
static PFun apply_terms(const Fluct &F, int l, const std::vector<Term> &terms, const PFun &src) {
  const Grid &g = *F.g;
  int nn = g.nn(), d = F.d;
  std::vector<double> x = g.nodes(), sv = src.at_nodes(), out(nn, 0), fi(nn), fk(nn);
  std::vector<double> yi(nn), yk(nn), el(nn);
  std::vector<double> a(l + 1), b(l + 1), c(l + 1), e(l + 1);
  for (int i = 0; i < nn; ++i) {
    free_logs(d, x[i], l, a.data(), b.data(), c.data(), e.data());
    fi[i] = std::exp(a[l]);
    fk[i] = std::exp(b[l]);
    yi[i] = c[l];
    yk[i] = e[l];
    el[i] = std::exp(a[l] + b[l]);
  }
  for (const Term &t : terms) {
    std::vector<double> U(nn), W(nn), iu(nn), iw(nn);
    std::vector<double> av = F.funs[t.ia].at_nodes(), bv = F.funs[t.ib].at_nodes();
    if (l >= 2) {
      // From l = 2 on, k_l s^(d-1) ~ s^(1-l) has no Chebyshev series on the first panel: the
      // integrals are taken scaled, A = i_l^-1 int_0^r i_l a f s^(d-1) and B = k_l^-1 int_r^R
      // k_l b f s^(d-1), as y' + (ln i_l)' y = a f s^(d-1) outwards from 0 and y' + (ln k_l)' y
      // = -b f s^(d-1) inwards from R, and K_l f = sum_t c_t i_l k_l (b_t A_t + a_t B_t) (l = 0,
      // 1 keep the integrals of the unscaled functions).
      for (int i = 0; i < nn; ++i) {
        double wt = std::pow(x[i], d - 1) * sv[i];
        iu[i] = av[i] * wt;
        iw[i] = -bv[i] * wt;
      }
      std::vector<double> A = solve_first(g, yi, iu, 0, +1).at_nodes();
      std::vector<double> B = solve_first(g, yk, iw, 0, -1).at_nodes();
      for (int i = 0; i < nn; ++i) out[i] += t.coef * el[i] * (bv[i] * A[i] + av[i] * B[i]);
      continue;
    }
    for (int i = 0; i < nn; ++i) {
      U[i] = t.coef * fi[i] * av[i];
      W[i] = fk[i] * bv[i];
      double wt = std::pow(x[i], d - 1) * sv[i];
      iu[i] = U[i] * wt;
      iw[i] = W[i] * wt;
    }
    std::vector<double> cu = PFun::from_nodes(g, iu).cumint(+1).at_nodes();
    std::vector<double> cw = PFun::from_nodes(g, iw).cumint(-1).at_nodes();
    for (int i = 0; i < nn; ++i) out[i] += W[i] * cu[i] + U[i] * cw[i];
  }
  return PFun::from_nodes(g, out);
}
Fluct::Fluct(const Instanton &in_, double cv_, int lzm_, int lmax_)
    : in(&in_), g(in_.g), d(in_.d), lmax(lmax_), lzm(lzm_), cv(cv_) {
  if (d == 1) lmax = std::min(lmax, 1);
  int nn = g->nn(), m = lmax + 1;
  std::vector<double> x = g->nodes(), LI, LK, YU, YW;
  node_logs(d, x, lmax, LI, LK, YU, YW);
  std::vector<double> V(nn), zero(nn, 0), pu(nn), pw(nn);
  for (int i = 0; i < nn; ++i) V[i] = pot(x[i]);
  dl.assign(lmax + 1, 0);
  terms_orth.assign(lmax + 1, {});
  terms_mpr.assign(lmax + 1, {});
  terms_perp.assign(lmax + 1, {});
  funs.push_back(PFun::from(*g, [](double) { return 1.; }));
  for (int l = 0; l <= lmax; ++l) {
    if (l == lzm) continue;
    for (int i = 0; i < nn; ++i) {
      pu[i] = 2 * YU[i * m + l] + (d - 1) / x[i];
      pw[i] = 2 * YW[i * m + l] + (d - 1) / x[i];
    }
    int ia = (int)funs.size();
    funs.push_back(solve_ivp(*g, pu, V, zero, 1, 0, +1));
    funs.push_back(solve_ivp(*g, pw, V, zero, 1, 0, -1));
    dl[l] = funs[ia](g->rmax());
    terms_orth[l] = terms_mpr[l] = terms_perp[l] = {{1 / dl[l], ia, ia + 1}};
  }
  if (lzm >= 0 && lzm <= lmax) {
    int l = lzm;
    std::vector<double> ch(nn), ach(nn), bch(nn);
    for (int i = 0; i < nn; ++i) {
      ch[i] = lzm == 0 ? (*in)(x[i]) : in->d1(x[i]);
      ach[i] = ch[i] / std::exp(LI[i * m + l]);
      bch[i] = ch[i] / std::exp(LK[i * m + l]);
      pu[i] = 2 * YU[i * m + l] + (d - 1) / x[i];
      pw[i] = 2 * YW[i * m + l] + (d - 1) / x[i];
    }
    chi = PFun::from_nodes(*g, ch);
    int iac = (int)funs.size();
    funs.push_back(PFun::from_nodes(*g, ach));
    funs.push_back(PFun::from_nodes(*g, bch));
    int ibc = iac + 1;
    // u1: regular, M u1 = -chi; w1: decaying, M w1 = -chi (asymptotically C r k_l'(r)/2).
    funs.push_back(solve_ivp(*g, pu, V, ach, 0, 0, +1));
    int iau = iac + 2;
    double R = g->rmax();
    std::vector<double> tli(l + 1), tlk(l + 1), tyu(l + 1), tyw(l + 1);
    free_logs(d, R, l, tli.data(), tlk.data(), tyu.data(), tyw.data());
    double yw = tyw[l], cc = funs[ibc](R), q0 = l * (l + d - 2) / (R * R) + 1;
    double ywp = q0 - yw * yw - (d - 1) * yw / R;
    funs.push_back(solve_ivp(*g, pw, V, bch, cc * R * yw / 2, cc * (yw + R * ywp) / 2, -1));
    int ibw = iac + 3;
    // Radial integral int r^(d-1) a b of two functions given at the nodes.
    auto rint = [&](const std::vector<double> &a, const std::vector<double> &b) {
      std::vector<double> v(nn);
      for (int i = 0; i < nn; ++i) v[i] = a[i] * b[i] * std::pow(x[i], d - 1);
      return PFun::from_nodes(*g, v).integral();
    };
    nchi = rint(ch, ch);
    afull = nchi / kappa(d, l);
    // G~ = [u1(r<) chi(r>) + chi(r<) w1(r>)] / nchi, then the pseudo-inverse G_perp = G~ - c0 chi
    // chi (perp) and orth = G_perp + kappa chi chi / nchi^2 (= sum |chi><chi| / A^2 in full space).
    std::vector<Term> gt = {{1 / nchi, iau, ibc}, {1 / nchi, iac, ibw}};
    c0 = rint(ch, apply_terms(*this, l, gt, chi).at_nodes()) / (nchi * nchi);
    gt.push_back({-c0, iac, ibc});
    // mpr = P G_perp P^T + rank, P = 1 - |chi><V chi| / <chi|V|chi>: with ph = G_perp (V chi), cmpr
    // = <chi|V|chi> and bmpr = <V chi|ph>, the terms -(chi ph + ph chi)/cmpr + bmpr chi chi/cmpr^2.
    std::vector<double> vch(nn);
    for (int i = 0; i < nn; ++i) vch[i] = V[i] * ch[i];
    std::vector<double> phn = apply_terms(*this, l, gt, PFun::from_nodes(*g, vch)).at_nodes();
    std::vector<double> aph(nn), bph(nn);
    for (int i = 0; i < nn; ++i) {
      aph[i] = phn[i] / std::exp(LI[i * m + l]);
      bph[i] = phn[i] / std::exp(LK[i * m + l]);
    }
    cmpr = rint(vch, ch);
    bmpr = rint(vch, phn);
    int iap = (int)funs.size();
    funs.push_back(PFun::from_nodes(*g, aph));
    funs.push_back(PFun::from_nodes(*g, bph));
    int ibp = iap + 1;
    double rank = kappa(d, l) / (nchi * nchi);
    std::vector<Term> mt = gt;
    mt.push_back({-1 / cmpr, iac, ibp});
    mt.push_back({-1 / cmpr, iap, ibc});
    mt.push_back({bmpr / (cmpr * cmpr), iac, ibc});
    mt.push_back({rank, iac, ibc});
    terms_perp[l] = gt;
    gt.push_back({rank, iac, ibc});
    terms_orth[l] = gt;
    terms_mpr[l] = mt;
  }
  std::vector<const PFun *> fp;
  for (auto &f : funs) fp.push_back(&f);
  bank.build(*g, fp);
}
const std::vector<Term> &Fluct::terms(int l, Zm zm) const {
  return zm == Zm::orth ? terms_orth[l] : zm == Zm::mpr ? terms_mpr[l] : terms_perp[l];
}
double Fluct::g0pw(int l, double r, double rp) const {
  double rl = std::max(RMIN, std::min(r, rp)), rg = std::max(RMIN, std::max(r, rp));
  std::vector<double> a(l + 1), b(l + 1), c(l + 1), e(l + 1), f(l + 1), h(l + 1), u(l + 1),
      v(l + 1);
  free_logs(d, rl, l, a.data(), b.data(), c.data(), e.data());
  free_logs(d, rg, l, f.data(), h.data(), u.data(), v.data());
  return std::exp(a[l] + h[l]);
}
double Fluct::ell(int l, double r, double rp, Zm zm) const {
  double rl = std::max(RMIN, std::min(r, rp)), rg = std::max(RMIN, std::max(r, rp)), s = 0;
  for (const Term &t : terms(l, zm)) s += t.coef * funs[t.ia](rl) * funs[t.ib](rg);
  return g0pw(l, r, rp) * s;
}
double Fluct::hpw(int l, double r, double rp, Zm zm) const {
  double rl = std::max(RMIN, std::min(r, rp)), rg = std::max(RMIN, std::max(r, rp)), s = 0;
  for (const Term &t : terms(l, zm)) s += t.coef * funs[t.ia](rl) * funs[t.ib](rg);
  return g0pw(l, r, rp) * (s - 1);
}
PFun Fluct::apply(int l, const PFun &src, Zm zm) const {
  return apply_terms(*this, l, terms(l, zm), src);
}
PFun Fluct::apply_free(int l, const PFun &src) const {
  return apply_terms(*this, l, {{1., 0, 0}}, src);
}
void Fluct::fill_from(const Cache &src, Cache &c) const {
  c.r = src.r;
  c.li = src.li;
  c.lk = src.lk;
  c.yu = src.yu;
  c.yw = src.yw;
  c.f.resize(bank.nf);
  bank.eval(c.r, c.f.data());
}
void Fluct::fill(double r, int L, Cache &c) const {
  r = std::max(r, RMIN);
  c.r = r;
  c.li.resize(L + 1);
  c.lk.resize(L + 1);
  c.yu.resize(L + 1);
  c.yw.resize(L + 1);
  free_logs(d, r, L, c.li.data(), c.lk.data(), c.yu.data(), c.yw.data());
  c.f.resize(bank.nf);
  bank.eval(r, c.f.data());
}
void Fluct::combine(const Cache &cl, const Cache &cg, int L, bool sub, double *ho,
    double *hm) const {
  double w = sub ? wsub(cl.r, cg.r) : 0;
  for (int l = 0; l <= L; ++l) {
    double g0 = std::exp(cl.li[l] + cg.lk[l]), so = 0, sm = 0;
    for (const Term &t : terms_orth[l]) so += t.coef * cl.f[t.ia] * cg.f[t.ib];
    if (l == lzm)
      for (const Term &t : terms_mpr[l]) sm += t.coef * cl.f[t.ia] * cg.f[t.ib];
    else
      sm = so;
    double e = sub ? -0.5 * g0 * ((d - 2) + cl.r * cl.yu[l] + cg.r * cg.yw[l]) : 0;
    ho[l] = g0 * (so - 1) - w * e;
    hm[l] = g0 * (sm - 1) - w * e;
  }
}
void Fluct::hcoinc_terms(double r, int L, bool sub, double *to, double *tm) const {
  Cache c;
  fill(r, L, c);
  combine(c, c, L, sub, to, tm);
  for (int l = 0; l <= L; ++l) {
    to[l] *= kappa(d, l);
    tm[l] *= kappa(d, l);
  }
}
double Fluct::rank_full(double r, double rp, double z) const {
  if (lzm < 0 || lzm > lmax) return 0;
  if (lzm > 1) die("Fluct::rank_full", "zero-mode sector above l = 1");
  double c = lzm == 0 ? (*in)(r) * (*in)(rp) : z * in->d1(r) * in->d1(rp);
  return c / (afull * afull);
}
double Fluct::hcoinc(double r, int L, Zm zm, const std::vector<double> &pw, bool sub) const {
  if (L > lmax) die("Fluct::hcoinc", "cutoff above lmax");
  std::vector<double> to(L + 1), tm(L + 1), nu, y;
  hcoinc_terms(r, L, sub, to.data(), tm.data());
  const std::vector<double> &t = zm == Zm::mpr ? tm : to;
  double h = sub ? wsub(r, r) * g0sq_kernel(d, 0) : 0;
  for (int l = 0; l <= L; ++l) h += t[l];
  if (d == 3 && !pw.empty()) {
    for (int l = L / 2; l <= L; ++l) {
      nu.push_back(l + 0.5);
      y.push_back(t[l]);
    }
    std::vector<double> c = fit_powers(nu, y, pw);
    for (size_t j = 0; j < pw.size(); ++j) h += c[j] * hzeta(pw[j], L + 1.5);
  }
  if (zm == Zm::perp) h -= rank_full(r, r, 1.);
  return h;
}
PFun Fluct::hcoinc_pfun(Zm zm, int L, const std::vector<double> &pw) const {
  std::vector<double> x = g->nodes(), v(x.size());
  for (size_t i = 0; i < x.size(); ++i) v[i] = hcoinc(x[i], L, zm, pw, true);
  return PFun::from_nodes(*g, v);
}
// Tails in l.
double hzeta(double s, double a) {
  double sum = 0;
  int N = 20;
  for (int k = 0; k < N; ++k) sum += std::pow(a + k, -s);
  double b = a + N;
  sum += std::pow(b, 1 - s) / (s - 1) + std::pow(b, -s) / 2 + s * std::pow(b, -s - 1) / 12
      - s * (s + 1) * (s + 2) * std::pow(b, -s - 3) / 720
      + s * (s + 1) * (s + 2) * (s + 3) * (s + 4) * std::pow(b, -s - 5) / 30240;
  return sum;
}
std::vector<double> fit_powers(const std::vector<double> &nu, const std::vector<double> &y,
    const std::vector<double> &p) {
  int k = (int)p.size();
  std::vector<double> A(k * k, 0), b(k, 0);
  for (size_t i = 0; i < nu.size(); ++i)
    for (int a = 0; a < k; ++a) {
      b[a] += std::pow(nu[i], -p[a]) * y[i];
      for (int c = 0; c < k; ++c) A[a * k + c] += std::pow(nu[i], -p[a] - p[c]);
    }
  lu_solve(A, b, k);
  return b;
}
double richardson(double vl, double v2l, double p) {
  double f = std::pow(2., p);
  return (f * v2l - vl) / (f - 1);
}
// Gel'fand-Yaglom.
Gy gelfand_yaglom(const Instanton &in, double cv, int lzm, int lmax) {
  const Grid &g = *in.g;
  int d = in.d;
  if (d == 1) lmax = std::min(lmax, 1);
  int nn = g.nn(), n = g.n, m = lmax + 1;
  const ChebRef &R = cheb_ref(n);
  std::vector<double> x = g.nodes(), V(nn), zero(nn, 0), p(nn), YU((size_t)nn * m);
  Gy out;
  out.lnd.assign(m, 0);
  out.trq.assign(m, 0);
  std::vector<double> li(m), lk(m), yu(m), yw(m);
  for (int i = 0; i < nn; ++i) {
    double f = in(x[i]);
    V[i] = cv * f * f;
    free_logs(d, x[i], lmax, li.data(), lk.data(), yu.data(), yw.data());
    int pp = i / n, j = i % n;
    double h = (g.edges[pp + 1] - g.edges[pp]) / 2, wt = h * R.wq[j] * std::pow(x[i], d - 1) * V[i];
    for (int l = 0; l <= lmax; ++l) {
      YU[(size_t)i * m + l] = yu[l];
      out.trq[l] += wt * std::exp(li[l] + lk[l]);
    }
  }
  for (int l = 0; l <= lmax; ++l) {
    for (int i = 0; i < nn; ++i) p[i] = 2 * YU[(size_t)i * m + l] + (d - 1) / x[i];
    PFun a = solve_ivp(g, p, V, zero, 1, 0, +1);
    double D = a(g.rmax());
    if (l == lzm) {
      std::vector<double> av = a.at_nodes(), f(nn);
      for (int i = 0; i < nn; ++i) f[i] = -V[i] * av[i];
      D = -solve_ivp(g, p, V, f, 0, 0, +1)(g.rmax());
    }
    out.lnd[l] = std::log(std::fabs(D));
    if (D < 0 && ((int)degeneracy(d, l)) % 2) out.sign = -out.sign;
  }
  return out;
}
double gy_mu(const Instanton &I, double cv, int l, double mu) {
  const Grid &g = *I.g;
  int nn = g.nn(), d = I.d;
  std::vector<double> x = g.nodes(), p(nn), q(nn), z(nn, 0), li(l + 1), lk(l + 1), yu(l + 1),
      yw(l + 1);
  for (int i = 0; i < nn; ++i) {
    free_logs(d, x[i], l, li.data(), lk.data(), yu.data(), yw.data());
    p[i] = 2 * yu[l] + (d - 1) / x[i];
    double f = I(x[i]);
    q[i] = mu * cv * f * f;
  }
  return solve_ivp(g, p, q, z, 1, 0, +1)(g.rmax());
}
// Integrals.
double radint(const Grid &g, int d, const std::function<double(double)> &f) {
  return solid_angle(d) * PFun::from(g, [&](double r) { return std::pow(r, d - 1) * f(r); })
      .integral();
}
std::vector<XYPoint> xy_points(const std::vector<double> &redges, int nr,
    const std::vector<double> &rhoedges, int nrho, const std::vector<double> &rpb, int nrp) {
  std::vector<double> xr, wr, xh, wh, gx, gw;
  composite_gl(redges, nr, xr, wr);
  composite_gl(rhoedges, nrho, xh, wh);
  gauss_legendre(nrp, gx, gw);
  std::vector<XYPoint> pts;
  for (size_t i = 0; i < xr.size(); ++i)
    for (size_t j = 0; j < xh.size(); ++j) {
      double r = xr[i], rho = xh[j], a = std::fabs(r - rho), b = r + rho;
      std::vector<double> e = {a};
      for (double t : rpb)
        if (t > a && t < b) e.push_back(t);
      if (r > a && r < b) e.push_back(r);
      e.push_back(b);
      std::sort(e.begin(), e.end());
      for (size_t k = 0; k + 1 < e.size(); ++k) {
        double s = (e[k + 1] - e[k]) / 2, m = (e[k + 1] + e[k]) / 2;
        if (s <= 0) continue;
        for (int q = 0; q < nrp; ++q) {
          double rp = m + s * gx[q], z = (r * r + rp * rp - rho * rho) / (2 * r * rp);
          z = std::max(-1., std::min(1., z));
          double w = 8 * M_PI * M_PI * r * rho * rp * wr[i] * wh[j] * s * gw[q];
          pts.push_back({r, rp, z, rho, w});
        }
      }
    }
  return pts;
}
std::vector<XYPoint> x1_points(const std::vector<double> &edges, int n) {
  std::vector<double> xr, wr, gx, gw;
  composite_gl(edges, n, xr, wr);
  gauss_legendre(n, gx, gw);
  std::vector<XYPoint> pts;
  for (size_t i = 0; i < xr.size(); ++i) {
    double r = xr[i];
    std::vector<double> e = edges;
    e.push_back(r);
    std::sort(e.begin(), e.end());
    for (size_t k = 0; k + 1 < e.size(); ++k) {
      double s = (e[k + 1] - e[k]) / 2, m = (e[k + 1] + e[k]) / 2;
      if (s <= 0) continue;
      for (int q = 0; q < n; ++q) {
        double rp = m + s * gx[q], w = 2 * wr[i] * s * gw[q];
        pts.push_back({r, rp, 1., std::fabs(r - rp), w});
        pts.push_back({r, rp, -1., r + rp, w});
      }
    }
  }
  return pts;
}
std::vector<double> xy_multi(const std::vector<const Fluct *> &fs, const std::vector<XYPoint> &pts,
    const std::vector<int> &Ls, bool sub, int nacc, const XYMulti &f, int nthreads, Zm zm) {
  size_t nf = fs.size(), nl = Ls.size(), np = pts.size();
  int L = Ls.back(), d = fs[0]->d;
  for (const Fluct *F : fs)
    if (L > F->lmax || F->d != d) die("xy_multi", "cutoff above lmax or mixed dimensions");
  if (zm == Zm::perp) die("xy_multi", "the delta gauge is the caller's (subtract rank_full)");
  nthreads = std::max(1, nthreads);
  std::vector<std::vector<double>> accs(nthreads, std::vector<double>(nacc, 0.));
  auto work = [&](int t) {
    size_t i0 = np * t / nthreads, i1 = np * (t + 1) / nthreads;
    std::vector<Fluct::Cache> cx(nf), cy(nf);
    std::vector<std::vector<double>> ho(nf, std::vector<double>(L + 1)), hm = ho;
    std::vector<std::vector<double>> hs(nf, std::vector<double>(nl));
    std::vector<const double *> hp(nf);
    for (size_t k = 0; k < nf; ++k) hp[k] = hs[k].data();
    double lastr = -1;
    for (size_t i = i0; i < i1; ++i) {
      const XYPoint &q = pts[i];
      if (q.r != lastr) {
        fs[0]->fill(q.r, L, cx[0]);
        for (size_t k = 1; k < nf; ++k) fs[k]->fill_from(cx[0], cx[k]);
        lastr = q.r;
      }
      fs[0]->fill(q.rp, L, cy[0]);
      for (size_t k = 1; k < nf; ++k) fs[k]->fill_from(cy[0], cy[k]);
      for (size_t k = 0; k < nf; ++k) {
        if (q.rp < q.r)
          fs[k]->combine(cy[k], cx[k], L, sub, ho[k].data(), hm[k].data());
        else
          fs[k]->combine(cx[k], cy[k], L, sub, ho[k].data(), hm[k].data());
        double so = sub ? fs[k]->wsub(q.r, q.rp) * g0sq_kernel(d, q.rho) : 0;
        double p0 = 1, p1 = q.z, z = q.z;
        size_t jj = 0;
        for (int l = 0; l <= L; ++l) {
          double pl = l == 0 ? 1 : l == 1 ? z : ((2 * l - 1) * z * p1 - (l - 1) * p0) / l;
          if (l >= 2) {
            p0 = p1;
            p1 = pl;
          }
          so += kappa(d, l) * pl * (zm == Zm::mpr ? hm[k][l] : ho[k][l]);
          while (jj < nl && Ls[jj] == l) hs[k][jj++] = so;
        }
      }
      f(q, g0_kernel(d, q.rho), hp.data(), accs[t].data());
    }
  };
  std::vector<std::thread> th;
  for (int t = 1; t < nthreads; ++t) th.emplace_back(work, t);
  work(0);
  for (auto &x : th) x.join();
  std::vector<double> out(nacc, 0.);
  for (int t = 0; t < nthreads; ++t)
    for (int a = 0; a < nacc; ++a) out[a] += accs[t][a];
  return out;
}
// Momentum space.
double fourier3(const PFun &f, double p, double tailc) {
  const Grid &g = *f.g;
  std::vector<double> x, w;
  composite_gl(g.edges, std::max(g.n + 8, 40), x, w);
  double s = 0;
  for (size_t i = 0; i < x.size(); ++i) {
    double pr = p * x[i], sc = pr < 1e-4 ? 1 - pr * pr / 6 : std::sin(pr) / pr;
    s += w[i] * x[i] * x[i] * f(x[i]) * sc;
  }
  double R = g.rmax();
  if (tailc != 0) {
    if (p < 1e-8)
      s += tailc * (R + 1) * std::exp(-R);
    else
      s += tailc / p * std::exp(-R) * (std::sin(p * R) + p * std::cos(p * R)) / (1 + p * p);
  }
  return 4 * M_PI * s;
}
double kdiff(double p) {
  double u = p * p / 9, v;
  if (u < 1e-2) {
    // Series: sum_k (-u)^k [1/(2k) - 1/(2k+1)], k >= 1.
    v = 0;
    double t = 1;
    for (int k = 1; k <= 12; ++k) {
      t *= -u;
      v += t * (1. / (2 * k) - 1. / (2 * k + 1));
    }
  } else {
    v = 1 - 3 / p * std::atan(p / 3) - std::log1p(u) / 2;
  }
  return v / (16 * M_PI * M_PI);
}
// Transverse zero-mode sector by reduction of order.
PFun pinv0_ro(const Instanton &I, const std::function<double(double)> &src, double beta,
    double &yR, double &ypinf) {
  const Grid &g = *I.g;
  int d = I.d;
  double R = g.rmax(), I2 = I.moment(2), rc = 2;
  double ps = radint(g, d, [&](double r) { return I(r) * src(r); });
  auto f = [&](double r) { return src(r) - ps / I2 * I(r); };
  double betap = beta - ps / I2;
  PFun a = PFun::from(g, [&](double r) { return std::pow(r, d - 1) * I(r) * f(r); });
  PFun in = a.cumint(+1), out = a.cumint(-1);
  // int_R^inf s^(d-1) Phi f ~ betap int_R^inf s^(d-1) Phi^2 = betap C^2 e^-2R / 2 (d = 1, 3).
  double tailR = betap * I.cinf * I.cinf * std::exp(-2 * R) / 2;
  PFun yp = PFun::from(g, [&](double r) {
    double num = r < rc ? -in(r) : out(r) + tailR, p = I(r);
    return num / (std::pow(r, d - 1) * p * p);
  });
  PFun Y = yp.cumint(+1);
  double y0 = -radint(g, d, [&](double r) { return I(r) * I(r) * Y(r); }) / I2;
  yR = y0 + Y(R);
  ypinf = betap / 2;
  return PFun::from(g, [&](double r) { return I(r) * (y0 + Y(r)); });
}} // namespace inst

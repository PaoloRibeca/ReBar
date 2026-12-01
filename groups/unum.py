#!/usr/bin/env python3
# unum.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The U(n) x U(m) model against the literature: the published series of the massive zero-momentum scheme (Butti,
# Pelissetto and Vicari 2003; Pelissetto and Vicari 2013; Calabrese and Parruccini 2004), as stored in
# results/checks/groups/unum-literature.json, the map between their couplings and ours, the comparison with the
# coefficients of rg.py, the identities between our series (U(2) x U(2) = O(4) x O(2), O(2) x O(3) = O(3) x O(2)), and
# the pseudo-epsilon series of the marginal n^+(m, 3) with its statistical errors (generated/unum-pseudoeps.*).  A
# library of paper.py and of check T9; run alone, it prints the comparisons.
#
# This program was designed and developed by the author(s),
# with the assistance of the following AI tool(s):
#   2026 Claude (Anthropic).
# The final logic and implementation were reviewed and verified in
# their entirety by the author(s).
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""unum.py -- U(n) x U(m) against the published series, the identities between our series, and n^+(m, 3).

usage: unum.py [--generated DIR]
       unum.py pseudo --build DIR --json FILE MODEL ... [--draws D] [--seed S]     (a readable table on stdout)

The first form prints, for the coefficients files DIR/unum<m>-coefficients.json (default groups/generated), the
comparison with the published series, the identity U(2) x U(2) = O(4) x O(2) (unum2 at n = 2 against onm at n = 4)
and O(2) x O(3) = O(3) x O(2) (onm3 at n = 2 against onm at n = 3), and the pseudo-epsilon series of n^+(m, 3)
(central values) against Calabrese and Parruccini's.

Couplings (groups/README.md, "U(n) x U(m)"; u, v = g/8pi on E_u, E_v of theories/groups/UnxUm.json):
  * Butti, Pelissetto and Vicari 2003 (BPV03), n = m = N: ubar = K u, vbar = K v, K = (N^2+4)/3, beta_ubar =
    K beta_u, beta_vbar = K beta_v; their entry b_ij = (4+N^2)^(i+j) [ubar^i vbar^j] beta = (4+N^2)^(i+j) K^(1-i-j)
    [u^i v^j] beta_u (or beta_v); their Table 3 (N = 4) gives [ubar^i vbar^j] beta = K^(1-i-j) [u^i v^j] beta_u;
  * Pelissetto and Vicari 2013 (PV13), N = 2: their u, v are BPV03's ubar, vbar, K = 8/3; eta_phi is our eta, eta_t
    our eta_phi2 (1/nu = 2 - eta_phi + eta_t);
  * Calabrese and Parruccini 2004 (CP04): n^+(m, 3) does not depend on the normalisation.
The model files unum<m>.json give ubar = (mn+4)u/3 and vbar = (m^2+4)v/3: at n = m, BPV03's couplings.

Comparison: per entry pull = (ours - theirs) / sqrt(err_ours^2 + err_theirs^2), err_theirs the rounding of the
typeset number ('last_digit' units of its last digit: 0.5, or 1 for PV13, which truncates); entries exact on both
sides by their relative deviation only; the entries flagged in the data file ("suspect") apart.  Summary by source,
function and loop order (beta at total degree d: d - 1 loops; eta, eta_phi2 at d: d loops).

U(2) x U(2) = O(4) x O(2) (Basile, Pelissetto and Vicari 2005): with Phi = sum_mu z_mu e_mu, e_mu = (1, i sigma)/sqrt(2),
Tr (Phi^+ Phi)^2 = (zbar z)^2 - |z z|^2 / 2, so E_v of U(2) x U(2) is E_u/2 - E_v of O(4) x O(2) (n = 4, m = 2): u_O =
u + v/2, v_O = -v; beta_u = beta_uO + beta_vO/2, beta_v = -beta_vO, F(u, v) = F_O(u + v/2, -v) for eta, eta_phi2, nu.
The two series come from the same integrals with exact weights by different paths of the engine (the complex field
summed over its arrangements; the real 4 x 2 matrix): every coefficient must agree to rounding.  O(n) x O(m) is
symmetric under n <-> m with the same u, v, ubar, vbar and R (mn = 6): onm3 at n = 2 and onm at n = 3 have the same
entries.

Pseudo-epsilon (CP04, Sec. IV): the linear terms of both beta functions are multiplied by tau, u = tau x, v = tau y,
and the conditions beta_u/tau^2 = beta_v/tau^2 = det(Omega/tau) = 0 (the fixed points U+ and U- meet) are solved order
by order in tau for x, y and n: order 0 by Newton's method from the one-loop meeting point n_0 = 5m + 2 sqrt(6)
sqrt(m^2 - 1), order k > 0 by the Jacobian of order 0 (exact derivatives by the complex step).  beta to degree D gives
n^+ = sum_k c_k tau^k to k = D - 2.  The input is beta_u, beta_v in u, v as polynomials in n (rg.series on the
polynomial sums).  'pseudo' adds the statistical errors: DRAWS draws (default 200, seed 2026) of the sums of every
order of build/<model>/ from the Gaussian of their polynomial components (the covariance of gsums.py order, factorised
once per order after scaling to unit variances, its null directions dropped), each giving its c_k; the error is
their standard deviation.  c_0 and c_1 come from the exact one- and two-loop terms.
"""
import json, math, os, random, sys
from decimal import Decimal
from fractions import Fraction

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "results", "checks", "groups", "unum-literature.json")
sys.path.insert(0, HERE)
import rg  # noqa: E402

FUNCS = {"beta_ubar": "beta_u", "beta_vbar": "beta_v", "eta": "eta", "eta_phi2": "eta_phi2", "nu": "nu"}
SERIES = {"BPV03": "BPV03-beta", "BPV03-T3": "BPV03-N4", "PV13": "PV13-eta"}


# ------------------------------------------------------------------------------------------------- the data
def load(path=DATA):
    with open(path) as fh:
        return json.load(fh)


def number(s, last_digit=0.5):
    """(value, error, exact) of a typeset string"""
    if "." not in s and "e" not in s.lower():
        return float(Fraction(s)), 0.0, True
    d = Decimal(s)
    return float(d), float(Decimal(1).scaleb(d.as_tuple().exponent)) * last_digit, False


def value_at(entry, N=None, last_digit=0.5):
    """(value, error, exact) of an entry: 'terms' [[power of N, string]] at N, or 'value'"""
    if "value" in entry:
        return number(entry["value"], last_digit)
    v, e2, ex = 0.0, 0.0, True
    for p, s in entry["terms"]:
        x, e, exact = number(s, last_digit)
        v += x * N ** p
        e2 += (e * N ** p) ** 2
        ex = ex and exact
    return v, math.sqrt(e2), ex


def loops(function, degree):
    return degree - 1 if function.startswith("beta") else degree


def entries_of(data, name, N=None):
    """{(function, i, j): (value, error, exact)} of a series of the data file (N: that of BPV03's polynomials)"""
    s = data["series"][name]
    return {(FUNCS[e["function"]], e["i"], e["j"]): value_at(e, N, s.get("last_digit", 0.5)) for e in s["entries"]}


def suspects(data):
    return {(name, FUNCS[e["function"]], e["i"], e["j"]): e["suspect"] for name, s in data["series"].items()
            for e in s.get("entries", []) if "suspect" in e}


def cp_series(data, m):
    """[(c_k, error)] of CP04's n^+(m, 3), or None"""
    d = data["series"]["CP04-pseudo-eps"]["m"].get(str(m))
    return [number(s)[:2] for s in d["tau"]] if d else None


# ------------------------------------------------------------------------------------------------- our coefficients
def raw(model, tab):
    """{function: {(a, b): (value, error)}}: the entries of one N of a coefficients file as [u^a v^b] of the function
    in our couplings (entry = cu^(i-r) cv^(j+dj-sv) [u^a v^b] F, rg.entries)"""
    out = {}
    cu, cv = float(model["cu"]), float(model["cv"])
    for t, c in model["tables"].items():
        (di, dj), r = c["shift"], c.get("R", 0)
        sv = 1 if c["function"] == "beta_vbar" else 0
        for key, (x, e) in tab.get(t, {}).items():
            i, j = (int(z) for z in key.split(","))
            fac = cu ** (i - r) * cv ** (j + dj - sv)
            out.setdefault(FUNCS[c["function"]], {})[(i + di, j + dj)] = (x / fac, e / abs(fac))
    return out


def from_ours(source, function, i, j, x, N):
    """the published entry from our [u^i v^j] of the function (also for an error): BPV03 (4+N^2)^(i+j) K^(s-i-j) x,
    BPV03-T3 and PV13 K^(s-i-j) x, K = (N^2+4)/3, s = 1 for beta"""
    K = (N * N + 4) / 3.0
    s = 1 if function.startswith("beta") else 0
    return ((4 + N * N) ** (i + j) if source == "BPV03" else 1.0) * K ** (s - i - j) * x


def compare(data, res, model):
    """[(source, function, i, j, loops, ours, err, theirs, err, pull or None, relative deviation, flag or None)] of a
    U(n) x U(m) coefficients file at n = m: BPV03 (any m), its Table 3 (m = 4), PV13 (m = 2)"""
    m = int(model["fixed"]["m"])
    tab = res["N"].get("%g" % m)
    if tab is None:
        return []
    R = raw(model, tab)
    sus = suspects(data)
    rows = []
    for source, name, N in (("BPV03", "BPV03-beta", m), ("BPV03-T3", "BPV03-N4", 4), ("PV13", "PV13-eta", 2)):
        if N != m:
            continue
        for (f, i, j), (th, et, ex) in sorted(entries_of(data, name, N).items()):
            if (i, j) not in R.get(f, {}):
                continue
            x, e = R[f][(i, j)]
            ours, eo = from_ours(source, f, i, j, x, N), abs(from_ours(source, f, i, j, e, N))
            tot = math.hypot(eo, et)
            pull = (ours - th) / tot if tot > 0 and not (ex and eo == 0) else None
            rel = abs(ours - th) / abs(th) if th else abs(ours - th)
            rows.append((source, f, i, j, loops(f, i + j), ours, eo, th, et, pull, rel, sus.get((name, f, i, j))))
    return rows


def summary(rows):
    """{(source, function, loops): {n, max_pull, mean_pull, max_rel, worst, exact}}, the flagged entries left out"""
    out = {}
    for r in rows:
        if r[11]:
            continue
        s = out.setdefault((r[0], r[1], r[4]), {"n": 0, "pulls": [], "max_rel": 0.0, "worst": None})
        s["n"] += 1
        s["max_rel"] = max(s["max_rel"], r[10])
        if r[9] is not None:
            s["pulls"].append(r[9])
            if s["worst"] is None or abs(r[9]) > abs(s["worst"][9]):
                s["worst"] = r
    for s in out.values():
        p = s.pop("pulls")
        s["exact"] = not p
        s["max_pull"] = max(abs(x) for x in p) if p else None
        s["mean_pull"] = sum(p) / len(p) if p else None
    return out


# ------------------------------------------------------------------------------------------------- identities
def onm_to_unum(R):
    """the [u^a v^b] of O(4) x O(2) (OnxOm.json, n = 4, m = 2) as those of U(2) x U(2): u_O = u + v/2, v_O = -v,
    beta_u = beta_uO + beta_vO/2, beta_v = -beta_vO, F(u, v) = F_O(u + v/2, -v) (values only)"""
    pre = dict(R)
    if "beta_u" in R and "beta_v" in R:
        bu = dict((k, x) for k, (x, e) in R["beta_u"].items())
        for k, (x, e) in R["beta_v"].items():
            bu[k] = bu.get(k, 0.0) + 0.5 * x
        pre["beta_u"] = {k: (x, 0.0) for k, x in bu.items()}
        pre["beta_v"] = {k: (-x, 0.0) for k, (x, e) in R["beta_v"].items()}
    out = {}
    for f, d in pre.items():
        r = {}
        for (a, b), (x, e) in d.items():
            for k in range(a + 1):                      # (u + v/2)^a (-v)^b
                w = math.factorial(a) // (math.factorial(k) * math.factorial(a - k)) * 0.5 ** k * (-1) ** b
                r[(a - k, k + b)] = r.get((a - k, k + b), 0.0) + w * x
        out[f] = r
    return out


def deviation(x, y, scale):
    """|x - y| relative to the larger of the two, or to 1e-12 of the largest value of their kind if both are below"""
    return abs(x - y) / max(abs(x), abs(y), 1e-12 * scale) if x != y else 0.0


def identity_u2o4(unum2, m_unum, onm, m_onm):
    """U(2) x U(2) of a unum2 file at n = 2 against O(4) x O(2) of an onm file at n = 4, coefficient by coefficient:
    {(function, loops): (largest deviation, a, b, ours, theirs, statistical error)}"""
    A = raw(m_unum, unum2["N"]["2"])
    B = onm_to_unum(raw(m_onm, onm["N"]["4"]))
    out = {}
    for f, d in A.items():
        scale = {}
        for (a, b), (x, e) in d.items():
            k = loops(f, a + b)
            scale[k] = max(scale.get(k, 0.0), abs(x))
        for (a, b), (x, e) in d.items():
            if (a, b) not in B.get(f, {}):
                continue
            y = B[f][(a, b)]
            k = (f, loops(f, a + b))
            w = deviation(x, y, scale[k[1]])
            if k not in out or w > out[k][0]:
                out[k] = (w, a, b, x, y, e)
    return out


def identity_tables(res_a, Na, res_b, Nb):
    """the entries of two coefficients files with the same normalisation, res_a at Na against res_b at Nb (onm3 at
    n = 2 against onm at n = 3): {(table, total degree): (largest deviation, key, value a, value b)}"""
    A, B = res_a["N"][Na], res_b["N"][Nb]
    out = {}
    for t in A:
        scale = max([abs(v) for v, e in A[t].values()] + [0.0])
        for key, (x, e) in A[t].items():
            if key not in B.get(t, {}):
                continue
            y = B[t][key][0]
            i, j = map(int, key.split(","))
            k = (t, i + j)
            w = deviation(x, y, scale)
            if k not in out or w > out[k][0]:
                out[k] = (w, key, x, y)
    return out


# ------------------------------------------------------------------------------------------------- pseudo-epsilon
def _smul(p, q, K):
    r = [0.0] * (K + 1)
    for i, x in enumerate(p):
        if x == 0:
            continue
        for j in range(min(len(q), K + 1 - i)):
            r[i + j] += x * q[j]
    return r


def _sadd(p, q, c=1.0):
    n = max(len(p), len(q))
    return [(p[i] if i < len(p) else 0.0) + c * (q[i] if i < len(q) else 0.0) for i in range(n)]


def _shift(p, d, K):
    return ([0.0] * d + list(p))[:K + 1]


def _poly_n(c, nser, K):
    r = [0.0] * (K + 1)
    for x in reversed(c):
        r = _smul(r, nser, K)
        r[0] += x
    return r


def _residuals(A, B, X, K):
    """the three conditions as series in tau to tau^K, X = (x, y, n) series"""
    x, y, n = X
    D = max(a + b for a, b in list(A) + list(B))
    px, py = [[1.0] + [0.0] * K], [[1.0] + [0.0] * K]
    for _ in range(D):
        px.append(_smul(px[-1], x, K))
        py.append(_smul(py[-1], y, K))
    cache = {}

    def coef(t, T, key):
        if (t, key) not in cache:
            cache[(t, key)] = _poly_n(T[key], n, K)
        return cache[(t, key)]
    F = [[-c for c in x], [-c for c in y]]           # the linear terms, -tau u / tau^2
    M = [[[-1.0], [0.0]], [[0.0], [-1.0]]]           # Omega / tau: the linear terms
    for t, T in enumerate((A, B)):
        for (a, b) in T:
            d = a + b
            if d < 2 or d - 2 > K:
                continue
            c = coef(t, T, (a, b))
            mono = _smul(px[a], py[b], K)
            F[t] = _sadd(F[t], _shift(_smul(c, mono, K), d - 2, K))
            if a:
                M[t][0] = _sadd(M[t][0], _shift(_smul([a * z for z in c], _smul(px[a - 1], py[b], K), K), d - 2, K))
            if b:
                M[t][1] = _sadd(M[t][1], _shift(_smul([b * z for z in c], _smul(px[a], py[b - 1], K), K), d - 2, K))
    G = _sadd(_smul(M[0][0], M[1][1], K), _smul(M[0][1], M[1][0], K), -1.0)
    return [(F[0] + [0.0] * (K + 1))[:K + 1], (F[1] + [0.0] * (K + 1))[:K + 1], (G + [0.0] * (K + 1))[:K + 1]]


def _jacobian0(A, B, x0):
    h = 1e-30
    J = [[0.0] * 3 for _ in range(3)]
    for k in range(3):
        X = [[complex(v)] for v in x0]
        X[k][0] += complex(0.0, h)
        r = _residuals(A, B, X, 0)
        for i in range(3):
            J[i][k] = r[i][0].imag / h
    return J


def _solve3(J, r):
    def det(M):
        return (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
    d = det(J)
    out = []
    for k in range(3):
        Mk = [row[:] for row in J]
        for i in range(3):
            Mk[i][k] = r[i]
        out.append(det(Mk) / d)
    return out


def n_plus(A, B, m):
    """[c_0, c_1, ...] of n^+(m, 3) = sum c_k tau^k from beta_u (A) and beta_v (B): {(a, b): [coefficients of n^0,
    n^1, ...]}, A[(1, 0)] = B[(0, 1)] = [-1], any linear normalisation of u, v"""
    D = max(a + b for a, b in list(A) + list(B))
    K = D - 2
    n0 = 5 * m + 2 * math.sqrt(6.0) * math.sqrt(m * m - 1.0)
    a20, a11, a02 = (_poly_n(A.get(k, [0.0]), [n0], 0)[0] for k in ((2, 0), (1, 1), (0, 2)))
    b11, b02 = (_poly_n(B.get(k, [0.0]), [n0], 0)[0] for k in ((1, 1), (0, 2)))
    # on beta_v = 0 (v != 0) b11 x + b02 y = 1; beta_u = 0 then fixes x (two roots, equal at n^+)
    qa = a20 - a11 * b11 / b02 + a02 * (b11 / b02) ** 2
    qb = -1.0 + a11 / b02 - 2 * a02 * b11 / b02 ** 2
    x0 = -qb / (2 * qa)
    X0 = [x0, (1 - b11 * x0) / b02, n0]
    for _ in range(60):
        r = [z[0] for z in _residuals(A, B, [[v] for v in X0], 0)]
        dx = _solve3(_jacobian0(A, B, X0), [-z for z in r])
        X0 = [X0[i] + dx[i] for i in range(3)]
        if max(abs(z) for z in dx) < 1e-15 * (1 + max(abs(z) for z in X0)):
            break
    J = _jacobian0(A, B, X0)
    X = [[X0[i]] + [0.0] * K for i in range(3)]
    for k in range(1, K + 1):
        r = _residuals(A, B, X, k)
        dx = _solve3(J, [-r[i][k] for i in range(3)])
        for i in range(3):
            X[i][k] = dx[i]
    return X[2]


def beta_polys(inp, degree):
    """(A, B) for n_plus from polynomial inputs {order: (kind, L, V, {(t, k): Poly})} (rg.poly_inputs), the terms
    of total degree 2 to degree"""
    ser = rg.series(inp, rg.Poly([0.0]))
    A, B = {(1, 0): [-1.0]}, {(0, 1): [-1.0]}
    for T, f in ((A, "beta_u"), (B, "beta_v")):
        for a in range(degree + 1):
            for b in range(degree + 1 - a):
                if a + b >= 2:
                    x = ser[f][a][b]
                    c = x.trimmed() if isinstance(x, rg.Poly) else [x]
                    if any(c):
                        T[(a, b)] = c
    return A, B


def pseudo_central(sums, model):
    """the central c_k of n^+(m, 3) from a sums file of rg.py (its polynomials in n)"""
    model = rg.model_of(model)
    deg = rg.degrees(sums["orders"])["bu"]
    return n_plus(*beta_polys(rg.poly_inputs(sums), deg), int(model["fixed"]["m"]))


def _factor(C):
    """a lower-triangular L with L L^T = C, C scaled to unit diagonal first and its null directions dropped"""
    n = len(C)
    s = [math.sqrt(C[i][i]) if C[i][i] > 0 else 0.0 for i in range(n)]
    L = [[0.0] * n for _ in range(n)]
    for j in range(n):
        if not s[j]:
            continue
        d = 1.0 - sum(L[j][k] ** 2 for k in range(j))
        if d <= 1e-12:
            continue
        L[j][j] = math.sqrt(d)
        for i in range(j + 1, n):
            if s[i]:
                L[i][j] = (C[i][j] / (s[i] * s[j]) - sum(L[i][k] * L[j][k] for k in range(j))) / L[j][j]
    return [[L[i][k] * s[i] for k in range(n)] for i in range(n)]


def pseudo(build, names, draws=200, seed=2026):
    """{model: {m, degree, tau: [[c_k, error]]}} from the order files build/<model>/*.json"""
    rnd = random.Random(seed)
    out = {}
    for name in names:
        model = rg.load_model(name)
        data = rg.load_build(build, model)
        if not data:
            raise SystemExit("unum.py: no sums of %s in %s" % (name, build))
        deg = rg.degrees(data)["bu"]
        orders = []
        for o, d in data.items():
            idx = [tuple(x) for x in d["index"]]
            n = len(idx)
            C = [d["cov"][a * n:(a + 1) * n] for a in range(n)]
            orders.append((o, d["kind"], d["L"], d["V"], idx, d["sum"], _factor(C)))

        def inputs(z):
            inp = {}
            for (o, kd, L, V, idx, s, Lm), zz in zip(orders, z):
                x = [s[i] + (sum(Lm[i][k] * zz[k] for k in range(i + 1)) if zz else 0.0) for i in range(len(idx))]
                p = {}
                for (t, k, j), v in zip(idx, x):
                    q = p.setdefault((t, k), rg.Poly([0.0] * (j + 1)))
                    if len(q.c) <= j:
                        q.c += [0.0] * (j + 1 - len(q.c))
                    q.c[j] += v
                inp[o] = (kd, L, V, p)
            return inp
        m = int(model["fixed"]["m"])
        central = n_plus(*beta_polys(inputs([None] * len(orders)), deg), m)
        samples = []
        for _ in range(draws):
            z = [[rnd.gauss(0.0, 1.0) for _ in idx] for (o, kd, L, V, idx, s, Lm) in orders]
            samples.append(n_plus(*beta_polys(inputs(z), deg), m))
        err = []
        for k in range(len(central)):
            xs = [c[k] for c in samples]
            if max(xs) == min(xs):                     # from the exact orders only
                err.append(0.0)
                continue
            mu = math.fsum(xs) / len(xs)
            err.append(math.sqrt(math.fsum((x - mu) ** 2 for x in xs) / (len(xs) - 1)))
        out[name] = {"m": m, "degree": deg, "tau": [[c, e] for c, e in zip(central, err)]}
    return {"draws": draws, "seed": seed, "models": out}


# ------------------------------------------------------------------------------------------------- reports
def report_literature(data, res, model):
    m = int(model["fixed"]["m"])
    rows = compare(data, res, model)
    L = ["U(%d) x U(%d) (%s at n = %d) against the published series: %d entries" % (m, m, model["name"], m, len(rows))]
    for (src, f, l), s in sorted(summary(rows).items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        if s["exact"]:
            L.append("  %-8s %-8s L=%d  %3d exact      max relative deviation %.1e" % (src, f, l, s["n"], s["max_rel"]))
        else:
            w = s["worst"]
            L.append("  %-8s %-8s L=%d  %3d  max |pull| %5.2f  mean pull %+5.2f  max rel. dev. %.1e  (worst %d,%d: "
                     "%.10g(%.2g) against %.10g(%.2g))" % (src, f, l, s["n"], s["max_pull"], s["mean_pull"], s["max_rel"],
                                                           w[2], w[3], w[5], w[6], w[7], w[8]))
    for r in rows:
        if r[11]:
            L.append("  flagged  %-8s %-8s %d,%d L=%d: ours % .10g(%.2g), typeset % .10g, pull %+.1f; with the sign "
                     "reversed %+.2f" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[9],
                                         (r[5] + r[7]) / math.hypot(r[6], r[8])))
    return "\n".join(L) + "\n"


def report_pseudo(data, tau, m, label):
    lit = cp_series(data, m) or []
    L = ["n^+(%d, 3) = sum c_k tau^k (%s):" % (m, label)]
    for k, (c, e) in enumerate(tau):
        if k < len(lit):
            th, et = lit[k]
            L.append("  tau^%d  ours % .7f +- %.1g  CP04 % .4f  deviation %+.1f units of the last digit" % (
                k, c, e, th, (c - th) / (2 * et)))
        else:
            L.append("  tau^%d  ours % .7f +- %.1g  (beyond CP04)" % (k, c, e))
    return "\n".join(L) + "\n"


def main(argv):
    if argv[:1] == ["pseudo"]:
        opts, names = {"--draws": "200", "--seed": "2026"}, []
        it = iter(argv[1:])
        for a in it:
            if a in ("--build", "--json", "--draws", "--seed"):
                opts[a] = next(it)
            elif not a.startswith("-"):
                names.append(a)
            else:
                print(__doc__)
                return 2
        if "--build" not in opts or "--json" not in opts or not names:
            print(__doc__)
            return 2
        out = pseudo(opts["--build"], names, int(opts["--draws"]), int(opts["--seed"]))
        rg.dump(out, opts["--json"], ["models", "*"])
        data = load()
        sys.stdout.write("# the pseudo-epsilon series of n^+(m, 3) of U(n) x U(m) (unum.py pseudo): central values from "
                         "the polynomial sums, errors from %d draws (seed %d)\n" % (out["draws"], out["seed"]))
        for name, d in out["models"].items():
            sys.stdout.write(report_pseudo(data, d["tau"], d["m"], "%s, beta to degree %d" % (name, d["degree"])))
        return 0
    gen = os.path.join(HERE, "generated")
    it = iter(argv)
    for a in it:
        if a == "--generated":
            gen = next(it)
        else:
            print(__doc__)
            return 2
    data = load()
    get = lambda name: json.load(open(os.path.join(gen, name)))
    have = lambda name: os.path.exists(os.path.join(gen, name))
    for name in ("unum2", "unum3", "unum4", "unum6"):
        if have("%s-coefficients.json" % name):
            sys.stdout.write(report_literature(data, get("%s-coefficients.json" % name), rg.load_model(name)))
    if have("unum2-coefficients.json") and have("onm-coefficients.json"):
        w = identity_u2o4(get("unum2-coefficients.json"), rg.load_model("unum2"), get("onm-coefficients.json"),
                          rg.load_model("onm"))
        sys.stdout.write("U(2) x U(2) (unum2, n = 2) against O(4) x O(2) (onm, n = 4), largest deviation %.1e:\n" %
                         max(v[0] for v in w.values()))
        for (f, l), v in sorted(w.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            sys.stdout.write("  %-8s L=%-2d %.1e  (%d,%d: % .14g against % .14g; statistical error %.1g)\n" % ((f, l) + v))
    if have("onm3-coefficients.json") and have("onm-coefficients.json"):
        w = identity_tables(get("onm3-coefficients.json"), "2", get("onm-coefficients.json"), "3")
        sys.stdout.write("O(2) x O(3) (onm3, n = 2) against O(3) x O(2) (onm, n = 3): %d entries compared, largest "
                         "deviation %.1e\n" % (len(w), max(v[0] for v in w.values())))
    for name in ("unum2", "unum3", "unum4"):
        if have("%s-sums.json" % name):
            tau = pseudo_central(rg.load_sums(os.path.join(gen, "%s-sums.json" % name)), name)
            sys.stdout.write(report_pseudo(data, [(c, 0.0) for c in tau], int(name[4:]), "central values"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

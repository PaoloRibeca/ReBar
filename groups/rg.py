#!/usr/bin/env python3
# rg.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The RG functions of a theory with two couplings, as its model file describes it (models/<model>.json: the cubic and
# O(n) x O(2) models of the paper, and others), from the per-order sums of the engine: the sums at fixed N with their
# covariances (generated/<model>-sums.json), the Callan-Symanzik relations with two couplings, and the coefficients
# of beta_ubar, beta_vbar, eta, eta_phi2 and nu in the normalisation of the model file, with their errors, at fixed N
# and as polynomials in N (generated/<model>-coefficients.{json,txt}).  Also a library: load_model, load_sums,
# sums_at, draw, series, tables, coefficients.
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
"""rg.py -- the RG functions of a theory with two couplings, described by its model file, from the per-order sums.

usage: rg.py sums MODEL --build DIR --out FILE [--N LIST]
       rg.py coefficients MODEL --sums FILE --json FILE      (the readable tables on stdout)
       rg.py make MODEL ...                                  (the variables of the models for the Makefile)

MODEL is a model file, models/<MODEL>.json (cubic, onm: the paper's; onm3, unum2), or a path to one (README.md,
"Model files").  'sums' reads DIR/<model>/<order>.json (the sums of every order as polynomials in N, the dimension of
the model that stays a variable, with their covariance: the engine's --sums for cubic and onm, gsums.py order for any
group file) and writes, per order, the central sums as polynomials in N and, at every N of LIST (default: the values
of the model file, cubic 0,1,2,3,4; onm 1,2,3,4,6,8), the sums of the projections t and powers k with their
covariance (upper triangle, row by row, ten significant digits).  'coefficients' turns them into the coefficients
of the RG functions.  'make' prints, per model, its group file, the --set options of the values it fixes, its
hard-wired counter if it has one (then the engine's --model makes its sums, else its --gsums), the value of m, and the
orders of make sums ("production") and of make MODEL-full ("optional"), as variables of make (build/models.mk).

The two couplings (u, v = g/8pi as in the ledger) multiply the vertex tensors u E1 + v E2 of the group file: cubic E1
= S, E2 = d_abcd; O(n) x O(m), U(n) x U(m) E1 = E_u, E2 = E_v (../theories/groups).  The sum s(t, k) of an order of
kind b, h or c with V vertices is the coefficient of u^(V-k) v^k of its projection t.  The Callan-Symanzik relations
of the ledger (doc/CONVENTIONS.md) hold componentwise:
    bt_1 = sum_L (-1)^(L+1) s_bL(0, .),  bt_2 = sum_L (-1)^(L+1) s_bL(1, .),  h = sum_L (-1)^L s_hL(0, .),
    c = sum_L (-1)^(L+1) s_cL(0, .),
    eta = 2h/(1+h),  beta_u = -u + 2 eta u + (2-eta) bt_1,  beta_v = -v + 2 eta v + (2-eta) bt_2,
    eta_phi2 = -(2-eta) c,  1/nu = (2-eta)(1-c),
as series in u and v to total degree 11.  Couplings of the literature (the "normalisation" of the model file): ubar =
k u, vbar = kv v, beta_ubar = k beta_u, beta_vbar = kv beta_v, with k and R functions of N and the fixed symbols
(cubic k = (N+8)/6, R = 9/(N+8); O(n) x O(m) k = (mn+8)/6, R = 9/(mn+8)) and kv = 3/2.  Entry (i, j) of a table of
the model file (function F, shift (di, dj), power r of R, first total degree n0) is
    R^(r-i) [ubar^(i+di) vbar^(j+dj)] F,   i + j >= n0,   F = beta_ubar, beta_vbar, eta, eta_phi2 or nu,
that is rho^(r-i) kv^(sv-dj-j) times the coefficient of u^(i+di) v^(j+dj) of the function in u, v (sv = 1 for
beta_vbar, else 0), rho = R k: a polynomial in N if rho and kv are numbers and di + r = 1 for beta_ubar, 0 for the
others, which load_model checks.  The tables of the paper (rho = kv = 3/2):
    cubic (Carmona, Pelissetto, Vicari 2000; Phi4tools)        bu  R^-i [ubar^(i+1) vbar^j] beta_ubar
                                                               bv  R^-i [ubar^i vbar^(j+1)] beta_vbar
    O(n) x O(2) (Pelissetto, Rossi, Vicari 2001)               bu  R^(1-i) [ubar^i vbar^j] beta_ubar, i + j >= 2
                                                               bv  R^-i [ubar^i vbar^(j+1)] beta_vbar, i + j >= 1
    both                                                       ephi, et, nu  R^-i [ubar^i vbar^j] of eta, eta_phi2, nu
that is (2/3)^(i+j) times the coefficient in u, v ((2/3)^(i+j-1) for bu of O(n) x O(2)).
Degrees: beta to total degree min(Lb, Lh) + 1, eta to Lh, eta_phi2 to min(Lc, Lh + 1), nu to min(Lc, Lh), with Lb,
Lh, Lc the last complete orders of b, h, c.

Errors: first order, from the covariance of the sums of every order at that N; the orders are independent (different
integrals, sampled with different seeds), the projections and powers of one order are not.  The gradient of every
table entry with respect to every sum is exact (series(..., responses=True): every sum is one term of bt_1, bt_2,
h or c, and the derivatives of the functions are those terms times a few fixed series).  The
polynomials in N are the central values only (the algebra on polynomials); their errors at the N of the tables.
"""
import ast, json, math, os, sys
from fractions import Fraction

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
K = 11                                     # total degree of the series in (u, v): beta to ubar^11 needs B10, H10
TABLES = ("bu", "bv", "ephi", "et", "nu")
FUNCTIONS = {"beta_ubar": "beta_u", "beta_vbar": "beta_v", "eta": "eta", "eta_phi2": "eta_phi2", "nu": "nu"}


# ------------------------------------------------------------------------------------------------- model files
def rational(expr, values):
    """the value of an arithmetic expression (numbers, the symbols of values, + - * / and ^ or ** to an integer
    power) as a Fraction"""
    def ev(x):
        if isinstance(x, ast.Expression):
            return ev(x.body)
        if isinstance(x, ast.BinOp):
            a, b = ev(x.left), ev(x.right)
            if isinstance(x.op, ast.Add):
                return a + b
            if isinstance(x.op, ast.Sub):
                return a - b
            if isinstance(x.op, ast.Mult):
                return a * b
            if isinstance(x.op, ast.Div):
                return a / b
            if isinstance(x.op, ast.Pow) and b.denominator == 1:
                return a ** int(b)
        elif isinstance(x, ast.UnaryOp) and isinstance(x.op, (ast.UAdd, ast.USub)):
            return ev(x.operand) * (-1 if isinstance(x.op, ast.USub) else 1)
        elif type(x).__name__ in ("Num", "Constant"):
            v = x.value if type(x).__name__ == "Constant" else x.n
            if isinstance(v, int) or isinstance(v, float) and v == int(v):
                return Fraction(int(v))
        elif isinstance(x, ast.Name) and x.id in values:
            return Fraction(values[x.id])
        raise ValueError("'%s': not an expression of %s" % (expr, ", ".join(sorted(values)) or "numbers"))
    return ev(ast.parse(expr.replace("^", "**"), mode="eval"))


def expand(orders):
    """['b1', ..., 'b10', 'h2', ...] from 'b1-b10 h2 ...' (ranges of one kind, in the order given)"""
    out = []
    for x in orders.split():
        a, _, b = x.partition("-")
        out += [a[0] + str(L) for L in range(int(a[1:]), int((b or a)[1:]) + 1)]
    return out


def load_model(name):
    """the model file models/<name>.json (or the file name), checked, with "rho" = R k and "kv" (Fractions), "cu" and
    "cv" (their inverses, the factors of the tables per power of i and j) and the orders expanded ("order_list",
    "production", "optional")"""
    path = name if name.endswith(".json") else os.path.join(MODELS, name + ".json")
    with open(path) as fh:
        m = json.load(fh)

    def bad(why):
        raise SystemExit("rg.py: %s: %s" % (path, why))
    for key in ("name", "title", "group", "variable", "values", "couplings", "normalisation", "tables", "orders"):
        if key not in m:
            bad("no \"%s\"" % key)
    if len(m["couplings"]) != 2:
        bad("not two couplings")
    m["path"] = path
    fixed = m["fixed_values"] = {s: Fraction(str(x)) for s, x in m.get("fixed", {}).items()}
    # rho = R k and kv must not depend on the variable: compared at the values of the tables and at 1-12
    rho, kv = set(), set()
    for x in set(Fraction(str(y)) for y in m["values"]) | set(Fraction(y) for y in range(1, 13)):
        env = dict(fixed)
        env[m["variable"]] = x
        try:
            rho.add(rational(m["normalisation"]["R"], env) * rational(m["normalisation"]["k"], env))
            kv.add(rational(m["normalisation"]["kv"], env))
        except (KeyError, ValueError, ZeroDivisionError) as e:
            bad("normalisation: %s" % e)
    if len(rho) != 1 or len(kv) != 1:
        bad("R k and kv are not numbers: the entries of the tables would not be polynomials in %s" % m["variable"])
    m["rho"], m["kv"] = rho.pop(), kv.pop()
    m["cu"], m["cv"] = 1 / m["rho"], 1 / m["kv"]
    for t in TABLES:
        c = m["tables"].get(t)
        if not c or c.get("function") not in FUNCTIONS or len(c.get("shift", ())) != 2:
            bad("table %s: no function of %s or no shift" % (t, ", ".join(FUNCTIONS)))
        if c["shift"][0] + c.get("R", 0) != (1 if c["function"] == "beta_ubar" else 0):
            bad("table %s: R^(r-i) [ubar^(i+di) vbar^(j+dj)] is not a polynomial unless di + r = %d" % (
                t, 1 if c["function"] == "beta_ubar" else 0))
    m["order_list"] = expand(m["orders"])
    m["production"] = expand(m.get("make", {}).get("production", m["orders"]))
    m["optional"] = expand(m.get("make", {}).get("optional", ""))
    return m


def model_of(m):
    """a model: m itself if loaded, else the model file of that name (load_model), so that the functions of the
    library take either"""
    return load_model(m) if isinstance(m, str) else m


def make_vars(m):
    """the variables of model m for the Makefile (lines of make)"""
    n = m["name"]
    return "\n".join("%s_%s := %s" % (n, k, v) for k, v in (
        ("GROUP", m["group"]), ("SET", " ".join("--set %s=%s" % kv for kv in sorted(m.get("fixed", {}).items()))),
        ("COUNTER", m.get("make", {}).get("counter", "")), ("M", m.get("fixed", {}).get("m", "")),
        ("PRODUCTION", " ".join(m["production"])), ("OPTIONAL", " ".join(m["optional"]))))


# ------------------------------------------------------------------------------------------------- polynomials in N
class Poly:
    """A polynomial in N with float coefficients (N^0 first), for the series algebra of the central values."""
    __slots__ = ("c",)

    def __init__(self, c):
        self.c = list(c)

    def __add__(self, o):
        if not isinstance(o, Poly):
            o = Poly([o])
        a, b = (self.c, o.c) if len(self.c) >= len(o.c) else (o.c, self.c)
        return Poly([x + (b[i] if i < len(b) else 0.0) for i, x in enumerate(a)])

    __radd__ = __add__

    def __neg__(self):
        return Poly([-x for x in self.c])

    def __sub__(self, o):
        return self + (-o if isinstance(o, Poly) else -o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if not isinstance(o, Poly):
            return Poly([x * o for x in self.c])
        r = [0.0] * (len(self.c) + len(o.c) - 1)
        for i, x in enumerate(self.c):
            if x:
                for j, y in enumerate(o.c):
                    r[i + j] += x * y
        return Poly(r)

    __rmul__ = __mul__

    def __truediv__(self, x):
        return Poly([y / x for y in self.c])

    def __bool__(self):
        return any(self.c)

    def at(self, N):
        v = 0.0
        for x in reversed(self.c):
            v = v * N + x
        return v

    def trimmed(self):
        c = list(self.c)
        while len(c) > 1 and c[-1] == 0.0:
            c.pop()
        return c


# ------------------------------------------------------------------------------------------------- series in (u, v)
def zero(z=0.0):
    """a series in (u, v) truncated at total degree K: x[a][b] is the coefficient of u^a v^b, a + b <= K"""
    return [[z] * (K + 1 - a) for a in range(K + 1)]


def mul(x, y):
    r = zero()
    for a1 in range(K + 1):
        for b1, v in enumerate(x[a1]):
            if not v:
                continue
            d = K - a1 - b1
            for a2 in range(d + 1):
                ya, ra = y[a2], r[a1 + a2]
                for b2 in range(d - a2 + 1):
                    w = ya[b2]
                    if w:
                        ra[b1 + b2] = ra[b1 + b2] + v * w
    return r


def inv(x):
    """1/x, x[0][0] a nonzero constant: r x = 1 solved degree by degree"""
    x0 = x[0][0]
    x0 = x0.c[0] if isinstance(x0, Poly) else x0
    r = zero()
    r[0][0] = 1.0 / x0
    for n in range(1, K + 1):
        for a in range(n + 1):
            b = n - a
            s = 0.0
            for a1 in range(a + 1):
                for b1 in range(b + 1):
                    if a1 + b1 and x[a1][b1]:
                        s = s + x[a1][b1] * r[a - a1][b - b1]
            r[a][b] = -s / x0
    return r


def add(x, y, cy=1.0):
    return [[x[a][b] + cy * y[a][b] for b in range(K + 1 - a)] for a in range(K + 1)]


def inputs_of(inp, z=0.0):
    """the series bt_1, bt_2, h, c of the sums inp {order: (kind, L, V, {(t, k): sum})}, and the place of every sum:
    {(order, (t, k)): (function, a, b, sign)}"""
    f = {"b1": zero(z), "b2": zero(z), "h": zero(z), "c": zero(z)}
    place = {}
    for o, (kind, L, V, s) in inp.items():
        if V > K:
            continue
        for (t, k), x in s.items():
            a, b = V - k, k
            if kind == "b":
                name, sg = ("b1" if t == 0 else "b2"), (-1) ** (L + 1)
            elif kind == "h" and t == 0:
                name, sg = "h", (-1) ** L
            elif kind == "c" and t == 0:
                name, sg = "c", (-1) ** (L + 1)
            else:
                raise ValueError("%s: projection %d of a two-point order" % (o, t))
            f[name][a][b] = f[name][a][b] + sg * x
            place[(o, (t, k))] = (name, a, b, sg)
    return f, place


def series(inp, z=0.0, responses=False):
    """inp {order: (kind, L, V, {(t, k): sum})} -> the series in (u, v) of beta_u, beta_v, eta, eta_phi2, nu; the
    coefficients are floats (z = 0.0) or Polys (z = Poly([0.0])).  responses: also the derivatives of the five
    functions with respect to a unit term u^a v^b of bt_1, bt_2, h or c, which are u^a v^b times the series
        bt_1: beta_u <- 2 - eta;   bt_2: beta_v <- 2 - eta;   c: eta_phi2 <- -(2 - eta), nu <- nu^2 (2 - eta);
        h: eta <- A = 2/(1+h)^2, beta_u <- A (2u - bt_1), beta_v <- A (2v - bt_2), eta_phi2 <- A c,
           nu <- nu^2 A (1 - c)
    (first order, exactly), with the place of every sum (inputs_of)."""
    f, place = inputs_of(inp, z)
    b1, b2, h, c = f["b1"], f["b2"], f["h"], f["c"]
    one = zero(z)
    one[0][0] = one[0][0] + 1.0
    i1h = inv(add(one, h))
    eta = [[2 * x for x in row] for row in mul(h, i1h)]
    tme = add([[2 * x for x in row] for row in one], eta, -1.0)        # 2 - eta
    u, v = zero(z), zero(z)
    u[1][0] = u[1][0] + 1.0
    v[0][1] = v[0][1] + 1.0
    bu = add(add(mul(tme, b1), mul(eta, u), 2.0), u, -1.0)
    bv = add(add(mul(tme, b2), mul(eta, v), 2.0), v, -1.0)
    ep2 = [[-x for x in row] for row in mul(tme, c)]
    omc = add(one, c, -1.0)
    nu = inv(mul(tme, omc))
    out = {"beta_u": bu, "beta_v": bv, "eta": eta, "eta_phi2": ep2, "nu": nu}
    if not responses:
        return out
    A = [[2 * x for x in row] for row in mul(i1h, i1h)]
    nu2 = mul(nu, nu)
    R = {"b1": {"beta_u": tme}, "b2": {"beta_v": tme},
         "c": {"eta_phi2": [[-x for x in row] for row in tme], "nu": mul(nu2, tme)},
         "h": {"eta": A, "beta_u": mul(A, add([[2 * x for x in row] for row in u], b1, -1.0)),
               "beta_v": mul(A, add([[2 * x for x in row] for row in v], b2, -1.0)), "eta_phi2": mul(A, c),
               "nu": mul(nu2, mul(A, omc))}}
    return out, R, place


def degrees(orders):
    """the highest total degree of every table from the orders present"""
    def last(kind, lo):
        L = lo - 1
        while "%s%d" % (kind, L + 1) in orders:
            L += 1
        return L
    Lb, Lh, Lc = last("b", 1), last("h", 2), last("c", 1)
    db = min(Lb, Lh) + 1
    return {"bu": db, "bv": db, "ephi": Lh, "et": min(Lc, Lh + 1), "nu": min(Lc, Lh)}


def entries(model, deg):
    """{table: [(i, j, function, a, b, factor)]}: entry (i, j) = factor [u^a v^b] function, factor =
    cu^(i-r) cv^(j+dj-sv) (rg.py's docstring; computed as (2/3)^(i+j...) when cu = cv = 2/3)"""
    model, out = model_of(model), {}
    cu, cv = float(model["cu"]), float(model["cv"])
    for t in TABLES:
        c = model["tables"][t]
        f, (di, dj), r = FUNCTIONS[c["function"]], c["shift"], c.get("R", 0)
        sv = 1 if c["function"] == "beta_vbar" else 0
        d, rows = deg[t], []
        for n in range(d + 1):
            for i in range(n, -1, -1):
                j = n - i
                if n >= c.get("from", 0) and n + di + dj <= d:
                    pu, pv = i - r, j + dj - sv
                    rows.append((i, j, f, i + di, j + dj, cu ** (pu + pv) if cu == cv else cu ** pu * cv ** pv))
        out[t] = rows
    return out


def tables(ser, ent):
    """{table: [value of every entry, in the order of ent]}"""
    return {t: [ser[f][a][b] * p for (i, j, f, a, b, p) in rows] for t, rows in ent.items()}


# ------------------------------------------------------------------------------------------------- the sums
def load_build(build, model):
    """{order: sums} of the orders of the model present in build/<model>/ (the engine's --sums, or gsums.py order),
    checked against the values that the model fixes"""
    model, out = model_of(model), {}
    for o in model["order_list"]:
        p = os.path.join(build, model["name"], o + ".json")
        if os.path.exists(p):
            with open(p) as fh:
                out[o] = d = json.load(fh)
            fixed = dict(d.get("fixed", {}))
            if d.get("m") is not None:
                fixed["m"] = d["m"]
            for s, x in fixed.items():
                if Fraction(str(x)) != model["fixed_values"].get(s):
                    raise SystemExit("rg.py: %s has %s = %s, the model %s %s" % (
                        p, s, x, model["name"], "%s = %s" % (s, model["fixed_values"][s])
                        if s in model["fixed_values"] else "leaves it free"))
    return out


def contract(d, N):
    """(entries [(t, k)], sums, covariance as a list of rows) of a groupweights order at N"""
    idx = [tuple(x) for x in d["index"]]
    n = len(idx)
    tk = sorted(set((t, k) for t, k, j in idx))
    pos = {x: i for i, x in enumerate(tk)}
    pw = [float(N) ** j for t, k, j in idx]
    s = [0.0] * len(tk)
    C = [[0.0] * len(tk) for _ in tk]
    sm, cv = d["sum"], d["cov"]
    for a, (t, k, j) in enumerate(idx):
        p = pos[(t, k)]
        s[p] += sm[a] * pw[a]
        row, base = C[p], a * n
        for b, (t2, k2, j2) in enumerate(idx):
            x = cv[base + b]
            if x:
                row[pos[(t2, k2)]] += x * pw[a] * pw[b]
    return tk, s, C


def make_sums(build, model, Ns):
    model = model_of(model)
    data = load_build(build, model)
    if not data:
        raise SystemExit("rg.py: no sums of %s in %s" % (model["name"], build))
    orders = {}
    for o, d in data.items():
        e = {"kind": d["kind"], "L": d["L"], "V": d["V"], "classes": d["classes"], "checks": d["checks"],
             "poly": {"index": d["index"], "sum": d["sum"]}, "at": {}}
        for N in Ns:
            tk, s, C = contract(d, N)
            e["entries"] = [list(x) for x in tk]
            e["at"]["%g" % N] = {"sum": s, "cov": [float("%.10g" % C[a][b]) for a in range(len(tk))
                                                   for b in range(a, len(tk))]}
        orders[o] = e
    first = data[next(iter(data))]
    out = {"group": model["name"], "m": first.get("m")}
    if "fixed" in first:                      # the general sums (gsums.py order): every symbol fixed
        out["fixed"] = first["fixed"]
    out.update({"N": Ns, "title": model["title"], "orders": orders})
    return out


def dump(obj, path, nest):
    """obj as JSON in path, one line per item of the dicts at the keys of nest (by level), written atomically"""
    def enc(x, level):
        if isinstance(x, dict) and level < len(nest) and nest[level] in ("*",) + tuple(x):
            items = []
            for k, v in x.items():
                inner = enc(v, level + 1) if (nest[level] == "*" or k == nest[level]) else json.dumps(v, separators=(",", ":"))
                items.append("%s:%s" % (json.dumps(k), inner))
            return "{\n" + ",\n".join(items) + "\n}"
        return json.dumps(x, separators=(",", ":"))
    with open(path + ".tmp", "w") as fh:
        fh.write(enc(obj, 0) + "\n")
    os.replace(path + ".tmp", path)


def load_sums(path):
    with open(path) as fh:
        return json.load(fh)


def sums_at(sums, N):
    """{order: (kind, L, V, {(t, k): sum}, entries, covariance rows)} at an N of the sums file"""
    out = {}
    for o, e in sums["orders"].items():
        at = e["at"]["%g" % N]
        tk = [tuple(x) for x in e["entries"]]
        n = len(tk)
        C = [[0.0] * n for _ in range(n)]
        q = 0
        for a in range(n):
            for b in range(a, n):
                C[a][b] = C[b][a] = at["cov"][q]
                q += 1
        out[o] = (e["kind"], e["L"], e["V"], dict(zip(tk, at["sum"])), tk, C)
    return out


def draw(inp, rnd):
    """one draw of the sums of every order from its Gaussian (the orders are independent), for a resummation with its
    statistical error: inp from sums_at, rnd a random.Random -> {order: (kind, L, V, {(t, k): sum})}, the input of
    series.  The covariance of an order is factorised by a Cholesky decomposition that drops the directions of zero
    variance (an order with fewer classes than entries has a singular covariance)."""
    out = {}
    for o, (kd, L, V, s, tk, C) in inp.items():
        n = len(tk)
        Lm = [[0.0] * n for _ in range(n)]
        top = max([C[i][i] for i in range(n)] + [0.0])
        for j in range(n):
            d = C[j][j] - sum(Lm[j][k] ** 2 for k in range(j))
            if d <= 1e-13 * top:
                continue
            Lm[j][j] = math.sqrt(d)
            for i in range(j + 1, n):
                Lm[i][j] = (C[i][j] - sum(Lm[i][k] * Lm[j][k] for k in range(j))) / Lm[j][j]
        z = [rnd.gauss(0.0, 1.0) for _ in range(n)]
        out[o] = (kd, L, V, {x: s[x] + sum(Lm[i][k] * z[k] for k in range(i + 1)) for i, x in enumerate(tk)})
    return out


def poly_inputs(sums):
    out = {}
    for o, e in sums["orders"].items():
        s = {}
        for (t, k, j), x in zip(e["poly"]["index"], e["poly"]["sum"]):
            p = s.setdefault((t, k), Poly([0.0] * (j + 1)))
            if len(p.c) <= j:
                p.c += [0.0] * (j + 1 - len(p.c))
            p.c[j] += x
        out[o] = (e["kind"], e["L"], e["V"], s)
    return out


# ------------------------------------------------------------------------------------------------- coefficients
def coefficients(sums, model):
    """the tables at every N of the sums file with their errors, and the central polynomials in N"""
    model = model_of(model)
    deg = degrees(sums["orders"])
    ent = entries(model, deg)
    res = {"group": model["name"], "title": model["title"], "degrees": deg, "orders": list(sums["orders"]),
           "N": {}, "poly": {}}
    for N in sums["N"]:
        inp = sums_at(sums, N)
        ser, R, place = series({o: (kd, L, V, s) for o, (kd, L, V, s, tk, C) in inp.items()}, responses=True)
        base = tables(ser, ent)
        var = {t: [0.0] * len(v) for t, v in base.items()}
        for o, (kd, L, V, s, tk, C) in inp.items():
            live = [p for p in range(len(tk)) if C[p][p] > 0]
            if not live:
                continue
            for t, rows in ent.items():
                for q, (i, j, f, a, b, pw) in enumerate(rows):
                    g = []
                    for p in live:
                        name, a0, b0, sg = place[(o, tk[p])]
                        r = R[name].get(f)
                        g.append(sg * pw * r[a - a0][b - b0] if r and a >= a0 and b >= b0 else 0.0)
                    var[t][q] += sum(g[x] * C[live[x]][live[y]] * g[y] for x in range(len(live)) for y in range(len(live))
                                     if g[x] and g[y])
        res["N"]["%g" % N] = {t: {"%d,%d" % rows[q][:2]: [base[t][q], math.sqrt(max(var[t][q], 0.0))]
                                  for q in range(len(rows))} for t, rows in ent.items()}
    ptab = tables(series(poly_inputs(sums), Poly([0.0])), ent)
    for t, rows in ent.items():
        res["poly"][t] = {"%d,%d" % rows[q][:2]: (ptab[t][q].trimmed() if isinstance(ptab[t][q], Poly)
                                                  else [ptab[t][q]]) for q in range(len(rows))}
    return res


def report(res, sums, model):
    L = ["# %s" % res["title"], "# from the ledger's integrals with the tensor weights of groups/ (rg.py); errors: statistical, "
         "first order, from the covariance of the per-order sums; entries as polynomials in N below each table",
         "# orders: %s" % " ".join(res["orders"]), "# degrees: %s" % ", ".join("%s %d" % kv for kv in res["degrees"].items()),
         "# classes: %d; exact checks of every class: %s" % (
             sum(e["classes"] for e in sums["orders"].values()),
             ", ".join("%s %d ok %d failed" % (c, sum(e["checks"][c][0] for e in sums["orders"].values() if c in e["checks"]),
                                                sum(e["checks"][c][1] for e in sums["orders"].values() if c in e["checks"]))
                       for c in next(iter(sums["orders"].values()))["checks"])
             or "none (the general sums of the engine, gsums.py)")]
    for t in TABLES:
        L.append("")
        L.append("%s   [%s]" % (t, model["tables"][t]["name"]))
        L.append(("  %-5s %s" % ("i,j", "".join("%-30s" % ("N = %s" % N) for N in res["N"]))).rstrip())
        for key in res["poly"][t]:
            row = "  %-5s " % key
            for N in res["N"]:
                v, e = res["N"][N][t][key]
                row += "%-30s" % ("% .12g" % v if not e else "% .12g +- %.2g" % (v, e))
            L.append(row.rstrip())
        L.append("  as polynomials in N (coefficients of N^0, N^1, ...):")
        for key, c in res["poly"][t].items():
            L.append("  %-5s %s" % (key, " ".join("% .15g" % x for x in c)))
    return "\n".join(L) + "\n"


def main(argv):
    if len(argv) < 2 or argv[0] not in ("sums", "coefficients", "make"):
        print(__doc__)
        return 2
    if argv[0] == "make":
        print("\n".join(make_vars(load_model(x)) for x in argv[1:]))
        return 0
    what, model = argv[0], load_model(argv[1])
    opts = {}
    it = iter(argv[2:])
    for a in it:
        if a in ("--build", "--out", "--sums", "--json", "--N"):
            opts[a] = next(it)
        else:
            print(__doc__)
            return 2
    if what == "sums":
        if "--build" not in opts or "--out" not in opts:
            print(__doc__)
            return 2
        Ns = [float(x) if "." in x else int(x) for x in opts["--N"].split(",")] if "--N" in opts else model["values"]
        out = make_sums(opts["--build"], model, Ns)
        dump(out, opts["--out"], ["orders", "*", "at", "*"])
        return 0
    if "--sums" not in opts or "--json" not in opts:
        print(__doc__)
        return 2
    sums = load_sums(opts["--sums"])
    if sums["group"] != model["name"]:
        raise SystemExit("rg.py: %s holds the sums of %s, not of %s" % (opts["--sums"], sums["group"], model["name"]))
    res = coefficients(sums, model)
    dump(res, opts["--json"], ["*", "*", "*"])
    sys.stdout.write(report(res, sums, model))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

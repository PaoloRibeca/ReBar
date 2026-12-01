#!/usr/bin/env python3
# interp.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The group factor of a class too large for the engine with its dimensions symbolic, as an exact polynomial in them:
# the engine run with the dimensions fixed on a small grid of integers (each run small), and the values interpolated
# exactly; and the failed classes of the general sums of an order so computed, several at a time under a memory cap
# and resumably, and added to them.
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
"""interp.py -- the classes that the engine cannot do with the dimensions symbolic, by exact interpolation.

usage: interp.py class GROUPFILE NICKEL OUT [OPTIONS]
       interp.py batch GSUMS TABLE OUT [--group GROUPFILE] [--lines A[-B],...] [OPTIONS]
OPTIONS: [--set NAME=VALUE ...] [--model MODEL] [--symmetric A,B] [--modes num,all] [--procs P] [--mem MB]
         [--work DIR] [--engine BIN] [--no-check]

'class' writes the group factor of the graph NICKEL (rebar-forge.groups GROUPFILE --nickel NICKEL) as a polynomial
in its free symbols (OUT, JSON: the symbols by name, the basis and its structures, and per term [t, exponent of each
symbol, "p/q"], with the bound, the mode and the cost of the runs).  'batch' computes the failed classes of GSUMS,
the general sums of an order (rebar-forge.groups --gsums; or the classes of the lines given by --lines, each failed or
outside the lines that GSUMS read), from TABLE, the class table of the order (.tsv or .tsv.xz), and writes OUT, GSUMS
with them added (gsums.py merge); a class that still fails stays in its "failed".  GROUPFILE (batch: by default the
"file" of GSUMS in ../theories/groups) and the --set values (batch: those of GSUMS) are those of the engine; --model
MODEL (models/<MODEL>.json) gives --symmetric (and, for 'class', GROUPFILE may then be -).

Method.  The dimensions are the free symbols of the loops of the spaces of the group file, the couplings the other
free symbols (u, v).  A dimension may not appear in the coefficient of a tensor: then it comes only from the closed
strands of its spaces, and its degree in the factor of a graph is at most nu(G) times its degree in the loops (summed
over the spaces), nu(G) the largest number of edge-disjoint cycles of the graph (a closed strand runs along a closed
trail of lines, every line carries one strand of each space, and edge-disjoint closed trails hold independent
cycles: nu(G) <= L).  nu(G) is computed for every class (an exact search; the bound min(L, lines / girth) if it takes
too long).  With D that bound, the engine is run with every dimension fixed at D + 1 small integers (0, 1, -1, 2,
-2, ...: small rationals) and the couplings symbolic (mode num): each run has the states of the symbolic one, but one
polynomial in the couplings per state instead of a box of them over the powers of the dimensions.  With --symmetric
A,B (a model symmetric under the exchange of the dimensions A and B, as O(n) x O(m) and U(n) x U(m)) only the points
whose value of A comes no later in that list than that of B are run, (D+1)(D+2)/2 instead of (D+1)^2.  The
coefficient of every structure and monomial of the couplings is interpolated exactly (Newton, one dimension after the
other), so the result is exact if the bound holds; one more run at a point outside the grid and off its diagonal is
compared with it (not with --no-check), which also tests the symmetry.  Modes, tried in the order of --modes (default
num,all) while a run is out of memory: sym, the first dimension symbolic and the others on the grid (D + 1 runs, more
memory each); num; all, the couplings fixed too (the first to 1, the second at V + 1 values: the factor is
homogeneous of degree V in them, the vertex being linear in them), one number per state (about a third of the memory
of num), at V + 1 times the runs.

Runs: PROCS engines at a time (--procs, default 1), each with one thread under --mem MB of address space (default
1500, lowered to the hard limit of this process if it has one; the memory of the whole is at most PROCS x MB); the
engine is build/rebar-forge.groups next to this file (--engine).
Every run's output is kept in WORK (default OUT.work), batch: WORK/L<line>/, and every class when done in
WORK/L<line>.json, so that a rerun does only what is missing; a run out of memory is retried only with a larger --mem.
Sums (batch): per class as the engine accumulates them, S I c(t, e) and S^2 err^2 c(q) c(q') for q <= q' (S the weight
polynomial of the class at N = 1, I and err its integral and error), added over the classes in table order with
compensated sums into WORK/interp.json, the general sums of those classes, which gsums.py merge adds to GSUMS."""
import ast, json, lzma, os, re, resource, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gsums as GS  # noqa: E402

ENGINE = os.path.join(HERE, "build", "rebar-forge.groups")
THEORY = os.path.join(os.path.dirname(HERE), "theories", "groups")
MODELS = os.path.join(HERE, "models")
NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
BUDGET = 200000                            # nodes of the exact search of nu(G) before the cheaper bound is taken


# ------------------------------------------------------------------------------------------------- graphs
def nickel_graph(nickel):
    """(V, internal lines [(i, j)]) of a Nickel index as the engine reads it (vertices 0-9 then A-Z, e a leg)"""
    parts = nickel.split("|")
    if parts[-1] == "":
        parts.pop()
    lines = []
    for i, p in enumerate(parts):
        for c in p.strip():
            if c != "e":
                lines.append((i, int(c, 36)))
    return len(parts), lines


def cycles(V, lines):
    """every cycle of the multigraph as a bit mask of its lines: self-loops, pairs of parallel lines and simple cycles"""
    adj = [[] for _ in range(V)]
    out = set()
    for e, (a, b) in enumerate(lines):
        if a == b:
            out.add(1 << e)
        else:
            adj[a].append((b, e))
            adj[b].append((a, e))

    def dfs(s, v, seen, mask):
        for w, e in adj[v]:
            if mask >> e & 1:
                continue
            if w == s:
                out.add(mask | 1 << e)
            elif w > s and not seen >> w & 1:
                dfs(s, w, seen | 1 << w, mask | 1 << e)
    for s in range(V):                     # the cycles whose smallest vertex is s
        for w, e in adj[s]:
            if w > s:
                dfs(s, w, 1 << s | 1 << w, 1 << e)
    return out


def packing(V, lines):
    """(bound, exact): nu(G), the largest number of edge-disjoint cycles (exact), or min(L, lines / girth) if the
    search takes more than BUDGET nodes"""
    cyc = sorted(cycles(V, lines), key=lambda c: (bin(c).count("1"), c))
    E = len(lines)
    comps = list(range(V))

    def find(x):
        while comps[x] != x:
            comps[x] = comps[comps[x]]
            x = comps[x]
        return x
    for a, b in lines:
        comps[find(a)] = find(b)
    L = E - V + len(set(find(x) for x in range(V)))
    cheap = min(L, E // bin(cyc[0]).count("1")) if cyc else 0
    memo, nodes = {}, [0]

    def best(avail, cands):
        """nu of the lines of avail; cands: a list of cycles holding every cycle inside avail"""
        inside = [c for c in cands if c & avail == c]
        union = 0
        for c in inside:
            union |= c
        if union in memo:
            return memo[union]
        nodes[0] += 1
        if nodes[0] > BUDGET:
            raise OverflowError
        r = 0
        if inside:
            # the line of the union in the fewest cycles: no chosen cycle has it, or one of those has it
            count = {}
            for c in inside:
                x = c
                while x:
                    e = x & -x
                    count[e] = count.get(e, 0) + 1
                    x ^= e
            e = min(count, key=lambda k: (count[k], k))
            r = best(union & ~e, inside)
            for c in inside:
                if c & e:
                    r = max(r, 1 + best(union & ~c, inside))
        memo[union] = r
        return r
    try:
        return best((1 << E) - 1, cyc), True
    except OverflowError:
        return cheap, False


# ------------------------------------------------------------------------------------------------- expressions
def degree(expr, sym):
    """the degree in sym of a polynomial expression (numbers, symbols, + - *, / by a number, ^ or ** a natural)"""
    def dg(x):
        if isinstance(x, ast.Expression):
            return dg(x.body)
        if isinstance(x, ast.BinOp):
            if isinstance(x.op, (ast.Add, ast.Sub)):
                return max(dg(x.left), dg(x.right))
            if isinstance(x.op, ast.Mult):
                return dg(x.left) + dg(x.right)
            if isinstance(x.op, ast.Div) and dg(x.right) == 0:
                return dg(x.left)
            if isinstance(x.op, ast.Pow) and type(x.right).__name__ in ("Num", "Constant"):
                return dg(x.left) * int(x.right.value if type(x.right).__name__ == "Constant" else x.right.n)
        elif isinstance(x, ast.UnaryOp):
            return dg(x.operand)
        elif type(x).__name__ in ("Num", "Constant"):
            return 0
        elif isinstance(x, ast.Name):
            return 1 if x.id == sym else 0
        raise SystemExit("interp.py: '%s' is not a polynomial expression" % expr)
    return dg(ast.parse(expr.replace("^", "**"), mode="eval"))


def parse_poly(text):
    """{((symbol, exponent), ...): Fraction} of a polynomial printed by the engine ("3/2*u^2*v - v^3 + 1")"""
    out = {}
    text = text.strip()
    sign = 1
    if text.startswith("-"):
        sign, text = -1, text[1:]
    pieces = re.split(r" ([+-]) ", text)
    for k in range(0, len(pieces), 2):
        if k:
            sign = -1 if pieces[k - 1] == "-" else 1
        c, mono = Fraction(sign), []
        for f in pieces[k].split("*"):
            if NAME.match(f):
                s, _, e = f.partition("^")
                mono.append((s, int(e) if e else 1))
            else:
                c *= Fraction(f)
        if c:
            key = tuple(sorted(mono))
            out[key] = out.get(key, 0) + c
    return {k: x for k, x in out.items() if x}


# ------------------------------------------------------------------------------------------------- the group file
class Group:
    """the dimensions (with their degree in the loops) and the couplings of a group file, --set applied"""

    def __init__(self, path, settings):
        with open(path) as fh:
            g = json.load(fh)
        self.path, self.settings = path, list(settings)
        consts = {k: str(v) for k, v in g.get("constants", {}).items()}
        consts.update(dict(self.settings))

        def subst(text, depth=0):
            return NAME.sub(lambda mo: "(%s)" % subst(consts[mo.group(0)], depth + 1)
                            if mo.group(0) in consts and depth < 20 else mo.group(0), text)
        self.dims = {}
        for s in g["spaces"].values():
            text = subst(str(s.get("loop", s["dimension"])))
            for x in set(NAME.findall(text)):
                if degree(text, x):
                    self.dims[x] = self.dims.get(x, 0) + degree(text, x)
        coef = set()
        for t in g["tensors"].values():
            for term in t.get("terms", []) + t.get("sum", []):
                coef |= set(NAME.findall(subst(str(term[0]))))
        coef.discard("i")
        clash = coef & set(self.dims)
        if clash:
            raise SystemExit("interp.py: %s: the dimension %s is in the coefficient of a tensor: its degree is not "
                             "bounded by the closed strands" % (path, ", ".join(sorted(clash))))
        self.couplings = sorted(coef)
        self.symbols = sorted(set(self.dims) | coef)
        # homogeneous of degree V in the couplings: the vertex a sum of tensors without couplings, each times one
        nick = g["tensors"].get(g.get("nickel") or "", {})

        def free_of(name, seen=()):
            t = g["tensors"].get(name, {})
            if name in seen:
                return False
            return (not any(set(NAME.findall(subst(str(x[0])))) & coef for x in t.get("terms", [])) and
                    all(not set(NAME.findall(subst(str(x[0])))) & coef and free_of(x[1], seen + (name,))
                        for x in t.get("sum", [])))
        self.homogeneous = (len(self.couplings) == 2 and "sum" in nick and not nick.get("terms") and
                            all(subst(str(x[0])).strip("() ") in coef and free_of(x[1]) for x in nick["sum"]))


# ------------------------------------------------------------------------------------------------- the engine
def run_engine(engine, group, nickel, values, mem):
    """one run on one graph, the symbols of values fixed, under mem MB of address space and one thread: (status 'ok',
    'oom' or 'error', stdout or the reason, CPU seconds, largest resident MB); mem is lowered to the hard limit of
    this process, if any (a larger one could not be set)"""
    kb, hard = mem * 1024, resource.getrlimit(resource.RLIMIT_AS)[1]
    if hard != resource.RLIM_INFINITY:
        kb = min(kb, hard // 1024)
    cmd = ["/bin/sh", "-c", 'ulimit -v %d && exec "$@"' % kb, "sh", engine, group, "--nickel", nickel]
    for k, x in values:
        cmd += ["--set", "%s=%s" % (k, x)]
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, env=env)
    out, err = p.stdout.read(), p.stderr.read()
    _, status, ru = os.wait4(p.pid, 0)
    p.returncode = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
    p.stdout.close()
    p.stderr.close()
    cpu, rss = ru.ru_utime + ru.ru_stime, ru.ru_maxrss / 1024.0
    if p.returncode == 0:
        return "ok", out, cpu, rss
    if "out of memory" in err or "bad_alloc" in err or p.returncode < 0:
        return "oom", err.strip()[-200:] or "signal %d" % -p.returncode, cpu, rss
    return "error", err.strip()[-300:], cpu, rss


def read_output(out):
    """(basis, {structure: {((symbol, exponent), ...): Fraction}}) of the engine's output for one graph; (None, {}) if
    the factor vanishes at that point (no partition of the legs left: the engine then names no basis)"""
    basis, coefs, on, tensor = None, {}, False, False
    for line in out.split("\n"):
        if line.startswith("# basis "):
            basis, on = line[8:].split(",")[0].strip(), True
        elif on and "\t" in line:
            name, poly = line.split("\t", 1)
            coefs[name] = parse_poly(poly)
        elif "\t" in line and not line.startswith("#"):
            tensor = True
    if basis is None and tensor:
        raise ValueError("no basis in the output")
    return basis, coefs


# ------------------------------------------------------------------------------------------------- interpolation
def newton(xs, ys):
    """the coefficients (ascending powers) of the polynomial of degree < len(xs) through the points, exact"""
    n = len(xs)
    d = list(ys)
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            d[i] = (d[i] - d[i - 1]) / (xs[i] - xs[i - j])
    c = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):         # Horner on the Newton form
        new = [Fraction(0)] * n
        for k in range(n - 1):
            new[k + 1] += c[k]
            new[k] -= c[k] * xs[i]
        new[0] += d[i]
        c = new
    return c


def interpolate(nodes, values):
    """{exponents: coefficient} of the polynomial that takes values[(i_1, i_2, ...)] (missing: 0) at (nodes[0][i_1],
    nodes[1][i_2], ...), of degree below len(nodes[a]) in the a-th variable"""
    cur = dict(values)
    for a, xs in enumerate(nodes):
        cols = {}
        for idx, y in cur.items():
            cols.setdefault(idx[:a] + idx[a + 1:], {})[idx[a]] = y
        cur = {}
        for rest, col in cols.items():
            for e, x in enumerate(newton(xs, [col.get(i, Fraction(0)) for i in range(len(xs))])):
                if x:
                    cur[rest[:a] + (e,) + rest[a:]] = x
    return cur


def node(k):
    """the k-th node of a grid: 0, 1, -1, 2, -2, ..."""
    return (k + 1) // 2 * (1 if k % 2 else -1)


class Plan:
    """the runs of one class in one mode: the symbols on the grid (with their nodes), those fixed for every run
    (mode all: the first coupling at 1), the points (tuples of node indices) and the check point"""

    def __init__(self, G, V, nu, mode, symmetric):
        dims = sorted(G.dims)
        self.mode, self.V = mode, V
        self.bound = {d: nu * G.dims[d] for d in dims}
        grid = dims[1:] if mode == "sym" else dims
        self.grid = list(grid) + ([G.couplings[1]] if mode == "all" else [])
        self.size = [self.bound[d] + 1 for d in grid] + ([V + 1] if mode == "all" else [])
        self.const = [(G.couplings[0], "1")] if mode == "all" else []
        self.pair = None
        if symmetric and all(x in grid for x in symmetric) and self.bound[symmetric[0]] == self.bound[symmetric[1]]:
            self.pair = (self.grid.index(symmetric[0]), self.grid.index(symmetric[1]))
        points = [()]
        for n in self.size:
            points = [p + (i,) for p in points for i in range(n)]
        if self.pair:
            points = [p for p in points if p[self.pair[0]] <= p[self.pair[1]]]
        self.points = points
        self.check = tuple(n + a for a, n in enumerate(self.size)) if self.grid else None

    def values(self, point):
        return [(s, str(node(i))) for s, i in zip(self.grid, point)] + self.const

    def name(self, point):
        return self.mode + "".join("_%s%d" % (s, node(i)) for s, i in zip(self.grid, point))

    def mirror(self, point):
        if not self.pair:
            return None
        a, b = self.pair
        q = list(point)
        q[a], q[b] = q[b], q[a]
        return tuple(q)


def solve(G, plan, results):
    """the terms [t index into the structures, exponents of G.symbols, Fraction] of the factor from the outputs of
    the runs {point: (basis, coefs)}, and (basis, structures); the check point compared if it was run"""
    basis, structures = None, None
    vals = {}
    for p, (b, coefs) in results.items():
        if p == plan.check or b is None:                   # b None: the factor vanishes there
            continue
        if basis is None:
            basis, structures = b, list(coefs)             # in the order of the basis
        if b != basis:
            raise ValueError("the runs are on different bases (%s, %s)" % (basis, b))
        for q in [p] + ([plan.mirror(p)] if plan.mirror(p) else []):
            for s, poly in coefs.items():
                for mono, x in poly.items():
                    vals.setdefault((s, mono), {})[q] = x
    nodes = [[Fraction(node(i)) for i in range(n)] for n in plan.size]
    pos = {s: i for i, s in enumerate(G.symbols)}
    terms = []
    for (s, mono), v in sorted(vals.items()):
        for e, x in interpolate(nodes, v).items():
            exps = [0] * len(G.symbols)
            for sym, k in mono:
                exps[pos[sym]] += k
            for sym, k in zip(plan.grid, e):
                if plan.mode == "all" and sym == G.couplings[1]:
                    exps[pos[G.couplings[0]]] += plan.V - k
                exps[pos[sym]] += k
            terms.append((s, tuple(exps), x))
    out = {}
    for s, e, x in terms:
        out[(s, e)] = out.get((s, e), 0) + x
    if structures is None:
        raise ValueError("no run")
    if plan.check in results:                  # the polynomial at the check point against the engine
        b, coefs = results[plan.check]
        at = dict(plan.values(plan.check))
        want = {}
        for (s, e), x in out.items():
            mono, y = [], x
            for sym, k in zip(G.symbols, e):
                if sym in at:
                    y *= Fraction(at[sym]) ** k
                elif k:
                    mono.append((sym, k))
            key = (s, tuple(sorted(mono)))
            want[key] = want.get(key, 0) + y
        got = {(s, mono): x for s, poly in coefs.items() for mono, x in poly.items()}
        if b not in (basis, None) or {k: x for k, x in want.items() if x} != got:
            raise ValueError("the polynomial differs from the engine at %s" % ", ".join("%s = %s" % kv for kv in
                                                                                   plan.values(plan.check)))
    return basis, structures, [[structures.index(s)] + list(e) + [x] for (s, e), x in sorted(out.items()) if x]


# ------------------------------------------------------------------------------------------------- one class
class Runner:
    """the engine runs of all the classes, PROCS at a time"""

    def __init__(self, engine, group, settings, procs, mem):
        self.engine, self.group, self.settings, self.mem = engine, group, list(settings), mem
        self.pool = ThreadPoolExecutor(max(1, procs))

    def run(self, nickel, values, path):
        """the cached output of a run (path.out; path.oom holds the --mem of a run out of memory) or a new run:
        (status, output or reason, CPU s, RSS MB, cached)"""
        if os.path.exists(path + ".out"):
            with open(path + ".out") as fh:
                return "ok", fh.read(), 0.0, 0.0, True
        if os.path.exists(path + ".oom"):
            with open(path + ".oom") as fh:
                if int(fh.read().split()[0]) >= self.mem:
                    return "oom", "out of memory at %d MB (earlier run)" % self.mem, 0.0, 0.0, True
        st, out, cpu, rss = run_engine(self.engine, self.group, nickel, self.settings + values, self.mem)
        if st == "ok":
            with open(path + ".out.tmp", "w") as fh:
                fh.write("# cpu %.3f s, rss %.1f MB\n" % (cpu, rss) + out)
            os.replace(path + ".out.tmp", path + ".out")
        elif st == "oom":
            with open(path + ".oom", "w") as fh:
                fh.write("%d MB, cpu %.3f s, rss %.1f MB: %s\n" % (self.mem, cpu, rss, out))
        return st, out, cpu, rss, False


def do_class(R, G, nickel, work, modes, symmetric, check):
    """the factor of one class: a dict (the JSON of 'class'), or raises ValueError with the reason"""
    t0 = time.time()
    V, lines = nickel_graph(nickel)
    nu, exact = packing(V, lines)
    os.makedirs(work, exist_ok=True)
    tried, cost = [], [0, 0.0, 0.0]
    for mode in modes:
        if mode == "all" and not G.homogeneous:
            tried.append("all: the vertex is not linear in two couplings")
            continue
        plan = Plan(G, V, nu, mode, symmetric)
        points = plan.points + ([plan.check] if check and plan.check is not None else [])
        futs = [(p, R.pool.submit(R.run, nickel, plan.values(p), os.path.join(work, plan.name(p)))) for p in points]
        results, failed = {}, None
        for p, f in futs:
            st, out, cpu, rss, cached = f.result()
            if not cached:
                cost[0] += 1
                cost[1] += cpu
                cost[2] = max(cost[2], rss)
            if st == "ok":
                results[p] = read_output(out)
            elif failed is None or st == "error":
                failed = (st, out)
        if failed and failed[0] == "error":
            raise ValueError("engine: %s" % failed[1])
        if failed:
            tried.append("%s: out of memory" % mode)
            continue
        basis, structures, terms = solve(G, plan, results)
        return {"nickel": nickel, "group": os.path.basename(G.path), "set": dict(G.settings), "symbols": G.symbols,
                "basis": basis, "structures": structures, "nu": nu, "exact_nu": exact, "bound": plan.bound,
                "mode": mode, "points": len(plan.points), "checked": bool(check and plan.check is not None),
                "runs": cost[0], "cpu": round(cost[1], 3), "rss": round(cost[2], 1),
                "wall": round(time.time() - t0, 3), "tried": tried,
                "terms": [t[:-1] + [str(t[-1])] for t in terms]}
    raise ValueError("; ".join(tried) or "no mode")


# ------------------------------------------------------------------------------------------------- the sums
def table_rows(path, wanted):
    """{line: (nickel, S, I, err)} of the lines wanted of a class table (.tsv or .tsv.xz)"""
    out = {}
    last = max(wanted)
    with (lzma.open(path, "rt") if path.endswith(".xz") else open(path)) as fh:
        for k, row in enumerate(fh, 1):
            if k > last:
                break
            if k in wanted:
                f = row.rstrip("\n").split("\t")
                out[k] = (f[0], sum(Fraction(x) for x in f[1].split(",")), float(f[2]), float(f[3]))
    missing = sorted(set(wanted) - set(out))
    if missing:
        raise SystemExit("interp.py: %s has no line %d" % (path, missing[0]))
    return out


def partial(h, done, rows, failed, path):
    """the general sums of the classes done ({line: class JSON}), in table order, as a file of gsums.py"""
    sym = h["symbols"]
    S, Sc, C, Cc = {}, {}, {}, {}

    def add(acc, comp, k, x):
        s = acc.get(k, 0.0)
        t = s + x
        comp[k] = comp.get(k, 0.0) + ((s - t) + x if abs(s) >= abs(x) else (x - t) + s)
        acc[k] = t
    for line in sorted(done):
        d = done[line]
        if d["symbols"] != sym or d["basis"] != h["basis"] or d["structures"] != h["structures"]:
            raise SystemExit("interp.py: line %d: symbols, basis or structures differ from those of %s" % (
                line, h["path"]))
        nickel, Sg, I, err = rows[line]
        nz = sorted((tuple(t[:-1]), float(Sg * Fraction(t[-1]))) for t in d["terms"])
        e2 = err * err
        for a, (ka, wa) in enumerate(nz):
            add(S, Sc, ka, wa * I)
            x = wa * e2
            for kb, wb in nz[a:]:
                add(C, Cc, (ka, kb), x * wb)
    index = sorted(S)
    lines = []
    for line in sorted(done):
        if lines and line == lines[-1][1] + 1:
            lines[-1][1] = line
        else:
            lines.append([line, line])
    GS.write(path, h, h, lines, len(done), sorted(failed), index, [S[k] + Sc[k] for k in index],
             [C.get((a, b), 0.0) + Cc.get((a, b), 0.0) for i, a in enumerate(index) for b in index[i:]])


# ------------------------------------------------------------------------------------------------- main
def parse_lines(text):
    out = []
    for x in text.split(","):
        a, _, b = x.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def main(argv):
    if len(argv) < 4 or argv[0] not in ("class", "batch"):
        raise SystemExit(__doc__)
    what, args = argv[0], argv[1:4]
    settings, opts, check = [], {}, True
    it = iter(argv[4:])
    for a in it:
        if a == "--set":
            k, _, x = next(it).partition("=")
            settings = [s for s in settings if s[0] != k] + [(k, x)]
        elif a in ("--model", "--symmetric", "--modes", "--procs", "--mem", "--work", "--engine", "--group", "--lines"):
            opts[a] = next(it)
        elif a == "--no-check":
            check = False
        else:
            raise SystemExit(__doc__)
    model = {}
    if "--model" in opts:
        p = opts["--model"] if opts["--model"].endswith(".json") else os.path.join(MODELS, opts["--model"] + ".json")
        with open(p) as fh:
            model = json.load(fh)
    symmetric = opts["--symmetric"].split(",") if "--symmetric" in opts else model.get("symmetric")
    modes = opts.get("--modes", "num,all").split(",")
    if any(m not in ("sym", "num", "all") for m in modes):
        raise SystemExit("interp.py: the modes are sym, num and all")
    procs, mem = int(opts.get("--procs", 1)), int(opts.get("--mem", 1500))
    engine = os.path.abspath(opts.get("--engine", ENGINE))
    if what == "class":
        gpath, nickel, out = args
        if gpath == "-":
            gpath = os.path.join(THEORY, model["group"])
        G = Group(gpath, settings)
        R = Runner(engine, gpath, settings, procs, mem)
        try:
            d = do_class(R, G, nickel, opts.get("--work", out + ".work"), modes, symmetric, check)
        except ValueError as e:
            raise SystemExit("interp.py: %s: %s" % (nickel, e))
        with open(out, "w") as fh:
            json.dump(d, fh)
        print("%s: %d terms, nu %d, mode %s, %d runs, %.1f CPU s, %.0f MB" % (
            nickel, len(d["terms"]), d["nu"], d["mode"], d["runs"], d["cpu"], d["rss"]))
        return 0
    src, table, out = args
    h = GS.head(src)
    if settings and dict(settings) != h["set"]:
        raise SystemExit("interp.py: %s was made with --set %s" % (src, h["set"]))
    settings = sorted(h["set"].items())
    gpath = opts.get("--group", os.path.join(THEORY, h["file"]))
    G = Group(gpath, settings)
    if G.symbols != h["symbols"]:
        raise SystemExit("interp.py: the symbols of %s (%s) are not those of %s (%s)" % (
            gpath, G.symbols, src, h["symbols"]))
    failed = {f[0]: f for f in h["failed"]}
    if "--lines" in opts:
        wanted = parse_lines(opts["--lines"])
        for line in wanted:
            if line not in failed and any(a <= line <= b for a, b in h["lines"]):
                raise SystemExit("interp.py: line %d was summed in %s" % (line, src))
    else:
        wanted = sorted(failed)
    work = opts.get("--work", out + ".work")
    os.makedirs(work, exist_ok=True)
    rows = table_rows(table, set(wanted)) if wanted else {}
    for line in wanted:
        if line in failed and failed[line][1] != rows[line][0]:
            raise SystemExit("interp.py: line %d of %s is %s, not %s" % (line, table, rows[line][0], failed[line][1]))
    R = Runner(engine, gpath, settings, procs, mem)
    lock = threading.Lock()
    done, still, cost = {}, [], [0, 0.0, 0.0]

    def one(line):
        path = os.path.join(work, "L%d.json" % line)
        if os.path.exists(path):
            with open(path) as fh:
                d = json.load(fh)
        else:
            try:
                d = do_class(R, G, rows[line][0], os.path.join(work, "L%d" % line), modes, symmetric, check)
            except ValueError as e:
                with lock:
                    still.append([line, rows[line][0], str(e)])
                    sys.stderr.write("interp.py: line %d (%s): %s\n" % (line, rows[line][0], e))
                return
            d["line"] = line
            with open(path + ".tmp", "w") as fh:
                json.dump(d, fh)
            os.replace(path + ".tmp", path)
            with lock:
                cost[0] += d["runs"]
                cost[1] += d["cpu"]
                cost[2] = max(cost[2], d["rss"])
                sys.stderr.write("interp.py: line %d (%s): nu %d, mode %s, %d runs, %.1f CPU s, %.0f MB\n" % (
                    line, d["nickel"], d["nu"], d["mode"], d["runs"], d["cpu"], d["rss"]))
        with lock:
            done[line] = d
    with ThreadPoolExecutor(max(1, procs)) as drivers:
        list(drivers.map(one, wanted))
    R.pool.shutdown()
    left = [failed[x] for x in failed if x not in wanted] + still
    part = os.path.join(work, "interp.json")
    partial(h, done, rows, sorted(still), part)
    GS.merge(out, [src, part])
    print("%s: %d classes computed (%d new runs, %.1f CPU s, largest %.0f MB), %d still failed" % (
        out, len(done), cost[0], cost[1], cost[2], len(left)))
    return 0 if not left else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

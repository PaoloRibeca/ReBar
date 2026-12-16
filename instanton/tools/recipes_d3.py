#!/usr/bin/env python3
# recipes_d3.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The integrals of the regrouped term lists in d = 3 as eval_d3 computes them: a regrouped term split into its
# connected components in the canonical form of gen3.canon, and the recipe of a component in eval_d3's job language
# written from its graph alone (check L36: the 16 lower pieces of d3 and d4 against data/d2-terms-d3.json.xz and the
# recipes of data/d2-jobs-d3.txt.xz, stored inputs).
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
"""recipes_d3.py -- the components of a regrouped term and their eval_d3 recipes, from the graph (a library).

split(key)        the connected components of a canonical key (gen3.canon), each in gen3.canon form: points joined
                  by a line (i != j), an (x_i - x_j)^2 weight or a contracted index are in one component
recanon(key)      a key in higher/gen.py's labelling (gen.canon's, as in data/d2-terms-d3.json.xz) in
                  gen3.canon's labelling
recipe(key, sub)  the recipe lines of a component (sub: the term is prod K - prod G0), or Refused
normal(lines)     a recipe in a normal form, for comparing texts: products flattened and sorted, unit factors dropped,
                  the two functions of T2 and TP lines sorted, equal lines merged
read_jobs(path)   {section: {component id: [recipe lines]}} of a job file (data/d2-jobs-d3.txt.xz)

The rules of recipe() follow eval_d3.cpp's semantics:
- a point weight is Phi^a r^b Phi'^c, (mono a b c), times unit vectors xh_l: Phi (1,0,0), PhiN (N,0,0), x2 (0,2,0),
  xdPhi = r Phi' (0,1,1), gradPhi2 (0,0,2), M:a:b:c (a,b,c); xPhi_l = r Phi xh_l, xxdPhi_kl = r Phi' xh_k xh_l,
  dPhi_l = Phi' xh_l (other factors are refused);
- (x_a - x_b)^2 = x_a^2 + x_b^2 - 2 r_a r_b xh_a.xh_b: three terms, with coefficients 1, 1, -2;
- a point held by one line is integrated onto its neighbour: weight 1 gives u (line L) or uT (L_T); weight r^2 gives
  v, vT; weight r xh_l gives tL, tT, and xh_l moves to the neighbour; any other weight must decay (a power of Phi or
  Phi', a self-loop H or HT, a decaying subtree) and gives (L0 w) or (T0 w);
- one point left: T1 of the product (self-loops: fun HL, HT), the unit vectors contracted in pairs (xh.xh = 1); the
  first point from which every hanging subtree is acceptable is the one integrated last;
- two points left: T2 with the kernel of what joins them (two lines a, b: K2:a:b; R; Y:a:b:c; W:a:b:c:d; H and R
  together: HR:a), z^k with k the number of unit vectors shared by the two points;
- three points left, two joined by two lines a, b and the third joined to each by one line of the same type c: T2
  with KC:a:b:c:W, W the third point's function;
- two points and no line: TP (the product of the two radial integrals times <z^k>);
- subG0: T1 of (sub F F0), u, uT -> 1, v, vT -> r^2 + 6, tL, tT -> r in F0 (the integrals of G0 = e^-r/(4 pi r));
  two lines between two points: K2s:a:b;
- more than three points left (the multi-point integrals of the GPU runs): refused.
"""
import json
import lzma
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "higher"))
import gen3 as G3  # noqa: E402
import reduce as RD  # noqa: E402

PROP = {"L": "L", "LT": "T"}
LOOP = {"H": "HL", "HT": "HT"}
LEAF = {("L", (0, 0, 0)): "u", ("LT", (0, 0, 0)): "uT", ("L", (0, 2, 0)): "v", ("LT", (0, 2, 0)): "vT"}
VLEAF = {"L": "tL", "LT": "tT"}
G0OF = {"u": "(fun one)", "uT": "(fun one)", "v": "(add (mono 0 2 0) (scale 6 (fun one)))",
        "vT": "(add (mono 0 2 0) (scale 6 (fun one)))", "tL": "(fun r)", "tT": "(fun r)"}


class Refused(Exception):
    pass


def tup(x):
    return tuple(tup(y) for y in x) if isinstance(x, list) else x


def split(key):
    """the connected components of a canonical key, each in gen3.canon form"""
    pts, edges, r2 = RD.expand(key)
    par = list(range(len(pts)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    links = [(i, j) for i, j, _ in edges] + [tuple(x) for x in r2]
    owner = {}
    for p, fs in enumerate(pts):
        for f in fs:
            if f[0] in G3.INDEXED:
                for lab in f[1:]:
                    owner.setdefault(lab, []).append(p)
    links += [(ps[0], q) for ps in owner.values() for q in ps[1:]]
    for a, b in links:
        par[find(a)] = find(b)
    groups = {}
    for p in range(len(pts)):
        groups.setdefault(find(p), []).append(p)
    out = []
    for g in sorted(groups.values()):
        ren = {p: k for k, p in enumerate(g)}
        out.append(G3.canon([list(pts[p]) for p in g], [(ren[i], ren[j], t) for i, j, t in edges if i in ren],
                            [(ren[i], ren[j]) for i, j in r2 if i in ren])[0])
    return out


def recanon(key):
    """a key in any labelling (lists or tuples, as JSON gives it) in gen3.canon's"""
    pts, e, r2 = RD.expand(tup(key))
    return G3.canon(pts, e, r2)[0]


def weight(fs):
    """((a, b, c), [labels]) of a point's factors"""
    a = b = c = 0
    labs = []
    for f in fs:
        n = f[0]
        if n == "Phi":
            a += 1
        elif n.startswith("Phi") and n[3:].isdigit():
            a += int(n[3:])
        elif n == "x2":
            b += 2
        elif n == "xdPhi":
            b, c = b + 1, c + 1
        elif n == "gradPhi2":
            c += 2
        elif n.startswith("M:"):
            x, y, z = (int(t) for t in n[2:].split(":"))
            a, b, c = a + x, b + y, c + z
        elif n == "xPhi":
            a, b = a + 1, b + 1
            labs.append(f[1])
        elif n == "xxdPhi":
            b, c = b + 1, c + 1
            labs += [f[1], f[2]]
        elif n == "dPhi":
            c += 1
            labs.append(f[1])
        else:
            raise Refused("factor " + n)
    return (a, b, c), labs


def _mono(m):
    return "(mono %d %d %d)" % m if m != (0, 0, 0) else ""


def _mul(xs):
    xs = [x for x in xs if x]
    return "(fun one)" if not xs else xs[0] if len(xs) == 1 else "(mul %s)" % " ".join(xs)


def _decays(m, parts):
    return m[0] >= 1 or m[2] >= 1 or any(p.startswith(("(fun H", "(L0", "(T0")) or p.startswith("(mul")
                                         and _decays((0, 0, 0), [p[5:]]) for p in parts)


def _unpaired(labs):
    return [l for l in labs if labs.count(l) != 2]


class _Graph:
    def __init__(self, pts, edges, r2, sub):
        self.n = len(pts)
        self.w, self.labs = zip(*[weight(fs) for fs in pts]) if pts else ((), ())
        self.lines = [(i, j, t) for i, j, t in edges if i != j and t in PROP]
        self.loops = [(i, t) for i, j, t in edges if i == j]
        self.special = [(i, j, t) for i, j, t in edges if i != j and t not in PROP]
        if any(t not in LOOP for _, t in self.loops):
            raise Refused("self-loop %s" % (self.loops,))
        self.r2, self.sub = list(r2), sub

    def nbrs(self, p, alive):
        return [(j if i == p else i, t) for i, j, t in self.lines if p in (i, j) and (j if i == p else i) in alive]

    def func(self, p, parent, t, w, labs):
        """the function at the parent of the subtree rooted at p, joined to it by a line of type t: (expr, labels)"""
        kids = [(q, tq) for q, tq in self.nbrs(p, range(self.n)) if q != parent]
        loops = ["(fun %s)" % LOOP[tl] for i, tl in self.loops if i == p]
        if not kids and not loops:
            if (t, w[p]) in LEAF and not labs[p]:
                return "(fun %s)" % LEAF[(t, w[p])], []
            if w[p] == (0, 1, 0) and len(labs[p]) == 1:
                return "(fun %s)" % VLEAF[t], list(labs[p])
        if _unpaired(labs[p]):
            raise Refused("a unit vector inside a subtree")
        parts = [_mono(w[p])] + loops
        for q, tq in kids:
            e, moved = self.func(q, p, tq, w, labs)
            if moved:
                raise Refused("a unit vector two levels down")
            parts.append(e)
        parts = [x for x in parts if x]
        if not _decays(w[p], parts):
            raise Refused("a subtree that does not decay")
        return "(%s %s)" % ("L0" if t == "L" else "T0", _mul(parts)), []

    def at(self, c, avoid, w, labs):
        """the function of the point c with its hanging subtrees (not through avoid): ([parts], labels)"""
        L = list(labs[c])
        parts = [_mono(w[c])] + ["(fun %s)" % LOOP[tl] for i, tl in self.loops if i == c]
        for q, tq in self.nbrs(c, [p for p in range(self.n) if p not in avoid]):
            e, moved = self.func(q, c, tq, w, labs)
            parts.append(e)
            L += moved
        return [x for x in parts if x], L

    def variants(self):
        """the expansion of the (x_a - x_b)^2 weights: [(coefficient, weights, labels)]"""
        out = [(1, list(self.w), [list(l) for l in self.labs])]
        for k, (a, b) in enumerate(self.r2):
            new = []
            for c, w, labs in out:
                for p in (a, b):
                    w1 = list(w)
                    w1[p] = (w1[p][0], w1[p][1] + 2, w1[p][2])
                    new.append((c, w1, labs))
                w3 = list(w)
                l3 = [list(l) for l in labs]
                for p in (a, b):
                    w3[p] = (w3[p][0], w3[p][1] + 1, w3[p][2])
                    l3[p].append("r2_%d" % k)
                new.append((-2 * c, w3, l3))
            out = new
        return out

    def cores(self):
        alive = set(range(self.n))
        while len(alive) > 1:
            deg = {p: len(self.nbrs(p, alive)) + sum(1 for i, j, t in self.special if p in (i, j)) for p in alive}
            leaves = [p for p in sorted(alive) if deg[p] == 1 and len(self.nbrs(p, alive)) == 1]
            if not leaves:
                break
            alive.discard(leaves[0])
        return alive

    @staticmethod
    def zpow(Lx, Ly):
        k = 0
        for l in set(Lx) | set(Ly):
            nx, ny = Lx.count(l), Ly.count(l)
            if nx == 1 and ny == 1:
                k += 1
            elif sorted((nx, ny)) != [0, 2]:
                raise Refused("label %s: %d, %d" % (l, nx, ny))
        return k

    @staticmethod
    def g0(e):
        for k, v in G0OF.items():
            e = e.replace("(fun %s)" % k, v)
        if "L0" in e or "T0" in e:
            raise Refused("subG0 with a subtree")
        return e

    def compile(self):
        cores = self.cores()
        core_lines = [(i, j, t) for i, j, t in self.lines if i in cores and j in cores]
        if len(cores) == 1:
            if self.special:
                raise Refused("a special line in a tree")
            last = Refused("no point")
            for c in range(self.n):
                try:
                    out = []
                    for coef, w, labs in self.variants():
                        parts, L = self.at(c, (), w, labs)
                        if _unpaired(L):
                            raise Refused("an unpaired unit vector")
                        e = _mul(parts)
                        out.append("T1 %d %s" % (coef, "(sub %s %s)" % (e, self.g0(e)) if self.sub else e))
                    return out
                except Refused as ex:
                    last = ex
            raise last
        if len(cores) == 2:
            x, y = sorted(cores)
            ts = sorted(PROP[t] for i, j, t in core_lines)
            sp = sorted(t for i, j, t in self.special)
            if not ts and not sp:
                kern = None
            elif not sp and len(ts) == 2:
                kern = ("K2s:%s:%s" if self.sub else "K2:%s:%s") % tuple(ts)
            elif self.sub:
                raise Refused("subG0 with a special kernel")
            elif not ts and sp == ["R"]:
                kern = "R"
            elif not ts and len(sp) == 1 and sp[0].split(":")[0] in ("Y", "W"):
                kern = sp[0].split(":")[0] + ":" + ":".join(PROP[t] for t in sp[0].split(":")[1].split("."))
            elif not ts and sp in (["H", "R"], ["HT", "R"]):
                kern = "HR:%s" % ("L" if "H" in sp else "T")
            else:
                raise Refused("two points joined by %s %s" % (ts, sp))
            out = []
            for coef, w, labs in self.variants():
                fx, Lx = self.at(x, (y,), w, labs)
                fy, Ly = self.at(y, (x,), w, labs)
                k = self.zpow(Lx, Ly)
                out.append("TP %d %d %s %s" % (coef, k, _mul(fx), _mul(fy)) if kern is None else
                           "T2 %d %s %d %s %s" % (coef, kern, k, _mul(fx), _mul(fy)))
            return out
        if len(cores) == 3 and not self.special and not self.sub:
            for wp in sorted(cores):
                x, y = sorted(cores - {wp})
                direct = sorted(PROP[t] for i, j, t in core_lines if {i, j} == {x, y})
                via = [t for i, j, t in core_lines if wp in (i, j)]
                ends = sorted(j if i == wp else i for i, j, t in core_lines if wp in (i, j))
                if len(direct) == 2 and len(via) == 2 and ends == [x, y] and via[0] == via[1]:
                    out = []
                    for coef, w, labs in self.variants():
                        W, Lw = self.at(wp, (x, y), w, labs)
                        if Lw:
                            raise Refused("a unit vector at the composite vertex")
                        fx, Lx = self.at(x, (y, wp), w, labs)
                        fy, Ly = self.at(y, (x, wp), w, labs)
                        out.append("T2 %d KC:%s:%s:%s:%s %d %s %s" % (coef, direct[0], direct[1], PROP[via[0]], _mul(W),
                                                                      self.zpow(Lx, Ly), _mul(fx), _mul(fy)))
                    return out
            raise Refused("three points, not a composite")
        raise Refused("a multi-point integral (%d points left)" % len(cores))


def recipe(key, sub):
    """the recipe lines of the component with canonical key `key` (sub: prod K - prod G0); Refused if none"""
    pts, edges, r2 = RD.expand(key)
    return _Graph([list(fs) for fs in pts], edges, r2, bool(sub)).compile()


# ------------------------------------------------------------------------------------- the normal form of a recipe
def _parse(s, p=0):
    q = p + 1
    while s[q] not in " )":
        q += 1
    op, kids = s[p + 1:q], []
    while s[q] == " ":
        q += 1
        if s[q] == "(":
            k, q = _parse(s, q)
        else:
            r = q
            while s[r] not in " )":
                r += 1
            k, q = s[q:r], r
        kids.append(k)
    return (op, kids), q + 1


def _canon(t):
    if isinstance(t, str):
        return t
    op, kids = t[0], [_canon(k) for k in t[1]]
    if op != "mul":
        return (op, tuple(kids))
    flat = []
    for k in kids:
        flat += list(k[1]) if isinstance(k, tuple) and k[0] == "mul" else [k]
    flat = [k for k in flat if k not in (("mono", ("0", "0", "0")), ("fun", ("one",)))]
    return ("fun", ("one",)) if not flat else flat[0] if len(flat) == 1 else ("mul", tuple(sorted(flat, key=repr)))


def _expr(s):
    return _canon(_parse(s)[0])


def _fields(s):
    out, p = [], 0
    while p < len(s):
        while p < len(s) and s[p] == " ":
            p += 1
        q, depth = p, 0
        while q < len(s) and not (s[q] == " " and depth == 0):
            depth += (s[q] == "(") - (s[q] == ")")
            q += 1
        if q > p:
            out.append(s[p:q])
        p = q
    return out


def normal(lines):
    """{line in normal form: coefficient} of a recipe"""
    acc = {}
    for l in lines:
        f = _fields(l)
        if f[0] == "T1":
            k, c = ("T1", "", "", _expr(f[2])), f[1]
        elif f[0] == "TP":
            k, c = ("TP", f[2], "", tuple(sorted([_expr(f[3]), _expr(f[4])], key=repr))), f[1]
        else:
            kern = f[2]
            if kern.startswith("KC:"):
                p = kern.split(":", 4)
                kern = ":".join(p[:4]) + ":" + repr(_expr(p[4]))
            k, c = ("T2", kern, f[3], tuple(sorted([_expr(f[4]), _expr(f[5])], key=repr))), f[1]
        num, _, den = c.partition("/")
        acc[k] = acc.get(k, 0.0) + float(num) / (float(den) if den else 1.0)
    return {k: v for k, v in acc.items() if v != 0}


def read_jobs(path):
    """{section: {component id: [recipe lines]}} of a job file of eval_d3 (xz or plain)"""
    out, sec, cur = {}, None, None
    with (lzma.open(path, "rt") if path.endswith(".xz") else open(path)) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("## "):
                sec = out.setdefault(line[3:].strip(), {})
            elif line.startswith("C "):
                cur = sec.setdefault(int(line.split()[1]), [])
            elif line == "E":
                cur = None
            elif cur is not None and line:
                cur.append(line)
    return out


def write_job(path, recipes):
    """a job file of eval_d3 from {component id: [recipe lines]}"""
    with open(path, "w") as fh:
        for cid in sorted(recipes):
            fh.write("C %d\n%s\nE\n" % (cid, "\n".join(recipes[cid])))


def load_decomposition(path):
    """data/d2-terms-d3.json.xz -> (the JSON, {stored id: gen3 key})"""
    with lzma.open(path, "rt") as fh:
        T = json.load(fh)
    return T, {c["id"]: recanon(json.loads(c["key"])) for c in T["components"]}

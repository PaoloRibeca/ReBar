#!/usr/bin/env python3
# strands.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The group factor of a Feynman graph from a data description of the index structure of a theory (theories/groups/*.json):
# every field index is a tuple of strands in index spaces, every vertex and propagator a sum of terms (a polynomial
# coefficient times a set partition of its strand ends), and the factor of a graph is obtained by a transfer over its
# vertices whose state is the partition of the open strand ends, closed strands giving the loop value of their space.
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
"""strands.py -- the group factor of a graph from a group file (theories/groups/README.md), a library and a command.

A group file names index spaces (a dimension and the value of a closed strand, oriented or not), fields (a tuple of
strands, each in a space, with a direction in an oriented space) and tensors (the vertices, the propagators, the
external structures and the projectors of external legs), each a sum of terms "coefficient, pattern", the
coefficient a Laurent polynomial in the symbols of the file (i the imaginary unit), the pattern a set partition of the
strand ends of the tensor's legs.  The factor of a graph is the tensor over the strand ends of its external legs
  {partition of the external strand ends: polynomial}
obtained by a transfer over the vertices, in an order of small cut: the state is the partition of the open strand
ends (the cut lines, at their processed end, and the external legs met so far) into index components and carries a
polynomial; adding a vertex applies each term of its tensor and of the propagators of the lines it completes, joins
the ends, and every component left with no open end is closed and multiplied by the loop value of its space.  When
the legs of the "nickel" vertex are of several fields (a complex field: Phibar, Phi, Phibar, Phi), a Nickel graph is
the sum over the arrangements of those fields on the slots of its vertices: the state also carries the field of every
open slot, a line takes the propagator of its two fields (none: the arrangement vanishes), and the tensor is the mean
over the arrangements of the fields on the external legs, each read on the legs sorted by field.

  Group(path, settings)        the file, with constants of the file overridden by settings {name: expression}
  Graph(vertices, lines, ext)  vertex types (tensor names), lines ((v, slot), (w, slot)), external legs (v, slot)
  nickel_graph(group, nk)      the phi^4 graph of a Nickel index, every vertex the file's "nickel" vertex
  parse_graph(group, text)     a graph from JSON or from the compact form "TYPE TYPE ... : v.s-w.s ... [: v.s ...]"
  contract(group, graph)       -> Result: .legs (fields of the external legs, sorted by field for an arranged
                                  graph), .tensor, .stats
  project(group, legs, tensor) -> (basis, [(structure, coefficient)]): the coefficients of the first basis of the file
                                  whose legs are those of the graph, after the projectors of the external legs and,
                                  if the basis says so, the symmetrization over the legs of the same field; solved
                                  exactly and checked for consistency
  Poly, parse_poly(text)       Laurent polynomials over the rationals and i (i^2 = -1)

usage: strands.py GROUPFILE (--nickel NICKEL | --graph GRAPH) [--set NAME=VALUE ...] [--raw] [--stats]
  --nickel NICKEL     a phi^4 graph by its Nickel index ('ee12|e22|e|'), legs in vertex order
  --graph GRAPH       a graph as JSON (a file or the text: {"vertices": [TYPE, ...], "lines": [["v.s", "w.s"], ...],
                      "external": ["v.s", ...]}) or in the compact form; the slots of a vertex are the legs of its
                      tensor in order, every slot not on a line is external (in the order of "external" if given,
                      otherwise by vertex and slot)
  --set NAME=VALUE    give a symbol of the file a value (an expression), e.g. --set m=2 or --set T_F=1
  --raw               print the tensor over the external strand ends only, no projection
  --stats             print the vertex order, the largest frontier and the largest number of states
Output: one line per partition of the external strand ends ("leg.strand ... | ..." TAB polynomial), then one line per
structure of the basis (name TAB coefficient).
"""
import itertools
import json
import os
import re
import sys
import time
from fractions import Fraction
from math import gcd as _gcd

IMAG = "i"


# ----------------------------------------------------------------------------------------------------------------------
# Laurent polynomials: {monomial: Fraction}, a monomial a sorted tuple of (symbol, nonzero exponent), i^2 = -1


def _norm(d):
    """(monomial, sign) of {symbol: exponent}, the exponent of i reduced to 0 or 1"""
    sign = 1
    e = d.get(IMAG)
    if e is not None:
        r = e % 2
        if ((e - r) // 2) % 2:
            sign = -1
        d[IMAG] = r
    return tuple(sorted((s, x) for s, x in d.items() if x)), sign


_MUL = {}


def _mono_mul(a, b):
    k = (a, b)
    r = _MUL.get(k)
    if r is None:
        if not a:
            r = (b, 1)
        elif not b:
            r = (a, 1)
        else:
            d = dict(a)
            for s, e in b:
                d[s] = d.get(s, 0) + e
            r = _norm(d)
        _MUL[k] = r
    return r


def _addto(t, u, scale=1):
    for m, c in u.items():
        x = t.get(m, 0) + c * scale
        if x:
            t[m] = x
        else:
            t.pop(m, None)


def _mul(a, b):
    out = {}
    for m1, c1 in a.items():
        for m2, c2 in b.items():
            m, s = _mono_mul(m1, m2)
            out[m] = out.get(m, 0) + (c1 * c2 if s > 0 else -c1 * c2)
    return {m: c for m, c in out.items() if c}


class Poly(object):
    """a Laurent polynomial with rational coefficients in named symbols, i the imaginary unit"""
    __slots__ = ("t",)

    def __init__(self, t=None):
        self.t = {} if t is None else t

    @classmethod
    def const(cls, c):
        c = Fraction(c)
        return cls({(): c} if c else {})

    @classmethod
    def symbol(cls, name, e=1):
        m, s = _norm({name: e})
        return cls({m: Fraction(s)})

    def __add__(self, o):
        t = dict(self.t)
        _addto(t, _poly(o).t)
        return Poly(t)

    __radd__ = __add__

    def __neg__(self):
        return Poly({m: -c for m, c in self.t.items()})

    def __sub__(self, o):
        t = dict(self.t)
        _addto(t, _poly(o).t, -1)
        return Poly(t)

    def __rsub__(self, o):
        return _poly(o) - self

    def __mul__(self, o):
        return Poly(_mul(self.t, _poly(o).t))

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self * _poly(o).inverse()

    def __rtruediv__(self, o):
        return _poly(o) * self.inverse()

    def __pow__(self, k):
        if k < 0:
            return self.inverse() ** -k
        r = Poly.const(1)
        for _ in range(k):
            r = r * self
        return r

    def inverse(self):
        if len(self.t) != 1:
            raise ValueError("only a monomial can be inverted, not %s" % self)
        (m, c), = self.t.items()
        mi, s = _norm({x: -e for x, e in m})
        return Poly({mi: s / c})

    def is_unit(self):
        return len(self.t) == 1

    def __eq__(self, o):
        return self.t == _poly(o).t

    def __ne__(self, o):
        return not self == o

    __hash__ = None

    def __bool__(self):
        return bool(self.t)

    __nonzero__ = __bool__

    def symbols(self):
        return sorted(set(s for m in self.t for s, _ in m))

    def subs(self, values):
        """the polynomial with symbols replaced by values {name: Poly or number}"""
        r = Poly()
        for m, c in self.t.items():
            x = Poly.const(c)
            for s, e in m:
                x = x * (_poly(values[s]) ** e if s in values else Poly.symbol(s, e))
            r = r + x
        return r

    def coefficient(self, **powers):
        """the polynomial coefficient of the product of the given powers of symbols (other symbols kept)"""
        out = {}
        for m, c in self.t.items():
            d = dict(m)
            if all(d.get(s, 0) == e for s, e in powers.items()):
                for s in powers:
                    d.pop(s, None)
                out[tuple(sorted(d.items()))] = c
        return Poly(out)

    def __str__(self):
        if not self.t:
            return "0"
        items = sorted(self.t.items(), key=lambda mc: (-sum(e for _, e in mc[0]), [(s, -e) for s, e in mc[0]]))
        out = []
        for m, c in items:
            mono = "*".join(s if e == 1 else "%s^%d" % (s, e) for s, e in m)
            a = abs(c)
            if not mono:
                txt = str(a)
            elif a == 1:
                txt = mono
            else:
                txt = "%s*%s" % (a, mono)
            if not out:
                out.append(("-" if c < 0 else "") + txt)
            else:
                out.append((" - " if c < 0 else " + ") + txt)
        return "".join(out)

    __repr__ = __str__


def _poly(x):
    if isinstance(x, Poly):
        return x
    if isinstance(x, (int, Fraction)):
        return Poly.const(x)
    raise TypeError("not a polynomial: %r" % (x,))


_TOKENS = re.compile(r"\s*(?:(\d+)|([A-Za-z_][A-Za-z0-9_]*)|([-+*/^()]))")


def parse_poly(text, constants=None):
    """the Poly of an expression: integers, symbols, + - * / ^ (integer exponents, negative allowed) and parentheses;
    a divisor must be a monomial; a symbol named in constants {name: Poly} is replaced by its value"""
    constants = constants or {}
    toks, pos, text = [], 0, str(text)
    while pos < len(text.rstrip()):
        m = _TOKENS.match(text, pos)
        if not m:
            raise ValueError("bad expression %r at %r" % (text, text[pos:]))
        toks.append(m.group(1) or m.group(2) or m.group(3))
        pos = m.end()
    toks.append(None)
    i = [0]

    def peek():
        return toks[i[0]]

    def take():
        i[0] += 1
        return toks[i[0] - 1]

    def expr():
        neg = False
        if peek() in ("+", "-"):
            neg = take() == "-"
        r = term()
        if neg:
            r = -r
        while peek() in ("+", "-"):
            if take() == "+":
                r = r + term()
            else:
                r = r - term()
        return r

    def term():
        r = power()
        while peek() in ("*", "/"):
            if take() == "*":
                r = r * power()
            else:
                r = r / power()
        return r

    def power():
        r = atom()
        if peek() == "^":
            take()
            sgn = 1
            if peek() == "-":
                take()
                sgn = -1
            t = take()
            if t is None or not t.isdigit():
                raise ValueError("bad exponent in %r" % text)
            r = r ** (sgn * int(t))
        return r

    def atom():
        t = take()
        if t is None:
            raise ValueError("unexpected end of %r" % text)
        if t.isdigit():
            return Poly.const(int(t))
        if t == "(":
            r = expr()
            if take() != ")":
                raise ValueError("missing ')' in %r" % text)
            return r
        if t == "-":
            return -power()
        if re.match(r"[A-Za-z_]", t):
            return constants[t] if t in constants else Poly.symbol(t)
        raise ValueError("unexpected %r in %r" % (t, text))

    r = expr()
    if peek() is not None:
        raise ValueError("trailing %r in %r" % (peek(), text))
    return r


# ----------------------------------------------------------------------------------------------------------------------
# Group files


class Tensor(object):
    """legs: field names; terms: [(Poly, blocks)], blocks a sorted tuple of sorted tuples of ends (leg, strand)"""

    def __init__(self, name, legs, terms):
        self.name, self.legs, self.terms = name, list(legs), terms


class Basis(object):
    def __init__(self, name, structures, symmetrize):
        self.name, self.structures, self.symmetrize = name, structures, symmetrize


def _merge(pairs):
    d = {}
    for c, blocks in pairs:
        d[blocks] = d.get(blocks, Poly()) + c
    return [(c, b) for b, c in sorted(d.items()) if c]


class Group(object):
    """a group file (theories/groups/README.md) read and checked"""

    def __init__(self, path, settings=None):
        with open(path) as fh:
            data = json.load(fh)
        self.path, self.data = path, data
        self.name = data.get("name", os.path.basename(path))
        settings = dict(settings or {})
        self.constants = {}
        for k, v in data.get("constants", {}).items():
            self.constants[k] = parse_poly(settings.pop(k) if k in settings else v, self.constants)
        for k, v in settings.items():
            self.constants[k] = parse_poly(v, self.constants)
        self.spaces, self.space_index, self.loop = {}, {}, []
        for k, v in data["spaces"].items():
            dim = self.poly(v["dimension"])
            loop = self.poly(v.get("loop", v["dimension"]))
            self.spaces[k] = {"dimension": dim, "loop": loop, "oriented": bool(v.get("oriented", False))}
            self.space_index[k] = len(self.loop)
            self.loop.append(loop)
        self.fields = {}
        for k, v in data["fields"].items():
            strands = []
            for s in v["strands"]:
                if s[1] not in self.spaces:
                    raise ValueError("field %s: unknown space %s" % (k, s[1]))
                if self.spaces[s[1]]["oriented"]:
                    if len(s) != 3 or s[2] not in ("in", "out"):
                        raise ValueError("field %s: a strand of the oriented space %s needs 'in' or 'out'" % (k, s[1]))
                    strands.append((s[0], s[1], 1 if s[2] == "out" else -1))
                else:
                    if len(s) != 2:
                        raise ValueError("field %s: no direction in the unoriented space %s" % (k, s[1]))
                    strands.append((s[0], s[1], 0))
            self.fields[k] = strands
        self._raw = data["tensors"]
        self.tensors = {}
        self._modes = modes = {}
        for k in data.get("external", {}).values():
            modes[k] = "map"
        for k in self._raw:
            self._tensor(k, modes.get(k, "join"), ())
        self.vertices = list(data.get("vertices", []))
        self.propagators = {}
        for k in data.get("propagators", []):
            T = self.tensors[k]
            if len(T.legs) != 2:
                raise ValueError("propagator %s: not two legs" % k)
            for key, sw in (((T.legs[0], T.legs[1]), False), ((T.legs[1], T.legs[0]), True)):
                if key in self.propagators and self.propagators[key][0] is not T:
                    raise ValueError("two propagators for the fields %s" % (key,))
                self.propagators.setdefault(key, (T, sw))
        self.external = {}
        for f, k in data.get("external", {}).items():
            T = self.tensors[k]
            if len(T.legs) != 2 or not (self._compatible(f, T.legs[0]) and self._compatible(f, T.legs[1])):
                raise ValueError("external projector %s does not fit the field %s" % (k, f))
            self.external[f] = T
        self.bases = []
        for b in data.get("bases", []):
            ss = b["structures"]
            legs = self.tensors[ss[0]].legs
            for s in ss:
                if self.tensors[s].legs != legs:
                    raise ValueError("basis %s: the structures have different legs" % b.get("name"))
            self.bases.append(Basis(b.get("name", "+".join(ss)), ss, bool(b.get("symmetrize", False))))
        self.prepared = {}
        self.nickel = data.get("nickel")
        for k in self.vertices + ([self.nickel] if self.nickel else []):
            if k not in self.tensors:
                raise ValueError("unknown vertex %s" % k)
        self.field_order = {f: k for k, f in enumerate(self.fields)}
        self.arrangements = self._arrangements() if self.nickel else []

    def _arrangements(self):
        """a Nickel vertex with legs of several fields (a complex field: Phibar, Phi, Phibar, Phi): per sequence of its
        fields on the slots, a Tensor with those legs, the mean of the vertex over the permutations of its legs that
        give it; [] if its legs are of one field"""
        T = self.tensors[self.nickel]
        if len(set(T.legs)) < 2:
            return []
        for f in T.legs:
            if [s[1] for s in self.fields[f]] != [s[1] for s in self.fields[T.legs[0]]]:
                raise ValueError("nickel vertex %s: the fields %s and %s have strands in different spaces" % (
                    T.name, f, T.legs[0]))
        n, seqs = len(T.legs), {}
        for p in itertools.permutations(range(n)):
            seq = [None] * n
            for k in range(n):
                seq[p[k]] = T.legs[k]
            x = seqs.setdefault(tuple(seq), [0, []])
            x[0] += 1
            x[1].extend((c, tuple(sorted(tuple(sorted((p[l], s) for l, s in b)) for b in blocks)))
                        for c, blocks in T.terms)
        out = []
        for seq in sorted(seqs, key=lambda q: [self.field_order[f] for f in q]):
            cnt, pairs = seqs[seq]
            out.append(Tensor("%s[%s]" % (T.name, " ".join(seq)), seq, _merge([(c * Fraction(1, cnt), b)
                                                                                for c, b in pairs])))
        return out

    def poly(self, text):
        return parse_poly(text, self.constants)

    def _compatible(self, f, g):
        """same strands (space and direction), whatever the names of the fields"""
        return [(s[1], s[2]) for s in self.fields[f]] == [(s[1], s[2]) for s in self.fields[g]]

    def _end(self, tname, legs, text):
        m = re.match(r"(\d+)(?:\.([A-Za-z0-9_]+))?$", text)
        if not m:
            raise ValueError("tensor %s: bad end %r" % (tname, text))
        leg = int(m.group(1))
        if leg >= len(legs):
            raise ValueError("tensor %s: no leg %d" % (tname, leg))
        strands = self.fields[legs[leg]]
        if m.group(2) is None:
            if len(strands) != 1:
                raise ValueError("tensor %s: end %r needs a strand name" % (tname, text))
            return (leg, 0)
        names = [s[0] for s in strands]
        if m.group(2) not in names:
            raise ValueError("tensor %s: leg %d has no strand %s" % (tname, leg, m.group(2)))
        return (leg, names.index(m.group(2)))

    def _tensor(self, name, mode, stack):
        if name in self.tensors:
            return self.tensors[name]
        if name in stack:
            raise ValueError("tensor %s defined through itself" % name)
        if name not in self._raw:
            raise ValueError("unknown tensor %s" % name)
        spec = self._raw[name]
        legs = spec["legs"]
        for f in legs:
            if f not in self.fields:
                raise ValueError("tensor %s: unknown field %s" % (name, f))
        allends = set((l, s) for l, f in enumerate(legs) for s in range(len(self.fields[f])))
        pairs = []
        for coef, pattern in spec.get("terms", []):
            c = self.poly(coef)
            blocks = []
            seen = set()
            for b in pattern:
                block = tuple(sorted(self._end(name, legs, x) for x in b.split()))
                if len(block) < 2 and block:
                    raise ValueError("tensor %s: a block of one end, %r" % (name, b))
                spaces = set(self.fields[legs[l]][s][1] for l, s in block)
                if len(spaces) > 1:
                    raise ValueError("tensor %s: block %r joins different spaces" % (name, b))
                if block and self.spaces[spaces.pop()]["oriented"]:
                    dirs = [self.fields[legs[l]][s][2] * (-1 if mode == "map" and l == 1 else 1) for l, s in block]
                    if sorted(dirs) != [-1, 1]:
                        raise ValueError("tensor %s: block %r of an oriented space does not join an 'out' end to an "
                                         "'in' end" % (name, b))
                if seen & set(block) or len(set(block)) != len(block):
                    raise ValueError("tensor %s: an end used twice in %r" % (name, pattern))
                seen |= set(block)
                if block:
                    blocks.append(block)
            if seen != allends:
                raise ValueError("tensor %s: pattern %r leaves ends %s free" % (name, pattern, sorted(allends - seen)))
            pairs.append((c, tuple(sorted(blocks))))
        for coef, other in spec.get("sum", []):
            c = self.poly(coef)
            T = self._tensor(other, self._modes.get(other, "join"), stack + (name,))
            if len(T.legs) != len(legs) or not all(self._compatible(f, g) for f, g in zip(legs, T.legs)):
                raise ValueError("tensor %s: the legs of %s do not fit" % (name, other))
            pairs.extend((c * c2, b) for c2, b in T.terms)
        T = Tensor(name, legs, _merge(pairs))
        self.tensors[name] = T
        return T

    def propagator(self, f, g):
        try:
            return self.propagators[(f, g)]
        except KeyError:
            raise ValueError("no propagator joins the fields %s and %s" % (f, g))


# ----------------------------------------------------------------------------------------------------------------------
# Graphs


class Graph(object):
    """vertices: tensor names; lines: [((v, slot), (w, slot))]; external: [(v, slot)], the order of the legs"""

    def __init__(self, vertices, lines, external=None, group=None):
        self.vertices, self.lines = list(vertices), [tuple(map(tuple, l)) for l in lines]
        self.arranged = False   # every vertex the sum of the arrangements of the group (a Nickel graph)
        used = {}
        for li, (a, b) in enumerate(self.lines):
            for x in (a, b):
                if x in used:
                    raise ValueError("slot %d.%d on two lines" % x)
                used[x] = li
        if group is not None:
            for t in self.vertices:
                if t not in group.tensors:
                    raise ValueError("no tensor %s in the group file" % t)
            free = [(v, s) for v, t in enumerate(self.vertices) for s in range(len(group.tensors[t].legs))
                    if (v, s) not in used]
            for (v, s) in used:
                if v >= len(self.vertices) or s >= len(group.tensors[self.vertices[v]].legs):
                    raise ValueError("no slot %d.%d" % (v, s))
            if external is None:
                external = free
            external = [tuple(x) for x in external]
            if sorted(external) != sorted(free):
                raise ValueError("the external legs %s are not the free slots %s" % (external, free))
        self.external = [tuple(x) for x in (external or [])]


def _slot(text):
    m = re.match(r"(\d+)\.(\d+)$", text.strip())
    if not m:
        raise ValueError("bad slot %r (vertex.slot)" % text)
    return (int(m.group(1)), int(m.group(2)))


def parse_graph(group, text):
    """a graph from JSON (a file name or the text) or from the compact form 'TYPE ... : v.s-w.s ... [: v.s ...]'"""
    if os.path.exists(text):
        with open(text) as fh:
            text = fh.read()
    if text.lstrip().startswith("{"):
        d = json.loads(text)
        lines = [(_slot(a), _slot(b)) for a, b in d.get("lines", [])]
        ext = [_slot(x) for x in d["external"]] if "external" in d else None
        return Graph(d["vertices"], lines, ext, group)
    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise ValueError("compact graph: 'TYPE ... : v.s-w.s ... [: v.s ...]'")
    vertices = parts[0].split()
    lines = []
    for x in parts[1].split():
        a, b = x.split("-")
        lines.append((_slot(a), _slot(b)))
    ext = [_slot(x) for x in parts[2].split()] if len(parts) == 3 else None
    return Graph(vertices, lines, ext, group)


def nickel_graph(group, nk):
    """the graph of a Nickel index ('ee12|e22|e|': per vertex its legs 'e' and its lines to vertices of equal or
    higher label, 0-9 then A-Z), every vertex the group's "nickel" vertex; slots in the order met, legs in vertex
    order; summed over the arrangements of its fields if the vertex has several"""
    if not group.nickel:
        raise ValueError("the group file names no vertex for Nickel indices")
    parts = nk.strip().split("|")
    if parts and parts[-1] == "":
        parts.pop()
    V = len(parts)
    nslot = [0] * V

    def slot(v):
        nslot[v] += 1
        return (v, nslot[v] - 1)
    lines, ext = [], []
    for i, p in enumerate(parts):
        for ch in p:
            if ch == "e":
                ext.append(slot(i))
                continue
            j = int(ch, 36)
            if not i <= j < V:
                raise ValueError("bad Nickel index %r" % nk)
            a = slot(i)
            lines.append((a, slot(j)))
    n = len(group.tensors[group.nickel].legs)
    if any(x != n for x in nslot):
        raise ValueError("Nickel index %r: a vertex without %d legs" % (nk, n))
    g = Graph([group.nickel] * V, lines, sorted(ext), group)
    g.arranged = bool(group.arrangements)
    return g


# ----------------------------------------------------------------------------------------------------------------------
# The transfer


def vertex_order(V, lines):
    """(order, largest cut in lines): from every start vertex the greedy order of groups/src/tensors.cpp (the vertex
    with most lines to the processed ones, fewest to the others), the least largest cut, then the least sum"""
    m = [[0] * V for _ in range(V)]
    for (v, _), (w, _) in lines:
        if v != w:
            m[v][w] += 1
            m[w][v] += 1
    deg = [sum(r) for r in m]
    best = None
    for s0 in range(V):
        done, inn, order = [False] * V, [0] * V, []
        cut = mx = sm = 0
        for t in range(V):
            v = s0
            if t:
                bk = None
                for w in range(V):
                    if not done[w]:
                        k = 8 * inn[w] - (deg[w] - inn[w])
                        if bk is None or k > bk:
                            bk, v = k, w
            done[v] = True
            order.append(v)
            cut += deg[v] - 2 * inn[v]
            for w in range(V):
                if not done[w]:
                    inn[w] += m[v][w]
            mx = max(mx, cut)
            sm += cut
        if best is None or (mx, sm) < best[:2]:
            best = (mx, sm, order)
    return best[2], best[0]


class Result(object):
    def __init__(self, legs, tensor, stats):
        self.legs, self.tensor, self.stats = legs, tensor, stats


def _join(key, nnew, blocks, keep):
    """one space: the labels key of its old open ends joined with nnew new ends by blocks (old ends first, then the
    new ones) -> (labels of the kept ends, number of closed components)"""
    k = (max(key) + 1) if key else 0
    nodes = list(key)
    nodes.extend(range(k, k + nnew))
    nn = k + nnew
    par = list(range(nn))
    for blk in blocks:
        r0 = nodes[blk[0]]
        while par[r0] != r0:
            r0 = par[r0]
        for e in blk[1:]:
            r = nodes[e]
            while par[r] != r:
                r = par[r]
            if r != r0:
                par[r] = r0
    lab, newkey = {}, []
    for e in keep:
        r = nodes[e]
        while par[r] != r:
            r = par[r]
        x = lab.get(r)
        if x is None:
            x = lab[r] = len(lab)
        newkey.append(x)
    return tuple(newkey), sum(1 for x in range(nn) if par[x] == x and x not in lab)


def _advance(states, parts, nnew, keep, term_parts, term_coef, factor):
    """one vertex: states {per-space labels of the open ends: poly dict} -> the new states.  Per space s: parts[s] the
    distinct patterns of the terms in that space (blocks over its old open ends, then its nnew[s] new ends),
    keep[s] its ends that stay open; per term t its pattern in each space term_parts[t] and its coefficient class
    term_coef[t]; factor(coefficient class, closed per space) the poly dict that multiplies"""
    ns = len(parts)
    cache = [{} for _ in range(ns)]
    buckets = {}
    for key, poly in states.items():
        res = []
        for s in range(ns):
            ks, cs = key[s], cache[s]
            r = []
            for pi, blocks in enumerate(parts[s]):
                x = cs.get((ks, pi))
                if x is None:
                    x = cs[(ks, pi)] = _join(ks, nnew[s], blocks, keep[s])
                r.append(x)
            res.append(r)
        for tp, tc in zip(term_parts, term_coef):
            if ns == 1:
                nk, nc = res[0][tp[0]]
                bk = ((nk,), tc, (nc,))
            else:
                xs = [res[s][tp[s]] for s in range(ns)]
                bk = (tuple(x[0] for x in xs), tc, tuple(x[1] for x in xs))
            acc = buckets.get(bk)
            if acc is None:
                buckets[bk] = dict(poly)
            else:
                for m, c in poly.items():
                    acc[m] = acc.get(m, 0) + c
    out = {}
    for (newkey, tc, sig), acc in buckets.items():
        tgt = out.get(newkey)
        prod = _mul(acc, factor(tc, sig))
        if tgt is None:
            out[newkey] = prod
        else:
            _addto(tgt, prod)
    return {k: v for k, v in out.items() if v}


def contract(group, graph):
    """the tensor of the graph over the strand ends of its external legs: Result with .tensor {partition: Poly}, a
    partition a sorted tuple of blocks of ends (external leg index, strand index)"""
    t0 = time.time()
    V = len(graph.vertices)
    if not V:
        raise ValueError("a graph without vertices")
    fields =[group.tensors[t].legs for t in graph.vertices]
    eid, espace, einfo = {}, [], []
    for v in range(V):
        for slot, f in enumerate(fields[v]):
            for s, st in enumerate(group.fields[f]):
                eid[(v, slot, s)] = len(espace)
                espace.append(group.space_index[st[1]])
                einfo.append((v, slot, s))
    at = [[] for _ in range(V)]
    for li, ((v, _), (w, _)) in enumerate(graph.lines):
        at[v].append(li)
        if w != v:
            at[w].append(li)
    extleg = {x: k for k, x in enumerate(graph.external)}
    online = {}
    for li, (a, b) in enumerate(graph.lines):
        online[a] = online[b] = li
    order, width = vertex_order(V, graph.lines)
    done = [False] * V
    cur = []
    ns = len(group.loop)
    # a state: (per-space labels of the open ends, the fields of the open slots of an arranged graph) -> poly dict
    states = {(tuple(() for _ in range(ns)), ()): {(): 1}}
    slots = []
    scale = 1
    maxw, maxs = 0, 1
    for v in order:
        lines, closing = [], set()
        for li in at[v]:
            a, b = graph.lines[li]
            other = b[0] if a[0] == v else a[0]
            if other != v and not done[other]:
                continue
            lines.append((a, b))
            for x in (a, b):
                for s in range(len(group.fields[fields[x[0]][x[1]]])):
                    closing.add(eid[(x[0], x[1], s)])
        vends = [eid[(v, l, s)] for l, f in enumerate(fields[v]) for s in range(len(group.fields[f]))]
        keep = [e for e in cur if e not in closing] + [e for e in vends if e not in closing]
        # per space: the local index of its old open ends, then of its new ends
        local, nnew, keep_s = {}, [], []
        for s in range(ns):
            old = [e for e in cur if espace[e] == s]
            new = [e for e in vends if espace[e] == s]
            for i, e in enumerate(old + new):
                local[e] = i
            nnew.append(len(new))
            keep_s.append([local[e] for e in keep if espace[e] == s])
        # an arranged graph: the far ends of the lines to processed vertices, whose fields a state carries, and the
        # slots open after the step (the kept ones first, then those of the vertex)
        ends = set(x for ab in lines for x in ab)
        far = [a if a[0] != v else b for a, b in lines if a[0] != v or b[0] != v] if graph.arranged else []
        kept = [x for x in slots if x not in ends] if graph.arranged else []
        opened = [(v, l) for l in range(len(fields[v])) if (v, l) not in ends] if graph.arranged else []
        pos = {x: k for k, x in enumerate(slots)}
        alts = group.arrangements if graph.arranged else [group.tensors[graph.vertices[v]]]

        def variant(vt, ff):
            """the terms of the vertex vt and of the propagators of the lines, the far ends of the fields ff: (parts,
            term_parts, term_coef, coefs), None if a line of an arranged graph has no propagator"""
            def field(x):
                return vt.legs[x[1]] if x[0] == v else ff[far.index(x)] if graph.arranged else fields[x[0]][x[1]]
            choices = [[(c, [tuple(eid[(v, l, s)] for l, s in blk) for blk in blocks]) for c, blocks in vt.terms]]
            for a, b in lines:
                if graph.arranged and (field(a), field(b)) not in group.propagators:
                    return None
                P, sw = group.propagator(field(a), field(b))
                sides = (b, a) if sw else (a, b)
                choices.append([(c, [tuple(eid[(sides[l][0], sides[l][1], s)] for l, s in blk) for blk in blocks])
                                for c, blocks in P.terms])
            parts, pids = [[] for _ in range(ns)], [{} for _ in range(ns)]
            coefs, cids = [], {}
            term_parts, term_coef = [], []
            for combo in itertools.product(*choices):
                c = Poly.const(1)
                per = [[] for _ in range(ns)]
                for cc, bb in combo:
                    c = c * cc
                    for blk in bb:
                        per[espace[blk[0]]].append(tuple(local[e] for e in blk))
                if not c:
                    continue
                tp = []
                for s in range(ns):
                    pat = tuple(sorted(per[s]))
                    if pat not in pids[s]:
                        pids[s][pat] = len(parts[s])
                        parts[s].append(pat)
                    tp.append(pids[s][pat])
                ck = tuple(sorted(c.t.items()))
                if ck not in cids:
                    cids[ck] = len(coefs)
                    coefs.append(c)
                term_parts.append(tuple(tp))
                term_coef.append(cids[ck])
            return parts, term_parts, term_coef, coefs
        # the states by the fields of their open slots; per such fields, the variants of the vertex that apply
        bysig, variants, work = {}, {}, []
        for (key, sig), poly in states.items():
            bysig.setdefault(sig, {})[key] = poly
        for sig in bysig:
            ff = tuple(sig[pos[x]] for x in far)
            for k, vt in enumerate(alts):
                if (k, ff) not in variants:
                    variants[(k, ff)] = variant(vt, ff)
                if variants[(k, ff)] is not None:
                    work.append((sig, k, ff))
        if bysig and not work:
            raise ValueError("no arrangement of the fields joins the lines of a vertex")
        # integer arithmetic: every coefficient of the step times the common denominator
        den = 1
        for x in variants.values():
            for c in x[3] if x is not None else []:
                for y in c.t.values():
                    den = den * y.denominator // _gcd(den, y.denominator)
        scale *= den
        new = {}
        for sig, k, ff in work:
            parts, term_parts, term_coef, coefs = variants[(k, ff)]
            fcache = {}

            def factor(tc, csig, coefs=coefs, den=den, fcache=fcache):
                r = fcache.get((tc, csig))
                if r is None:
                    p = coefs[tc] * den
                    for s, n in enumerate(csig):
                        if n:
                            p = p * group.loop[s] ** n
                    r = fcache[(tc, csig)] = {m: (int(x) if x.denominator == 1 else x) for m, x in p.t.items()}
                return r
            nsig = tuple(sig[pos[x]] for x in kept) + tuple(alts[k].legs[x[1]] for x in opened)
            for key, poly in _advance(bysig[sig], parts, nnew, keep_s, term_parts, term_coef, factor).items():
                tgt = new.get((key, nsig))
                if tgt is None:
                    new[(key, nsig)] = poly
                else:
                    _addto(tgt, poly)
        states = {k: p for k, p in new.items() if p}
        cur = keep
        slots = kept + opened
        done[v] = True
        maxw = max(maxw, len(cur))
        maxs = max(maxs, len(states))
    # the final states: partitions of the external ends, per sequence of the fields of the external legs
    tensors = {}
    for (key, sig), poly in states.items():
        blocks = {}
        for s in range(ns):
            for e, l in zip([e for e in cur if espace[e] == s], key[s]):
                v, slot, st = einfo[e]
                blocks.setdefault((s, l), []).append((extleg[(v, slot)], st))
        part = tuple(sorted(tuple(sorted(b)) for b in blocks.values()))
        seq = [None] * len(sig)
        for x, f in zip(slots, sig):
            seq[extleg[x]] = f
        tensor = tensors.setdefault(tuple(seq), {})
        tensor[part] = tensor.get(part, Poly()) + Poly({m: Fraction(c, scale) for m, c in poly.items()})
    tensors = {q: t for q, t in ((q, {p: c for p, c in t.items() if c}) for q, t in tensors.items()) if t}
    legs = [fields[v][s] for v, s in graph.external]
    if graph.arranged:
        legs, tensor = _fold(group, tensors, legs)
    else:
        tensor = tensors.get((), {})
    stats = {"order": order, "cut_lines": width, "frontier": maxw, "states": maxs, "seconds": time.time() - t0}
    return Result(legs, tensor, stats)


def _fold(group, tensors, legs):
    """(legs, tensor) of an arranged graph from its tensors per sequence of the fields of its external legs: the legs
    sorted by field (in the order of the file; kept if there is no tensor), the tensor the mean over the distinct
    sequences of those fields (a multinomial number of them, those absent zero) of the tensors relabelled to them"""
    if tensors:
        legs = list(next(iter(tensors)))
    legs = sorted(legs, key=lambda f: group.field_order[f])
    count = 1
    for k, f in enumerate(legs):
        count = count * (k + 1) // legs[:k + 1].count(f)
    out = {}
    for seq, t in tensors.items():
        if sorted(seq, key=lambda f: group.field_order[f]) != legs:
            raise ValueError("the arrangements of the graph do not all have the same external fields")
        legmap, used = {}, set()
        for k, f in enumerate(seq):
            q = min(q for q in range(len(legs)) if legs[q] == f and q not in used)
            used.add(q)
            legmap[k] = q
        for p, c in relabel(t, legmap).items():
            out[p] = out.get(p, Poly()) + c * Fraction(1, count)
    return legs, {p: c for p, c in out.items() if c}


# ----------------------------------------------------------------------------------------------------------------------
# Tensors over external legs: projectors, symmetrization, projection on a basis


def tensor_of(T):
    """a Tensor of the file as {partition: Poly}"""
    out = {}
    for c, blocks in T.terms:
        out[blocks] = out.get(blocks, Poly()) + c
    return {p: c for p, c in out.items() if c}


def relabel(tensor, legmap):
    out = {}
    for part, c in tensor.items():
        p = tuple(sorted(tuple(sorted((legmap[l], s) for l, s in b)) for b in part))
        out[p] = out.get(p, Poly()) + c
    return {p: c for p, c in out.items() if c}


def attach(group, legs, tensor, leg, P):
    """the tensor with the map P (a two-leg tensor, leg 0 the leg before, leg 1 after) applied to one leg"""
    out = {}
    for part, c in tensor.items():
        for c2, blocks in P.terms:
            par = {}

            def find(x):
                while par.setdefault(x, x) != x:
                    x = par[x]
                return x

            def ren(e):
                return ("old", e[1]) if e[0] == leg else ("ext", e)
            for b in part:
                r0 = find(ren(b[0]))
                for e in b[1:]:
                    r = find(ren(e))
                    if r != r0:
                        par[r] = r0
            for b in blocks:
                xs = [("old", s) if l == 0 else ("ext", (leg, s)) for l, s in b]
                r0 = find(xs[0])
                for x in xs[1:]:
                    r = find(x)
                    if r != r0:
                        par[r] = r0
            comps = {}
            for x in list(par):
                comps.setdefault(find(x), []).append(x)
            coef = c * c2
            newp = []
            for xs in comps.values():
                ext = sorted(x[1] for x in xs if x[0] == "ext")
                if ext:
                    newp.append(tuple(ext))
                else:
                    s = xs[0][1]
                    coef = coef * group.spaces[group.fields[legs[leg]][s][1]]["loop"]
            p = tuple(sorted(newp))
            out[p] = out.get(p, Poly()) + coef
    return {p: c for p, c in out.items() if c}


_ORBITS = {}


def _orbit(legs, part):
    """the orbit of a partition under the permutations of the legs that preserve their fields"""
    k = (legs, part)
    r = _ORBITS.get(k)
    if r is None:
        n = len(legs)
        orb = set()
        for p in itertools.permutations(range(n)):
            if all(legs[p[i]] == legs[i] for i in range(n)):
                orb.add(tuple(sorted(tuple(sorted((p[l], s) for l, s in b)) for b in part)))
        r = tuple(sorted(orb))
        for q in r:
            _ORBITS[(legs, q)] = r
    return r


def symmetrize(legs, tensor):
    """the average over the permutations of the legs that preserve their fields: on every orbit of partitions the
    mean of the coefficients"""
    legs = tuple(legs)
    sums = {}
    for part, c in tensor.items():
        orb = _orbit(legs, part)
        sums[orb] = sums.get(orb, Poly()) + c
    out = {}
    for orb, c in sums.items():
        if c:
            c = c * Fraction(1, len(orb))
            for q in orb:
                out[q] = c
    return out


def solve(rhs, basis):
    """[c_i] with rhs = sum_i c_i basis_i exactly (pivots must be monomials); ValueError if inconsistent"""
    n = len(basis)
    rows = sorted(set(rhs).union(*[set(b) for b in basis]))
    M = [[b.get(p, Poly()) for b in basis] + [rhs.get(p, Poly())] for p in rows]
    r = 0
    for col in range(n):
        cand = [i for i in range(r, len(M)) if M[i][col].is_unit()]
        if not cand:
            if any(M[i][col] for i in range(r, len(M))):
                raise ValueError("no monomial pivot for structure %d" % col)
            raise ValueError("the structures of the basis are not independent")
        cand.sort(key=lambda i: (bool(M[i][col].symbols()), i))
        piv = cand[0]
        M[r], M[piv] = M[piv], M[r]
        inv = M[r][col].inverse()
        M[r] = [x * inv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][col]:
                f = M[i][col]
                M[i] = [x - f * y for x, y in zip(M[i], M[r])]
        r += 1
    for i in range(r, len(M)):
        if M[i][n]:
            raise ValueError("the tensor is not in the span of the basis (residual %s on %s)" % (M[i][n], rows[i]))
    return [M[i][n] for i in range(n)]


def prepare(group, legs, tensor):
    """the tensor with the external projector of each leg's field applied"""
    for k, f in enumerate(legs):
        if f in group.external:
            tensor = attach(group, legs, tensor, k, group.external[f])
    return tensor


def project(group, legs, tensor, basis=None):
    """(basis, [(structure, coefficient)]) of the first basis of the file whose legs are those of the graph (or of
    the basis named); None if there is none"""
    for b in group.bases:
        if basis is not None and b.name != basis:
            continue
        blegs = group.tensors[b.structures[0]].legs
        if sorted(blegs) != sorted(legs):
            continue
        legmap, used = {}, set()
        for k, f in enumerate(legs):
            p = min(q for q in range(len(blegs)) if blegs[q] == f and q not in used)
            used.add(p)
            legmap[k] = p
        R = prepare(group, blegs, relabel(tensor, legmap))
        B = group.prepared.get(b.name)
        if B is None:
            B = [prepare(group, blegs, tensor_of(group.tensors[s])) for s in b.structures]
            if b.symmetrize:
                B = [symmetrize(blegs, x) for x in B]
            group.prepared[b.name] = B
        if b.symmetrize:
            R = symmetrize(blegs, R)
        return b, list(zip(b.structures, solve(R, B)))
    return None


def format_partition(group, legs, part):
    def end(l, s):
        st = group.fields[legs[l]]
        return str(l) if len(st) == 1 else "%d.%s" % (l, st[s][0])
    return " | ".join(" ".join(end(l, s) for l, s in b) for b in part) if part else "(none)"


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description="the group factor of a graph from a group file (theories/groups/)")
    ap.add_argument("group")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--nickel")
    g.add_argument("--graph")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args(argv)
    settings = {}
    for x in a.set:
        k, _, v = x.partition("=")
        settings[k.strip()] = v
    group = Group(a.group, settings)
    graph = nickel_graph(group, a.nickel) if a.nickel else parse_graph(group, a.graph)
    res = contract(group, graph)
    if a.stats:
        st = res.stats
        print("# vertex order %s; largest cut %d lines; largest frontier %d strand ends; largest number of states %d; "
              "%.3f s" % (" ".join(map(str, st["order"])), st["cut_lines"], st["frontier"], st["states"],
                          st["seconds"]))
    if graph.arranged:
        print("# legs %s, the mean over the arrangements of these fields on the external legs" % (
            " ".join(res.legs) or "(none)"))
    for part, c in sorted(res.tensor.items()):
        print("%s\t%s" % (format_partition(group, res.legs, part), c))
    if not a.raw:
        pr = project(group, res.legs, res.tensor)
        if pr is None:
            print("# no basis of the group file has the legs %s" % " ".join(res.legs))
        else:
            b, cs = pr
            print("# basis %s%s" % (b.name, ", symmetrized over the legs" if b.symmetrize else ""))
            for name, c in cs:
                print("%s\t%s" % (name, c))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

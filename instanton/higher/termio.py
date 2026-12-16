#!/usr/bin/env python3
# termio.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The term lists of the Wick generator as JSON files: written by generate.py and regroup3.py, read back by their
# consumers (a library).  Every term is named by the neutral identifier of its graph (../../theories/IDENTIFIER.md);
# the generator's own key is rebuilt from the identifier when a list is read.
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
"""termio.py -- the JSON files of the term lists of gen3.py, gen3rg.py, gen4fast.py, reduce.py and regroup3.py (a
library).

A term list (generate.py delta, wick, rotgauss, rg, wick4, wick4rg; also the lists of ../topological/topogen.py) is
  {"format": "rebar-terms 3", "generator": "...", "rotgauss": false | true | "d1", "terms": {piece: {order: [term, ...]}}}
and a regrouped list (regroup3.py --save)
  {"format": "rebar-regrouped 3", "generator": "...", "pieces": {name: [term, ...]}},
one term per line, a term being
  {"id": "[V=...;E=...;D=sub]", "coeff": [[monomial, "p/q"], ...], "origin": [[vertex, ...], ...]}
with the id the neutral identifier of the graph (../../theories/IDENTIFIER.md: the points as coloured vertices, the
lines, links and index chains as coloured edges, the subtraction of the perturbative vacuum as the decoration sub),
a monomial [[symbol, exponent], ...] sorted by symbol as in poly.py, and the origin (the multisets of vertices that
produced the term, for checks) in term lists only; "generator" names the program that wrote the list.  Read back,
every monomial is a tuple and the orders are integers; load_terms returns {"terms": {piece: {order: [gen.Term]}},
"rotgauss": ...} with every Term carrying its identifier (Term.id) and the key of gen3.canon rebuilt from it
(Term.key: identifier.to_wick, then gen3.canon), and load_regrouped the {name: {(key, subG0): Poly}} of regroup3.py.
"""
import json
import os
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "theories"))
import identifier as ID  # noqa: E402
import gen3  # noqa: E402
from gen import Term  # noqa: E402
from poly import Poly  # noqa: E402

TERMS = "rebar-terms 3"
REGROUPED = "rebar-regrouped 3"
GENERATOR = "instanton/higher/generate.py"
EMPTY_KEY = ((), (), (), ())                # the key of a term reduced to a constant (regroup3.canon_key)


def _tup(x):
    return tuple(_tup(y) for y in x) if isinstance(x, list) else x


def term_id(key, subG0):
    """the neutral identifier of a term of the Wick generator"""
    return ID.identifier(ID.from_wick_key(key, subG0))


def term_key(ident):
    """(key of gen3.canon, subG0) of an identifier: the inverse of term_id on its image"""
    g = ID.from_text(ident)
    pts, eds, r2 = ID.to_wick(g)
    if pts:
        key = gen3.canon(pts, eds, r2)[0]
    else:
        key = EMPTY_KEY
    return key, "sub" in g.decorations


def _entry(key, sub, coeff, origin=None):
    e = {"id": term_id(key, sub), "coeff": [[m, str(c)] for m, c in coeff.t.items()]}
    if origin is not None:
        e["origin"] = sorted(origin)
    return e


def _poly(cj):
    p = Poly()
    p.t = {_tup(m): Fr(c) for m, c in cj}
    return p


def _list(ents, ind):
    return "[" + ",".join("\n%s %s" % (ind, json.dumps(e)) for e in ents) + ("\n%s]" % ind if ents else "]")


def _write(path, head, name, body):
    """Write {head..., NAME: {piece: value}} with one term per line, body being [(piece, value)] and a value either
    a list of entries or a dict {order: list of entries}."""
    parts = []
    for q, v in body:
        if isinstance(v, dict):
            v = "{" + ",".join("\n  %s: %s" % (json.dumps(o), _list(ents, "  ")) for o, ents in v.items()) + "\n }"
        else:
            v = _list(v, " ")
        parts.append("\n %s: %s" % (json.dumps(q), v))
    head = "".join("%s: %s, " % (json.dumps(k), json.dumps(x)) for k, x in head)
    with open(path + ".tmp", "w") as fh:
        fh.write("{%s%s: {%s\n}}\n" % (head, json.dumps(name), ",".join(parts)))
    os.replace(path + ".tmp", path)


def dump_terms(path, terms, rotgauss, generator=GENERATOR):
    """{piece: {order: [gen.Term]}} -> PATH"""
    _write(path, (("format", TERMS), ("generator", generator), ("rotgauss", rotgauss)), "terms",
           [(q, {str(o): [_entry(t.key, t.subG0, t.coeff, t.origin) for t in ts] for o, ts in byo.items()})
            for q, byo in terms.items()])


def load_terms(path):
    """PATH -> {"terms": {piece: {order: [gen.Term]}}, "rotgauss": ..., "generator": ...}"""
    with open(path) as fh:
        d = json.load(fh)
    if d.get("format") != TERMS:
        raise ValueError("%s: not a term list of format %s" % (path, TERMS))
    out = {}
    for q, byo in d["terms"].items():
        out[q] = {}
        for o, ts in byo.items():
            lst = out[q][int(o)] = []
            for e in ts:
                key, sub = term_key(e["id"])
                t = Term(key, _poly(e["coeff"]), sub)
                t.id = e["id"]
                t.origin = set(_tup(e.get("origin", [])))
                lst.append(t)
    return {"terms": out, "rotgauss": d["rotgauss"], "generator": d.get("generator")}


def dump_regrouped(path, saved, generator="instanton/higher/regroup3.py"):
    """{name: {(key, subG0): Poly}} -> PATH"""
    _write(path, (("format", REGROUPED), ("generator", generator)), "pieces",
           [(pc, [_entry(k, s, c) for (k, s), c in acc.items()]) for pc, acc in saved.items()])


def load_regrouped(path):
    """PATH -> {name: {(key, subG0): Poly}}"""
    with open(path) as fh:
        d = json.load(fh)
    if d.get("format") != REGROUPED:
        raise ValueError("%s: not a regrouped list of format %s" % (path, REGROUPED))
    return {pc: {term_key(e["id"]): _poly(e["coeff"]) for e in ents} for pc, ents in d["pieces"].items()}

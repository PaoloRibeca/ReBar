#!/usr/bin/env python3
# rules.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The reader of a rules file (README.md): the schema checked key by key, the rationals and the polynomials in N
# converted, so that every consumer (the generators, the Table I generator, the identifier, the drawing tool)
# reads the Feynman rules of a theory through one function and a typo cannot silently drop a factor.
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
"""rules.py -- read a rules file (theories/<theory>.json, schema in README.md) with its schema checked (a library).

load(path) -> the file as a dict, with every section's keys checked against the schema below (an unknown key is an
error), every id matched against ID, every "factor" converted to a Factor (rational: Fraction, N: {power: Fraction},
monomial: {symbol: exponent}, every symbol declared in "symbols") and every reference (a point colour of an element,
the field of a leg, the line colour of a link, the glyph page) resolved.  Python 3.6, standard library.

    python3 rules.py FILE...      check the files and print their summary (elements, sources, colours)
"""
import json
import os
import re
import sys
from fractions import Fraction

FORMAT = "rebar-rules 1"
ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.]*$")

# the keys allowed in every section ("todo" everywhere: an open point for the author, text)
TOP = ("format", "theory", "title", "reference", "symbols", "expansion", "fields", "points", "lines", "elements",
       "sources", "constants", "formulas", "symmetry_factor", "group", "decorations", "identifier", "glyphs",
       "implementations", "notes", "todo", "companion", "functions")
KEYS = {
    "function": ("sources", "selection", "selfloops", "description", "todo"),
    "expansion": ("parameter", "relative_order", "max_order"),
    "relative_order": ("symbol", "power_of_parameter", "sign"),
    "field": ("name", "components", "line", "style", "description"),
    "point": ("weight", "description", "indexed", "shape", "label", "reduced", "family", "label_template", "definition",
              "todo"),
    "line": ("kind", "field", "weight", "description", "glyph", "style", "label", "table", "reduced", "family", "expansion", "definition",
             "todo"),
    "element": ("table", "glyph", "shape", "order", "factor", "points", "legs", "pairs", "links",
                "translation_invariant", "generated_by", "word", "q", "implemented", "todo"),
    "source": ("table", "glyph", "shape", "points", "legs", "pairs", "external_index", "bilocal",
               "translation_invariant", "implemented", "todo"),
    "constants": ("leading", "terms", "todo"),
    "leading": ("table", "description", "implemented"),
    "constant": ("order", "factor", "implemented", "todo"),
    "factor": ("rational", "N", "monomial"),
    "formula": ("statement", "insertions", "matrix", "scalar", "implemented", "todo"),
    "insertion": ("point", "leg", "slots", "sign", "description"),
    "matrix_entry": ("word", "order", "atoms", "pair", "factor", "q_series"),
    "scalar": ("N", "series", "argument_factor", "argument_point"),
    "symmetry_factor": ("convention", "statement", "sources_distinguishable", "repeated_elements", "equals",
                        "implemented", "todo"),
    "group": ("name", "rule", "statement", "closed_loop", "open_strand", "polynomial_variable", "tensor",
              "implemented", "todo"),
    "decoration": ("description", "applies_when", "implemented"),
    "identifier": ("form", "points_are", "notes", "todo"),
    "glyphs": ("file", "description", "lines", "points", "roles", "labels", "conventions", "todo"),
    "glyph": ("feyncad", "label", "description"),
    "role": ("applies_to", "feyncad", "description"),
    "labels": ("vertex", "point", "product", "line", "index_letters", "size", "decorations"),
    "implementation": ("program", "role", "reads_rules"),
}
SHAPES = ("filled-dot", "open-dot", "cross", "square", "diamond")
STYLES = ("solid", "dashed", "dotted", "grey", "double")
LINE_KINDS = ("propagator", "link", "composite")


class RulesError(ValueError):
    pass


class Factor:
    """rational x sum_k N[k] N^k x prod monomial[s]^e"""
    __slots__ = ("rational", "N", "monomial")

    def __init__(self, rational, N, monomial):
        self.rational, self.N, self.monomial = rational, N, monomial

    def terms(self):
        """{(power of N, sorted tuple of (symbol, exponent)): Fraction}"""
        mono = tuple(sorted(self.monomial.items()))
        return {(k, mono): self.rational * c for k, c in self.N.items() if c}

    def __repr__(self):
        return "Factor(%s, %s, %s)" % (self.rational, dict(self.N), self.monomial)


def _check_keys(where, d, allowed):
    if not isinstance(d, dict):
        raise RulesError("%s: an object expected" % where)
    for k in d:
        if k not in allowed:
            raise RulesError("%s: unknown key %r (allowed: %s)" % (where, k, ", ".join(allowed)))


def _check_id(where, s):
    if not isinstance(s, str) or not ID.match(s):
        raise RulesError("%s: %r is not an id" % (where, s))
    return s


def _rational(where, s):
    if not isinstance(s, str):
        raise RulesError("%s: rationals are strings, got %r" % (where, s))
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        raise RulesError("%s: %r is not a rational" % (where, s))


def _npoly(where, lst):
    if lst is None:
        return {0: Fraction(1)}
    if not isinstance(lst, list) or not all(isinstance(p, list) and len(p) == 2 for p in lst):
        raise RulesError("%s: a polynomial in N is a list of [power, rational] pairs" % where)
    out = {}
    for k, c in lst:
        if not isinstance(k, int) or k < 0 or k in out:
            raise RulesError("%s: bad or repeated power %r" % (where, k))
        out[k] = _rational(where, c)
    return out


def _factor(where, f, symbols, parameter):
    _check_keys(where, f, KEYS["factor"])
    mono = f.get("monomial", {})
    if not isinstance(mono, dict):
        raise RulesError("%s: monomial must be an object" % where)
    for s, e in mono.items():
        if s not in symbols or s == parameter or s == "N":
            raise RulesError("%s: symbol %r not declared (or reserved)" % (where, s))
        if not isinstance(e, int) or e == 0:
            raise RulesError("%s: exponent of %s must be a nonzero integer" % (where, s))
    return Factor(_rational(where, f.get("rational", "1")), _npoly(where, f.get("N")), dict(mono))


def _legs(where, legs, fields, npoints):
    if not isinstance(legs, list):
        raise RulesError("%s: legs must be a list" % where)
    for leg in legs:
        if not (isinstance(leg, list) and len(leg) == 2 and leg[0] in fields and isinstance(leg[1], int)
                and 0 <= leg[1] < npoints):
            raise RulesError("%s: bad leg %r" % (where, leg))
    return [tuple(leg) for leg in legs]


def _pairs(where, pairs, nlegs):
    for p in pairs:
        if not (isinstance(p, list) and len(p) == 2 and all(isinstance(x, int) and 0 <= x < nlegs for x in p)
                and p[0] != p[1]):
            raise RulesError("%s: bad pair %r" % (where, p))
    return [tuple(p) for p in pairs]


def _links(where, links, lines, npoints):
    for l in links:
        if not (isinstance(l, list) and len(l) == 3 and all(isinstance(x, int) and 0 <= x < npoints for x in l[:2])
                and l[2] in lines and lines[l[2]]["kind"] == "link"):
            raise RulesError("%s: bad link %r" % (where, l))
    return [tuple(l) for l in links]


COMPANION = "-reduced.json"     # <theory>-reduced.json beside the rules file: the derived colours of the reduced lists


def load(path):
    """The rules file at PATH, checked; rationals and polynomials converted (see the module docstring).  The
    companion PATH[:-5] + "-reduced.json", when it exists, is merged in first: its points, lines and glyphs (the
    colours that the reduced and regrouped lists add to the rules, each with "reduced": true), so that the
    identifier's validation and the drawing tool see one vocabulary."""
    with open(path) as fh:
        d = json.load(fh)
    cpath = path[:-5] + COMPANION if path.endswith(".json") else None
    if cpath and os.path.exists(cpath):
        with open(cpath) as fh:
            c = json.load(fh)
        if c.get("theory") != d.get("theory"):
            raise RulesError("%s: companion of %r, not of %r" % (cpath, c.get("theory"), d.get("theory")))
        for sec in ("points", "lines"):
            for k, v in c.get(sec, {}).items():
                if k in d.get(sec, {}):
                    raise RulesError("%s: %s.%s is also in %s" % (cpath, sec, k, path))
                v["reduced"] = True
                d.setdefault(sec, {})[k] = v
        for sec in ("points", "lines"):
            d.setdefault("glyphs", {}).setdefault(sec, {}).update(c.get("glyphs", {}).get(sec, {}))
        d["companion"] = cpath
    _check_keys(path, d, TOP)
    for name, fn in d.get("functions", {}).items():     # the correlation functions to generate (theories/forge.py)
        _check_keys("%s functions.%s" % (path, name), fn, KEYS["function"])
        if fn.get("selection", "connected") not in ("connected", "1PI"):
            raise RulesError("%s functions.%s: selection %r" % (path, name, fn.get("selection")))
        for sid in fn.get("sources", ()):
            if sid not in d.get("sources", {}):
                raise RulesError("%s functions.%s: unknown source %r" % (path, name, sid))
    if d.get("format") != FORMAT:
        raise RulesError("%s: format %r, %r expected" % (path, d.get("format"), FORMAT))
    for k in ("theory", "title", "reference", "symbols", "expansion", "fields", "points", "lines", "elements",
              "sources", "symmetry_factor", "group", "identifier"):
        if k not in d:
            raise RulesError("%s: section %r missing" % (path, k))
    if not isinstance(d["theory"], str) or not re.match(r"[A-Za-z0-9_-]+$", d["theory"]):
        raise RulesError("%s: theory must be the file's stem" % path)
    symbols = d["symbols"]
    if not isinstance(symbols, dict) or not all(ID.match(s) and isinstance(t, str) for s, t in symbols.items()):
        raise RulesError("%s: symbols must map ids to their meaning" % path)
    ex = d["expansion"]
    _check_keys(path + " expansion", ex, KEYS["expansion"])
    _check_keys(path + " expansion.relative_order", ex["relative_order"], KEYS["relative_order"])
    parameter = _check_id(path, ex["parameter"])
    if parameter not in symbols:
        raise RulesError("%s: the expansion parameter must be a declared symbol" % path)
    maxorder = ex["max_order"]
    if not isinstance(maxorder, int) or maxorder < 1:
        raise RulesError("%s: max_order must be a positive integer" % path)
    fields = d["fields"]
    for fid, f in fields.items():
        _check_id(path + " fields", fid)
        _check_keys("%s fields.%s" % (path, fid), f, KEYS["field"])
        f["components"] = _npoly("%s fields.%s.components" % (path, fid), f["components"])
        if f.get("style", "solid") not in STYLES:
            raise RulesError("%s fields.%s: bad style" % (path, fid))
    points = d["points"]
    for pid, p in points.items():
        _check_id(path + " points", pid)
        _check_keys("%s points.%s" % (path, pid), p, KEYS["point"])
        if not isinstance(p.get("indexed", 0), int) or p.get("indexed", 0) < 0:
            raise RulesError("%s points.%s: indexed must be a non-negative integer" % (path, pid))
        if p.get("shape") is not None and p["shape"] not in SHAPES:
            raise RulesError("%s points.%s: bad shape %r" % (path, pid, p["shape"]))
    lines = d["lines"]
    for lid, l in lines.items():
        _check_id(path + " lines", lid)
        _check_keys("%s lines.%s" % (path, lid), l, KEYS["line"])
        if l.get("kind") not in LINE_KINDS:
            raise RulesError("%s lines.%s: kind must be one of %s" % (path, lid, LINE_KINDS))
        if l.get("field") is not None and l["field"] not in fields:
            raise RulesError("%s lines.%s: unknown field %r" % (path, lid, l["field"]))
        if l.get("style") is not None and l["style"] not in STYLES:
            raise RulesError("%s lines.%s: bad style" % (path, lid))
    for fid, f in fields.items():
        if f["line"] not in lines or lines[f["line"]]["field"] != fid:
            raise RulesError("%s fields.%s: its line %r must be a line of this field" % (path, fid, f["line"]))
    pages = {}
    for sec in ("elements", "sources"):
        for eid, e in d[sec].items():
            where = "%s %s.%s" % (path, sec, eid)
            _check_id(path + " " + sec, eid)
            _check_keys(where, e, KEYS["element" if sec == "elements" else "source"])
            pts = e.get("points", [])
            for pc in pts:
                if pc not in points:
                    raise RulesError("%s: unknown point colour %r" % (where, pc))
            e["legs"] = _legs(where, e.get("legs", []), fields, len(pts))
            e["pairs"] = _pairs(where, e.get("pairs", []), len(e["legs"]))
            e["links"] = _links(where, e.get("links", []), lines, len(pts))
            if e.get("shape") is not None and e["shape"] not in SHAPES:
                raise RulesError("%s: bad shape" % where)
            if "glyph" in e:
                if not isinstance(e["glyph"], int) or e["glyph"] < 1:
                    raise RulesError("%s: glyph must be a page number" % where)
                pages.setdefault(e["glyph"], []).append(eid)
            if sec == "elements":
                if "order" not in e or not isinstance(e["order"], int) or not 0 < e["order"] <= maxorder:
                    raise RulesError("%s: order must lie in 1..%d" % (where, maxorder))
                e["factor"] = _factor(where + ".factor", e.get("factor", {}), symbols, parameter)
                if e.get("generated_by") is not None and e["generated_by"] not in d.get("formulas", {}):
                    raise RulesError("%s: generated_by names no formula" % where)
            else:
                if e.get("bilocal") is not None:
                    b = e["bilocal"]
                    if not (isinstance(b, list) and len(b) == 3 and b[0] in d["sources"] and b[1] in d["sources"]
                            and b[2] in lines and lines[b[2]]["kind"] == "link"):
                        raise RulesError("%s: bilocal must be [source, source, link colour]" % where)
                elif not pts:
                    raise RulesError("%s: a source has a point" % where)
    for fid, f in d.get("formulas", {}).items():
        where = "%s formulas.%s" % (path, fid)
        _check_id(path + " formulas", fid)
        _check_keys(where, f, KEYS["formula"])
        for iid, ins in f.get("insertions", {}).items():
            _check_keys(where + ".insertions." + iid, ins, KEYS["insertion"])
            if ins["point"] not in points or ins["leg"] not in fields or ins["sign"] not in (1, -1):
                raise RulesError("%s: bad insertion %s" % (where, iid))
        for m in f.get("matrix", []):
            _check_keys(where + ".matrix", m, KEYS["matrix_entry"])
            m["factor"] = _factor(where + ".matrix.factor", m["factor"], symbols, parameter)
        if "scalar" in f:
            _check_keys(where + ".scalar", f["scalar"], KEYS["scalar"])
            f["scalar"]["N"] = _npoly(where + ".scalar.N", f["scalar"].get("N"))
            f["scalar"]["argument_factor"] = _factor(where + ".scalar.argument_factor",
                                                     f["scalar"]["argument_factor"], symbols, parameter)
    if "constants" in d:
        c = d["constants"]
        _check_keys(path + " constants", c, KEYS["constants"])
        if "leading" in c:
            _check_keys(path + " constants.leading", c["leading"], KEYS["leading"])
        for i, t in enumerate(c.get("terms", [])):
            where = "%s constants.terms[%d]" % (path, i)
            _check_keys(where, t, KEYS["constant"])
            if not isinstance(t.get("order"), int) or not 0 < t["order"] <= maxorder:
                raise RulesError("%s: order must lie in 1..%d" % (where, maxorder))
            t["factor"] = _factor(where + ".factor", t["factor"], symbols, parameter)
    _check_keys(path + " symmetry_factor", d["symmetry_factor"], KEYS["symmetry_factor"])
    _check_keys(path + " group", d["group"], KEYS["group"])
    if "closed_loop" in d["group"]:
        d["group"]["closed_loop"] = _npoly(path + " group.closed_loop", d["group"]["closed_loop"])
    for did, dec in d.get("decorations", {}).items():
        _check_id(path + " decorations", did)
        _check_keys("%s decorations.%s" % (path, did), dec, KEYS["decoration"])
    _check_keys(path + " identifier", d["identifier"], KEYS["identifier"])
    if d["identifier"].get("form") not in ("neutral", "nickel"):
        raise RulesError("%s identifier: form must be neutral or nickel" % path)
    if "glyphs" in d:
        g = d["glyphs"]
        _check_keys(path + " glyphs", g, KEYS["glyphs"])
        for sec, known in (("lines", lines), ("points", points)):
            for c, gl in g.get(sec, {}).items():
                if c not in known:
                    raise RulesError("%s glyphs.%s: %r is not a colour of the file" % (path, sec, c))
                _check_keys("%s glyphs.%s.%s" % (path, sec, c), gl, KEYS["glyph"])
                if "feyncad" not in gl or not (gl["feyncad"] is None or isinstance(gl["feyncad"], str)):
                    raise RulesError("%s glyphs.%s.%s: feyncad must be a FeynCAD option string or null" % (path, sec, c))
        for rid, r in g.get("roles", {}).items():
            _check_id(path + " glyphs.roles", rid)
            _check_keys("%s glyphs.roles.%s" % (path, rid), r, KEYS["role"])
            if not isinstance(r.get("feyncad"), str):
                raise RulesError("%s glyphs.roles.%s: feyncad must be a FeynCAD option string" % (path, rid))
        if "labels" in g:
            _check_keys(path + " glyphs.labels", g["labels"], KEYS["labels"])
            if not all(isinstance(s, str) for s in g["labels"].get("index_letters", [])):
                raise RulesError("%s glyphs.labels: index_letters must be TeX strings" % path)
    for i, imp in enumerate(d.get("implementations", [])):
        _check_keys("%s implementations[%d]" % (path, i), imp, KEYS["implementation"])
    d["_pages"] = pages
    return d


def summary(d):
    els = d["elements"]
    gen = [e for e in els if els[e].get("generated_by")]
    byorder = {}
    for e in els.values():
        byorder[e["order"]] = byorder.get(e["order"], 0) + 1
    return ("%s: %d elements (%d from formulas) at orders %s, %d sources, %d point colours, %d line colours, "
            "%d glyph pages" % (d["theory"], len(els), len(gen),
                                " ".join("%d:%d" % kv for kv in sorted(byorder.items())), len(d["sources"]),
                                len(d["points"]), len(d["lines"]), len(d["_pages"])))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        print(summary(load(p)))

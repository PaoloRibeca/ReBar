#!/usr/bin/env python3
# elements.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Writes the body of the table of the elements of papers/large-order (the elements of the graphs around the instanton, with their
# terms in -S) from the rules file theories/instanton-ON.json, so that the paper, the generators and the figures read
# the Feynman rules from one place; checks on the way that the Jacobian elements listed in the rules file are the
# expansion of the formula it states.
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
"""elements.py -- the table of the elements of the large-order paper from the rules file (theories/README.md).

usage: elements.py [--rules FILE] [--out FILE]
    FILE the rules file (default ../theories/instanton-ON.json); OUT the body of the table (default
    ../papers/large-order/generated/elements.tex, \\input by sections/instanton.tex inside its table* environment,
    whose caption and row macros \\el, \\term, \\fterm, \\half stay in the paper).

Every row is rendered from the data of the rules file: a local vertex from its factor, order, point colour and legs;
a Jacobian element from its factor and word (in the notation B, q, c of the paper, the sign of B = -int dd Phi eta
restored); the groups that share a glyph (the mass counterterms, the linear terms, the constants) from the factors
of their members, with the structure of every member checked (so a changed factor changes the table or stops the
generation); the lines from their definitions.  Before writing, the Jacobian elements listed in the rules file are
compared with the expansion of the formula the file states (logdet_elements): ids, orders, factors and shapes.
"""
import os
import sys
from fractions import Fraction
from itertools import product
from math import factorial

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "theories"))
sys.path.insert(0, os.path.join(HERE, "topological"))
import rules as RU  # noqa: E402
from canon import canonical  # noqa: E402

RULES = os.path.join(ROOT, "theories", "instanton-ON.json")
OUT = os.path.join(ROOT, "papers", "large-order", "generated", "elements.tex")
WIDTH = 120
GREEK = ["\\mu", "\\nu", "\\rho", "\\sigma", "\\tau", "\\kappa", "\\lambda", "\\alpha"]
TEX = {"N": "N", "A": "\\Acal", "I2": "I_2", "c1": "c_1", "c2": "c_2", "c3": "c_3", "c4": "c_4", "c5": "c_5"}


# ----------------------------------------------------------------------------------------- the Jacobian formula
def canon_word(w):
    """a trace of a word in symmetric matrices: invariant under rotations and reversal"""
    n = len(w)
    c = []
    for r in range(n):
        x = w[r:] + w[:r]
        c.append(x)
        c.append(x[::-1])
    return min(c)


def binom(n, k):
    return factorial(n) // (factorial(k) * factorial(n - k)) if 0 <= k <= n else 0


def _mul(f1, f2):
    """product of two Factors"""
    N = {}
    for a, ca in f1.N.items():
        for b, cb in f2.N.items():
            N[a + b] = N.get(a + b, 0) + ca * cb
    mono = dict(f1.monomial)
    for s, e in f2.monomial.items():
        mono[s] = mono.get(s, 0) + e
        if mono[s] == 0:
            del mono[s]
    return RU.Factor(f1.rational * f2.rational, {k: v for k, v in N.items() if v}, mono)


def _pow(f, k):
    out = RU.Factor(Fraction(1), {0: Fraction(1)}, {})
    for _ in range(k):
        out = _mul(out, f)
    return out


def _scale(f, r):
    return RU.Factor(f.rational * r, dict(f.N), dict(f.monomial))


def _gcd(a, b):
    """gcd of two non-negative Fractions"""
    from math import gcd
    return Fraction(gcd(a.numerator * b.denominator, b.numerator * a.denominator), a.denominator * b.denominator)


def normalised(poly, mono):
    """{power: Fraction} x monomial -> Factor with the content of the polynomial in the rational and the leading
    coefficient positive: (N-1) rather than (-1+N), -1/2 (N-1) rather than (1/2 - N/2)"""
    poly = {k: c for k, c in poly.items() if c}
    if not poly:
        return None
    g = None
    for c in poly.values():
        g = abs(c) if g is None else _gcd(g, abs(c))
    s = -1 if poly[max(poly)] < 0 else 1
    return RU.Factor(g * s, {k: c / (g * s) for k, c in poly.items()}, dict(mono))


def logdet_elements(formula, kmax):
    """The elements of a formula of the kind of ln|det J| (rules file, "formulas"): the scalar series N-poly x
    ln(1 + x), x = argument_factor x <argument_point>, plus tr ln(1 + M), M the sum of the matrix entries (each a
    word letter: its atoms, its factor and, with q_series, a factor (1 + x)^(-1)), expanded to order kmax in the
    expansion parameter.  Returns {id: element dict as the rules file lists it}, the factor accumulated over the
    words of a rotation class."""
    ins = formula["insertions"]
    sc = formula["scalar"]
    xf = sc["argument_factor"]
    qpt = sc["argument_point"]
    out = {}

    def shape(letters, m):
        pts, legs, pairs, links = [], [], [], []
        left, right = [], []
        for e in letters:
            atoms = e["atoms"]
            first = len(pts)
            for a in atoms:
                pts.append(ins[a]["point"])
                legs.append([ins[a]["leg"], len(pts) - 1])
            if e.get("pair"):
                pairs.append([first + e["pair"][0], first + e["pair"][1]])
            left.append(first)
            right.append(len(pts) - 1)
        L = len(letters)
        for t in range(L):
            links.append([right[t], left[(t + 1) % L], "mu"])
        for _ in range(m):
            pts.append(ins[qpt]["point"])
            legs.append([ins[qpt]["leg"], len(pts) - 1])
        return pts, legs, pairs, links

    def add(order, word, m, fac, letters):
        name = "J%d_%s%s" % (order, word, "q%d" % m if m else "")
        if name not in out:
            pts, legs, pairs, links = shape(letters, m)
            out[name] = {"order": order, "word": word, "q": m, "points": pts, "legs": legs, "pairs": pairs,
                         "links": links, "generated_by": "logdet", "_poly": {}, "_mono": fac.monomial}
        e = out[name]
        if e["_mono"] != fac.monomial:
            raise ValueError("logdet: two monomials for %s" % name)
        for k, c in fac.N.items():
            e["_poly"][k] = e["_poly"].get(k, 0) + fac.rational * c

    # the scalar series: N-poly sum_m (-1)^(m+1)/m x^m
    Npoly = RU.Factor(Fraction(1), dict(sc["N"]), {})
    for m in range(1, kmax + 1):
        fac = _scale(_mul(Npoly, _pow(xf, m)), Fraction((-1) ** (m + 1), m))
        add(m, "", m, fac, [])
    # tr ln(1 + M) = sum_L (-1)^(L+1)/L tr M^L
    entries = formula["matrix"]
    bym = {e["word"]: e for e in entries}
    for L in range(1, kmax + 1):
        for word in product(sorted(bym), repeat=L):
            letters = [bym[w] for w in word]
            base = sum(e["order"] for e in letters)
            if base > kmax:
                continue
            nq = sum(1 for e in letters if e.get("q_series"))
            fac = RU.Factor(Fraction((-1) ** (L + 1), L), {0: Fraction(1)}, {})
            for e in letters:
                fac = _mul(fac, e["factor"])
                for a in e["atoms"]:
                    fac = _scale(fac, ins[a]["sign"])
            cw = canon_word("".join(word))
            letters_c = [bym[w] for w in cw]
            for m in range(0, kmax - base + 1):
                if nq == 0 and m > 0:
                    break
                bm = Fraction(1) if nq == 0 else Fraction((-1) ** m * binom(nq + m - 1, m))
                add(base + m, cw, m, _scale(_mul(fac, _pow(xf, m)), bm), letters_c)
    res = {}
    for name, e in out.items():
        f = normalised(e.pop("_poly"), e.pop("_mono"))
        if f is not None:
            e["factor"] = f
            res[name] = e
    return res


# ----------------------------------------------------------------------------------------- checks of the rules
def element_graph(e):
    """the points of an element as a labelled multigraph (point colour and leg field per point; mu links and the
    O(N) pairs as edges), for the comparison of two listings of the same element"""
    legs = {}
    for f, p in e["legs"]:
        legs.setdefault(p, []).append(f)
    labels = [(pc, tuple(sorted(legs.get(i, [])))) for i, pc in enumerate(e["points"])]
    edges = [(a, b, c) for a, b, c in e["links"]]
    for l1, l2 in e["pairs"]:
        edges.append((e["legs"][l1][1], e["legs"][l2][1], "pair"))
    return canonical(labels, edges)


def check_formula(d):
    """every element generated_by a formula is in its expansion with the same factor and shape, and conversely"""
    for fid, formula in d.get("formulas", {}).items():
        listed = {eid: e for eid, e in d["elements"].items() if e.get("generated_by") == fid}
        exp = logdet_elements(formula, d["expansion"]["max_order"])
        if set(listed) != set(exp):
            raise SystemExit("elements.py: the elements of %s listed in the rules file differ from the expansion: "
                             "missing %s, extra %s" % (fid, sorted(set(exp) - set(listed)),
                                                       sorted(set(listed) - set(exp))))
        for eid, e in listed.items():
            x = exp[eid]
            if e["order"] != x["order"] or e["factor"].terms() != x["factor"].terms():
                raise SystemExit("elements.py: %s: listed %s at order %d, expanded %s at order %d"
                                 % (eid, e["factor"], e["order"], x["factor"], x["order"]))
            if element_graph(e) != element_graph(x):
                raise SystemExit("elements.py: %s: the listed points, legs, pairs and links are not the expansion's"
                                 % eid)
            if e.get("word") != x["word"] or e.get("q", 0) != x["q"]:
                raise SystemExit("elements.py: %s: word/q differ from the expansion" % eid)
        counts = {}
        for e in listed.values():
            counts[e["order"]] = counts.get(e["order"], 0) + 1
        print("elements.py: %s: %d elements to order %d (%s) equal to the expansion of the formula"
              % (fid, len(listed), d["expansion"]["max_order"],
                 " ".join("%d:%d" % kv for kv in sorted(counts.items()))))


# ----------------------------------------------------------------------------------------- TeX rendering
def eps(order, parameter_tex="\\epsilon"):
    return parameter_tex if order == 1 else "%s^%s" % (parameter_tex, order if order < 10 else "{%d}" % order)


def _den(q):
    return str(q) if q < 10 else "{%d}" % q


def sym_tex(s, e):
    t = TEX[s]
    if e == 1:
        return t
    return "%s^%s" % (t, e if 0 < e < 10 else "{%d}" % e)


def npoly_tex(N):
    """(N-1), N, (N-1)^2 ... as TeX; '' for 1"""
    if N == {0: Fraction(1)}:
        return ""
    if N == {0: Fraction(-1), 1: Fraction(1)}:
        return "(N-1)"
    if N == {1: Fraction(1)}:
        return "N"
    if N == {0: Fraction(-2), 1: Fraction(1)}:
        return "(N-2)"
    terms = []
    for k in sorted(N, reverse=True):
        c = N[k]
        t = ("" if abs(c) == 1 and k else str(abs(c))) + ("N" if k == 1 else "N^%d" % k if k else "")
        terms.append(("-" if c < 0 else "+") + t)
    s = "".join(terms)
    return "(" + (s[1:] if s[0] == "+" else s) + ")"


def coefficient_tex(factor, order, bsign=1):
    """sign eps^order rational N-poly monomial as TeX: the numerator carries eps and the positive powers, the
    denominator the rational's denominator and the negative powers (the paper's style)"""
    r = factor.rational * bsign
    sign = "-" if r < 0 else ""
    r = abs(r)
    num = [str(r.numerator)] if r.numerator != 1 else []
    num.append(eps(order))
    npt = npoly_tex(factor.N)
    if npt:
        num.append(npt)
    for s, e in sorted(factor.monomial.items()):
        if e > 0:
            num.append(sym_tex(s, e))
    den = [_den(r.denominator)] if r.denominator != 1 else []
    for s, e in sorted(factor.monomial.items()):
        if e < 0:
            den.append(sym_tex(s, -e))
    ns = _join_tex(num)
    if not den:
        return sign + ns
    ds = _join_tex(den)
    if len(den) == 1 and r.denominator != 1 and len(num) == 1:
        return "%s\\frac{%s}%s" % (sign, ns, ds)        # \frac{\epsilon^2}4
    return "%s\\frac{%s}{%s}" % (sign, ns, ds)


def _join_tex(parts):
    """concatenate TeX factors, a space where a control word would run into a letter"""
    s = ""
    for p in parts:
        if s and s[-1].isalpha() and s.rsplit("\\", 1)[-1].isalpha() and p[0].isalpha():
            s += " "
        s += p
    return s


def weight_tex(points, d):
    ws = [d["points"][pc]["weight"] for pc in points]
    return "".join(w for w in ws if w != "1")


def legs_tex(e, d):
    """eta^k (xi.xi)^m from the legs and pairs of a local element"""
    fields = [f for f, _ in e["legs"]]
    k = fields.count("e")
    nx = fields.count("x")
    if nx % 2 or len(e["pairs"]) != nx // 2:
        raise SystemExit("elements.py: the xi legs of a local vertex must be paired")
    parts = []
    if k:
        parts.append("\\eta" if k == 1 else "\\eta^%d" % k)
    if nx:
        parts.append("\\xi\\cdot\\xi" if nx == 2 else "(\\xi\\cdot\\xi)^%d" % (nx // 2))
    return "\\,".join(parts)


def local_term_tex(e, d):
    """eps^o r int weight legs"""
    if len(e["points"]) != 1 or e["links"]:
        raise SystemExit("elements.py: %s is not a local vertex" % e)
    w = weight_tex(e["points"], d)
    body = legs_tex(e, d)
    sep = "\\," if w and w[-1].isalpha() else ""
    return coefficient_tex(e["factor"], e["order"]) + _join_tex(["\\int", w + sep + body])


def jacobian_term_tex(e, d, formula):
    """the element in the notation of the formula's insertions: sum over indices of the word, times q^m"""
    ins = formula["insertions"]
    word = e["word"]
    nB = sum(1 for e2 in formula["matrix"] for a in e2["atoms"] if ins[a]["sign"] < 0
             for ch in word if ch == e2["word"])
    pre = coefficient_tex(e["factor"], e["order"], (-1) ** nB)
    if not word:
        return pre + "\\,q" + ("" if e["q"] == 1 else "^%d" % e["q"])
    bym = {m["word"]: m for m in formula["matrix"]}
    L = len(word)
    g = GREEK[:L]
    latin = ["b", "b'", "b''", "b'''"]
    body, used_latin = [], []
    nc = 0
    for t, ch in enumerate(word):
        m = bym[ch]
        lft, rgt = g[t], g[(t + 1) % L]
        if len(m["atoms"]) == 1:
            body.append("%s_{%s%s}" % (m["atoms"][0], lft, rgt))
        else:
            b = latin[nc]
            nc += 1
            used_latin.append(b)
            body.append("%s_{%s %s}%s_{%s %s}" % (m["atoms"][0], lft, b, m["atoms"][1], rgt, b))
    sub = "".join(g) + ("," + ",".join(used_latin) if used_latin else "")
    q = "" if not e["q"] else ("\\,q" if e["q"] == 1 else "\\,q^%d" % e["q"])
    return "%s\\sum_{%s}%s%s" % (pre, sub, "".join(body), q)


def signed_sum_tex(members):
    """[(order, Fraction coefficient of |common|, symbol)] -> (overall sign, 'eps^a c_1-eps^b c_2+...')"""
    members = sorted(members)
    first = members[0][1]
    overall = "-" if first < 0 else ""
    parts = []
    for i, (o, c, s) in enumerate(members):
        c = c * (-1 if first < 0 else 1)
        if c not in (1, -1):
            raise SystemExit("elements.py: a grouped term with coefficient %s" % c)
        parts.append(("" if i == 0 else "+" if c > 0 else "-") + ("-" if i == 0 and c < 0 else "") + eps(o) + TEX[s])
    return overall, "".join(parts)


def mass_group_tex(els, d):
    """the c_k rho/2 counterterms of one glyph: pairs (eta eta, xi.xi) per order with one common factor"""
    byorder = {}
    for eid, e in els.items():
        if e["points"] != ["1"] or len(e["legs"]) != 2 or e["links"]:
            raise SystemExit("elements.py: %s does not fit the mass-counterterm row" % eid)
        byorder.setdefault(e["order"], []).append(e)
    members, common = [], None
    for o, pair in sorted(byorder.items()):
        fields = sorted("".join(f for f, _ in e["legs"]) for e in pair)
        if fields != ["ee", "xx"] or pair[0]["factor"].terms() != pair[1]["factor"].terms():
            raise SystemExit("elements.py: order %d: the eta eta and xi.xi counterterms must come with equal factors"
                             % o)
        f = pair[0]["factor"]
        if f.N != {0: Fraction(1)} or len(f.monomial) != 1 or list(f.monomial.values()) != [1]:
            raise SystemExit("elements.py: order %d: a counterterm factor is a rational times one symbol" % o)
        r = abs(f.rational)
        if common is None:
            common = r
        elif common != r:
            raise SystemExit("elements.py: the counterterms do not share a rational factor")
        members.append((o, f.rational / r, list(f.monomial)[0]))
    sign, body = signed_sum_tex(members)
    pre = "" if common == 1 else "\\frac%s%s" % (_den(common.numerator), _den(common.denominator))
    return "%s%s(%s)\\int(\\eta^2+\\xi\\cdot\\xi)" % (sign, pre, body)


def linear_group_tex(els, d, formula):
    """the linear terms of one glyph: at order 1 the three pieces of eps int j_1 eta (checked against the paper's
    definition j_1 = c_1 Phi - Lap Phi/A + (N-1) Phi/I_2), above it the counterterm pieces -(eps^3 c_2 - ...)"""
    first, rest = {}, []
    for eid, e in els.items():
        if len(e["legs"]) != 1 or e["legs"][0][0] != "e":
            raise SystemExit("elements.py: %s does not fit the linear-source row" % eid)
        if e["order"] == 1:
            first[eid] = e
        else:
            rest.append(e)
    got = {}
    for eid, e in first.items():
        got.setdefault((tuple(e["points"]), tuple(sorted(e["links"]))), []).append(e["factor"].terms())
    expected = {(("Phi",), ()): [{(0, (("c1", 1),)): Fraction(1)}, {(0, (("I2", -1),)): Fraction(-1),
                                                                        (1, (("I2", -1),)): Fraction(1)}],
                (("ddPhi",), ((0, 0, "mu"),)): [{(0, (("A", -1),)): Fraction(-1)}]}
    if {k: sorted(v, key=repr) for k, v in got.items()} != {k: sorted(v, key=repr) for k, v in expected.items()}:
        raise SystemExit("elements.py: the order-1 linear elements are not eps int j_1 eta with "
                         "j_1 = c_1 Phi - Lap Phi/A + (N-1) Phi/I_2: %s" % got)
    members = []
    for e in rest:
        f = e["factor"]
        if e["points"] != ["Phi"] or e["links"] or abs(f.rational) != 1 or f.N != {0: Fraction(1)} \
                or len(f.monomial) != 1 or list(f.monomial.values()) != [1]:
            raise SystemExit("elements.py: a linear counterterm is +-c_k on a Phi point")
        members.append((e["order"], f.rational, list(f.monomial)[0]))
    sign, body = signed_sum_tex(members)
    return "\\epsilon\\int j_1\\eta%s(%s)\\int\\Phi\\,\\eta" % (sign or "+", body)


def constants_tex(d):
    c = d["constants"]
    members, common = [], None
    for t in c["terms"]:
        f = t["factor"]
        syms = [s for s in f.monomial if s != "I2"]
        if f.monomial.get("I2") != 1 or len(syms) != 1 or f.monomial[syms[0]] != 1 or f.N != {0: Fraction(1)}:
            raise SystemExit("elements.py: a constant is a rational times c_k I_2")
        r = abs(f.rational)
        if common is None:
            common = r
        elif r != common:
            raise SystemExit("elements.py: the constants do not share a rational factor")
        members.append((t["order"], f.rational / r, syms[0]))
    sign, body = signed_sum_tex(members)
    pre = "" if common == 1 else "\\frac%s%s" % (_den(common.numerator), _den(common.denominator))
    return c["leading"]["table"], "%s%s(%s)I_2" % (sign or "+", pre, body)


def source_tex(s, d):
    if s.get("bilocal"):
        a, b, link = s["bilocal"]
        sa = d["sources"][a]
        fld = d["fields"][sa["legs"][0][0]]["name"]
        idx = "_%s" % sa["external_index"] if sa.get("external_index") else ""
        return "\\iint%s\\,\\%s%s(x)\\,\\%s%s(y)" % (d["lines"][link]["weight"], fld, idx, fld, idx)
    w = weight_tex(s["points"], d)
    f, _ = s["legs"][0]
    leg = "\\" + d["fields"][f]["name"] + ("_%s" % s["external_index"] if s.get("external_index") else "")
    sep = "\\," if w and w[-1].isalpha() else ""
    return _join_tex(["\\int", w + sep + leg])


def el(page):
    return "\\el%d" % page if page < 10 else "\\el{%d}" % page


def wrap(line):
    """break a row at the last space before WIDTH, continuation indented (the paper's source style)"""
    out = []
    while len(line) > WIDTH:
        k = line.rfind(" ", 0, WIDTH + 1)
        if k <= 0:
            break
        out.append(line[:k])
        line = "  " + line[k + 1:]
    out.append(line)
    return "\n".join(out)


def row(page, text, formula=False):
    return wrap("%s & %s{%s}\\\\" % (el(page), "\\fterm" if formula else "\\term", text))


def table_body(d):
    els = d["elements"]
    formulas = d.get("formulas", {})
    L = ["\\begin{tabular*}{\\textwidth}{@{}l@{\\vline}l@{}}", "\\hline\\hline", "\\half{%",
         "\\multicolumn{2}{l}{Propagators}\\\\"]
    for lid, l in d["lines"].items():
        if "table" in l:
            L.append(row(l["glyph"], l["table"]))
    L += ["\\hline", "\\multicolumn{2}{l}{Jacobian}\\\\"]
    gen = {eid: e for eid, e in els.items() if e.get("generated_by")}
    shown = sorted((e["glyph"], eid) for eid, e in gen.items() if "glyph" in e and e["order"] == 2)
    for page, eid in shown:
        L.append(row(page, jacobian_term_tex(gen[eid], d, formulas[gen[eid]["generated_by"]]), True))
    kmax = d["expansion"]["max_order"]
    counts = [sum(1 for e in gen.values() if e["order"] == k) for k in range(3, kmax + 1)]
    pages = sorted(set(e["glyph"] for e in gen.values() if e["order"] >= 3 and "glyph" in e))
    if len(pages) != 1:
        raise SystemExit("elements.py: the Jacobian elements of order >= 3 share one glyph")
    L.append(row(pages[0], "The terms of order $\\epsilon^k$ of $\\ln|\\det J|$, $k=3$ to %d (%s and %d of them): a "
                 "power of $q$ times at most one trace of a word in $B$ and $cc^T$, with $k$ points"
                 % (kmax, ", ".join(str(c) for c in counts[:-1]), counts[-1])))
    L.append("\\hline")
    lead, rest = constants_tex(d)
    L.append("\\multicolumn{2}{l}{\\rule[-2.2ex]{0pt}{6ex}Constant: $\\displaystyle%s\n  %s$}\\\\" % (lead, rest))
    L += ["}&\\half{%", "\\multicolumn{2}{l}{Local vertices}\\\\"]
    bypage = {}
    for eid, e in els.items():
        if not e.get("generated_by") and "glyph" in e:
            bypage.setdefault(e["glyph"], {})[eid] = e
    # the order-1 Jacobian elements share the glyph of the linear terms
    for eid, e in gen.items():
        if "glyph" in e and e["glyph"] in bypage:
            bypage[e["glyph"]][eid] = e
    for page in sorted(bypage):
        grp = bypage[page]
        if len(grp) == 1:
            L.append(row(page, local_term_tex(list(grp.values())[0], d), True))
        elif all(len(e["legs"]) == 1 for e in grp.values()):
            L.append(row(page, linear_group_tex(grp, d, formulas["logdet"]), True))
        else:
            L.append(row(page, "$\\displaystyle%s$, dashed legs for $\\xi\\cdot\\xi$" % mass_group_tex(grp, d)))
    L += ["\\hline", "\\multicolumn{2}{l}{Sources}\\\\"]
    spage = {}
    for sid, s in d["sources"].items():
        spage.setdefault(s["glyph"], []).append(s)
    for page in sorted(spage):
        ss = spage[page]
        if len(ss) == 1:
            L.append(row(page, source_tex(ss[0], d), True))
        elif len(ss) == 2 and ss[1].get("bilocal"):
            L.append(row(page, "$\\displaystyle%s$, and the same for the $\\xi_a$" % source_tex(ss[0], d)))
        elif len(ss) == 2:
            L.append(row(page, "$\\displaystyle%s$; dashed, $\\displaystyle%s$" % (source_tex(ss[0], d),
                                                                                  source_tex(ss[1], d))))
        else:
            raise SystemExit("elements.py: more than two sources on glyph %d" % page)
    L += ["}\\\\", "\\hline\\hline", "\\end{tabular*}"]
    return "\n".join(L) + "\n"


def main(argv):
    rules, out = RULES, OUT
    it = iter(argv)
    for x in it:
        if x == "--rules":
            rules = next(it)
        elif x == "--out":
            out = next(it)
        else:
            raise SystemExit(__doc__)
    d = RU.load(rules)
    check_formula(d)
    head = ("% generated/elements.tex -- body of the table of the elements (the elements of the graphs around the instanton and "
            "their terms in -S).\n% WRITTEN BY instanton/elements.py (make -C instanton) from " + os.path.relpath(rules, ROOT)
            + ": do not edit by hand; the glyph pages are those of figures/elements.mp.\n")
    body = table_body(d)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        fh.write(head + body)
    print("elements.py: %s written (%d rows)" % (os.path.relpath(out), body.count("\\\\\n")))


if __name__ == "__main__":
    main(sys.argv[1:])

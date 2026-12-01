#!/usr/bin/env python3
# gsums.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The general sums of an order (rebar-forge.groups --classes TABLE --order ORDER --gsums FILE): partial files of
# disjoint sets of classes added into one, a summary of such files, and the sums of an order with every symbol but
# one dimension fixed, in the form of the engine's --sums that rg.py reads; and an order file in that form kept in the
# repository, checked and unpacked.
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
"""gsums.py -- add the general sums of disjoint sets of classes of one order, summarize them, or fix their symbols.

usage: gsums.py merge OUT IN ...   the sums of the files IN (.json, or .json.xz) into OUT
       gsums.py info IN ...        per file: group, order, classes, failed classes, components, lines
       gsums.py order IN OUT (--model MODEL | --var X [--set NAME=VALUE ...] [--name NAME])
                                   the sums of IN with every symbol but the dimension X and the couplings fixed, as an
                                   order file of rg.py (OUT, build/<model>/<order>.json)
       gsums.py stored IN OUT --model MODEL
                                   a stored order file IN (.json.xz) of a model with a counter, checked, into OUT

A file of rebar-forge.groups --gsums has five lines: the group (name, file, the values given to --set, symbols, basis,
structures), the order (kind, L, V), the lines of the class table read ("lines", ranges), the classes summed and the
failed ones ([line, Nickel index, reason]), the index (per component [t, exponent of each symbol]), the sums and the
upper triangle of the covariance (row by row, in the order of the index).  merge refuses files of another group,
group file, --set, order or symbol set; it adds the sums and the covariances component by component (the union of
the components, compensated sums in double precision), concatenates the classes, keeps as failed only the classes no
other file summed, and refuses a line summed by two files (the sets of classes must be disjoint).  Nothing is ever
subtracted.  A file without "set" (written before the header recorded it) counts as one without --set.

order: the couplings are the two of the model file ("couplings", u and v: the power of the first is V - k, k that of
the second), X its variable and the fixed symbols its "fixed" (with --model; models/<MODEL>.json, rg.load_model), or
those given.  A symbol already fixed by the engine's --set must have the same value; every other symbol must be one of
the couplings, X or fixed.  Each component [t, e] goes to [t, k, j] (j the exponent of X) times the product of the
fixed values to their exponents (rounded once to double); the terms of every sum and of every entry of the full
covariance are added exactly and rounded once (math.fsum).  OUT is the layout of the engine's --sums (one line
of header, then index, sum, cov) with "checks" empty, "m" if m is fixed, "fixed" (every value fixed, by the engine or
here) and "from" (the source).  A file with failed classes is refused: complete it first (interp.py batch).

stored: an order file of a model with a counter kept in the repository, xz-compressed
(../results/checks/groups/orders/<model>/<order>.json.xz: the engine's --sums with --model, made elsewhere in chunks
of classes whose files were added), as the Makefile takes it for build/<model>/<order>.json: it must be the order of
its name, made with the counter and the value of m of the model, with no class failed and every class passing every
exact check; it is written to OUT as it was received."""
import json
import math
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("group", "file", "set", "symbols", "kind", "L", "V")


def opened(path):
    """a file of sums, xz-compressed if its name ends in .xz"""
    if path.endswith(".xz"):
        import lzma
        return lzma.open(path, "rt")
    return open(path)


def head(path):
    """the first three lines of a file (all but the index, sums and covariance) as a dict, with the index"""
    with opened(path) as fh:
        lines = [fh.readline() for _ in range(3)]
    h = json.loads(lines[0] + lines[1] + lines[2].rstrip().rstrip(",") + "}")
    h.setdefault("set", {})
    h["path"] = path
    return h


def numbers(path):
    """(sum, cov) of a file, lists of floats"""
    with opened(path) as fh:
        for _ in range(3):
            fh.readline()
        s, c = fh.readline(), fh.readline()
    return json.loads(s[s.index("["):s.rindex("]") + 1]), json.loads(c[c.index("["):c.rindex("]") + 1])


def write(out, g, h, lines, classes, failed, index, S, C):
    """a file of general sums (the five lines of the engine), written atomically: group g, order h"""
    with open(out + ".tmp", "w") as fh:
        fh.write("{%s, %s, \"set\": %s, %s, \"basis\": %s, \"structures\": %s,\n" % tuple(
            ["\"%s\": %s" % (k, json.dumps(h[k])) for k in ("group", "file")] + [json.dumps(h["set"])]
            + ["\"symbols\": %s" % json.dumps(h["symbols"])] + [json.dumps(g["basis"]),
                                                                 json.dumps(g.get("structures", []))]))
        fh.write(" \"kind\": %s, \"L\": %d, \"V\": %d, \"lines\": %s, \"classes\": %d, \"failed\": %s,\n" % (
            json.dumps(h["kind"]), h["L"], h["V"], json.dumps(lines), classes, json.dumps(failed)))
        fh.write(" \"index\": %s,\n" % json.dumps([list(k) for k in index]))
        fh.write(" \"sum\": [%s],\n" % ", ".join(repr(x) for x in S))
        fh.write(" \"cov\": [%s]}\n" % ", ".join(repr(x) for x in C))
    os.replace(out + ".tmp", out)


def merge(out, paths):
    heads = [head(p) for p in paths]
    ref = heads[0]
    for h in heads[1:]:
        for k in KEYS:
            if h[k] != ref[k]:
                raise SystemExit("gsums.py: %s and %s differ in %s (%r, %r)" % (ref["path"], h["path"], k, ref[k],
                                                                                  h[k]))
    based = [h for h in heads if h["basis"] is not None]
    for h in based[1:]:
        if (h["basis"], h["structures"]) != (based[0]["basis"], based[0]["structures"]):
            raise SystemExit("gsums.py: %s and %s are on different bases" % (based[0]["path"], h["path"]))
    # the classes: a failed one stays failed unless another file summed it; no line is summed twice
    ranges = sorted((a, b, i) for i, h in enumerate(heads) for a, b in h["lines"])
    failed = [set(f[0] for f in h["failed"]) for h in heads]
    for x in range(len(ranges)):
        a, b, i = ranges[x]
        for y in range(x + 1, len(ranges)):
            c, d, j = ranges[y]
            if c > b:
                break
            for line in range(max(a, c), min(b, d) + 1):
                if line not in failed[i] and line not in failed[j]:
                    raise SystemExit("gsums.py: line %d summed by %s and %s" % (line, heads[i]["path"],
                                                                                  heads[j]["path"]))
    left = []
    for i, h in enumerate(heads):
        for f in h["failed"]:
            if not any(a <= f[0] <= b and f[0] not in failed[k] for a, b, k in ranges if k != i):
                left.append(f)
    left = sorted(dict((f[0], f) for f in left).values())
    lines = []
    for a, b, _ in ranges:
        if lines and a <= lines[-1][1] + 1:
            lines[-1][1] = max(lines[-1][1], b)
        else:
            lines.append([a, b])
    # the components and the compensated sums (Neumaier)
    index = sorted(set(tuple(k) for h in heads for k in h["index"]))
    pos = {k: i for i, k in enumerate(index)}
    U = len(index)
    off = [a * U - a * (a - 1) // 2 for a in range(U)]
    S, Sc = [0.0] * U, [0.0] * U
    C, Cc = [0.0] * (U * (U + 1) // 2), [0.0] * (U * (U + 1) // 2)
    for h in heads:
        if not h["index"]:
            continue
        s, c = numbers(h["path"])
        m = [pos[tuple(k)] for k in h["index"]]
        n = len(m)
        for a in range(n):
            x, i = s[a], m[a]
            t = S[i] + x
            Sc[i] += (S[i] - t) + x if abs(S[i]) >= abs(x) else (x - t) + S[i]
            S[i] = t
        q = 0
        for a in range(n):
            base = off[m[a]] - m[a]
            for b in range(a, n):
                x, i = c[q], base + m[b]
                q += 1
                t = C[i] + x
                Cc[i] += (C[i] - t) + x if abs(C[i]) >= abs(x) else (x - t) + C[i]
                C[i] = t
    S = [x + y for x, y in zip(S, Sc)]
    C = [x + y for x, y in zip(C, Cc)]
    classes = sum(h["classes"] for h in heads)
    write(out, based[0] if based else ref, ref, lines, classes, left, index, S, C)
    print("%s: %d files, %d classes, %d failed, %d components" % (out, len(paths), classes, len(left), U))


def info(paths):
    for p in paths:
        h = head(p)
        print("%s\t%s%s %s%d\tclasses %d\tfailed %d\tcomponents %d\tlines %s" % (
            p, h["group"], "".join(" %s=%s" % kv for kv in sorted(h["set"].items())), h["kind"], h["L"], h["classes"],
            len(h["failed"]), len(h["index"]), " ".join("%d-%d" % (a, b) for a, b in h["lines"])))


def order(src, out, var, couplings, fixed, name, origin):
    """the order file of rg.py from the general sums src: var the dimension left, couplings (u, v), fixed {symbol:
    Fraction}"""
    h = head(src)
    if h["failed"]:
        raise SystemExit("gsums.py: %s has %d failed classes (interp.py batch completes it)" % (src, len(h["failed"])))
    engine = {s: Fraction(x) for s, x in h["set"].items()}
    for s, x in fixed.items():
        if s in engine and engine[s] != x:
            raise SystemExit("gsums.py: %s was made with %s = %s, not %s" % (src, s, engine[s], x))
    sym = h["symbols"]
    for s in sym:
        if s not in couplings and s != var and s not in fixed:
            raise SystemExit("gsums.py: the symbol %s of %s is neither a coupling, nor %s, nor fixed" % (s, src, var))
    for s in couplings:
        if s not in sym:
            raise SystemExit("gsums.py: %s has no coupling %s" % (src, s))
    iv, ix = sym.index(couplings[1]), (sym.index(var) if var in sym else None)
    s, c = numbers(src)
    idx, fac = [], []
    for comp in h["index"]:
        t, e = comp[0], comp[1:]
        f = Fraction(1)
        for name_, x in zip(sym, e):
            if name_ in fixed:
                f *= fixed[name_] ** x
        idx.append((t, e[iv], e[ix] if ix is not None else 0))
        fac.append(float(f))
    new = sorted(set(idx))
    where = dict((x, i) for i, x in enumerate(new))
    pos = [where[x] for x in idx]
    n, m = len(idx), len(new)
    terms = [[] for _ in range(m)]
    for a in range(n):
        terms[pos[a]].append(s[a] * fac[a])
    cterms = [[] for _ in range(m * m)]
    q = 0                                     # the upper triangle, row by row
    for a in range(n):
        for b in range(a, n):
            x = c[q] * fac[a] * fac[b]
            q += 1
            if x:
                cterms[pos[a] * m + pos[b]].append(x)
                if a != b:
                    cterms[pos[b] * m + pos[a]].append(x)
    if q != len(c):
        raise SystemExit("gsums.py: %s: %d covariances for %d components" % (src, len(c), n))
    S = [math.fsum(x) for x in terms]
    C = [math.fsum(x) for x in cterms]
    allfixed = dict(engine)
    allfixed.update(fixed)
    value = lambda x: int(x) if x.denominator == 1 else str(x)
    with open(out + ".tmp", "w") as fh:
        fh.write("{\"group\": %s, " % json.dumps(name))
        if "m" in allfixed:
            fh.write("\"m\": %s, " % json.dumps(value(allfixed["m"])))
        fh.write("\"kind\": %s, \"L\": %d, \"V\": %d, \"J\": %d, \"classes\": %d, \"failed\": 0, \"checks\": {}, "
                 "\"fixed\": %s, \"from\": %s,\n" % (
                     json.dumps(h["kind"]), h["L"], h["V"], 1 + max([j for t, k, j in new] + [0]), h["classes"],
                     json.dumps({k: value(x) for k, x in sorted(allfixed.items())}),
                     json.dumps({"gsums": os.path.basename(src), "group": h["group"], "file": h["file"],
                                 "variable": var, "model": origin})))
        fh.write(" \"index\": %s,\n" % json.dumps([list(x) for x in new]))
        fh.write(" \"sum\": [%s],\n" % ", ".join(repr(x) for x in S))
        fh.write(" \"cov\": [%s]}\n" % ", ".join(repr(x) for x in C))
    os.replace(out + ".tmp", out)
    print("%s: %d components -> %d (%s; %s free) -> %s" % (
        src, n, m, ", ".join("%s = %s" % (k, x) for k, x in sorted(allfixed.items())) or "nothing fixed", var, out))


def stored(src, out, model):
    """the stored order file src of a model (rg.load_model) with a counter, checked, written to out as received"""
    with opened(src) as fh:
        text = fh.read()
    d = json.loads(text)
    o = os.path.basename(src).split(".")[0]
    counter, m = model.get("make", {}).get("counter"), model["fixed_values"].get("m")
    why = []
    if o not in model["order_list"] or "%s%s" % (d.get("kind"), d.get("L")) != o:
        why.append("not the order %s of the model %s" % (o, model["name"]))
    if d.get("group") != counter or d.get("m") is None or Fraction(str(d["m"])) != m:
        why.append("made with %s at m = %s, the model with %s at m = %s" % (d.get("group"), d.get("m"), counter, m))
    if d.get("failed") != 0 or not d.get("checks") or any(c != [d["classes"], 0] for c in d["checks"].values()):
        why.append("%s classes failed, exact checks %s of %s classes" % (d.get("failed"), json.dumps(d.get("checks")),
                                                                         d.get("classes")))
    if why:
        raise SystemExit("gsums.py: %s: %s: not to be used" % (src, "; ".join(why)))
    with open(out + ".tmp", "w") as fh:
        fh.write(text)
    os.replace(out + ".tmp", out)
    print("%s: %s of %s, %d classes, every exact check passed (%s) -> %s" % (
        src, o, model["name"], d["classes"], ", ".join(sorted(d["checks"])), out))


def main(argv):
    if len(argv) >= 3 and argv[0] == "merge":
        merge(argv[1], argv[2:])
    elif len(argv) >= 2 and argv[0] == "info":
        info(argv[1:])
    elif len(argv) >= 3 and argv[0] == "order":
        src, out, model, var, fixed, name = argv[1], argv[2], None, None, {}, None
        it = iter(argv[3:])
        for a in it:
            if a == "--model":
                model = next(it)
            elif a == "--var":
                var = next(it)
            elif a == "--set":
                k, _, x = next(it).partition("=")
                fixed[k] = Fraction(x)
            elif a == "--name":
                name = next(it)
            else:
                raise SystemExit(__doc__)
        couplings = ["u", "v"]
        if model:
            sys.path.insert(0, HERE)
            import rg
            m = rg.load_model(model)
            if var or fixed:
                raise SystemExit("gsums.py: order takes --model, or --var and --set")
            var, fixed, couplings, name = m["variable"], m["fixed_values"], m["couplings"], name or m["name"]
        if not var:
            raise SystemExit(__doc__)
        order(src, out, var, couplings, fixed, name or head(src)["group"], model)
    elif len(argv) == 5 and argv[0] == "stored" and argv[3] == "--model":
        sys.path.insert(0, HERE)
        import rg
        stored(argv[1], argv[2], rg.load_model(argv[4]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

#!/usr/bin/env python3
# L33_d4plan.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Check L33: every MPF that the GPUs sampled for d4 and every one-point integral of d4, unfolded through the leaf plan
# (the radial tables that replace subtrees of the MPFs), is the integral of the spec or specs whose coefficients it
# carries; the coefficients of each spec reach the registers, table corrections and one-point values of the right
# key; two alterations of the plan are detected by exactly the entries that use them.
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
"""L33 -- the leaf plan of d4 against its specs, and the binding of the coefficients to the registers.

Claim (the independent evaluations and the list of the checks): every sampled MPF
and every radial integral of d4, unfolded, is the integral whose coefficient it carries.

Terms.  Spec: the form 'n|weights|lines|r2|sub|dots' in which the coefficients of d4 name an MPF (instanton/ledger/
d4/inputs/all.txt.xz, by id; check L32 holds them to the list of d4).  Leaf plan (inputs/leafplan-all.txt.xz, the
production bundle's d4/plan.txt; in the public tree its first line, a comment with the command that wrote it,
is rewritten):
T lines 'T k kappa w sl lines nr2 nd kids', each a radial table T<k> that stands
for a point of weight w (with the self-loop sl) tied to its parent by the lines, nr2 factors (x - y)^2 and nd dots,
with the tables kids hanging from it; D lines 'D id w sl', each a one-point integral (a spec computed entirely by
radial quadrature, by integrators/radial).  Unit: an MPF sampled on the GPUs (inputs/units-compact.json.xz: its spec
ids, its production id rep, its reduced key in which tables T<k> replace subtrees).  Unfolding: a table replaced by
the points and lines it stands for, recursively.  Registers: the part's units-*.tsv and stats-*.tsv, one row per list
position (instanton/ledger/README.md).
Inputs: instanton/ledger/orders.json (parts d4 and d4-rsurr2: the SHA-256 of every file read); instanton/ledger/d4:
inputs/leafplan-all.txt.xz, units-compact.json.xz, d4.txt.xz (the production list), all.txt.xz, units-*.tsv,
stats-*.tsv, tablecorr-d4.txt.xz, onept-{h025,h0125,h00625,a129}.txt.xz; d4-rsurr2/inputs/d4-list.txt.xz;
theories/canon.py (the canonical form by individualisation and refinement, as the cross-check).
What runs:
  (a) every file read as orders.json records it (in the public tree, the plan's SHA-256 those of the public file),
      the plan from its second line the bundle's d4/plan.txt (PLAN_REST, the SHA-256 of the bundle's file from
      its second line, recorded here: the first line is the comment that differs);
  (b) the counts: 63143 units carrying 63154 spec ids, all distinct; 30439 D lines; units' and D lines' ids partition
      the 93593 specs; units numbered 0..63142, tables 0..10482, each used by a unit or a D line;
  (c) the binding: the production list and the part's units-*.tsv have the same rows in the same order; the reps are
      distinct, they are the list's ids and each is one of its unit's spec ids; the unit's key is the list's key and
      the tsv's key of its rep; the tsv's points and class are those of the key; stats-*.tsv has a row per position;
      tablecorr-d4 holds exactly the reps, with their class; the four one-point files hold exactly the D ids; the
      cured part's keys are production ids with their keys and classes; with two reps' tsv keys swapped in memory,
      exactly those two units are flagged;
  (d) the canonical forms on 1500 specs relabelled at random (points permuted, lines shuffled): unchanged;
  (e) every D line, unfolded, isomorphic to the spec of its id;
  (f) every unit's key, unfolded (its own points, lines, r2, subG0 and dots kept, each table attached at its point),
      isomorphic to the spec of each of its ids;
      (e) and (f) by two canonical forms: the smallest relabelling within the classes of two rounds of colour
      refinement (cached by key, as a SHA-256 of the form), and theories/canon.py on every key (uncached), which must
      give the same verdict every time;
  (g) the census of the six leaf types that no other check compares directly (weight 1 through L+LT, Y(LLT)
      or Y(TTT); Phi through LT; xdPhi^2 and xdPhi^3 through L): their users, all among those that pass (printed);
  (h) the alterations: the line L of the table with an L line and the most users made LT, and the last kid of the
      table with kids and the most users (another) dropped; with each, exactly the units and D lines that use the
      table (directly or through other tables) fail (e), (f) (by the cached canonical form).
PASS: (a) to (f) and (h) as stated.  About 8 minutes on one core, 0.2 GB.
"""
import collections
import hashlib
import itertools
import json
import lzma
import math
import os
import random
import resource
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CLAIM = ("every sampled MPF and every radial integral of d4, unfolded through the leaf plan, is the integral of the "
         "specs whose coefficients it carries, and the coefficients reach the registers of the right key; two "
         "alterations of the plan are detected by exactly their users (the independent evaluations, the list of the checks)")
QUICK = False
LEDGER = os.path.join(C.ROOT, "instanton", "ledger")
P4 = os.path.join(LEDGER, "d4")
# the SHA-256 of the bundle's d4/plan.txt (324a2955...) without its first line, a comment, which the public plan
# rewrites
PLAN_REST = "1f5406a8add859ea65d521b17fb4c9fad61f7d57fc634f55810e6b5d69f90676"
CAP = 200000
T0 = time.time()
BAD = []
CN = C.load("rebar_canon", os.path.join(C.ROOT, "theories", "canon.py"))


def say(s=""):
    print(s)
    sys.stdout.flush()


def stamp(what):
    say("[%6.0f s, %4.0f MB] %s" % (time.time() - T0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                                    what))


def claim(step, ok, text):
    if not ok:
        BAD.append(step)
    say("  %s (%s) %s" % ("ok  " if ok else "FAIL", step, text))
    return ok


# --------------------------------------------------------------------------------------- the plan, unfolded
def read_plan(fn):
    T, D = {}, {}
    with lzma.open(fn, "rt") as fh:
        for line in fh:
            f = line.split()
            if not f or f[0].startswith("#"):
                continue
            if f[0] == "T":
                T[int(f[1])] = dict(kappa=int(f[2]), w=f[3], sl=f[4], lines=f[5].split(","), nr2=int(f[6]),
                                    nd=int(f[7]), kids=[] if f[8] == "-" else [int(x) for x in f[8].split(",")])
            elif f[0] == "D":
                D[int(f[1])] = dict(w=f[2], sl=f[3])
    return T, D


def split_w(w):
    """(the weight's factors without the tables, the tables' ids)"""
    fac = w.split("*") if w and w != "1" else []
    return [x for x in fac if not x.startswith("T")], [int(x[1:]) for x in fac if x.startswith("T")]


def attach(T, W, E, R2, DOT, parent, ks):
    """the tables ks attached at point parent: per table a new point (its weight without tables, its self-loop), its
    lines to the parent, nr2 factors r2 and nd dots, then its kids and the tables of its own weight"""
    for k in ks:
        t = T[k]
        fac, k2 = split_w(t["w"])
        j = len(W)
        W.append("*".join(fac) if fac else "1")
        if t["sl"] != "-":
            E.append("%d-%d%s" % (j, j, t["sl"]))
        for ln in t["lines"]:
            E.append("%d-%d%s" % (parent, j, ln))
        R2.extend(["%d-%d" % (parent, j)] * t["nr2"])
        DOT.extend(["%d.%d" % (parent, j)] * t["nd"])
        attach(T, W, E, R2, DOT, j, t["kids"] + k2)


def unfold_d(T, w, sl):
    """the whole key of 'D w sl'"""
    fac, kids = split_w(w)
    W, E, R2, DOT = ["*".join(fac) if fac else "1"], [], [], []
    if sl != "-":
        E.append("0-0%s" % sl)
    attach(T, W, E, R2, DOT, 0, kids)
    return "%d|%s|%s|%s|0|%s" % (len(W), ";".join(W), ",".join(E), ",".join(R2), ",".join(DOT))


def unfold_key(T, key):
    """the whole key of a unit's key: its own points, lines, r2, subG0 and dots, each table attached at its point"""
    f = key.split("|")
    n = int(f[0])
    ws = f[1].split(";")
    if len(ws) != n:
        raise ValueError("key %s: %d weights for %d points" % (key, len(ws), n))
    W, pend = [], []
    for w in ws:
        fac, ks = split_w(w)
        W.append("*".join(fac) if fac else "1")
        pend.append(ks)
    E = [e for e in f[2].split(",") if e]
    R2 = [e for e in f[3].split(",") if e] if len(f) > 3 else []
    DOT = [e for e in f[5].split(",") if e] if len(f) > 5 else []
    for i in range(n):
        attach(T, W, E, R2, DOT, i, pend[i])
    return "%d|%s|%s|%s|%s|%s" % (len(W), ";".join(W), ",".join(E), ",".join(R2), f[4] if len(f) > 4 else "0",
                                  ",".join(DOT))


def tables_of_w(T, w):
    """every table in the unfolding of a weight (with multiplicity)"""
    out = []

    def rec(ks):
        for k in ks:
            out.append(k)
            rec(T[k]["kids"] + split_w(T[k]["w"])[1])
    rec(split_w(w)[1])
    return out


# ------------------------------------------------------------------------------------- the canonical forms
def norm_w(w):
    out = []
    for x in (w.split("*") if w != "1" else []):
        if len(x) == 4 and x.startswith("Phi") and x[3].isdigit():
            out += ["Phi"] * int(x[3])
        else:
            out.append(x)
    return tuple(sorted(out))


def parse_key(key):
    """(points, weight multisets, {(i, j): the sorted labels between them: L:<type>, r2, dot}, subG0)"""
    f = key.split("|")
    n = int(f[0])
    W = [norm_w(w) for w in f[1].split(";")]
    E = collections.defaultdict(list)
    for e in (f[2].split(",") if f[2] else []):
        a, rest = e.split("-")
        k = 0
        while rest[k].isdigit():
            k += 1
        i, j = int(a), int(rest[:k])
        E[(min(i, j), max(i, j))].append("L:" + rest[k:])
    for e in (f[3].split(",") if len(f) > 3 and f[3] else []):
        i, j = (int(x) for x in e.split("-"))
        E[(min(i, j), max(i, j))].append("r2")
    for e in (f[5].split(",") if len(f) > 5 and f[5] else []):
        i, j = (int(x) for x in e.split("."))
        E[(min(i, j), max(i, j))].append("dot")
    return n, W, {k: tuple(sorted(v)) for k, v in E.items()}, f[4] if len(f) > 4 else "0"


STAT = collections.Counter()
CACHE = {}


def form_refined(key):
    """the smallest relabelling of the key's labelled multigraph, the points permuted within the classes of two rounds
    of colour refinement; beyond CAP permutations theories/canon.py instead"""
    n, W, E, sub = parse_key(key)
    nbr = [[] for _ in range(n)]
    for (a, b), v in E.items():
        nbr[a].append((v, b))
        if a != b:
            nbr[b].append((v, a))
    inv = [(W[i], tuple(sorted(v for (a, b), v in E.items() if i in (a, b)))) for i in range(n)]
    for _ in range(2):
        inv = [(W[i], tuple(sorted((v, inv[j]) for v, j in nbr[i]))) for i in range(n)]
    groups = collections.defaultdict(list)
    for i in range(n):
        groups[inv[i]].append(i)
    nperm = 1
    for g in groups.values():
        nperm *= math.factorial(len(g))
    STAT["perm<=%d" % (1 if nperm <= 1 else 24 if nperm <= 24 else 720 if nperm <= 720 else 40320 if nperm <= 40320
                       else CAP)] += 1
    if nperm > CAP:
        STAT["fallback"] += 1
        return ("C", sub, form_canon(n, W, E))
    best = None
    for perms in itertools.product(*(itertools.permutations(groups[g]) for g in sorted(groups))):
        lab = {}
        for p in perms:
            for i in p:
                lab[i] = len(lab)
        form = (tuple(W[i] for i in sorted(lab, key=lab.get)),
                tuple(sorted((min(lab[a], lab[b]), max(lab[a], lab[b]), v) for (a, b), v in E.items())), sub)
        if best is None or form < best:
            best = form
    return ("P", best)


def form_canon(n, W, E):
    """theories/canon.py: point label (weight multiset, its self-loops' labels), edge label the labels between two"""
    return CN.canonical([(W[i], E.get((i, i), ())) for i in range(n)], [(a, b, v) for (a, b), v in E.items() if a != b])


def digest(key):
    """the cached canonical form, as the SHA-256 of its repr"""
    d = CACHE.get(key)
    if d is None:
        d = CACHE[key] = hashlib.sha256(repr(form_refined(key)).encode()).digest()
    return d


def cross(key):
    """the cross-check, uncached"""
    n, W, E, sub = parse_key(key)
    return (sub, form_canon(n, W, E))


def same(k1, k2, check=True):
    """the verdict of the cached form; with check, theories/canon.py's too, which must agree"""
    a = digest(k1) == digest(k2)
    if check:
        b = cross(k1) == cross(k2)
        STAT["compared"] += 1
        if a != b:
            STAT["DISAGREE"] += 1
    return a


# ------------------------------------------------------------------------------------------------ the inputs
def files_check(O):
    P = O["parts"]["d4"]
    recs = [(P["list"]["file"], P["list"]["sha256"])] + \
        [(P["inputs"][k]["file"], P["inputs"][k]["sha256"]) for k in ("plan", "units", "specs")] + \
        [(f["name"], f["sha256"]) for f in P["files"]] + [(P["tablecorr"]["file"], P["tablecorr"]["sha256"])] + \
        [(P["onept"][t]["file"], P["onept"][t]["sha256"]) for t in ("h025", "h0125", "h00625", "a129")]
    bad = [f for f, s in recs if C.sha256(os.path.join(P4, f)) != s]
    Pc = O["parts"]["d4-rsurr2"]
    if C.sha256(os.path.join(LEDGER, "d4-rsurr2", Pc["list"]["file"])) != Pc["list"]["sha256"]:
        bad.append("d4-rsurr2/" + Pc["list"]["file"])
    with lzma.open(os.path.join(P4, P["inputs"]["plan"]["file"]), "rb") as fh:
        data = fh.read()
    plan = hashlib.sha256(data).hexdigest()
    rest = hashlib.sha256(data[data.index(b"\n") + 1:]).hexdigest()
    okp = plan == P["inputs"]["plan"]["sha256_source"] and rest == PLAN_REST
    claim("a", not bad and okp, "%d files as orders.json records them (%d differ %s); the plan decompressed %s... = "
          "orders.json's, from its second line the bundle's d4/plan.txt: %s"
          % (len(recs) + 1, len(bad), bad[:3], plan[:12], okp))
    return P, Pc


def read_list(fn):
    rows = []
    with lzma.open(fn, "rt") as fh:
        for line in fh:
            f = line.split()
            if f and not f[0].startswith("#"):
                rows.append((int(f[0]), f[1], f[2], f[3], f[4]))
    return rows


def read_tsv(P):
    rows, per = [], []
    for fe in P["files"]:
        if not fe["name"].startswith("units-"):
            continue
        n = 0
        with open(os.path.join(P4, fe["name"])) as fh:
            head = fh.readline().rstrip("\n").split("\t")
            if head != ["id", "cls", "budget", "cmax", "key", "C", "points"]:
                raise SystemExit("%s: header %s" % (fe["name"], head))
            for line in fh:
                f = line.rstrip("\n").split("\t")
                rows.append((int(f[0]), f[1], f[2], f[3], f[4], int(f[5]), int(f[6])))
                n += 1
        per.append((fe["name"], n))
    return rows, per


# ---------------------------------------------------------------------------------------------- the binding
def step_c(P, Pc, UC, PROD, TSV, per, D):
    prod_key = {r[0]: r[4] for r in PROD}
    tsv_key = {r[0]: r[4] for r in TSV}
    claim("c", len(PROD) == len(prod_key) == len(TSV) == len(tsv_key) == len(UC) and
          all(tuple(a) == tuple(b[:5]) for a, b in zip(PROD, TSV)),
          "the production list (%d rows) and units-*.tsv (%d rows: %s) the same rows in the same order, the five "
          "columns verbatim" % (len(PROD), len(TSV), " ".join("%s %d" % x for x in per)))
    reps = [u[2] for u in UC]
    claim("c", len(set(reps)) == len(reps) and set(reps) == set(prod_key) and all(u[2] in u[1] for u in UC),
          "the reps distinct, the list's ids, each one of its unit's spec ids")
    kd = [u[0] for u in UC if u[3] != prod_key[u[2]] or u[3] != tsv_key[u[2]]]
    claim("c", not kd, "every unit's key is the production list's and the tsv's key of its rep: %d differ %s" % (
        len(kd), kd[:5]))
    bad_pts = sum(1 for r in TSV if r[6] != int(r[4].split("|")[0]))
    bad_cls = 0
    for r in TSV:
        n = int(r[4].split("|")[0])
        hasT = any(x.startswith("T") for w in r[4].split("|")[1].split(";") for x in w.split("*"))
        if not r[1].startswith("c%d-" % n) or (("T-" in r[1]) != hasT and "sub" not in r[1]):
            bad_cls += 1
    claim("c", bad_pts == 0 and bad_cls == 0, "the tsv's points and class (c<n>-, T-) those of the key: %d and %d "
          "differ" % (bad_pts, bad_cls))
    nst = []
    for name, n in per:
        with open(os.path.join(P4, name.replace("units-", "stats-"))) as fh:
            nst.append(sum(1 for _ in fh) - 1)
    claim("c", nst == [n for _, n in per], "stats-*.tsv rows per file %s = units-*.tsv's" % nst)
    tc_cls, sec = {}, None
    with lzma.open(os.path.join(P4, P["tablecorr"]["file"]), "rt") as fh:
        for line in fh:
            if line.startswith("## "):
                sec = line[3:].strip()
            elif not line.startswith("#") and line.strip() and sec == "integrals":
                f = line.split()
                tc_cls[int(f[0])] = f[2]
    cls_of = {r[0]: r[1] for r in PROD}
    claim("c", set(tc_cls) == set(reps) and all(tc_cls[i] == cls_of[i] for i in tc_cls),
          "tablecorr-d4: %d units, exactly the reps, with their classes" % len(tc_cls))
    for t in ("h025", "h0125", "h00625", "a129"):
        ids = set()
        with lzma.open(os.path.join(P4, P["onept"][t]["file"]), "rt") as fh:
            for line in fh:
                if not line.startswith("#") and line.strip():
                    ids.add(int(line.split()[0]))
        claim("c", ids == set(D), "onept-%s: %d ids, exactly the D lines" % (t, len(ids)))
    rs = read_list(os.path.join(LEDGER, "d4-rsurr2", Pc["list"]["file"]))
    claim("c", all(prod_key.get(i) == k and cls_of.get(i) == c for i, c, b, m, k in rs),
          "the cured part d4-rsurr2: %d keys, each a production id with its key and class" % len(rs))
    sw = dict(tsv_key)
    a, b = UC[100][2], UC[200][2]
    sw[a], sw[b] = sw[b], sw[a]
    caught = [u[0] for u in UC if u[3] != sw[u[2]]]
    claim("c", caught == [100, 200], "the tsv keys of reps %d and %d swapped in memory: units %s flagged" % (
        a, b, caught))


# ------------------------------------------------------------------------------------------------- the census
SIX = [("1 through L+LT", lambda e: e[2] == "L,LT" and e[0] == ()),
       ("1 through Y(LLT)", lambda e: e[2] == "YLLT" and e[0] == ()),
       ("1 through Y(TTT)", lambda e: e[2] == "YTTT" and e[0] == ()),
       ("Phi through LT", lambda e: e[2] == "LT" and e[0] == ("Phi",)),
       ("xdPhi^2 through L", lambda e: e[2] == "L" and e[0] == ("xdPhi", "xdPhi") and e[4] == 0),
       ("xdPhi^3 through L", lambda e: e[2] == "L" and e[0] == ("xdPhi", "xdPhi", "xdPhi") and e[4] == 0)]


def census(T, users, ures, dres):
    ET = {k: (norm_w("*".join(split_w(t["w"])[0]) or "1"), t["sl"], ",".join(sorted(t["lines"])), t["nr2"], t["nd"])
          for k, t in T.items()}
    say("  %d elementary leaf types (weight without tables, self-loop, lines, nr2, nd) over %d tables" % (
        len(set(ET.values())), len(T)))
    allok = True
    for name, pred in SIX:
        ks = [k for k in T if pred(ET[k])]
        us = set().union(*[users[k] for k in ks]) if ks else set()
        nU = [x[1] for x in us if x[0] == "U"]
        nD = [x[1] for x in us if x[0] == "D"]
        okU, okD = sum(1 for x in nU if ures[x]), sum(1 for x in nD if dres[x])
        allok = allok and okU == len(nU) and okD == len(nD)
        say("  %-18s %4d tables; used by %5d units (%d pass) and %5d D lines (%d pass)" % (
            name, len(ks), len(nU), okU, len(nD), okD))
    return allok


def main():
    O = json.load(open(os.path.join(LEDGER, "orders.json")))
    P, Pc = files_check(O)
    T, D = read_plan(os.path.join(P4, P["inputs"]["plan"]["file"]))
    SPEC = {}
    with lzma.open(os.path.join(P4, P["inputs"]["specs"]["file"]), "rt") as fh:
        for line in fh:
            f = line.split()
            if f and not f[0].startswith("#"):
                SPEC[int(f[0])] = f[1]
    UC = json.load(lzma.open(os.path.join(P4, P["inputs"]["units"]["file"]), "rt"))["units_compact"]
    for u in UC:
        del u[4:]                                 # u, its spec ids, rep, key
    PROD = read_list(os.path.join(P4, P["list"]["file"]))
    TSV, per = read_tsv(P)
    stamp("inputs: %d tables, %d D lines, %d specs, %d units, %d production rows, %d tsv rows" % (
        len(T), len(D), len(SPEC), len(UC), len(PROD), len(TSV)))
    say("(b) the counts")
    ids = [s for u in UC for s in u[1]]
    claim("b", len(UC) == 63143 and len(ids) == len(set(ids)) == 63154 and len(D) == 30439 and
          not (set(ids) & set(D)) and (set(ids) | set(D)) == set(SPEC) and len(SPEC) == 93593 and
          [u[0] for u in UC] == list(range(len(UC))) and sorted(T) == list(range(len(T))) and len(T) == 10483,
          "%d units carrying %d spec ids (%d distinct; %d units with two), %d D lines; %d + %d = %d = the specs (%d), "
          "no id both; units 0..%d, tables 0..%d" % (len(UC), len(ids), len(set(ids)),
                                                    sum(1 for u in UC if len(u[1]) > 1), len(D), len(ids), len(D),
                                                    len(ids) + len(D), len(SPEC), len(UC) - 1, len(T) - 1))
    say("(c) the binding")
    step_c(P, Pc, UC, PROD, TSV, per, D)
    PROD = TSV = None
    say("(d) the canonical forms on random relabellings")
    rng = random.Random(129002)
    nbad = 0
    for i in rng.sample(sorted(SPEC), 1500):
        key = SPEC[i]
        f = key.split("|")
        n = int(f[0])
        perm = list(range(n))
        rng.shuffle(perm)
        ws = f[1].split(";")
        W2 = [None] * n
        for k in range(n):
            W2[perm[k]] = ws[k]

        def mp(e, sep):
            a, rest = e.split(sep)
            k = 0
            while k < len(rest) and rest[k].isdigit():
                k += 1
            return "%d%s%d%s" % (perm[int(a)], sep, perm[int(rest[:k])], rest[k:])
        E2 = [mp(e, "-") for e in f[2].split(",") if e]
        rng.shuffle(E2)
        k2 = "%d|%s|%s|%s|%s|%s" % (n, ";".join(W2), ",".join(E2), ",".join(mp(e, "-") for e in f[3].split(",") if e),
                                    f[4], ",".join(mp(e, ".") for e in f[5].split(",") if e))
        if not same(key, k2):
            nbad += 1
    claim("d", nbad == 0, "1500 specs relabelled at random: both canonical forms unchanged for %d" % (1500 - nbad))
    stamp("(d)")
    say("(e) the D lines unfolded against their specs")
    users = collections.defaultdict(set)
    dres = {}
    for c, did in enumerate(sorted(D)):
        dres[did] = same(unfold_d(T, D[did]["w"], D[did]["sl"]), SPEC[did])
        for k in tables_of_w(T, D[did]["w"]):
            users[k].add(("D", did))
    bd = [d for d in dres if not dres[d]]
    claim("e", not bd, "%d D lines: %d isomorphic to their specs, %d not %s" % (len(dres), len(dres) - len(bd), len(bd),
                                                                              bd[:5]))
    stamp("(e)")
    say("(f) the units unfolded against their specs")
    ures = {}
    for u in UC:
        uk = unfold_key(T, u[3])
        ures[u[0]] = all([same(uk, SPEC[s]) for s in u[1]])
        for w in u[3].split("|")[1].split(";"):
            for k in tables_of_w(T, w):
                users[k].add(("U", u[0]))
    bu = [u for u in ures if not ures[u]]
    claim("f", not bu, "%d units (%d spec ids): %d isomorphic to all their specs, %d not %s" % (
        len(UC), len(ids), len(UC) - len(bu), len(bu), bu[:5]))
    claim("f", all(users[k] for k in T), "every table used by a unit or a D line: %d unused" % sum(
        1 for k in T if not users[k]))
    claim("f", STAT["DISAGREE"] == 0, "the two canonical forms agree on all %d comparisons (%d keys in the cache; "
          "permutations after refinement %s; %d beyond %d)" % (
              STAT["compared"], len(CACHE), " ".join("%s %d" % (k, v) for k, v in sorted(STAT.items())
                                                     if k.startswith("perm")), STAT["fallback"], CAP))
    stamp("(f)")
    say("(g) the census of the six leaf types without a direct comparison in another check")
    census(T, users, ures, dres)
    say("(h) the alterations of the plan")
    base = set(("D", d) for d in dres if not dres[d]) | set(("U", u) for u in ures if not ures[u])

    def pick(pred, avoid=()):
        cand = [k for k in T if pred(T[k]) and k not in avoid and any(x[0] == "U" for x in users[k]) and
                any(x[0] == "D" for x in users[k])]
        cand.sort(key=lambda k: (-len(users[k]), k))
        return cand[0]
    k1 = pick(lambda t: "L" in t["lines"])
    k2 = pick(lambda t: len(t["kids"]) > 0 and k1 not in t["kids"], (k1,))
    okh = True
    for label, k in (("its line L made LT", k1), ("its last kid dropped", k2)):
        TT = dict(T)
        t = dict(T[k])
        if label.startswith("its line"):
            ln = list(t["lines"])
            ln[ln.index("L")] = "LT"
            t["lines"] = ln
        else:
            t["kids"] = t["kids"][:-1]
        TT[k] = t
        fails = set()
        for did in dres:
            if not same(unfold_d(TT, D[did]["w"], D[did]["sl"]), SPEC[did], False):
                fails.add(("D", did))
        for u in UC:
            uk = unfold_key(TT, u[3])
            if not all([same(uk, SPEC[s], False) for s in u[1]]):
                fails.add(("U", u[0]))
        fails -= base
        nU = sum(1 for x in users[k] if x[0] == "U")
        okh = claim("h", fails == users[k], "T%d, %s: %d users (%d units, %d D lines); %d fail now, the users "
                    "exactly: %s" % (k, label, len(users[k]), nU, len(users[k]) - nU, len(fails),
                                     fails == users[k])) and okh
        stamp("(h) T%d" % k)
    C.verdict("L33", not BAD, "%d D lines and %d units (%d spec ids) of d4 unfolded through the leaf plan: all "
              "isomorphic to their specs (two canonical forms, agreeing on %d comparisons); the binding of the units to "
              "the registers, table corrections and one-point files; %s%s" % (
                  len(dres), len(UC), len(ids), STAT["compared"], "the 2 alterations failed by exactly their users"
                  if okh else "AN ALTERATION NOT DETECTED AS IT MUST",
                  "; failed: " + " ".join(sorted(set(BAD))) if BAD else ""))


if __name__ == "__main__":
    main()

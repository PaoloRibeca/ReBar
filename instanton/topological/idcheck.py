#!/usr/bin/env python3
# idcheck.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The tests of the neutral identifier (identifier.py, IDENTIFIER.md) on every term list of the Wick generator, on
# the topological generator's pieces, on the rules file and on the phi^4 lists: the text round trip, the lossless
# mapping from and to the Wick key, the agreement with the canonical form of graphs/bin/topologies as an equivalence
# relation, and the conversion to and from the Nickel index.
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
"""idcheck.py -- the neutral identifier tested on every list.

usage: idcheck.py [--higher DIR] [--pieces FILE] [--rules FILE] [--phi4 FILE] [--topologies BIN] [--loops L2,L4]
  --higher DIR    the term lists of instanton/higher/generate.py all (terms3-wick.json, terms3.json, terms3-red.json,
                  terms3-rotgauss.json, terms3rg.json, terms3rg-red.json, regrouped3-d3.json); default
                  ../generated/higher
  --pieces FILE   topogen.py's output (default build/pieces.json; its topologies-cache.json is read next to it)
  --rules FILE    the instanton rules (default ../../theories/instanton-ON.json); --phi4 FILE the phi^4 rules
  --loops L2,L4   the phi^4 lists tested: graphs/lists/<L>-loop-2 for L <= L2 and <L>-loop-4 for L <= L4 (default 6,5),
                  and the integrator's gamma2_L<L>[_with_selfloops].txt, gamma4_L<L>.txt in the same range

Tests, per list (a line each; the last line is the verdict and the exit status):
  the term lists of generate.py (format rebar-terms 3 / rebar-regrouped 3 of ../higher/termio.py; also the
    components of instanton/data/d2-terms-d3.json.xz, whose gen3 keys are mapped to identifiers first): every colour
    declared in the rules; the identifier is canonical (re-canonicalising its parse gives the same text); identifier
    -> Wick points -> gen3.canon -> identifier gives the text back (lossless, slots included); the identifiers are
    distinct within a piece and order; the identifiers of the bare shapes (every colour forgotten) and the keys of
    graphs/bin/topologies -r -x on the same shapes partition the list alike; for the components of d2 also key ->
    identifier -> key, the same graph (the key itself, or a relabelling of it in gen3.canon's present labelling);
  pieces.json (topogen.py's term list, the same format): the same, plus: per piece and order the identifiers equal
    those of the list of the Wick generator, terms3-wick.json (compare.py's statement without the coefficients); the
    shapes of the terms made of local vertices only are among the topologies of the piece;
  the rules file: the Jacobian elements it lists against gen3.jacobian_terms (ids, orders, factors) to eps^6;
  phi^4: GAU string -> identifier (legs as ext points) injective on each list, partitioned as topologies -r partitions
    the list; identifier -> Nickel index equals gaugraph's; Nickel -> identifier -> Nickel the identity on the
    integrator's lists.
"""
import json
import lzma
import os
import subprocess
import sys
from fractions import Fraction

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
INST = os.path.dirname(HERE)
ROOT = os.path.dirname(INST)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(INST, "higher"))
sys.path.insert(0, os.path.join(ROOT, "theories"))
sys.path.insert(0, os.path.join(ROOT, "graphs", "tools"))
import identifier as ID  # noqa: E402
import rules as RU  # noqa: E402
import gen3  # noqa: E402
import gaugraph  # noqa: E402
import termio  # noqa: E402
import topogen  # noqa: E402

NAME_WICK = {'X': 'X', 'T': 'T', 'S': 'S', 'K00': 'F2', 'KTT': 'F2T', 'Q': 'Q', 'QT': 'QT', 'K000': 'K3',
             'K0TT': 'K3T', 'K0000': 'K4', 'K00TT': 'K4a', 'KTTTT': 'K4T'}
WICK_FILES = ("terms3-wick.json", "terms3.json", "terms3-red.json", "terms3-rotgauss.json", "terms3rg.json",
              "terms3rg-red.json")
FAIL = []


def bad(msg):
    FAIL.append(msg)
    print("  FAIL: " + msg)


def tup(x):
    return tuple(tup(y) for y in x) if isinstance(x, list) else x


def topo_keys(binary, lines, zerolegs):
    """the canonical keys of graphs/bin/topologies -r [-x] for a list of input lines, one per line"""
    if not lines:
        return []
    cmd = [binary, "-r"] + (["-x"] if zerolegs else [])
    p = subprocess.run(cmd, input="\n".join(lines) + "\n", stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True)
    if p.returncode:
        raise RuntimeError("topologies -r: %s" % p.stderr[-500:])
    out = p.stdout.split()
    if len(out) != len(lines):
        raise RuntimeError("topologies -r: %d keys for %d lines" % (len(out), len(lines)))
    return out


def partitions_agree(pairs):
    """pairs (a, b): True iff a determines b and b determines a"""
    ab, ba = {}, {}
    for a, b in pairs:
        ab.setdefault(a, set()).add(b)
        ba.setdefault(b, set()).add(a)
    return all(len(v) == 1 for v in ab.values()) and all(len(v) == 1 for v in ba.values()), len(ab), len(ba)


def shape_test(label, graphs, binary):
    """the shapes of the graphs: identifier.uncoloured against topologies -r -x, as partitions"""
    pairs, skipped = [], 0
    for g in graphs:
        b = ID.bare(g)
        if b is None:
            skipped += 1
            continue
        pairs.append((b, ID.uncoloured(g)))
    keys = topo_keys(binary, [b for b, _ in pairs], True)
    ok, na, nb = partitions_agree(list(zip(keys, [u for _, u in pairs])))
    print("  %s: shapes: %d graphs, %d bare classes (topologies -r -x), %d uncoloured identifiers: %s%s"
          % (label, len(pairs), na, nb, "the same partition" if ok else "DIFFERENT",
             "; %d graphs beyond the limits of topologies, skipped" % skipped if skipped else ""))
    if not ok:
        bad("%s: the shape partitions differ" % label)


def wick_isomorphic(ka, kb):
    """two Wick keys name the same graph: some relabelling of the points of ka gives kb (brute force over the
    permutations within the classes of equal point description; the chains compared as gen._chain_desc does)"""
    from itertools import permutations, product
    da, ea, ra, ca = ka
    db, eb, rb, cb = kb
    n = len(da)
    if sorted(da) != sorted(db) or n != len(db):
        return False
    groups = {}
    for p in range(n):
        groups.setdefault(da[p], []).append(p)
    targets = {}
    for p in range(n):
        targets.setdefault(db[p], []).append(p)
    keys = sorted(groups)
    for combo in product(*[permutations(targets[k]) for k in keys]):
        perm = [0] * n
        for k, ps in zip(keys, combo):
            for src, dst in zip(groups[k], ps):
                perm[src] = dst
        e = tuple(sorted((min(perm[i], perm[j]), max(perm[i], perm[j]), t) for i, j, t in ea))
        r = tuple(sorted((min(perm[i], perm[j]), max(perm[i], perm[j])) for i, j in ra))
        ch = tuple(sorted(_chain_desc(kind, seq, perm) for kind, seq in ca))
        if (e, r, ch) == (eb, rb, cb):
            return True
    return False


def _chain_desc(kind, seq, perm):
    s = tuple((perm[p], nm) for p, nm in seq)
    if kind == "P":
        return ("P", min(s, s[::-1]))
    cands = []
    for r in range(len(s)):
        rot = s[r:] + s[:r]
        cands.append(rot)
        cands.append(rot[::-1])
    return ("C", min(cands))


def connected(g):
    n = len(g.vertices)
    par = list(range(n))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for i, j, c in g.edges:
        par[f(i)] = f(j)
    return n > 0 and len(set(f(i) for i in range(n))) == 1


def wick_terms(path):
    """[(piece, order, identifier)] of a term list or a regrouped list (format 3)"""
    with open(path) as fh:
        d = json.load(fh)
    out = []
    if d.get("format") == "rebar-terms 3":
        for q, byo in d["terms"].items():
            for o, ts in byo.items():
                for t in ts:
                    out.append((q, int(o), t["id"]))
    elif d.get("format") == "rebar-regrouped 3":
        for pc, ts in d["pieces"].items():
            for t in ts:
                out.append((pc, 0, t["id"]))
    else:
        raise ValueError("%s: not a term list of format 3" % path)
    return out


def check_wick(label, terms, rules, binary):
    """the Wick tests on [(piece, order, identifier)]; returns {(piece, order): {identifier}} and the graphs"""
    ids = {}
    graphs = []
    nslots = nmax = 0
    for piece, order, t in terms:
        g = ID.from_text(t)
        ID.validate(g, rules)
        if ID.identifier(g) != t:
            bad("%s: %s is not canonical (its canonical text is %s)" % (label, t, ID.identifier(g)))
        pts, eds, r2 = ID.to_wick(g)
        key = gen3.canon(pts, eds, r2)[0] if pts else ((), (), (), ())   # regroup3.canon_key on a constant
        back = ID.identifier(ID.from_wick_key(key, "sub" in g.decorations))
        if back != t:
            bad("%s: identifier -> key -> identifier changes the graph: %s -> %s -> %s" % (label, t, key, back))
        if any(c == ID.AT for _, _, c in g.edges):
            nslots += 1
        nmax = max(nmax, len(g.vertices))
        ids.setdefault((piece, order), []).append(t)
        graphs.append(g)
    ndup = 0
    for po, ts in ids.items():
        if len(set(ts)) != len(ts):
            ndup += len(ts) - len(set(ts))
            bad("%s: %s: %d identifiers repeated" % (label, po, len(ts) - len(set(ts))))
    print("  %s: %d terms in %d pieces and orders, at most %d vertices, %d with satellite atoms: colours declared, "
          "canonical, identifier -> key -> identifier lossless, %s"
          % (label, len(terms), len(ids), nmax, nslots, "distinct" if not ndup else "%d DUPLICATES" % ndup))
    shape_test(label, graphs, binary)
    return {po: set(ts) for po, ts in ids.items()}, graphs


def check_pieces(path, rules, binary, wick_ids):
    with open(path) as fh:
        d = json.load(fh)
    if d.get("format") != "rebar-terms 3":
        raise ValueError("%s: not a term list of format 3" % path)
    topogen.topo_cache(os.path.join(os.path.dirname(os.path.abspath(path)), "topologies-cache.json"))
    types = topogen.build_types(rules)
    graphs = []
    nterms = 0
    equal = missing = 0
    for name, od in d["terms"].items():
        for o, terms in od.items():
            o = int(o)
            ids = set()
            local = []
            ndisc = 0
            for term in terms:
                t = term["id"]
                g = ID.from_text(t)
                ID.validate(g, rules)
                if ID.identifier(g) != t:
                    bad("pieces %s %d: %s is not canonical" % (name, o, t))
                ids.add(t)
                graphs.append(g)
                nterms += 1
                if not any(c in ("mu", "X2") for _, _, c in g.edges):
                    # a term of local vertices only: its points are the vertices of the topology topogen decorated,
                    # unless a Jacobian q^m element (m points, one vertex of the topology, no links) left the point
                    # graph disconnected
                    if connected(g):
                        local.append(g)
                    else:
                        ndisc += 1
            if len(ids) != len(terms):
                bad("pieces %s %d: %d identifiers for %d terms" % (name, o, len(ids), len(terms)))
            w = wick_ids.get((name, o))
            if w is None:
                missing += 1
                wnote = "no Wick piece"
            elif w == ids:
                equal += 1
                wnote = "= Wick"
            else:
                bad("pieces %s %d: identifiers differ from the Wick list's (%d missing, %d extra)"
                    % (name, o, len(w - ids), len(ids - w)))
                wnote = "DIFFERENT from Wick"
            # the shapes of the terms made of local vertices only against the topologies of the piece
            sources, _ = topogen.piece_sources(rules, name)
            tl = []
            for vals in topogen.piece_valence_multisets(types, sources, o):
                for s in topogen.topologies(vals):
                    G = gaugraph.parse(s)
                    V = G.V
                    line = [str(V)] + [str(len(gaugraph.lineset(G.adj[i][i]))) for i in range(V)]
                    for i in range(V):
                        for j in range(i + 1, V):
                            line.append(str(len(gaugraph.lineset(G.adj[i][j]))))
                    tl.append(" ".join(line))
            tkeys = set(topo_keys(binary, tl, True))
            bl = [ID.bare(g) for g in local]
            if any(b is None for b in bl):
                bad("pieces %s %d: a local-only term beyond the limits of topologies" % (name, o))
            lkeys = set(topo_keys(binary, [b for b in bl if b], True))
            if not lkeys <= tkeys:
                bad("pieces %s %d: %d shapes of local-only terms are not topologies of the piece"
                    % (name, o, len(lkeys - tkeys)))
            print("  pieces %-4s eps^%d: %5d terms (%s); %4d connected local-only terms on %4d shapes, %s the %5d "
                  "topologies of the piece (%d of which without such a decoration); %d local-only terms disconnected"
                  % (name, o, len(terms), wnote, len(local), len(lkeys),
                     "all among" if lkeys <= tkeys else "NOT ALL AMONG", len(tkeys), len(tkeys - lkeys), ndisc))
    print("  pieces: %d terms; %d pieces and orders equal to the Wick list's, %d without a Wick counterpart"
          % (nterms, equal, missing))
    shape_test("pieces", graphs, binary)


def check_d2_keys(comps):
    """the components of data/d2-terms-d3.json.xz: key -> identifier -> key gives the same graph, the key itself or a
    relabelling of it (their gen3 keys are in an earlier labelling of gen3.canon)"""
    same = relab = 0
    for c in comps:
        key, sub = tup(json.loads(c["key"])), c["sub"]
        ident = termio.term_id(key, sub)
        kback, sback = termio.term_key(ident)
        if sback != sub:
            bad("d2 component %d: subG0 changed" % c["id"])
        if kback == key:
            same += 1
        elif wick_isomorphic(key, kback):
            relab += 1
        else:
            bad("d2 component %d: %s -> %s -> %s changes the graph" % (c["id"], key, ident, kback))
    print("  data/d2-terms-d3.json.xz: %d components: key -> identifier -> key the same graph (%d the key itself, %d "
          "in gen3.canon's present labelling)" % (len(comps), same, relab))


def check_rules_jacobian(rules, kmax=6):
    """gen3.jacobian_terms(kmax) against the Jacobian elements of the rules file: ids, orders, factors"""
    listed = {eid: e for eid, e in rules["elements"].items() if e.get("generated_by") == "logdet"
              and e["order"] <= kmax}
    seen = set()
    for name, o, coef, atoms in gen3.jacobian_terms(kmax):
        if name not in listed:
            bad("rules: gen3's Jacobian term %s is not listed" % name)
            continue
        e = listed[name]
        sign = 1
        for a in atoms:                       # the sign of B = -int dd Phi eta, applied by gen.functional
            sign *= a[3]
        terms = {}
        for m, c in coef.t.items():
            k = dict(m).get("N", 0)
            rest = tuple(sorted((s, x) for s, x in m if s != "N"))
            terms[(k, rest)] = Fraction(c) * sign
        if e["order"] != o or e["factor"].terms() != terms:
            bad("rules: %s: factor %s at order %d in the rules, gen3 has %s x %d at order %d"
                % (name, e["factor"], e["order"], coef, sign, o))
        if sorted(e["points"]) != sorted({"LapPhi": "ddPhi"}.get(a[0][0][0], a[0][0][0]) for a in atoms):
            bad("rules: %s: points differ from gen3's" % name)
        seen.add(name)
    extra = set(listed) - seen
    if extra:
        bad("rules: Jacobian elements not generated by gen3 to eps^%d: %s" % (kmax, sorted(extra)))
    print("  rules: %d Jacobian elements to eps^%d equal to gen3.jacobian_terms (ids, orders, factors, points)"
          % (len(seen), kmax))


def _element_graph(points, links, pairs):
    """the graph of a Jacobian element: its points, its mu links, its O(N) pairs as 'on' edges"""
    return ID.identifier(ID.Graph([(p, ()) for p in points], [(a, b, "mu") for a, b, c in links] +
                                  [(a, b, "on") for a, b in pairs]))


def check_rules_patterns(rules, kmax=6):
    """the Jacobian elements of the rules file against jacobian.py's patterns (the Schur-complement derivation,
    independent of gen3): the same graphs (points, mu links, O(N) pairs) with the same factors"""
    import jacobian
    listed = {}
    for eid, e in rules["elements"].items():
        if e.get("generated_by") == "logdet" and e["order"] <= kmax:
            pt = [p for _, p in e["legs"]]
            listed[_element_graph(e["points"], e["links"], [(pt[a], pt[b]) for a, b in e["pairs"]])] = \
                (eid, topogen.factor_poly(e["factor"]))
    seen = set()
    kind = {"B": "ddPhi", "q": "Phi", "c": "dPhi"}
    for kinds, mu, on, coef, exps in jacobian.jacobian_patterns(kmax):
        t = _element_graph([kind[k] for k in kinds], [(a, b, "mu") for a, b in mu], on)
        if t not in listed:
            bad("rules: jacobian.py's pattern %s is not a Jacobian element of the rules" % t)
            continue
        eid, fp = listed[t]
        # the pattern's monomial in n = N-1, a = 1/A, i2 = 1/I2 as a polynomial in N, A, I2
        p = {topogen.pmono(A=-exps.get("a", 0), I2=-exps.get("i2", 0)): Fraction(coef)}
        p = topogen.pmul(p, topogen.ppow({topogen.pmono(N=1): Fraction(1), (): Fraction(-1)}, exps.get("n", 0)))
        if p != fp:
            bad("rules: %s: factor %s in the rules, %s from jacobian.py" % (eid, fp, p))
        seen.add(t)
    extra = [listed[t][0] for t in listed if t not in seen]
    if extra:
        bad("rules: Jacobian elements without a pattern of jacobian.py: %s" % sorted(extra))
    print("  rules: %d Jacobian elements to eps^%d equal to jacobian.py's patterns (graphs and factors)"
          % (len(seen), kmax))


def check_gau_list(path, rules, binary):
    with open(path) as fh:
        strings = [l.strip() for l in fh if l.strip()]
    ids, nick_ok = [], 0
    for s in strings:
        g = ID.from_gau(s)
        ID.validate(g, rules)
        t = ID.identifier(g)
        ids.append(t)
        if ID.to_nickel(ID.from_text(t)) == gaugraph.parse(s).nickel():
            nick_ok += 1
    keys = topo_keys(binary, strings, False)
    ok, na, nb = partitions_agree(list(zip(keys, ids)))
    dist = len(set(ids)) == len(ids)
    print("  graphs/lists/%s: %d graphs, identifiers %s, %d Nickel indices through the identifier equal to gaugraph's, "
          "%d classes by topologies -r and %d by the identifier: %s"
          % (os.path.basename(path), len(strings), "distinct" if dist else "NOT DISTINCT", nick_ok, na, nb,
             "the same partition" if ok else "DIFFERENT"))
    if not (ok and dist and nick_ok == len(strings)):
        bad("%s: phi^4 identifier tests" % path)


def check_nickel_list(path, rules):
    with open(path) as fh:
        nks = [l.split("\t")[1] for l in fh if l.strip() and not l.startswith("#")]
    ids = []
    back = 0
    for nk in nks:
        g = ID.from_nickel(nk)
        ID.validate(g, rules)
        t = ID.identifier(g)
        ids.append(t)
        if ID.to_nickel(ID.from_text(t)) == nk:
            back += 1
    dist = len(set(ids)) == len(ids)
    print("  integrators/tropical/data/lists/%s: %d Nickel indices, identifiers %s, Nickel -> identifier -> Nickel the identity "
          "on %d" % (os.path.basename(path), len(nks), "distinct" if dist else "NOT DISTINCT", back))
    if not (dist and back == len(nks)):
        bad("%s: Nickel round trip" % path)


def main(argv):
    higher = os.path.join(INST, "generated", "higher")
    pieces = os.path.join(HERE, "build", "pieces.json")
    rules_path = os.path.join(ROOT, "theories", "instanton-ON.json")
    phi4_path = os.path.join(ROOT, "theories", "phi4-zm.json")
    binary = os.environ.get("REBAR_TOPOLOGIES", os.path.join(ROOT, "graphs", "bin", "topologies"))
    loops = (6, 5)
    it = iter(argv)
    for x in it:
        if x == "--higher":
            higher = next(it)
        elif x == "--pieces":
            pieces = next(it)
        elif x == "--rules":
            rules_path = next(it)
        elif x == "--phi4":
            phi4_path = next(it)
        elif x == "--topologies":
            binary = next(it)
        elif x == "--loops":
            loops = tuple(int(v) for v in next(it).split(","))
        else:
            raise SystemExit(__doc__)
    rules = RU.load(rules_path)
    phi4 = RU.load(phi4_path)
    print("rules: %s; %s" % (RU.summary(rules), RU.summary(phi4)))
    check_rules_jacobian(rules)
    check_rules_patterns(rules)
    wick_ids = {}
    for f in WICK_FILES:
        p = os.path.join(higher, f)
        if not os.path.exists(p):
            print("  %s: missing, skipped" % f)
            continue
        terms = wick_terms(p)
        ids, _ = check_wick(f, terms, rules, binary)
        if f == "terms3-wick.json":
            wick_ids = {(NAME_WICK[q], o): s for (q, o), s in ids.items()}
    p = os.path.join(higher, "regrouped3-d3.json")
    if os.path.exists(p):
        check_wick("regrouped3-d3.json", wick_terms(p), rules, binary)
    p = os.path.join(INST, "data", "d2-terms-d3.json.xz")
    with lzma.open(p, "rt") as fh:
        comps = json.load(fh)["components"]
    check_wick("data/d2-terms-d3.json.xz",
               [("components", 0, ID.identifier(ID.from_wick_key(tup(json.loads(c["key"])), c["sub"]))) for c in comps],
               rules, binary)
    check_d2_keys(comps)
    if os.path.exists(pieces):
        check_pieces(pieces, rules, binary, wick_ids)
    else:
        print("  %s: missing, skipped" % pieces)
    for E, lmax in ((2, loops[0]), (4, loops[1])):
        for L in range(1, lmax + 1):
            p = os.path.join(ROOT, "graphs", "lists", "%d-loop-%d" % (L, E))
            if os.path.exists(p):
                check_gau_list(p, phi4, binary)
            for suffix in ("", "_with_selfloops"):
                p = os.path.join(ROOT, "integrators", "tropical", "data", "lists", "gamma%d_L%d%s.txt" % (E, L, suffix))
                if os.path.exists(p):
                    check_nickel_list(p, phi4)
    if FAIL:
        print("idcheck: FAIL: %d problems" % len(FAIL))
        return 1
    print("idcheck: PASS: every test above passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

#!/usr/bin/env python3
# topogen.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The graphs of the expansion around the O(N) instanton generated topologically: the bare topologies of
# graphs/bin/topologies decorated with the elements of the rules file (theories/instanton-ON.json), their weights
# assigned as the rules say, every graph named by its neutral identifier.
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
"""topogen.py -- the expansion around the O(N) instanton to relative O(t^3), or O(t^4) with --tmax 4, generated
topologically from the rules.

Independent of the Wick-contraction generator of ../higher: it reads the rules file of the theory
(../../theories/instanton-ON.json, schema in ../../theories/README.md) and the graph generator of this repository
(../../graphs/bin/topologies), and nothing else.  For every piece (a connected cumulant of the sources below) and
order: the valence lists that the elements of the rules can fill at that order; the connected multigraphs with
self-loops and those valences (topologies -t); every decoration of their vertices with an element of that valence
(an element: its points, its legs with their field and point, its pairs of legs sharing an O(N) index, its links,
its factor, its order, whether it is translation invariant) and an arrangement of the element's legs on the
vertex's half-edges; the lines coloured by the field of their legs (the field's line colour: e -> L, x -> T); the
weight of a labelled decoration prod(factor x leg realisations) x prod_sources m_s! / |Aut T|, |Aut T| the
half-edge automorphisms of the bare topology (vertex permutations x m! per parallel lines x 2^m m! per self-loops),
the symmetry-factor convention "labelled-sources" of the rules file (summed over the labelled decorations this is
sum_D prod(...)/|Aut D| over the decorated graphs D); the O(N) factors on the index strands of the fields with
more than one component (the group rule of the rules file: closed_loop per strand closed on itself, 1 or 0 per
strand between two external indices as they are equal or not); the links of the elements (mu between the index
slots of the Jacobian insertions, X2 of a bilocal source) as coloured edges; the decoration sub (the integrand is
prod(lines) - prod(G0)) when every element and source of the graph is translation invariant.  The graph is then
canonicalised as a coloured multigraph (identifier.py) and the weights of equal graphs are summed: the coefficient
of a graph is a polynomial in N and the symbols of the rules (c1, c2, c3, A, I2; A and I2 with negative exponents).

Pieces (the cumulants of the sources of the rules file; the sources Se, Sx, Sx2 and the bilocal Q, QT):
    X   vacuum (eps^2, eps^4, eps^6)        T  <Se>               S  <Sx2>                 (eps, eps^3, eps^5)
    F2  <Se Se>_c   F2T <Sx Sx>_c   Q, QT the bilocal sources                               (eps^0, eps^2, eps^4)
    K3  <Se^3>_c    K3T <Se Sx Sx>_c                                                        (eps, eps^3)
    K4  <Se^4>_c    K4a <Se Se Sx Sx>_c    K4T <Sx^4>_c    K4ab <Sx_a Sx_a Sx_b Sx_b>_c     (eps^2)
(Sx carries the external index a unless written Sx:b.)  The output is a term list in the format of
../higher/termio.py (rebar-terms 3: one term per line, {"id": identifier, "coeff": [[monomial, "p/q"], ...]}),
with the counts of topologies and labelled decorations of every piece and order in its header ("counts").

Usage: topogen.py [-o OUT.json] [--rules FILE] [--mutate NAME] [--tmax R] [--describe FILE] [PIECE[:ORDER] ...]
(default: every piece and order, build/pieces.json).  --describe FILE writes the pieces and orders asked as data
instead (the rules file, the index rule, the decoration sub, the mutation, the sources and bilocal links of every
piece), for theories/bin/rebar-forge.graphs --pieces, which generates the same terms.  --tmax R keeps the orders
through relative O(t^R): the order of relative O(t^r) of a piece with k sources is eps^(2r - k); the default is 3,
the list of d_1 to d_3, and 4 adds the order of d_4 (about three minutes and 760 MB on one core, of which X at eps^8
two minutes and 720 MB).  The bare topologies are cached in topologies-cache.json next to OUT.  --mutate NAME multiplies the factor of the element NAME of the rules file (V3a .. V4c, C1a .. C3b, L1, L3,
L5, J2_BB, ...) or of the first Jacobian element of order k (Pk) by 101/100: a negative control, which toycheck.py
must detect.
"""

import json
import os
import sys
import time
from fractions import Fraction
from math import factorial

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GRAPHS = os.path.join(ROOT, 'graphs')
sys.path.insert(0, os.path.join(GRAPHS, 'tools'))
sys.path.insert(0, os.path.join(ROOT, 'theories'))
sys.path.insert(0, HERE)

import identifier as ID  # noqa: E402
import rules as RU  # noqa: E402
# the general core of the generation: polynomials, vertex types, bare topologies, the decoration (theories/forge.py)
from forge import (pmono, pmul, pscale, ppow, padd_into, factor_poly, npoly, coef_to_json, coef_from_json,  # noqa: E402,F401
                   VType, element_type, source_type, build_types, topologies, topo_cache, save_topo_cache, Topo,
                   piece_valence_multisets, decorate)

RULES = os.path.join(ROOT, 'theories', 'instanton-ON.json')
FORMAT = 'rebar-terms 3'
GENERATOR = 'instanton/topological/topogen.py'
# piece: (source instances, orders); a source instance is a source id of the rules file, with ':label' for an
# external index other than the source's own
SOURCES = {
    'X': [], 'T': ['Se'], 'S': ['Sx2'], 'F2': ['Se', 'Se'], 'F2T': ['Sx', 'Sx'], 'Q': ['Q'], 'QT': ['QT'],
    'K3': ['Se'] * 3, 'K3T': ['Se', 'Sx', 'Sx'], 'K4': ['Se'] * 4, 'K4a': ['Se', 'Se', 'Sx', 'Sx'], 'K4T': ['Sx'] * 4,
    'K4ab': ['Sx', 'Sx', 'Sx:b', 'Sx:b'],
}
NSOURCES = {'Q': 2, 'QT': 2}      # a bilocal source is one entry of SOURCES and two integrated sources
TMAX = 3                          # the list of d_1 to d_3: relative O(t^3)


def piece_orders(name, tmax):
    """The orders of a piece through relative O(t^tmax): eps^(2r - number of sources), from the bare propagator
    (r = 1 for the two-point functions) and the tree graphs (r = 1 for T, S and the three-point functions, r = 2
    for the four-point ones) on."""
    k = NSOURCES.get(name, len(SOURCES[name]))
    return [2 * r - k for r in range(1, tmax + 1) if 2 * r - k >= (0 if k == 2 else 1 if k != 4 else 2)]


PIECES = {name: (src, piece_orders(name, TMAX)) for name, src in SOURCES.items()}


def piece_sources(rules, name):
    """[(instance name, VType)] of the sources of a piece, one entry per copy (equal copies share the VType), and
    the bilocal links [(instance, instance, colour)]; the two points of a bilocal source are distinct instances"""
    out, links, made = [], [], {}

    def instance(iname, sid, s, lab):
        if iname not in made:
            made[iname] = source_type(iname, sid, s, lab)
        out.append((iname, made[iname]))

    for spec in PIECES[name][0]:
        sid, _, label = spec.partition(':')
        s = rules['sources'][sid]
        if s.get('bilocal'):
            a, b, colour = s['bilocal']
            for k, half in enumerate((a, b)):
                h = rules['sources'][half]
                instance('%s.%d' % (sid, k), half, h, label or h.get('external_index'))
            links.append(('%s.0' % sid, '%s.1' % sid, colour))
        else:
            lab = label or s.get('external_index')
            instance(sid + (':' + lab if lab else ''), sid, s, lab)
    return out, links


class Rules:
    """What the decoration takes from the rules file: the line colour of every field, the fields with an O(N) index
    (more than one component), the closed-loop and open-strand factors, the source multiplicity convention."""

    def __init__(self, rules):
        self.line = {f: d['line'] for f, d in rules['fields'].items()}
        self.indexed = {f for f, d in rules['fields'].items() if d['components'] != {0: Fraction(1)}}
        g = rules['group']
        self.closed = npoly(g['closed_loop'])
        self.same = Fraction(g['open_strand']['same_external_index'])
        self.different = Fraction(g['open_strand']['different_external_indices'])
        sf = rules['symmetry_factor']
        if sf['convention'] != 'labelled-sources' or not sf['sources_distinguishable']:
            raise ValueError('topogen.py: the symmetry-factor convention %r is not implemented' % sf['convention'])
        if 'sub' not in rules.get('decorations', {}):
            raise ValueError('topogen.py: the rules declare no decoration sub')


def run_piece(rules, R, name, order, types, verbose=True):
    """{identifier: polynomial} of a piece and order, with the counts of topologies and labelled decorations"""
    sources, bilocal = piece_sources(rules, name)
    types_by_val = {}
    for t in types + list({id(t): t for _, t in sources}.values()):
        types_by_val.setdefault(t.valence, []).append(t)
    acc = {}
    stats = [0]
    ntopo = 0
    t0 = time.time()
    for vals in piece_valence_multisets(types, sources, order):
        for s in topologies(vals):
            topo = Topo(s)
            if topo.aut != topo.gaut:
                raise RuntimeError('automorphism count mismatch on %s: %d vs %d' % (s, topo.aut, topo.gaut))
            ntopo += 1
            decorate(topo, R, types_by_val, sources, order, bilocal, acc, stats)
    res = {}
    for (enc, ti), p in acc.items():
        if p:
            res[ID.to_text(enc, ['sub'] if ti else [])] = p
    if verbose:
        sys.stderr.write('%-5s eps^%d: %6d topologies, %8d labelled decorations, %6d integrands (%d nonzero), '
                         '%.1f s\n' % (name, order, ntopo, stats[0], len(acc), len(res), time.time() - t0))
    return res, ntopo, stats[0]


def write_list(path, rules, pieces, counts):
    """{piece: {order: {identifier: polynomial}}} -> a term list of format rebar-terms 3, one term per line"""
    head = [('format', FORMAT), ('generator', GENERATOR), ('rules', rules['theory']), ('rotgauss', False),
            ('counts', counts)]
    parts = []
    for name, byo in pieces.items():
        ords = []
        for o, res in byo.items():
            ents = [json.dumps({'id': t, 'coeff': coef_to_json(res[t])}) for t in sorted(res)]
            ords.append('\n  %s: [%s%s]' % (json.dumps(str(o)), ','.join('\n   ' + e for e in ents),
                                            '\n  ' if ents else ''))
        parts.append('\n %s: {%s\n }' % (json.dumps(name), ','.join(ords)))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        f.write('{%s"terms": {%s\n}}\n' % (''.join('%s: %s, ' % (json.dumps(k), json.dumps(v)) for k, v in head),
                                           ','.join(parts)))
    os.replace(path + '.tmp', path)


def describe_pieces(rules, rules_path, mutate, todo):
    """--describe: the pieces and orders of todo as data for theories/bin/rebar-forge.graphs --pieces: per piece its
    sources (instance, source of the rules file, external index), as piece_sources makes them, and the links of its bilocal
    sources; the index rule of the group (Rules) and the decoration sub of the translation-invariant graphs"""
    pieces = []
    for name, o in todo:
        srcs, links = [], []
        for spec in PIECES[name][0]:
            sid, _, label = spec.partition(':')
            s = rules['sources'][sid]
            if s.get('bilocal'):
                a, b, colour = s['bilocal']
                for k, half in enumerate((a, b)):
                    srcs.append(['%s.%d' % (sid, k), half, label or rules['sources'][half].get('external_index')])
                links.append(['%s.0' % sid, '%s.1' % sid, colour])
            else:
                lab = label or s.get('external_index')
                srcs.append([sid + (':' + lab if lab else ''), sid, lab])
        pieces.append({'piece': name, 'order': o, 'sources': srcs, 'bilocal': links})
    return {'format': 'rebar-pieces 1', 'generator': GENERATOR, 'rules': os.path.abspath(rules_path),
            'rule': 'components', 'decoration': 'sub', 'mutate': mutate, 'maxpoints': 12, 'pieces': pieces}


def main(argv):
    out = os.path.join(HERE, 'build', 'pieces.json')
    rules_path = RULES
    want, mutate, tmax, describe = [], None, TMAX, None
    i = 0
    while i < len(argv):
        if argv[i] == '-o':
            out = argv[i + 1]
            i += 2
        elif argv[i] == '--rules':
            rules_path = argv[i + 1]
            i += 2
        elif argv[i] == '--mutate':
            mutate = argv[i + 1]
            i += 2
        elif argv[i] == '--tmax':
            tmax = int(argv[i + 1])
            i += 2
        elif argv[i] == '--describe':
            describe = argv[i + 1]
            i += 2
        else:
            want.append(argv[i])
            i += 1
    rules = RU.load(rules_path)
    R = Rules(rules)
    topo_cache(os.path.join(os.path.dirname(os.path.abspath(out)), 'topologies-cache.json'))
    types = build_types(rules, mutate)
    todo = []
    for name in PIECES:
        for o in piece_orders(name, tmax):
            if not want or name in want or '%s:%d' % (name, o) in want:
                todo.append((name, o))
    if describe:
        with open(describe, 'w') as f:
            json.dump(describe_pieces(rules, rules_path, mutate, todo), f, indent=1)
            f.write('\n')
        sys.stderr.write('written %s\n' % describe)
        return
    pieces, counts = {}, {}
    for name, o in todo:
        res, ntopo, ndec = run_piece(rules, R, name, o, types)
        pieces.setdefault(name, {})[o] = res
        counts.setdefault(name, {})[str(o)] = {'topologies': ntopo, 'decorations': ndec}
        save_topo_cache()
    write_list(out, rules, pieces, counts)
    sys.stderr.write('written %s\n' % out)


if __name__ == '__main__':
    main(sys.argv[1:])

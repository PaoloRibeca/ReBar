#!/usr/bin/env python3
# compare.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Two term lists compared graph by graph in the neutral identifier: the terms missing from or extra in one, and
# the terms whose coefficients differ.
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
"""compare.py -- two term lists compared graph by graph in the neutral identifier.

usage: compare.py [--alias A=B,...] [--recanon] MINE.json THEIRS.json
    exit status 0 iff every term of a piece and order present in both lists matches one to one with an equal
    coefficient

Both lists are read as plain JSON in the format of ../higher/termio.py (rebar-terms 3: {"terms": {piece: {order:
[{"id": identifier, "coeff": [[monomial, "p/q"], ...]}, ...]}}}), whoever wrote them (topogen.py, the Wick
generator ../higher/generate.py wick, or another program): no code of either generator is imported.  A term is
named by its identifier (IDENTIFIER.md), so two lists agree on a graph iff they carry the same identifier with the
same coefficient, a polynomial in N and the symbols of the rules file (zero monomials dropped before the
comparison).  Pieces and orders present in one list only are reported and not counted as discrepancies (K4ab of
topogen.py has no Wick counterpart).  --alias maps piece names of THEIRS onto MINE's; the default is the table
between the paper's names of topogen.py and the Wick generator's (F2=K00 F2T=KTT K3=K000 K3T=K0TT K4=K0000
K4a=K00TT K4T=KTTTT).  --recanon re-canonicalises every identifier of both lists (identifier.py) and reports the
ones that were not canonical (idcheck.py tests this on every list; here it costs some seconds per list).
Lists generated in different rotation gauges are not comparable (the "rotgauss" field must agree).
"""

import json
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "theories"))
import identifier as ID  # noqa: E402

FORMAT = 'rebar-terms 3'
ALIAS = {'K00': 'F2', 'KTT': 'F2T', 'K000': 'K3', 'K0TT': 'K3T', 'K0000': 'K4', 'K00TT': 'K4a', 'KTTTT': 'K4T'}
ORDER = ['X', 'T', 'S', 'F2', 'F2T', 'Q', 'QT', 'K3', 'K3T', 'K4', 'K4a', 'K4T', 'K4ab']


def poly(cj):
    """[[monomial, "p/q"], ...] -> {monomial: Fraction} without zeros"""
    out = {}
    for m, c in cj:
        k = tuple(sorted((s, e) for s, e in m if e))
        v = out.get(k, 0) + Fraction(c)
        if v:
            out[k] = v
        else:
            out.pop(k, None)
    return out


def poly_str(p):
    if not p:
        return '0'
    return ' + '.join('%s%s' % (p[m], '*' + '*'.join(s if e == 1 else '%s^%d' % (s, e) for s, e in m) if m else '')
                      for m in sorted(p))


def load(path, alias, recanon):
    """{(piece, order): {identifier: polynomial}}, the rotgauss field, the identifiers that were not canonical"""
    with open(path) as f:
        d = json.load(f)
    if d.get('format') != FORMAT:
        raise ValueError('%s: format %r, %s expected' % (path, d.get('format'), FORMAT))
    out, notcanon = {}, []
    for name, od in d['terms'].items():
        for o, lst in od.items():
            acc = {}
            for term in lst:
                t = term['id']
                if recanon:
                    c = ID.identifier(ID.from_text(t))
                    if c != t:
                        notcanon.append((name, o, t, c))
                        t = c
                if t in acc:
                    raise ValueError('%s: identifier %s repeated in %s %s' % (path, t, name, o))
                p = poly(term['coeff'])
                if p:
                    acc[t] = p
            out[(alias.get(name, name), int(o))] = acc
    return out, d.get('rotgauss'), notcanon


def compare(mine, theirs, label):
    nbad = 0
    rows = []
    common = sorted(set(mine) & set(theirs), key=lambda x: (ORDER.index(x[0]) if x[0] in ORDER else len(ORDER),
                                                            x[0], x[1]))
    for po in common:
        th, me = theirs[po], mine[po]
        matched = mism = 0
        missing = [k for k in th if k not in me]
        extra = [k for k in me if k not in th]
        details = []
        for k in th:
            if k in me:
                if me[k] == th[k]:
                    matched += 1
                else:
                    mism += 1
                    details.append('  MISMATCH %s\n     mine   %s\n     theirs %s' % (k, poly_str(me[k]),
                                                                                    poly_str(th[k])))
        for k in missing:
            details.append('  MISSING in mine: %s   %s' % (k, poly_str(th[k])))
        for k in extra:
            details.append('  EXTRA in mine: %s   %s' % (k, poly_str(me[k])))
        nbad += mism + len(missing) + len(extra)
        rows.append((po, len(th), len(me), matched, len(missing), len(extra), mism))
        for line in details[:20]:
            print(line)
    print('%s:' % label)
    print('  %-5s %5s %7s %7s %8s %8s %6s %10s' % ('piece', 'eps^', 'theirs', 'mine', 'matched', 'missing',
                                                  'extra', 'mismatch'))
    for po, nt, nm, ma, mi, ex, mm in rows:
        print('  %-5s %5d %7d %7d %8d %8d %6d %10d' % (po[0], po[1], nt, nm, ma, mi, ex, mm))
    for side, only in (('mine', sorted(set(mine) - set(theirs))), ('theirs', sorted(set(theirs) - set(mine)))):
        if only:
            print('  in %s only (not compared): %s' % (side, ' '.join('%s:%d' % po for po in only)))
    return nbad, common


def main(argv):
    alias, recanon = dict(ALIAS), False
    args = []
    it = iter(argv)
    for x in it:
        if x == '--alias':
            alias = dict(kv.split('=') for kv in next(it).split(','))
        elif x == '--recanon':
            recanon = True
        else:
            args.append(x)
    if len(args) != 2:
        raise SystemExit(__doc__)
    mine, rg1, nc1 = load(args[0], {}, recanon)
    theirs, rg2, nc2 = load(args[1], alias, recanon)
    if rg1 != rg2:
        print('%s and %s were generated in different rotation gauges (%r, %r): not comparable'
              % (args[0], args[1], rg1, rg2))
        return 1
    for path, nc in ((args[0], nc1), (args[1], nc2)):
        if nc:
            print('%s: %d identifiers were not canonical (re-canonicalised for the comparison), e.g. %s %s: %s'
                  % (path, len(nc), nc[0][0], nc[0][1], nc[0][2]))
    nbad, common = compare(mine, theirs, 'every piece and order of %s against %s, graph by graph in the identifier'
                           % (os.path.basename(args[0]), os.path.basename(args[1])))
    nt = sum(len(theirs[po]) for po in common)
    print('VERDICT: %s' % ('every term matches one to one, coefficients exactly equal (%d terms, %d pieces and orders)'
                           % (nt, len(common)) if not nbad else '%d discrepancies' % nbad))
    return 0 if not nbad and not nc1 and not nc2 else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))

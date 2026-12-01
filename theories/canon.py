# canon.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The canonical form of a small coloured multigraph, by colour refinement and individualisation.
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
"""canon.py -- canonical form of a small coloured multigraph (standard library only).

canonical(labels, edges) -> key, with labels[i] the (comparable, hashable) label of node i and edges a list of
(u, v, elabel), u == v for a self-loop, parallel edges allowed.  Two graphs have the same key iff they are
isomorphic as labelled multigraphs.  Colour refinement (1-WL on the edge-label multisets), then individualisation
of the nodes of the first smallest non-singleton cell, the key being the least encoding over the leaves.
"""


def _rank(sigs):
    order = sorted(set(sigs))
    pos = {s: i for i, s in enumerate(order)}
    return [pos[s] for s in sigs]


def canonical(labels, edges, want_aut=False):
    n = len(labels)
    nb = [dict() for _ in range(n)]  # nb[u][v] = sorted tuple of edge labels
    loops = [[] for _ in range(n)]
    tmp = {}
    for u, v, l in edges:
        if u == v:
            loops[u].append(l)
        else:
            a, b = (u, v) if u < v else (v, u)
            tmp.setdefault((a, b), []).append(l)
    for (a, b), ls in tmp.items():
        t = tuple(sorted(ls))
        nb[a][b] = t
        nb[b][a] = t
    loops = [tuple(sorted(x)) for x in loops]
    nbl = [list(d.items()) for d in nb]
    col = _rank([(labels[i], loops[i], tuple(sorted(t for t in nb[i].values()))) for i in range(n)])

    def refine(col):
        ncells = len(set(col))
        while True:
            sigs = [(col[i], tuple(sorted((col[j], t) for j, t in nbl[i]))) for i in range(n)]
            new = _rank(sigs)
            k = len(set(new))
            if k == ncells:
                return new
            col, ncells = new, k

    def encode(col):
        perm = sorted(range(n), key=lambda i: col[i])
        pos = [0] * n
        for p, i in enumerate(perm):
            pos[i] = p
        lab = tuple((labels[i], loops[i]) for i in perm)
        ed = tuple(sorted((min(pos[a], pos[b]), max(pos[a], pos[b]), t) for (a, b), t in tmp_sorted))
        return (lab, ed)

    tmp_sorted = [((a, b), tuple(sorted(ls))) for (a, b), ls in tmp.items()]
    best = [None]
    nleaves_best = [0]

    def search(col):
        col = refine(col)
        cells = {}
        for i, c in enumerate(col):
            cells.setdefault(c, []).append(i)
        target = None
        for c in sorted(cells):
            if len(cells[c]) > 1 and (target is None or len(cells[c]) < len(cells[target])):
                target = c
        if target is None:
            e = encode(col)
            if best[0] is None or e < best[0]:
                best[0] = e
                nleaves_best[0] = 1
            elif e == best[0]:
                nleaves_best[0] += 1
            return
        for v in cells[target]:
            new = [2 * c + (0 if (i == v or c != target) else 1) for i, c in enumerate(col)]
            search(new)

    search(col)
    if want_aut:
        # every leaf with the best encoding is an automorphism image of the first one
        return best[0], nleaves_best[0]
    return best[0]


def aut_count(labels, edges):
    """Number of node permutations preserving labels and edge-label multisets (no edge permutations)."""
    return canonical(labels, edges, want_aut=True)[1]

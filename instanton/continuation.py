#!/usr/bin/env python3
# continuation.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The continuation of the large-order ratios beyond the known orders, with its band, as the programs of the figures
# (instanton/largeorderfig.py, instanton/paper.py) and of the Letter (instanton/letter.py) draw and quote it: the four
# computed corrections imposed and p further inverse powers fitted through the last p known ratios, p the number at
# which the prediction of the next order settles; its band, the largest change of the continuation when the last one
# or two known orders are withheld.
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
"""continuation.py -- the continuation of the large-order ratios and its band (a module, no main).

Every function takes r, a record of generated/refit-d3.json under the key 'd3' (refit.py: 'ratios', the known ratios
by order; 'kmax', the last known order; 'd', d1 to d4; 'b'; 'ordered', with 'm', the number of fitted terms at which
the prediction of the next order settles, or None), and f, the name of the function (beta, eta_phi2, eta).
  central(r, f)        the continuation, a function of k (real)
  halfwidth(r, f)      the half-width of its band, a function of k
  widest(r, f)         the largest width of the band relative to its lower edge, from the last known order but BACK
                       on, and its order
  peak(r, f)           the maximum of the continuation beyond the last known order, (k, ratio), or None
  truncated(r, K)      the record built on the known orders up to K only (for the tests on withheld orders)
  distance(r, f, k, v) the distance of a ratio v at the order k from the band, relative to v
  oscillator(rec, exact, f)  the record of the exact d = 1 series on which the continuation is tested
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "higher"))
import fits as F  # noqa: E402
import refit as RF  # noqa: E402

# The continuation of a function has the number of fitted terms at which the prediction of the next order settles
# (refit.py's 'ordered': m), or FALLBACK where it does not.  Its band is the continuation plus or minus the largest
# change it undergoes when it is built without the last orders of WITHHELD.
FALLBACK = 3
WITHHELD = (1, 2)
# The functions whose known ratios alternate about a smooth trend: their continuations are fixed by the means of
# consecutive known ratios in place of the ratios themselves, which removes the alternation. "mean": the mean of the
# continuation over two consecutive orders equals that of the known ratios; "mid": the continuation passes through
# the midpoint of the two.
SMOOTHED = {"eta": "mean"}
BACK = 2                    # the bands are drawn from the last known order but BACK
# the functions whose continuation is drawn without a star at its maximum (eta, whose continuations do not settle)
NO_STAR = ("eta",)
KPEAK = 3000                # the maxima are looked for up to this order


def smoothed(rs, K, p, model, ds, B, how):
    """the continuation with the corrections ds and p fitted terms, fixed by the last p means of consecutive ratios up
    to the order K (see SMOOTHED), as a function of k"""
    fx = RF.fixed(model, ds, B)
    nf, rows, ys = len(fx), [], []
    for k in range(K - p, K):
        ts = [F.terms(x, model, nf + p, B) for x in ((k, k + 1) if how == "mean" else (k + 0.5,))]
        t = [sum(c) / len(ts) for c in zip(*ts)]
        rows.append(t[nf:])
        ys.append(0.5 * (rs[k] + rs[k + 1]) - 1 - sum(c * x for c, x in zip(fx, t)))
    co = fx + F.lstsq(rows, ys)
    return lambda k: F.evaluate(k, model, co, B)


def fitted(r):
    """the number of fitted terms of the continuation of a function"""
    return r["ordered"]["m"] or FALLBACK


def continuation(r, f, K, p):
    """the continuation with the four corrections and p fitted terms in inverse powers, built on the ratios up to the
    order K: through the last p of them or, for the functions of SMOOTHED, by the last p means of consecutive ones"""
    rs = {int(k): v for k, v in r["ratios"].items() if int(k) <= K}
    if f in SMOOTHED:
        return smoothed(rs, K, p, "pow", r["d"], r["b"], SMOOTHED[f])
    co = RF.fit(rs, list(range(K - p + 1, K + 1)), "pow", r["d"], p, r["b"])
    return lambda k: F.evaluate(k, "pow", co, r["b"])


def central(r, f):
    """the continuation of f: the dashed line of the figures"""
    return continuation(r, f, r["kmax"], fitted(r))


def halfwidth(r, f):
    """the half-width of the band of f, a function of k: the largest change of the continuation when it is built
    without the last orders of WITHHELD (with as many fitted terms as the orders left allow)"""
    K, p, c0 = r["kmax"], fitted(r), central(r, f)
    low = max(min(int(k) for k in r["ratios"]), RF.KLOW)
    alt = [continuation(r, f, K - back, min(p, K - back - low + 1)) for back in WITHHELD]
    return lambda k: max(abs(c(k) - c0(k)) for c in alt)


def widest(r, f):
    """the largest width of the band of f, relative to its lower edge, over the range drawn, and its order"""
    c0, hw, best, k = central(r, f), halfwidth(r, f), (0.0, 0.0), float(r["kmax"] - BACK)
    while k < 2000:
        best = max(best, (2 * hw(k) / (c0(k) - hw(k)), k))
        k *= 1.002
    return best


def peak(r, f):
    """the maximum of the continuation of f after the last known order, (k, ratio), or None"""
    return F.maximum(central(r, f), r["kmax"], KPEAK)


def truncated(r, K):
    """the record r with the known orders up to K only: the same number of fitted terms, or as many as the orders
    left allow"""
    out = dict(r)
    out["ratios"] = {k: v for k, v in r["ratios"].items() if int(k) <= K}
    out["kmax"] = K
    if r["ordered"]["m"]:
        out["ordered"] = dict(r["ordered"])
        out["ordered"]["m"] = min(r["ordered"]["m"], K - max(min(int(k) for k in r["ratios"]), RF.KLOW) + 1)
    return out


def distance(r, f, k, v):
    """the distance of the ratio v at the order k from the band of f, relative to v (0 inside)"""
    c, h = central(r, f)(k), halfwidth(r, f)(k)
    return max(c - h - v, v - c - h, 0.0) / v


def oscillator(rec, exact, f):
    """the record of the exact series of the O(N) oscillator (d = 1) on which the continuation is tested: rec, its
    record under the key 'd1' of refit-d3.json (d1 to d4 exact, the last order used), and exact, its ratios by order;
    the number of fitted terms is that of refit.py's 'ordered' in d = 1 (where no error decides it) for the functions
    whose predictions settle in d = 3, and FALLBACK for those of SMOOTHED, as in d = 3"""
    return {"b": rec["b"], "kmax": rec["kmax"], "d": rec["d"],
            "ratios": {str(k): v for k, v in sorted(exact.items()) if k <= rec["kmax"]},
            "ordered": {"m": None if f in SMOOTHED else rec["ordered"]["m"]}}

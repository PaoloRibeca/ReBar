#!/usr/bin/env python3
# inputs.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The inputs of the instanton component: the paths of the repository, the loaders of the stored data files of
# instanton/data, of the coefficients of the ten-loop series
# (series/generated/coefficients.json) and of the generated intermediate files, and the constants pi, zeta(3) and
# zeta(5) in 50-digit decimal arithmetic.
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
"""inputs.py -- paths, data loaders and constants of instanton/ (a library).

Every path can be redirected: REBAR_INSTANTON_DATA (instanton/data), REBAR_INSTANTON_GENERATED (instanton/generated),
REBAR_COEFFICIENTS (series/generated/coefficients.json), so that a check can regenerate everything elsewhere.
"""
import json
import lzma
import os
from decimal import Decimal as D, getcontext

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.environ.get("REBAR_INSTANTON_DATA") or os.path.join(HERE, "data")
GENERATED = os.environ.get("REBAR_INSTANTON_GENERATED") or os.path.join(HERE, "generated")
COEFFICIENTS = os.environ.get("REBAR_COEFFICIENTS") or os.path.join(ROOT, "series", "generated", "coefficients.json")
SERIES = os.path.join(ROOT, "series")
PAPER = os.path.join(ROOT, "papers", "large-order")

getcontext().prec = 50
PI = D("3.1415926535897932384626433832795028841971693993751")
ZETA3 = D("1.2020569031595942853997381615114499907649862923405")
ZETA5 = D("1.0369277551433699263313654864570341680570809195019")


def data_path(name):
    return os.path.join(DATA, name)


def generated_path(name):
    return os.path.join(GENERATED, name)


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def integrals_d3():
    """data/integrals-d3.json: constants (strings), s_r, default, gauges {'<transl>-<rot>': {name: [value, error]}},
    independent {name: value}"""
    return load_json(data_path("integrals-d3.json"))


def integrals_d1():
    """data/integrals-d1.json: gauges {'<transl>-<rot>': {values: {key: string}, log: [...]}}"""
    return load_json(data_path("integrals-d1.json"))


def exact_d1():
    """data/exact-d1.json: per N the amplitudes C and d1 .. d4 of every function (values and uncertainties as
    strings), the ratios of the amplitudes to the leading formula, the closed forms"""
    return load_json(data_path("exact-d1.json"))


def exact_d1_series(N):
    """data/exact-d1-N<N>-K250.json.xz: the exact d = 1 series, 250 orders (decimal strings)"""
    with lzma.open(data_path("exact-d1-N%d-K250.json.xz" % N), "rt") as fh:
        return json.load(fh)


def exact_d0():
    """data/exact-d0-K100.json: series and ratios of the d = 0 O(N) model, N = 0..4, 100 orders"""
    return load_json(data_path("exact-d0-K100.json"))


def reference_d3():
    """data/d1-d3-reference.json: d1 in d = 3, N = 0..4, the reference assembly"""
    return load_json(data_path("d1-d3-reference.json"))


def coefficients():
    """series/generated/coefficients.json: the RG coefficients of the ten-loop paper"""
    return load_json(COEFFICIENTS)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=False)
        fh.write("\n")


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write(text)

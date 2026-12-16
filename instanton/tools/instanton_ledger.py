#!/usr/bin/env python3
# instanton_ledger.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# The library of the instanton ledger (instanton/ledger/README.md, format rebar-instanton-ledger-1): the layout
# (orders.json, the units and stats tables of a part, the archive of the runs), the reader of a d3prod run (its jobs'
# settings, lists, logs and state files, streamed line by line), the reduction of a run's replicas to the per-unit
# registers, the folding of a run into a part, the combination of the registers of several runs into the estimate
# of a unit (value, covariance of the two gauges, U-statistic of the square, gauge difference), and the merge test of
# a run against the runs before it.  Used by the other tools of the ledger (ledger-merge.py, ledger-replay.py,
# ledger-assemble.py, ledger_w1.py, ledger_exact.py, ledger_cured.py, radial-tests.py), by paper.py, higher/gauges3.py,
# integrators/waves/tools/waveslib.py and the checks L19, L29, L30 and L31.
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
"""instanton_ledger.py -- the instanton ledger as a library (Python >= 3.6, standard library only).

Paths: the ledger is instanton/ledger (or the --ledger of the tools), the archive $REBAR_INSTANTON_ARCHIVE or
../instanton-ledger-archive next to the repository root (in a git worktree, the one next to the main repository
when the worktree has none of its own).  The registers of a unit for one run (the columns
`<register>:<seed base>` of stats-NNNNNNN.tsv) are REGS below; their meaning and the error model are in
instanton/ledger/README.md, which this module follows line by line.
"""
import array
import collections
import datetime
import hashlib
import json
import lzma
import math
import os
import re
import tarfile
import tempfile

FORMAT = "rebar-instanton-ledger-1"
ROWS = 16384                            # list positions per units- / stats- file
ARCHIVE_PRESET = 1                      # xz preset of the archive (2.2x on state files, about 2 MB/s in Python)
REGS = ("R", "W", "W2", "S_dd", "S_gd", "M_dd", "M_gd", "M_dg", "M_df", "Q2_dd", "Q2_gd", "n", "nbad", "dev_s", "maxw")
NREG = len(REGS)
INT_REGS = ("R", "n", "nbad")
GAUGES = ("dd", "gd")
HERE = os.path.dirname(os.path.abspath(__file__))
INSTANTON = os.path.dirname(HERE)
ROOT = os.path.dirname(INSTANTON)
LEDGER = os.path.join(INSTANTON, "ledger")
STATE_FIELDS = 21                       # id rep comp seed N n nbad s0 c0 q0 qc0 s1 c1 q1 qc1 a ac q4 maxw dev wall


def _archive_candidates(root):
    """../instanton-ledger-archive next to the repository root and, when the root is a git worktree (its .git a
    file naming the main repository's .git/worktrees/<name>), next to the main repository"""
    out = [os.path.join(os.path.dirname(root), "instanton-ledger-archive")]
    dotgit = os.path.join(root, ".git")
    if os.path.isfile(dotgit):
        with open(dotgit) as fh:
            line = fh.readline().strip()
        if line.startswith("gitdir:"):
            gitdir = os.path.normpath(os.path.join(root, line[len("gitdir:"):].strip()))
            main = os.path.dirname(os.path.dirname(os.path.dirname(gitdir)))      # <main>/.git/worktrees/<name>
            out.append(os.path.join(os.path.dirname(main), "instanton-ledger-archive"))
    return out


def default_archive(root=ROOT):
    """$REBAR_INSTANTON_ARCHIVE, else the first candidate directory that exists, else the first candidate"""
    env = os.environ.get("REBAR_INSTANTON_ARCHIVE")
    if env:
        return env
    cands = _archive_candidates(root)
    for c in cands:
        if os.path.isdir(c):
            return c
    return cands[0]


ARCHIVE = default_archive()


class LedgerError(Exception):
    pass


# ------------------------------------------------------------------------------------------------------- utilities
def openf(fn, mode="rt"):
    return lzma.open(fn, mode) if fn.endswith(".xz") else open(fn, mode)


def sha256_file(path, decompress=False):
    """the SHA-256 of a file's bytes (decompress: of the bytes an .xz file holds)"""
    h = hashlib.sha256()
    with (lzma.open(path, "rb") if decompress else open(path, "rb")) as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def utc_now():
    return datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def load_json(path):
    with openf(path) as fh:
        return json.load(fh)


def dump_json(obj):
    return json.dumps(obj, indent=1) + "\n"


def write_atomic(path, text, binary=False):
    """write next to the final name and move into place"""
    tmp = path + ".new"
    with open(tmp, "wb" if binary else "w") as fh:
        fh.write(text)
    os.replace(tmp, path)


def read_kv(fn):
    """settings.txt / bundle.txt: {key: rest of the line}"""
    out = collections.OrderedDict()
    if fn and os.path.exists(fn):
        with open(fn) as fh:
            for line in fh:
                p = line.split(None, 1)
                if p and not p[0].startswith("#"):
                    out[p[0]] = p[1].strip() if len(p) == 2 else ""
    return out


def ncomp(key):
    """the mixture components of a unit's key (prodcheck.py / d4asm.py: a subG0 key, field 4 = 1, has one per
    distinct pair of points joined by a line; else 1)"""
    f = key.split("|")
    if len(f) < 5 or f[4] != "1":
        return 1
    pairs = set()
    for e in (f[2].split(",") if f[2] else []):
        a, rest = e.split("-")
        k = 0
        while rest[k].isdigit():
            k += 1
        i, j = int(a), int(rest[:k])
        if i != j:
            pairs.add((min(i, j), max(i, j)))
    return len(pairs)


def points(key):
    """the number of points of a key (its first field)"""
    return int(key.split("|")[0])


def read_list(path):
    """a production list (`id cls budget cmax key`, '#' lines skipped): [(id, cls, budget, cmax, key)] in order"""
    out = []
    with openf(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            if len(p) != 5:
                raise LedgerError("%s: a list line has %d fields, not 5: %r" % (path, len(p), line))
            out.append((int(p[0]), p[1], p[2], p[3], p[4]))
    return out


def chi2_sf(x, k):
    """P(chi^2_k > x) (regularised upper incomplete gamma, as series/rebar_ledger.py)"""
    if k <= 0:
        return float("nan")
    if x <= 0:
        return 1.0
    a, y = 0.5 * k, 0.5 * x
    lg = math.lgamma(a)
    if y < a + 1:
        s = t = 1.0 / a
        ap = a
        for _ in range(100000):
            ap += 1
            t *= y / ap
            s += t
            if abs(t) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(-y + a * math.log(y) - lg))
    b = y + 1 - a
    c, d = 1e300, 1 / b
    h = d
    for i in range(1, 100000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        e = d * c
        h *= e
        if abs(e - 1) < 1e-15:
            break
    return math.exp(-y + a * math.log(y) - lg) * h


def norm_sf2(z):
    """two-sided normal tail probability"""
    return math.erfc(abs(z) / math.sqrt(2))


def norm_isf2(p):
    """the u >= 0 with norm_sf2(u) = p, by bisection to the last digits (40 when p is below the range of the
    doubles)"""
    if p >= 1.0:
        return 0.0
    lo, hi = 0.0, 40.0
    if norm_sf2(hi) >= p:
        return hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if norm_sf2(mid) > p:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * hi:
            break
    return 0.5 * (lo + hi)


def _betacf(a, b, x):
    """the continued fraction of the regularised incomplete beta function (as ledger_w1._betacf)"""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def _ibeta(a, b, x):
    """the regularised incomplete beta function I_x(a, b) (as ledger_w1._ibeta)"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def t_sf2(t, nu):
    """P(|T| > t) for Student's t with nu degrees of freedom (the normal for nu = inf)"""
    if nu == float("inf"):
        return norm_sf2(t)
    return _ibeta(nu / 2.0, 0.5, nu / (nu + t * t))


def chi2_cdf(x, k):
    """P(chi^2_k <= x), accurate when small (the series of the regularised lower incomplete gamma; 1 - chi2_sf above
    the mean)"""
    if k <= 0:
        return float("nan")
    if x <= 0:
        return 0.0
    a, y = 0.5 * k, 0.5 * x
    if y >= a + 1:
        return 1.0 - chi2_sf(x, k)
    s = t = 1.0 / a
    ap = a
    for _ in range(100000):
        ap += 1
        t *= y / ap
        s += t
        if abs(t) < abs(s) * 1e-15:
            break
    return min(1.0, s * math.exp(-y + a * math.log(y) - math.lgamma(a)))


def satterthwaite(parts):
    """the Welch-Satterthwaite degrees of freedom of a sum of variance estimates [(variance, degrees of freedom)]:
    (sum v)^2 / sum (v^2 / dof), floored at 1; 1 when a part that carries variance has no degree of freedom (fewer than
    one, or unknown: None), inf when no part carries any"""
    s = sum(v for v, n in parts if v > 0)
    if s <= 0:
        return float("inf")
    if any(v > 0 and not (n is not None and n >= 1) for v, n in parts):
        return 1.0
    return max(1.0, s * s / sum(v * v / n for v, n in parts if v > 0))


def variance_parts(e, g):
    """the parts of the variance C_gg of an estimate (estimate()) with their degrees of freedom, as estimate() forms
    it: one run, C_gg with R - 1; several runs, (W_j / W)^2 C_j,gg with R_j - 1 each; the pooled covariance, C_gg with
    R - 1 (R the replicas of all the runs)"""
    if len(e["runs"]) == 1 or e["pooled"]:
        return [(e["C"][g][g], e["R"] - 1)]
    return [((x["W"] / e["N"]) ** 2 * x["C"][g][g], x["R"] - 1) for x in e["runs"]]


# ------------------------------------------------------------------------------------------------------ the ledger
def orders_path(ledger):
    return os.path.join(ledger, "orders.json")


def load_orders(ledger):
    p = orders_path(ledger)
    if not os.path.exists(p):
        return {"format": FORMAT, "rows": ROWS, "parts": collections.OrderedDict()}
    o = load_json(p)
    if o.get("format") != FORMAT:
        raise LedgerError("%s: format %r, not %s" % (p, o.get("format"), FORMAT))
    return o


def save_orders(ledger, orders):
    write_atomic(orders_path(ledger), dump_json(orders))


def part_dir(ledger, part):
    return os.path.join(ledger, part)


def file_name(kind, first):
    return "%s-%07d.tsv" % (kind, first)


def file_ranges(nunits, rows=ROWS):
    """[(first, rows)] of the files of a part of nunits positions"""
    out = []
    first = 0
    while first < nunits:
        out.append((first, min(rows, nunits - first)))
        first += rows
    return out


def write_units(ledger, part, units, rows=ROWS):
    """units-NNNNNNN.tsv from the production list [(id, cls, budget, cmax, key)]; returns [(name, first, rows,
    sha256)]"""
    d = part_dir(ledger, part)
    os.makedirs(d, exist_ok=True)
    out = []
    for first, n in file_ranges(len(units), rows):
        L = ["id\tcls\tbudget\tcmax\tkey\tC\tpoints"]
        for i, cls, budget, cmax, key in units[first:first + n]:
            L.append("%d\t%s\t%s\t%s\t%s\t%d\t%d" % (i, cls, budget, cmax, key, ncomp(key), points(key)))
        name = file_name("units", first)
        text = "\n".join(L) + "\n"
        write_atomic(os.path.join(d, name), text)
        out.append(dict(name=name, first=first, rows=n, sha256=sha256_text(text)))
    return out


def read_units(ledger, part, files):
    """[(id, cls, budget, cmax, key, C, points)] in list order from the part's units- files"""
    out = []
    for f in files:
        if not f["name"].startswith("units-"):
            continue
        with open(os.path.join(part_dir(ledger, part), f["name"])) as fh:
            next(fh)
            for line in fh:
                p = line.rstrip("\n").split("\t")
                out.append((int(p[0]), p[1], p[2], p[3], p[4], int(p[5]), int(p[6])))
    return out


class Stats:
    """the registers of a part: seeds (the column groups, in manifest order) and per list position a list of groups,
    each the NREG fields of the group as one tab-joined string, or None (the run did not sample the unit): one object
    per (unit, run), so that the d4 part with ten runs stays well under a gigabyte"""

    def __init__(self, seeds, rows):
        self.seeds, self.rows = seeds, rows

    @staticmethod
    def empty(nunits):
        return Stats([], [[] for _ in range(nunits)])

    @staticmethod
    def read(ledger, part, files, nunits):
        seeds = None
        rows = []
        for f in files:
            if not f["name"].startswith("stats-"):
                continue
            with open(os.path.join(part_dir(ledger, part), f["name"])) as fh:
                hdr = next(fh).rstrip("\n").split("\t")
                s = [int(c.split(":")[1]) for c in hdr[::NREG]]
                if seeds is None:
                    seeds = s
                elif s != seeds:
                    raise LedgerError("%s: other column groups than the first stats file" % f["name"])
                for line in fh:
                    p = line.rstrip("\n").split("\t")
                    if len(p) != NREG * len(s):
                        raise LedgerError("%s: a line has %d fields, not %d" % (f["name"], len(p), NREG * len(s)))
                    rows.append([None if p[k * NREG] == "" else "\t".join(p[k * NREG:(k + 1) * NREG])
                                 for k in range(len(s))])
        if seeds is None:
            return Stats.empty(nunits)
        if len(rows) != nunits:
            raise LedgerError("stats files: %d rows for %d units" % (len(rows), nunits))
        return Stats(seeds, rows)

    def add_group(self, seed, regs_by_pos):
        """a new column group: {position: [NREG strings]}"""
        if seed in self.seeds:
            raise LedgerError("seed base %d already has a column group" % seed)
        self.seeds.append(seed)
        for pos, row in enumerate(self.rows):
            g = regs_by_pos.get(pos)
            row.append(None if g is None else "\t".join(g))

    def write(self, ledger, part, rows=ROWS):
        """the stats- files; returns [(name, first, rows, sha256)]"""
        d = part_dir(ledger, part)
        hdr = "\t".join("%s:%d" % (r, s) for s in self.seeds for r in REGS)
        empty = "\t".join([""] * NREG)
        out = []
        for first, n in file_ranges(len(self.rows), rows):
            L = [hdr]
            for row in self.rows[first:first + n]:
                L.append("\t".join(empty if g is None else g for g in row))
            name = file_name("stats", first)
            text = "\n".join(L) + "\n"
            write_atomic(os.path.join(d, name), text)
            out.append(dict(name=name, first=first, rows=n, sha256=sha256_text(text)))
        return out

    def regs(self, pos):
        """[(seed, {register: number})] of the runs that sampled the unit at list position pos, in manifest order
        (the counts R, n, nbad as int, W as float: the assemblers' W is a sum of floats)"""
        out = []
        for seed, g in zip(self.seeds, self.rows[pos]):
            if g is not None:
                out.append((seed, dict(zip(REGS, (int(x) if r in INT_REGS else float(x)
                                                  for r, x in zip(REGS, g.split("\t")))))))
        return out


# ---------------------------------------------------------------------------------------------------- a run's jobs
class Job:
    """the files of one job of a run: a job's output directory, a results tarball (extracted to scratch), or the
    archive's copy"""
    NAMES = ("settings", "list", "bundle", "state", "results", "runlog", "launchlog", "onept", "onept_sums")
    REL = {"settings": "settings.txt", "list": "list.txt", "bundle": os.path.join("bundle", "bundle.txt"),
           "state": os.path.join("prod", "state.txt"), "results": os.path.join("prod", "results.txt"),
           "runlog": os.path.join("prod", "run.log"), "launchlog": "launch.log",
           "onept": os.path.join("onept", "onept.txt"), "onept_sums": os.path.join("onept", "SHA256SUMS")}
    ARCHIVED = {"settings": "settings.txt", "list": "list.txt", "bundle": "bundle.txt", "state": "state.txt.xz",
                "results": "results.txt.xz", "runlog": "run.log", "launchlog": "launch.log",
                "onept_sums": "onept.SHA256SUMS"}

    def __init__(self, name, paths):
        self.name, self.paths = name, paths
        self.settings = read_kv(paths.get("settings"))
        self.bundle = read_kv(paths.get("bundle"))

    @staticmethod
    def from_dir(d):
        paths = {}
        for k, rel in Job.REL.items():
            for p in (os.path.join(d, rel), os.path.join(d, rel + ".xz")):
                if os.path.exists(p):
                    paths[k] = p
                    break
        return Job(os.path.basename(os.path.normpath(d)), paths)

    @staticmethod
    def from_archive(d, j):
        paths = {}
        for k, rel in Job.ARCHIVED.items():
            p = os.path.join(d, "j%d.%s" % (j, rel))
            if os.path.exists(p):
                paths[k] = p
        return Job("j%d" % j, paths)

    def job(self):
        return int(self.settings.get("JOB", "-1"))


def open_jobs(args, scratch=None):
    """job directories or results tarballs -> [Job]; a tarball is extracted into scratch (a new directory each)"""
    jobs = []
    for a in args:
        if os.path.isdir(a):
            jobs.append(Job.from_dir(a))
        elif os.path.isfile(a) and (a.endswith(".tar.gz") or a.endswith(".tgz") or a.endswith(".tar")):
            d = tempfile.mkdtemp(prefix="ledger-job-", dir=scratch)
            with tarfile.open(a) as tf:
                members = [m for m in tf.getmembers() if not (m.name.startswith("/") or ".." in m.name.split("/"))]
                tf.extractall(d, members)
            inner = [os.path.join(d, x) for x in os.listdir(d)]
            root = inner[0] if len(inner) == 1 and os.path.isdir(inner[0]) else d
            j = Job.from_dir(root)
            j.name = os.path.basename(a).split(".tar")[0]
            jobs.append(j)
        else:
            raise LedgerError("%s: neither a job directory nor a results tarball" % a)
    return jobs


def parse_runlog(path):
    """the kernel table line, the self-test and refcheck counts and the production seconds of run.log (the
    refcheck line may be in launch.log instead)"""
    out = {"table": None, "selftest": None, "refcheck": None, "production_s": None}
    if not path or not os.path.exists(path):
        return out
    with open(path, errors="replace") as fh:
        for line in fh:
            m = re.search(r"table (\S+) \(nr (\d+) nth (\d+) h ([0-9.eE+-]+) svar (\d+) hsub (\d+) mu (\d+)\)", line)
            if m and out["table"] is None:
                out["table"] = dict(file=os.path.basename(m.group(1)), nr=int(m.group(2)), nth=int(m.group(3)),
                                    h=float(m.group(4)), svar=int(m.group(5)), hsub=int(m.group(6)), mu=int(m.group(7)))
            m = re.match(r"self-test: (\d+) classes PASS, (\d+) FAIL", line)
            if m:
                out["selftest"] = (int(m.group(1)), int(m.group(2)))
            m = re.match(r"refcheck: (\d+) integrals PASS, (\d+) FAIL", line)
            if m:
                out["refcheck"] = (int(m.group(1)), int(m.group(2)))
            m = re.match(r"done: production ([0-9.]+) s this job", line)
            if m:
                out["production_s"] = float(m.group(1))
    return out


def parse_launchlog(path):
    """exit code, wall seconds (start UTC on line 1, clock at 'exit code': the 'exit code' line carries no date, so
    the wall time is modulo 24 h), the refcheck counts, the UTC date"""
    out = {"exit": None, "wall_s": None, "refcheck": None, "date": None}
    if not path or not os.path.exists(path):
        return out
    with open(path, errors="replace") as fh:
        txt = fh.read()
    lines = txt.splitlines()
    t0 = re.search(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)Z\s*$", lines[0]) if lines else None
    if t0:
        out["date"] = t0.group(1) + t0.group(2) + t0.group(3)
    ex = re.findall(r"exit code (\d+) \((\d+):(\d+):(\d+)\)", txt)
    if ex:
        m = ex[-1]
        out["exit"] = int(m[0])
        if t0:
            start = 3600 * int(t0.group(4)) + 60 * int(t0.group(5)) + int(t0.group(6))
            end = 3600 * int(m[1]) + 60 * int(m[2]) + int(m[3])
            out["wall_s"] = (end - start) % 86400
    rc = re.findall(r"refcheck: (\d+) integrals PASS, (\d+) FAIL", txt)
    if rc:
        out["refcheck"] = (int(rc[-1][0]), int(rc[-1][1]))
    return out


def results_header(path):
    """the sampler settings string of results.txt (line 1, between 'settings: ' and '; seed') and {id: C}"""
    settings, C = None, {}
    if not path or not os.path.exists(path):
        return settings, C
    with openf(path) as fh:
        for line in fh:
            if line.startswith("#"):
                m = re.search(r"settings: (.*?); seed", line)
                if m and settings is None:
                    settings = m.group(1)
                continue
            p = line.split()
            if len(p) > 4:
                C[int(p[0])] = int(p[3])
    return settings, C


# ---------------------------------------------------------------------------------------------- reading a run
class RunData:
    """the classes of a run reduced per (unit, replica): the running sums of d4asm.read_states (W, md, mg, mask) in
    flat arrays [unit index k x REPS + (replica - FIRST)], the per-unit diagnostics, and the counters"""

    def __init__(self, ids, first, reps):
        self.ids, self.first, self.reps = ids, first, reps        # ids: the units of the jobs' lists, in list order
        self.k = {i: k for k, i in enumerate(ids)}
        n = len(ids) * reps
        self.W = array.array("d", [0.0]) * n
        self.md = array.array("d", [0.0]) * n
        self.mg = array.array("d", [0.0]) * n
        self.mask = array.array("q", [0]) * n
        self.n = array.array("q", [0]) * len(ids)
        self.nbad = array.array("q", [0]) * len(ids)
        self.dev = array.array("d", [0.0]) * len(ids)
        self.maxw = array.array("d", [0.0]) * len(ids)
        self.classes = self.dup = self.wrongseed = self.outside = self.foreign = self.short = 0
        self.job_classes = []


def read_run(jobs, owner, seed, first, reps):
    """the state files of the jobs streamed once; owner: {id: job index} (the jobs' lists); the arithmetic of
    d4asm.read_states (the first occurrence of a class wins).  A line with other than STATE_FIELDS fields is
    counted in D.short (a state file cut by a kill ends in one; d3prod's load_state ignores it; the merge refuses
    the run); a '#' line or an empty line is skipped; a compressed state file that ends before its end-of-stream
    marker is a LedgerError"""
    ids = [i for i in owner]
    D = RunData(ids, first, reps)
    D.job_classes = [0] * len(jobs)
    for ji, job in enumerate(jobs):
        sf = job.paths.get("state")
        if not sf:
            continue
        try:
            with openf(sf) as fh:
                _read_states(fh, ji, owner, seed, first, reps, D)
        except (EOFError, lzma.LZMAError) as e:
            raise LedgerError("REFUSED: %s: the state file %s cannot be read to its end (%s): truncated or corrupt"
                              % (job.name, os.path.basename(sf), e))
    return D


def _read_states(fh, ji, owner, seed, first, reps, D):
    for line in fh:
        p = line.split()
        if not p or p[0].startswith("#"):
            continue
        if len(p) != STATE_FIELDS:
            D.short += 1
            continue
        i = int(p[0])
        if owner.get(i) != ji:
            D.foreign += 1
            continue
        r, c, sd = int(p[1]), int(p[2]), int(p[3])
        if sd != seed + r:
            D.wrongseed += 1
        if r < first or r >= first + reps:
            D.outside += 1
            continue
        k = D.k[i]
        j = k * reps + (r - first)
        if D.mask[j] >> c & 1:
            D.dup += 1
            continue
        D.classes += 1
        D.job_classes[ji] += 1
        n = float(p[5])
        D.W[j] += float(p[4])
        if n > 0:
            D.md[j] += (float(p[7]) + float(p[8])) / n
            D.mg[j] += (float(p[11]) + float(p[12])) / n
        D.mask[j] |= 1 << c
        D.n[k] += int(n)
        D.nbad[k] += int(float(p[6]))
        D.dev[k] += float(p[19])
        w = float(p[18])
        if w > D.maxw[k]:
            D.maxw[k] = w


def replicas_of(D, k, C):
    """the complete replicas of unit k: [(W, m_dd, m_gd)] in ascending replica number (d4asm's reduction)"""
    full = (1 << C) - 1
    out = []
    b = k * D.reps
    for s in range(D.reps):
        if D.mask[b + s] == full:
            out.append((D.W[b + s], D.md[b + s] / C, D.mg[b + s] / C))
    return out


def fold(reps, n, nbad, dev, maxw):
    """the registers of a unit for one run from its complete replicas (README, 'The registers'): strings"""
    R = len(reps)
    if R == 0:
        return None
    W = sum(x[0] for x in reps)
    W2 = sum(x[0] * x[0] for x in reps)
    S = [sum(x[0] * x[1 + g] for x in reps) for g in (0, 1)]
    I = [S[g] / W for g in (0, 1)]
    M = {}
    for (g, h), name in (((0, 0), "M_dd"), ((1, 1), "M_gd"), ((0, 1), "M_dg")):
        M[name] = sum(x[0] * (x[1 + g] - I[g]) * (x[1 + h] - I[h]) for x in reps)
    Id = sum(x[0] * (x[1] - x[2]) for x in reps) / W
    M["M_df"] = sum(x[0] * ((x[1] - x[2]) - Id) ** 2 for x in reps)
    Q2 = [sum(x[0] * x[0] * x[1 + g] * x[1 + g] for x in reps) for g in (0, 1)]
    return ["%d" % R, "%d" % int(W), repr(W2), repr(S[0]), repr(S[1]), repr(M["M_dd"]), repr(M["M_gd"]),
            repr(M["M_dg"]), repr(M["M_df"]), repr(Q2[0]), repr(Q2[1]), "%d" % n, "%d" % nbad, "%.6f" % dev,
            "%.6g" % maxw]


# ------------------------------------------------------------------------------------------- the estimate of a unit
def _zero22():
    return [[0.0, 0.0], [0.0, 0.0]]


def estimate(regs):
    """regs: [(seed, {register: float})] of the runs that sampled a unit, in manifest order (README, 'The error
    model'): I, C (2 x 2), U (or None), R, N (= W), ediff2 (the variance of the gauge difference), runs (per run:
    seed, R, W, I_j, C_j), pooled (True when the per-run rule could not be used)"""
    R = sum(r["R"] for s, r in regs)
    W = sum(r["W"] for s, r in regs)
    S = [sum(r["S_dd"] for s, r in regs), sum(r["S_gd"] for s, r in regs)]
    I = [S[g] / W for g in (0, 1)]
    runs = []
    for seed, r in regs:
        Rj, Wj = r["R"], r["W"]
        Ij = [r["S_dd"] / Wj, r["S_gd"] / Wj]
        Cj = _zero22()
        dj = 0.0
        if Rj > 1:
            den = (Rj - 1) * Wj
            Cj = [[r["M_dd"] / den, r["M_dg"] / den], [r["M_dg"] / den, r["M_gd"] / den]]
            dj = r["M_df"] / den
        runs.append(dict(seed=seed, R=Rj, W=Wj, I=Ij, C=Cj, ediff2=dj))
    pooled = False
    if len(runs) == 1:
        C, ed2 = runs[0]["C"], runs[0]["ediff2"]
    elif all(x["R"] >= 2 for x in runs):
        C = _zero22()
        ed2 = 0.0
        for x in runs:
            f = (x["W"] / W) ** 2
            for g in (0, 1):
                for h in (0, 1):
                    C[g][h] += f * x["C"][g][h]
            ed2 += f * x["ediff2"]
    else:
        pooled = True
        C = _zero22()
        ed2 = 0.0
        if R > 1:
            Id = (S[0] - S[1]) / W
            for seed, r in regs:
                Wj = r["W"]
                Ij = [r["S_dd"] / Wj, r["S_gd"] / Wj]
                for (g, h), name in (((0, 0), "M_dd"), ((1, 1), "M_gd"), ((0, 1), "M_dg")):
                    v = (r[name] + Wj * (Ij[g] - I[g]) * (Ij[h] - I[h])) / ((R - 1) * W)
                    C[g][h] += v
                    if g != h:
                        C[h][g] += v
                ed2 += (r["M_df"] + Wj * ((Ij[0] - Ij[1]) - Id) ** 2) / ((R - 1) * W)
    U = None
    W2 = sum(r["W2"] for s, r in regs)
    if R > 1 and W * W > W2:
        Q2 = [sum(r["Q2_dd"] for s, r in regs), sum(r["Q2_gd"] for s, r in regs)]
        U = [(S[g] * S[g] - Q2[g]) / (W * W - W2) for g in (0, 1)]
    return dict(I=I, C=C, U=U, R=R, N=W, ediff2=ed2, runs=runs, pooled=pooled)


# the merge test of rule 7 (README, 'Merging a run'): its statistic is merge_test's 'student' block and its verdict
# merge_test_failures, called by the merge (merge_run) and by check L19 alike; merge_test_lines is the report
MERGE_RULE = "t-WS-1"         # the rule's statistic, recorded in every test that it judges
MERGE_P = 1e-6                # a p-value of the statistic below it, in either gauge, fails the test
MERGE_STRATA = (0.25, 0.75)   # the bounds of the strata of the new run's share of the variance (recorded only)


def _fin(x):
    """x, or None when it is infinite (JSON has no infinity)"""
    return None if x is None or x == float("inf") else x


def merge_test(new, old):
    """the merge test of a run against the runs before it on the units they share: new, old: {position: estimate}.
    Per gauge and unit z = (I_new - I_old) / sqrt(C_new + C_old).  Per gauge, with the errors taken as exact (z
    normal): chi2 = sum z^2 over the dof units and its chi^2 tail p, the largest |z| (max_z) and p_bonferroni = dof x
    its two-sided normal tail, the five largest |z| (worst: position, z).  The rule's statistic, in 'student': C_new and
    C_old are estimated from the replicas, so z is taken as Student's t with nu degrees of freedom, those of C_new +
    C_old by Welch-Satterthwaite over the parts of each (variance_parts, satterthwaite), and u as the normal deviate
    with the same two-sided tail (|u| <= |z|); sum_u2 = sum u^2 and its chi^2 tail p, its lower tail p_lower (small
    when the errors are overstated), the largest |u| (max_u) and p_bonferroni = dof x its two-sided normal tail,
    sum_Ez2 = sum nu / (nu - 2), the expectation of chi2 under the rule (None when a nu is 2 or less), the smallest
    and the median nu, sum u^2 by stratum of the new run's share of the variance C_new / (C_new + C_old) between the
    bounds MERGE_STRATA (strata: share_from, share_to, n, sum_u2, p, p_lower), the five largest |u| (worst: position,
    z, nu, u)"""
    out = {}
    bounds = (0.0,) + MERGE_STRATA + (1.0,)
    for g, gn in enumerate(GAUGES):
        chi, su, ez, n, worst, rows = 0.0, 0.0, 0.0, 0, [], []
        strata = [[0, 0.0] for _ in bounds[1:]]
        for pos in new:
            if pos not in old:
                continue
            vn, vo = new[pos]["C"][g][g], old[pos]["C"][g][g]
            v = vn + vo
            if v <= 0:
                continue
            z = (new[pos]["I"][g] - old[pos]["I"][g]) / math.sqrt(v)
            nu = satterthwaite(variance_parts(new[pos], g) + variance_parts(old[pos], g))
            u = math.copysign(norm_isf2(t_sf2(abs(z), nu)), z)
            chi += z * z
            su += u * u
            ez = None if ez is None or nu <= 2 else ez + (1.0 if nu == float("inf") else nu / (nu - 2))
            n += 1
            k = sum(1 for b in MERGE_STRATA if vn / v >= b)
            strata[k][0] += 1
            strata[k][1] += u * u
            worst.append((abs(z), pos, z))
            rows.append((abs(u), pos, z, nu, u))
        worst.sort(reverse=True)
        rows.sort(reverse=True)
        nus = sorted(r[3] for r in rows)
        zmax = worst[0][0] if worst else 0.0
        umax = rows[0][0] if rows else 0.0
        student = dict(rule=MERGE_RULE, sum_u2=su, p=chi2_sf(su, n) if n else None,
                       p_lower=chi2_cdf(su, n) if n else None, max_u=umax,
                       p_bonferroni=min(1.0, n * norm_sf2(umax)) if n else None, sum_Ez2=ez if n else None,
                       nu_min=_fin(nus[0]) if n else None, nu_median=_fin(nus[n // 2]) if n else None,
                       strata=[dict(share_from=lo, share_to=hi, n=m, sum_u2=s, p=chi2_sf(s, m) if m else None,
                                    p_lower=chi2_cdf(s, m) if m else None)
                               for lo, hi, (m, s) in zip(bounds[:-1], bounds[1:], strata)],
                       worst=[dict(position=pos, z=z, nu=_fin(nu), u=u) for a, pos, z, nu, u in rows[:5]])
        out[gn] = dict(chi2=chi, dof=n, p=chi2_sf(chi, n) if n else None, max_z=zmax,
                       p_bonferroni=min(1.0, n * norm_sf2(zmax)) if n else None,
                       worst=[dict(position=pos, z=z) for a, pos, z in worst[:5]], student=student)
    return out


def merge_test_failures(check):
    """the reasons why a merge test (merge_test's, or one recorded in the manifest) fails rule 7, [] when it passes:
    in either gauge, a p-value of the rule's statistic (its 'student' block: p, p_bonferroni) below MERGE_P.  A test
    with units but without the rule's statistic, or with that of another rule, fails, said so"""
    out = []
    for gn, c in (check or {}).items():
        if not c.get("dof"):
            continue
        s = c.get("student")
        if not s or s.get("rule") != MERGE_RULE:
            out.append("merge test (%s): not judged by the statistic of rule 7 (%s)" % (gn, MERGE_RULE))
        elif s["p"] < MERGE_P or s["p_bonferroni"] < MERGE_P:
            out.append("merge test (%s): under Student's t sum u^2 %.1f / %d (p %.2e), largest |u| %.2f (Bonferroni p "
                       "%.2e); with the errors taken as exact chi2 %.1f (p %.2e), largest |z| %.2f (Bonferroni p "
                       "%.2e)" % (gn, s["sum_u2"], c["dof"], s["p"], s["max_u"], s["p_bonferroni"], c["chi2"],
                                  c["p"], c["max_z"], c["p_bonferroni"]))
    return out


def merge_test_lines(check, nbefore):
    """the lines of the merge's report on a merge test (merge_test's) against nbefore runs: per gauge, the rule's
    statistic and the one with the errors taken as exact; the strata; a note when sum u^2 is below its lower 1e-6
    quantile (the errors look overstated: recorded, not judged)"""
    out = []
    nu = lambda x: "inf" if x is None else "%.0f" % x  # noqa: E731
    for gn, c in (check or {}).items():
        if not c["dof"]:
            continue
        s = c["student"]
        out.append("merge test against the %d run(s) before (%s): %d units; rule %s: sum u^2 %.1f (p %.3g, lower tail "
                   "%.3g), largest |u| %.2f (Bonferroni p %.3g), nu from %s (median %s); with the errors taken as "
                   "exact: chi2 %.1f (p %.3g; %s under the rule), largest |z| %.2f (Bonferroni p %.3g)" % (
                       nbefore, gn, c["dof"], s["rule"], s["sum_u2"], s["p"], s["p_lower"], s["max_u"],
                       s["p_bonferroni"], nu(s["nu_min"]), nu(s["nu_median"]), c["chi2"], c["p"],
                       "expected %.1f" % s["sum_Ez2"] if s["sum_Ez2"] is not None else "no finite expectation",
                       c["max_z"], c["p_bonferroni"]))
        out.append("  sum u^2 by the new run's share of the variance (%s): %s" % (gn, "; ".join(
            "%g to %g, %d units, %.1f (p %.3g)" % (x["share_from"], x["share_to"], x["n"], x["sum_u2"], x["p"])
            if x["n"] else "%g to %g, no units" % (x["share_from"], x["share_to"]) for x in s["strata"])))
        if s["p_lower"] < MERGE_P:
            out.append("NOTE (%s): sum u^2 is below its lower 1e-6 quantile (p %.2e): the errors look overstated "
                       "(recorded, not judged)" % (gn, s["p_lower"]))
    return out


# --------------------------------------------------------------------------------------------------- the archive
def archive_dir(archive, part, cid):
    return os.path.join(archive, part, cid)


def archive_job(archive, part, cid, job, j):
    """copy a job's files into the archive (state and results xz-compressed); returns {archived name: sha256 of the
    bytes}, each compressed copy checked to decompress to its SHA-256"""
    d = archive_dir(archive, part, cid)
    os.makedirs(d, exist_ok=True)
    out = collections.OrderedDict()
    for k, rel in Job.ARCHIVED.items():
        src = job.paths.get(k)
        if not src:
            continue
        dst = os.path.join(d, "j%d.%s" % (j, rel))
        h = hashlib.sha256()
        if rel.endswith(".xz"):
            with openf(src, "rb") as fi, lzma.open(dst + ".new", "wb", preset=ARCHIVE_PRESET) as fo:
                for b in iter(lambda: fi.read(1 << 20), b""):
                    h.update(b)
                    fo.write(b)
            os.replace(dst + ".new", dst)
            if sha256_file(dst, decompress=True) != h.hexdigest():
                raise LedgerError("%s: the archived copy does not decompress to its SHA-256" % dst)
        else:
            with open(src, "rb") as fi:
                data = fi.read()
            h.update(data)
            if os.path.exists(dst):
                with open(dst, "rb") as fh:
                    if fh.read() != data:
                        raise LedgerError("%s: already archived with other contents" % dst)
            else:
                write_atomic(dst, data, binary=True)
        out[rel] = h.hexdigest()
    return out


def archived_jobs(archive, part, entry):
    """the Jobs of a merged contribution from the archive (None if it is not there)"""
    d = archive_dir(archive, part, entry["id"])
    if not os.path.isdir(d):
        return None
    jobs = []
    for jd in entry["jobs"]:
        jobs.append(Job.from_archive(d, jd["job"]))
    return jobs


# ------------------------------------------------------------------------------------------- the part's totals
def totals(stats, units):
    """the sampling totals of a part from its registers: units sampled, replicas per unit (histogram), samples,
    device seconds, classes with non-finite samples"""
    sampled, samples, dev, nbad = 0, 0, 0.0, 0
    hist = collections.Counter()
    for pos in range(len(units)):
        regs = stats.regs(pos)
        if not regs:
            continue
        sampled += 1
        hist[sum(int(r["R"]) for s, r in regs)] += 1
        samples += sum(int(r["W"]) for s, r in regs)
        dev += sum(r["dev_s"] for s, r in regs)
        nbad += sum(int(r["nbad"]) for s, r in regs)
    return dict(units=len(units), units_sampled=sampled, runs=len(stats.seeds),
                replicas=[[r, n] for r, n in sorted(hist.items())], samples=samples, device_s=round(dev, 6),
                nbad=nbad)


# ------------------------------------------------------------------------------------------------ opening a part
def _store(ledger, part, sub, src, xz):
    """copy a file into <part>/<sub>/ (xz-compressed if asked); {file, sha256, sha256_source, from}"""
    d = os.path.join(part_dir(ledger, part), sub) if sub else part_dir(ledger, part)
    os.makedirs(d, exist_ok=True)
    name = os.path.basename(src)
    if xz and not name.endswith(".xz"):
        name += ".xz"
    dst = os.path.join(d, name)
    if name.endswith(".xz") and not src.endswith(".xz"):
        with open(src, "rb") as fi, lzma.open(dst + ".new", "wb", preset=6) as fo:
            for b in iter(lambda: fi.read(1 << 20), b""):
                fo.write(b)
        os.replace(dst + ".new", dst)
    else:
        with open(src, "rb") as fi:
            write_atomic(dst, fi.read(), binary=True)
    rel = (sub + "/" if sub else "") + name
    out = collections.OrderedDict(file=rel, sha256=sha256_file(dst))
    if name.endswith(".xz"):
        out["sha256_source"] = sha256_file(dst, decompress=True)
    return out, dst


def open_part(ledger, part, spec):
    """a new part from its spec (kind, accepts, list, bundle, kernel, sampler, assembly): the units file from the
    list, the list stored in inputs/, the entry of orders.json without stats"""
    orders = load_orders(ledger)
    if part in orders["parts"]:
        raise LedgerError("part %s is already open" % part)
    units = read_list(spec["list"])
    ids = [u[0] for u in units]
    if len(set(ids)) != len(ids):
        raise LedgerError("the list has repeated ids")
    files = write_units(ledger, part, units, orders.get("rows", ROWS))
    lst, _ = _store(ledger, part, "inputs", spec["list"], True)
    lst["units"] = len(units)
    lst["from"] = spec.get("list_from", os.path.basename(spec["list"]))
    entry = collections.OrderedDict()
    entry["kind"] = spec["kind"]
    entry["accepts"] = list(spec.get("accepts", [part]))
    entry["list"] = lst
    entry["bundle"] = spec["bundle"]
    entry["kernel"] = spec["kernel"]
    entry["sampler"] = spec["sampler"]
    entry["files"] = files
    entry["inputs"] = collections.OrderedDict()
    entry["onept"] = collections.OrderedDict()
    entry["tablecorr"] = spec.get("tablecorr_default", {})
    entry["assembly"] = spec.get("assembly", {})
    entry["contributions"] = []
    entry["totals"] = totals(Stats.empty(len(units)), units)
    entry["opened_utc"] = utc_now()
    orders["parts"][part] = entry
    save_orders(ledger, orders)
    return entry


def import_inputs(ledger, part, spec):
    """the assembly inputs of a part from its spec: 'inputs' {name: {path, from, xz}}, 'onept' {table: {path, from}
    or {expected_sha256, from} when the file is not available}, 'tablecorr' {path | file, from, key, runs}"""
    orders = load_orders(ledger)
    entry = orders["parts"][part]
    for name, s in spec.get("inputs", {}).items():
        rec, dst = _store(ledger, part, "inputs", s["path"], s.get("xz", False))
        rec["from"] = s.get("from", os.path.basename(s["path"]))
        if s.get("about"):
            rec["about"] = s["about"]
        entry["inputs"][name] = rec
    for table, s in spec.get("onept", {}).items():
        if s.get("path"):
            want = s.get("expected_sha256") or entry["onept"].get(table, {}).get("expected_sha256")
            got = sha256_file(s["path"])
            if want and got != want:
                raise LedgerError("onept %s: %s has SHA-256 %s, the part expects %s: not imported" % (
                    table, s["path"], got[:16], want[:16]))
            rec, dst = _store(ledger, part, "", s["path"], True)
            os.replace(dst, os.path.join(part_dir(ledger, part), "onept-%s.txt.xz" % table))
            rec["file"] = "onept-%s.txt.xz" % table
            n, kern = 0, None
            with openf(os.path.join(part_dir(ledger, part), rec["file"])) as fh:
                for line in fh:
                    if line.startswith("#"):
                        m = re.search(r"sha256 ([0-9a-f]+)", line)
                        if m:
                            kern = m.group(1)
                        continue
                    if line.strip():
                        n += 1
            rec["ids"] = n
            rec["kernel_sha256_prefix"] = kern
            rec["present"] = True
        else:
            rec = collections.OrderedDict(file="onept-%s.txt.xz" % table, present=False,
                                          expected_sha256=s.get("expected_sha256"))
        rec["from"] = s.get("from", "")
        if s.get("about"):
            rec["about"] = s["about"]
        entry["onept"][table] = rec
    if "tablecorr" in spec:
        s = spec["tablecorr"]
        rec = collections.OrderedDict()
        if s.get("path"):
            rec, dst = _store(ledger, part, "", s["path"], True)
        else:
            rec["file"] = s["file"]
            rec["sha256"] = sha256_file(os.path.join(INSTANTON, s["file"]))
        rec["key"] = s["key"]
        rec["from"] = s.get("from", "")
        if s.get("runs"):
            rec["runs"] = s["runs"]
        if s.get("about"):
            rec["about"] = s["about"]
        entry["tablecorr"] = rec
    if "assembly" in spec:
        entry["assembly"] = spec["assembly"]
    save_orders(ledger, orders)
    return entry


# ----------------------------------------------------------------------------------------------- merging a run
class Report(list):
    def say(self, s):
        self.append(s)


def _kernel_matches(a, b):
    return (a and b and a["file"] == b["file"] and a["nr"] == b["nr"] and a["nth"] == b["nth"]
            and a["svar"] == b["svar"] and a["hsub"] == b["hsub"] and a["mu"] == b["mu"]
            and abs(a["h"] - b["h"]) <= 1e-12 * abs(b["h"]))


def merge_run(ledger, archive, part, jobs, cid=None, package=None, note="", allow_partial=False, force=False,
              do_archive=True, replay=False, out=None):
    """fold a run (its jobs) into a part (README, 'Merging a run').  Returns (status, report lines): status 'merged',
    'forced' (merged with force over failed rules 3 to 7, the entry's forced and warnings recording it), 'noop' (the
    same id with the same files) or 'refused' (nothing written; force does not override rules 1 and 2, a seed base
    already merged or an id already merged with other files).  replay: the entry's merged_utc is not touched and the
    archive is not written (the jobs come from it)."""
    out = Report() if out is None else out
    orders = load_orders(ledger)
    if part not in orders["parts"]:
        raise LedgerError("part %s is not open (ledger-merge.py --open)" % part)
    P = orders["parts"][part]
    rows = orders.get("rows", ROWS)
    bad, warn = [], []
    # ---------------------------------------------------------------------------------------- rule 1: settings
    for j in jobs:
        if not j.settings:
            bad.append("%s: no settings.txt" % j.name)
    if bad:
        return _refuse(out, bad, forced_off=force)
    S = jobs[0].settings
    for key in ("SEED", "REPS", "SCALE", "NJOBS", "FIRST", "PART"):
        vals = sorted(set(j.settings.get(key, "0" if key == "FIRST" else "") for j in jobs))
        if len(vals) > 1:
            bad.append("the jobs differ in %s: %s" % (key, vals))
    part_label = S.get("PART", "")
    if part_label not in P["accepts"]:
        bad.append("PART %s is not one of %s" % (part_label, P["accepts"]))
    seed, reps = int(S.get("SEED", "0")), int(S.get("REPS", "0"))
    first, scale = int(S.get("FIRST", "0")), S.get("SCALE", "")
    njobs = int(S.get("NJOBS", "0"))
    have = sorted(j.job() for j in jobs)
    if have != list(range(njobs)):
        msg = "jobs %s of NJOBS %d" % (have, njobs)
        (warn if allow_partial else bad).append(msg + (" (--allow-partial)" if allow_partial else ""))
    if len(have) != len(set(have)):
        bad.append("a JOB index twice: %s" % have)
    for j in jobs:
        b = j.bundle.get("sha256")
        if b != P["bundle"]["sha256"]:
            bad.append("%s: leaf bundle %s, the part's is %s" % (j.name, (b or "?")[:16], P["bundle"]["sha256"][:16]))
        settings, _ = results_header(j.paths.get("results"))
        if settings != P["sampler"]:
            bad.append("%s: sampler settings %r, the part's are %r" % (j.name, settings, P["sampler"]))
        rl = parse_runlog(j.paths.get("runlog"))
        if not _kernel_matches(rl["table"], P["kernel"]):
            bad.append("%s: kernel table %s, the part's is %s" % (j.name, rl["table"], P["kernel"]))
        if j.paths.get("onept") and P.get("onept", {}).get("h025", {}).get("present"):
            want = P["onept"]["h025"].get("sha256_source")
            if sha256_file(j.paths["onept"]) != want:
                bad.append("%s: onept/onept.txt is not the part's one-point file" % j.name)
    # ------------------------------------------------------------------------------------------- rule 2: lists
    units = read_units(ledger, part, P["files"])
    pos_of = {u[0]: k for k, u in enumerate(units)}
    key_of = {u[0]: u[4] for u in units}
    C_of = {u[0]: u[5] for u in units}
    owner = collections.OrderedDict()
    for ji, j in enumerate(jobs):
        if not j.paths.get("list"):
            bad.append("%s: no list.txt" % j.name)
            continue
        for i, cls, budget, cmax, key in read_list(j.paths["list"]):
            if i in owner:
                bad.append("unit %d in the lists of two jobs" % i)
            owner[i] = ji
            if i not in key_of:
                bad.append("%s: unit %d is not in the part's list" % (j.name, i))
            elif key_of[i] != key:
                bad.append("%s: unit %d has another key than the part's list" % (j.name, i))
    if bad:
        # rules 1 and 2 describe what the run is (its part, bundle, sampler, kernel table, units): --force does not
        # override them, and nothing is merged
        return _refuse(out, bad, forced_off=force)
    owner = collections.OrderedDict(sorted(owner.items(), key=lambda kv: pos_of[kv[0]]))
    coverage = "all" if len(owner) == len(units) else dict(
        units=len(owner), sha256=sha256_text("\n".join(str(i) for i in owner) + "\n"))
    # ------------------------------------------------------------------------------------------- rule 3: classes
    D = read_run(jobs, owner, seed, first, reps)
    if D.wrongseed:
        bad.append("%d classes with a seed other than SEED + replica" % D.wrongseed)
    if D.foreign:
        bad.append("%d classes of units not in their job's list" % D.foreign)
    if D.outside:
        bad.append("%d classes of replicas outside %d..%d" % (D.outside, first, first + reps - 1))
    if D.short:
        bad.append("%d state line(s) cut short: a truncated or corrupt state file, not a partial run" % D.short)
    resC = {}
    for j in jobs:
        resC.update(results_header(j.paths.get("results"))[1])
    cbad = [i for i in owner if i in resC and resC[i] != C_of[i]]
    if cbad:
        bad.append("%d units whose C in results.txt is not ncomp(key), e.g. %s" % (len(cbad), cbad[:5]))
    # --------------------------------------------------------------------------------------- rule 4: completeness
    regs_by_pos = {}
    short = []
    nrep = collections.Counter()
    samples, device_s = 0, 0.0
    for i in owner:
        k = D.k[i]
        rr = replicas_of(D, k, C_of[i])
        nrep[len(rr)] += 1
        if len(rr) < reps:
            short.append(i)
        f = fold(rr, D.n[k], D.nbad[k], D.dev[k], D.maxw[k])
        if f is not None:
            regs_by_pos[pos_of[i]] = f
            samples += int(f[1])
            device_s += D.dev[k]
    if short:
        msg = "%d units with fewer than %d complete replicas (e.g. %s)" % (len(short), reps, short[:5])
        (warn if allow_partial else bad).append(msg + (" (--allow-partial)" if allow_partial else ""))
    # --------------------------------------------------------------------------------------- rule 5: independence
    for c in P["contributions"]:
        if c["first"] < first + reps and first < c["first"] + c["reps"]:
            bad.append("replicas %d..%d overlap contribution %s (%d..%d)" % (
                first, first + reps - 1, c["id"], c["first"], c["first"] + c["reps"] - 1))
        a0, a1 = seed + first, seed + first + reps - 1
        b0, b1 = c["seed"] + c["first"], c["seed"] + c["first"] + c["reps"] - 1
        if a0 <= b1 and b0 <= a1:
            bad.append("seeds %d..%d overlap contribution %s (%d..%d)" % (a0, a1, c["id"], b0, b1))
    # ----------------------------------------------------------------------------------------------- rule 6: logs
    jinfo = []
    date = None
    for ji, j in enumerate(jobs):
        rl, ll = parse_runlog(j.paths.get("runlog")), parse_launchlog(j.paths.get("launchlog"))
        rc = rl["refcheck"] or ll["refcheck"]
        if rl["selftest"] is None:
            bad.append("%s: no self-test line in run.log" % j.name)
        elif rl["selftest"][1]:
            bad.append("%s: self-test %d FAIL" % (j.name, rl["selftest"][1]))
        if rc is None:
            bad.append("%s: no refcheck line in run.log or launch.log" % j.name)
        elif rc[1]:
            bad.append("%s: refcheck %d FAIL" % (j.name, rc[1]))
        if ll["exit"] is None:
            bad.append("%s: no 'exit code' line in launch.log" % j.name)
        elif ll["exit"] != 0:
            bad.append("%s: exit code %d" % (j.name, ll["exit"]))
        date = date or ll["date"]
        jinfo.append(collections.OrderedDict(
            job=j.job(), name=j.name, exit=ll["exit"], wall_s=ll["wall_s"], production_s=rl["production_s"],
            selftest_pass=rl["selftest"][0] if rl["selftest"] else None,
            selftest_fail=rl["selftest"][1] if rl["selftest"] else None,
            refcheck_pass=rc[0] if rc else None, refcheck_fail=rc[1] if rc else None,
            classes=D.job_classes[ji], files=collections.OrderedDict()))
    cid = cid or "%s-%s-seed%d" % (date or "00000000", part, seed)
    # ------------------------------------------------------------------------------- the same id again: a no-op?
    old = [c for c in P["contributions"] if c["id"] == cid]
    if old:
        mine = {jd["job"]: dict((k, sha256_file(j.paths[kk], decompress=j.paths[kk].endswith(".xz")))
                                for kk, k in Job.ARCHIVED.items() if j.paths.get(kk))
                for j, jd in zip(jobs, jinfo)}
        theirs = {jd["job"]: dict(jd["files"]) for jd in old[0]["jobs"]}
        if mine == theirs:
            out.say("contribution %s is already merged with the same files: nothing to do" % cid)
            return "noop", out
        return _refuse(out, ["contribution %s is already merged with other files (a folded run cannot be replaced)"
                             % cid], forced_off=force)
    # ------------------------------------------------------------------------------------- rule 7: the merge test
    stats = Stats.read(ledger, part, P["files"], len(units))
    # the registers have one column group per seed base: not a rule that --force can override
    hard = ["seed base %d already has a column group" % seed] if seed in stats.seeds else []
    new, prev = {}, {}
    for pos, f in regs_by_pos.items():
        old_regs = stats.regs(pos)
        if not old_regs:
            continue
        new[pos] = estimate([(seed, dict(zip(REGS, (float(x) for x in f))))])
        prev[pos] = estimate(old_regs)
    check = merge_test(new, prev) if new else None
    bad += merge_test_failures(check)
    # ------------------------------------------------------------------------------------------------- the report
    out.say("run %s: PART %s, seed base %d, replicas %d..%d, SCALE %s, %d job(s) of NJOBS %d; bundle %s; %d units %s"
            % (cid, part_label, seed, first, first + reps - 1, scale, len(jobs), njobs, P["bundle"]["sha256"][:16],
               len(owner), "(the whole list)" if coverage == "all" else "(a sub-list of the part's %d)" % len(units)))
    out.say("classes: %d read (%d duplicates ignored, %d lines cut short); complete replicas per unit: %s; samples %d, "
            "device %.1f s" % (D.classes, D.dup, D.short, ", ".join("%d: %d units" % kv for kv in sorted(nrep.items())),
                               samples, device_s))
    for line in merge_test_lines(check, len(stats.seeds)):
        out.say(line)
    for w in warn:
        out.say("WARNING: " + w)
    if hard or (bad and not force):
        return _refuse(out, bad + hard, forced_off=force)
    # --force: rules 3 to 7 overridden, the run merged, the reasons kept in the manifest entry
    for b in bad:
        out.say("FORCED: " + b)
    # ------------------------------------------------------------------------------------------------ the archive
    if do_archive and not replay:
        for j, jd in zip(jobs, jinfo):
            jd["files"] = archive_job(archive, part, cid, j, j.job())
        out.say("archived under %s" % os.path.join(archive, part, cid))
    else:
        for j, jd in zip(jobs, jinfo):
            for kk, k in Job.ARCHIVED.items():
                if j.paths.get(kk):
                    jd["files"][k] = sha256_file(j.paths[kk], decompress=j.paths[kk].endswith(".xz"))
    # ------------------------------------------------------------------------------------------------ the registers
    stats.add_group(seed, regs_by_pos)
    sfiles = stats.write(ledger, part, rows)
    P["files"] = [f for f in P["files"] if f["name"].startswith("units-")] + sfiles
    entry = collections.OrderedDict()
    entry["id"] = cid
    entry["seed"] = seed
    entry["first"] = first
    entry["reps"] = reps
    entry["part_label"] = part_label
    entry["scale"] = scale
    entry["njobs"] = njobs
    entry["package"] = package
    entry["bundle_sha256"] = jobs[0].bundle.get("sha256")
    entry["jobs"] = jinfo
    entry["units"] = len(owner)
    entry["coverage"] = coverage
    entry["classes"] = D.classes
    entry["duplicates"] = D.dup
    entry["lines_cut"] = D.short
    entry["replicas"] = [[r, n] for r, n in sorted(nrep.items())]
    entry["samples"] = samples
    entry["device_s"] = round(device_s, 6)
    entry["complete"] = not short and have == list(range(njobs))
    entry["check"] = check
    entry["merged_utc"] = utc_now()
    entry["forced"] = bool(bad)
    entry["warnings"] = warn + ["forced: " + b for b in bad]
    entry["note"] = note
    P["contributions"].append(entry)
    P["totals"] = totals(stats, units)
    save_orders(ledger, orders)
    out.say("merged: column group %d added to %d units; %s" % (seed, len(regs_by_pos), ", ".join(
        "%s %s" % (f["name"], f["sha256"][:12]) for f in sfiles)))
    if bad:
        out.say("--force: merged in spite of the above (recorded in the manifest)")
        return "forced", out
    return "merged", out


def _refuse(out, bad, forced_off=False):
    """a refusal: the reasons, and nothing merged; forced_off: --force was given, but for what it does not override
    (rules 1 and 2, a seed base already merged, an id already merged with other files)"""
    for b in bad:
        out.say("REFUSED: " + b)
    if forced_off:
        out.say("--force overrides rules 3 to 7 only (not rules 1 and 2, a seed base already merged or an id already "
                "merged with other files): nothing was merged")
    return "refused", out

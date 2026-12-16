#!/usr/bin/env python3
# common.py -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>
#
# Shared code of the reproducibility checks (checks/<id>_<slug>.py): repository paths, loading of the
# repository's own Python tools, the CPU binary of the integrator (built on demand) and the compiled helpers
# (checks/tools/graphscan.cpp, integrators/tropical/tools/lists/listcheck.cpp), a cache of their outputs keyed by the
# SHA-256 of every input, and the final verdict line of a check.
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
"""Shared code of the checks.  Python >= 3.6, standard library only.

Every check prints its numbers and ends with exactly one verdict line, written by verdict():
    PASS <id>: <summary>     exit status 0
    FAIL <id>: <summary>     exit status 1
    SKIP <id>: needs <what>  exit status 2 (the parts that could run were run; their numbers are printed)
Binaries run with OMP_NUM_THREADS=2 (override with REBAR_THREADS); Python work is split over REBAR_JOBS processes
(default 2)."""
import array, glob, hashlib, importlib.util, math, multiprocessing, os, re, struct, subprocess, sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BUILD = os.path.join(HERE, "build")
CACHE = os.path.join(BUILD, "cache")
RESULTS = os.path.join(ROOT, "results", "checks")
GRAPHS = os.path.join(ROOT, "graphs")
GAU = os.path.join(GRAPHS, "lists")
INTEGRATOR = os.path.join(ROOT, "integrators", "tropical")
LISTS = os.path.join(INTEGRATOR, "data", "lists")
ITOOLS = os.path.join(INTEGRATOR, "tools")
SERIES = os.path.join(ROOT, "series")
GROUPS = os.path.join(ROOT, "groups")
LEDGER = os.environ.get("REBAR_LEDGER") or os.path.join(ROOT, "ledger")   # REBAR_LEDGER: another ledger, as series/
PAPER = os.path.join(ROOT, "papers", "ten-loop")
CPU = os.path.join(INTEGRATOR, "bin", "rebar-integrate.tropical-cpu")
THREADS = os.environ.get("REBAR_THREADS", "2")
JOBS = int(os.environ.get("REBAR_JOBS", "2"))
ENV = dict(os.environ, OMP_NUM_THREADS=THREADS)


def load(name, path):
    """Import a module from a file of the repository (the tools are scripts, not packages)."""
    if name in sys.modules:
        return sys.modules[name]
    d = os.path.dirname(path)
    sys.path.insert(0, d)            # their own sibling imports (rebar_ledger, zerodim_on, sumrules ...)
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    finally:
        sys.path.remove(d)
    return m


def gaugraph():
    return load("gaugraph", os.path.join(GRAPHS, "tools", "gaugraph.py"))


def series_module(name):
    return load(name, os.path.join(SERIES, name + ".py"))


def groups_module(name):
    return load(name, os.path.join(GROUPS, name + ".py"))


def run(cmd, stdin=None, timeout=None, cwd=None, env=None):
    """Run a command (list), return (status, stdout, stderr); binaries get OMP_NUM_THREADS (env: another environment)."""
    p = subprocess.run(cmd, input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                       timeout=timeout, env=env or ENV, cwd=cwd)
    return p.returncode, p.stdout, p.stderr


def python(script, *args, timeout=None):
    """Run one of the repository's Python tools with this interpreter, isolated (-I) as the house Makefiles do."""
    return run([sys.executable, "-I", "-B", script] + [str(a) for a in args], timeout=timeout)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def json_close(a, b, rtol, atol):
    """Two JSON trees (as loaded): the same keys, lengths, strings and flags, and every number x of a within
    rtol max(|x|, |y|) + atol of the number y of b in its place.  Returns (ok, numbers, differing, used, largest):
    used is the largest |x - y| / (rtol max(|x|, |y|) + atol), largest the largest |x - y|; a difference of
    structure makes used infinite."""
    stats = [0, 0, 0.0, 0.0]

    def walk(x, y):
        if isinstance(x, dict) and isinstance(y, dict):
            if set(x) != set(y):
                stats[2] = float("inf")
            for k in x:
                if k in y:
                    walk(x[k], y[k])
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                stats[2] = float("inf")
            for u, v in zip(x, y):
                walk(u, v)
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) and \
                not isinstance(y, bool):
            stats[0] += 1
            if x != y:
                stats[1] += 1
                d = abs(x - y)
                stats[2] = max(stats[2], d / (rtol * max(abs(x), abs(y)) + atol))
                stats[3] = max(stats[3], d)
        elif x != y:
            stats[2] = float("inf")
    walk(a, b)
    return stats[2] <= 1.0, stats[0], stats[1], stats[2], stats[3]


# The propagator table of the GPU runs of d3 and d4 (instanton/tropical/build/s3-h025.bin as the runs had it, SHA-256
# TABLE_SHA256), by its fingerprint: the 6 integers of its header and the number of radial nodes, the 8 doubles of
# its header, and for each of its parts (f, fp: the radial functions Phi, Phi'; tl, tt: the remainders of L and L_T
# on the grid) its largest absolute value, then the sum and the sum of absolute values (math.fsum) of each block of
# TABLE_CHUNK entries.  Another libm moves entries of the rebuilt table by their last bits (glibc 2.43 against the
# runs' machine: 31043 of the 2036385 entries of tl and 1302 of tt, by at most 1.05e-16 and 7.2e-17 of the part's
# largest value; f and fp identical), so the table is compared within TABLE_TOL of the part's largest value per entry.
TABLE_SHA256 = "b6d86d4b00ae9b69a9de5e5f7286fa6b8e08aa0ae8afb79974124619cac34694"
TABLE_CHUNK = 65536
TABLE_TOL = 1e-15
TABLE_RUNS = {
    "ints": [3, 177, 65, 160, 1, 1, 15361],
    "head": [0.025, 0.015625, 18.897251302546213, 18.89725130254613, 0.001953125, 2.7128083609408447, 1.0, 4.0],
    "f": [4.337387679976996, 1618.6248101167391, 1618.6248101167391],
    "fp": [5.017452404217604, -2220.7383004297553, 2220.7383004297553],
    "tl": [2.117126723876174, -20194.67499849874, 20194.67499849874, -16583.89790933957, 16583.89790933957,
           -10798.204179323668, 10798.289493059832, -6695.054408859475, 6708.511972552472, -4964.777878770403,
           5016.545936275221, -3366.628967105864, 3430.4093872082954, -2060.8176393613207, 2129.6712377660456,
           -1802.8764996855696, 1860.6749524699685, -1279.931155714822, 1320.8416057348072, -769.6398320738224,
           796.5027524985238, -657.4994984638224, 678.8158087902185, -444.8192759431018, 458.8178412664899,
           -275.29920082190176, 283.329957970306, -184.33635106425868, 190.64067397736227, -131.02152521408584,
           134.96647075093628, -80.84611165357528, 83.01260208459234, -43.90399243294999, 45.44496081597292,
           -32.38065503686669, 33.325293787817586, -18.926467312269732, 19.453236280035213, -9.466261885780003,
           9.759251937807237, -6.6994309536846925, 6.8906753618620975, -3.6807141117684794, 3.7841350208070423,
           -1.7677154025888984, 1.8176057512861932, -1.1219015359400264, 1.1544896192124743, -0.5980083746649771,
           0.6147088732919417, -0.2951071413173159, 0.3025541302136676, -0.13745073449995004, 0.14208905055929041,
           -0.08119492166271475, 0.08344395041781198, -0.03832033559366065, 0.03932933438900663, -0.015839001611856866,
           0.01632661340949604, -0.009211282203897468, 0.009464645661999003, -1.3199272736138729e-08,
           3.586456899799904e-08],
    "tt": [0.3854311368684806, -4761.546933382519, 4761.546933382519, -3997.3344572339056, 3997.3344572339056,
           -2745.8153480607934, 2745.8153480607934, -2005.0615552151507, 2005.0615552151507, -1673.5069585170643,
           1673.5069585170643, -1284.9038455999992, 1284.9038455999992, -889.5027405971052, 889.5027405971052,
           -816.821423423311, 816.821423423311, -609.08506640251, 609.08506640251, -383.23563995574324,
           383.23563995574324, -334.52461671506916, 334.52461671506916, -231.5612616687766, 231.5612616687766,
           -145.02091416529012, 145.02091416529012, -100.53567527519665, 100.53567527519665, -71.4215509468596,
           71.4215509468596, -44.218431994625334, 44.218431994625334, -24.78521041523628, 24.78521041523628,
           -18.145451304058497, 18.145451304058497, -10.650905425464206, 10.650905425464206, -5.407493407077687,
           5.407493407077687, -3.8229377118912984, 3.8229377118912984, -2.1089785371751772, 2.1089785371751772,
           -1.0186258658258787, 1.0186258658258787, -0.649546243430092, 0.649546243430092, -0.3467465172991816,
           0.3467465172991816, -0.17053169790231054, 0.17053169790231054, -0.08141750705130217, 0.08141750705130217,
           -0.04747891007078709, 0.04747891007078709, -0.02238793719101418, 0.02238793719101418, -0.009380876056167636,
           0.009380876056167636, -0.005420465998982163, 0.005420465998982163, -5.5875432417061005e-08,
           5.5875432417061005e-08],
}


def table_parts(path):
    """The propagator table of instanton/tropical (the layout of src/kern.hpp's load()): (the 6 integers of its header
    and the number of radial nodes, the 8 doubles of its header, {part: array of doubles}), or None if malformed"""
    with open(path, "rb") as fh:
        b = fh.read()
    if len(b) < 92:
        return None
    ints = list(struct.unpack_from("<6i", b, 0))
    head = list(struct.unpack_from("<8d", b, 24))
    n = struct.unpack_from("<i", b, 88)[0]
    a = array.array("d")
    a.frombytes(b[92:92 + (len(b) - 92) // 8 * 8])
    m = ints[1] * ints[1] * ints[2]
    if len(b) != 92 + 8 * (2 * n + 2 * m):
        return None
    return ints + [n], head, {"f": a[:n], "fp": a[n:2 * n], "tl": a[2 * n:2 * n + m], "tt": a[2 * n + m:]}


def table_check(path):
    """The table at path against the runs' (TABLE_RUNS): (ok, bitwise, largest).  ok: the integers of the header
    equal, its doubles within 1e-15 relative, and in every part the sum and the sum of absolute values of every block
    within TABLE_TOL of the part's largest value times the entries of the block (an error of a single entry above
    TABLE_CHUNK TABLE_TOL = 6.6e-11 of the largest value is seen); largest: the largest difference of a block sum
    per entry, relative to the part's largest value; bitwise: the SHA-256 is TABLE_SHA256."""
    bitwise = sha256(path) == TABLE_SHA256
    t = table_parts(path)
    if t is None:
        return False, bitwise, float("inf")
    ints, head, parts = t
    ok = ints == TABLE_RUNS["ints"] and all(abs(x - y) <= 1e-15 * abs(y) for x, y in zip(head, TABLE_RUNS["head"]))
    worst = 0.0
    for k, v in parts.items():
        ref = TABLE_RUNS[k]
        if len(ref) != 1 + 2 * ((len(v) + TABLE_CHUNK - 1) // TABLE_CHUNK):
            return False, bitwise, float("inf")
        for j in range(0, len(v), TABLE_CHUNK):
            blk = v[j:j + TABLE_CHUNK]
            i = 1 + 2 * (j // TABLE_CHUNK)
            for x, y in ((math.fsum(blk), ref[i]), (math.fsum(abs(u) for u in blk), ref[i + 1])):
                worst = max(worst, abs(x - y) / (len(blk) * ref[0]))
    return ok and worst <= TABLE_TOL, bitwise, worst


def cpu_binary():
    """integrators/tropical/bin/rebar-integrate.tropical-cpu, built when absent (make -C integrators/tropical cpu VARIANTS=e16, about 3 minutes); None if it
    cannot be built (the build log is then in checks/build/integrators/tropical-build.log)."""
    if os.access(CPU, os.X_OK):
        return CPU
    os.makedirs(BUILD, exist_ok=True)
    log = os.path.join(BUILD, "integrator-build.log")
    print("building %s (make -C integrators/tropical cpu VARIANTS=e16; log %s) ..." % (os.path.relpath(CPU, ROOT), os.path.relpath(log, ROOT)))
    sys.stdout.flush()
    with open(log, "w") as fh:
        subprocess.run(["make", "-C", INTEGRATOR, "cpu", "VARIANTS=e16", "-j", THREADS], stdout=fh, stderr=subprocess.STDOUT)
    return CPU if os.access(CPU, os.X_OK) else None


def _compile(out, sources, extra=()):
    """Compile a helper into checks/build unless an up-to-date binary is there; returns its path or None."""
    os.makedirs(BUILD, exist_ok=True)
    if os.access(out, os.X_OK) and all(os.path.getmtime(out) >= os.path.getmtime(s) for s in sources):
        return out
    cxx = os.environ.get("CXX", "g++")
    cmd = [cxx, "-O2", "-std=c++17"] + list(extra) + ["-o", out] + list(sources)
    st, so, se = run(cmd)
    if st:
        print("cannot build %s: %s\n%s" % (os.path.basename(out), " ".join(cmd), se))
        return None
    return out


def graphscan():
    return _compile(os.path.join(BUILD, "graphscan"), [os.path.join(HERE, "tools", "graphscan.cpp")], ["-fopenmp"])


def listcheck():
    src = os.path.join(INTEGRATOR, "src")
    return _compile(os.path.join(BUILD, "listcheck"), [os.path.join(ITOOLS, "lists", "listcheck.cpp"), os.path.join(src, "graph.cpp")],
                    ["-fopenmp", "-I" + src])


def cached(tag, inputs, compute):
    """Text output of compute() (a function returning a string), stored in checks/build/cache under the SHA-256 of
    the input files: an unchanged input is not recomputed.  `make clean` empties the cache."""
    h = hashlib.sha256(tag.encode())
    for p in inputs:
        h.update(sha256(p).encode())
    path = os.path.join(CACHE, "%s-%s.txt" % (tag, h.hexdigest()[:16]))
    if os.path.exists(path):
        with open(path) as fh:
            return fh.read()
    text = compute()
    os.makedirs(CACHE, exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        fh.write(text)
    os.replace(path + ".tmp", path)
    return text


HIGHER = os.path.join(ROOT, "instanton", "higher")
TROPICAL = os.path.join(ROOT, "instanton", "tropical")
GENERATOR = ("gen.py", "gen3.py", "gen3rg.py", "poly.py", "reduce.py", "regroup3.py", "export3.py", "generate.py",
             "termio.py", "../../theories/identifier.py",        # identifier.py: the names of the terms (termio.py)
             # the production list of generate.py delta: the topological route and the rules file
             "../topological/topogen.py", "../../theories/forge.py", "../../theories/canon.py", "../topological/jacobian.py",
             "gen4.py", "gen4fast.py", "wick4.cpp",              # the Wick generator of relative O(t^4) (wick4)
             "../../theories/rules.py", "../../theories/instanton-ON.json")


def higher_terms(what):
    """The directory of the term lists of instanton/higher/generate.py WHAT (delta, wick, wick4, wick4rg, rotgauss, rg, regroup, export),
    generated once into checks/build/cache/higher-<SHA-256 of the generator's sources>/ (one to three minutes each,
    one core) and reused while the sources are unchanged."""
    h = hashlib.sha256(b"higher")
    for f in GENERATOR:
        h.update(sha256(os.path.join(HIGHER, f)).encode())
    d = os.path.join(CACHE, "higher-%s" % h.hexdigest()[:16])
    need = {"delta": ("terms3.json", "terms3-red.json"), "wick": ("terms3-wick.json",), "wick4": ("terms4-wick.json",),
            "wick4rg": ("terms4-wick-rotgauss.json",), "rotgauss": ("terms3-rotgauss.json",),
            "rg": ("terms3rg.json", "terms3rg-red.json"), "regroup": ("regrouped3-d3.json",),
            "export": ("specs.txt", "pieces3.json")}
    deps = {"regroup": ("delta",), "export": ("delta", "rg")}
    for w in deps.get(what, ()) + (what,):
        if all(os.path.exists(os.path.join(d, f)) for f in need[w]):
            continue
        os.makedirs(d, exist_ok=True)
        st, so, se = run([sys.executable, "-B", os.path.join(HIGHER, "generate.py"), w, d])
        if st or not all(os.path.exists(os.path.join(d, f)) for f in need[w]):
            raise RuntimeError("generate.py %s failed: %s" % (w, se[-2000:]))
    return d


def tropical_binaries():
    """make -C instanton/tropical cpu trop3p table (the host builds and the d = 3 table); {name: path} or None"""
    st, so, se = run(["make", "-s", "-C", TROPICAL, "cpu", "trop3p", "table"])
    if st:
        print("cannot build instanton/tropical: %s" % se[-2000:])
        return None
    return {"d3prod": os.path.join(TROPICAL, "bin", "d3prod"), "trop3p": os.path.join(TROPICAL, "bin", "trop3p"),
            "table": os.path.join(TROPICAL, "build", "s3-h025.bin")}


def eval_d3():
    """instanton/higher's eval_d3 (the quadrature of the d = 3 integrals of d2 and of the deterministic part of d3,
    on the instanton library of instanton/numerics), built into checks/build"""
    out = os.path.join(BUILD, "eval_d3")
    num = os.path.join(ROOT, "instanton", "numerics")
    return _compile(out, [os.path.join(HIGHER, "eval_d3.cpp"), os.path.join(num, "inst.cpp")],
                    ["-pthread", "-I" + num, "-I" + HIGHER])


def qmc():
    """instanton/higher's qmc (the lattice integration of the 11 multi-point integrals of d2), built into
    checks/build with the propagators of instanton/tropical"""
    out = os.path.join(BUILD, "qmc")
    src = os.path.join(TROPICAL, "src")
    return _compile(out, [os.path.join(HIGHER, "qmc.cpp")], ["-pthread", "-I" + src])


def eval_d1():
    """instanton/higher's eval2_d1 (the exact d = 1 evaluator of the O(t^3) integrals), built into checks/build"""
    out, src = os.path.join(BUILD, "eval2_d1"), os.path.join(HIGHER, "eval2_d1.cpp")
    if os.access(out, os.X_OK) and os.path.getmtime(out) >= os.path.getmtime(src):
        return out
    os.makedirs(BUILD, exist_ok=True)
    cmd = [os.environ.get("CXX", "g++"), "-O2", "-std=gnu++17", "-fext-numeric-literals", "-o", out, src, "-lquadmath"]
    st, so, se = run(cmd)
    if st:
        print("cannot build eval2_d1: %s\n%s" % (" ".join(cmd), se))
        return None
    return out


def _scan_key(path, tag="graphscan"):
    h = hashlib.sha256(tag.encode())
    for p in (path, os.path.join(HERE, "tools", "graphscan.cpp")):
        h.update(sha256(p).encode())
    base = os.path.join(CACHE, "%s-%s-%s" % (tag, os.path.basename(path), h.hexdigest()[:16]))
    return base + ".txt", base + ".nickel"


def _run_graphscan(path, opts):
    """graphscan OPTS PATH -> stdout; an xz-compressed list (.xz) is first decompressed to a file in checks/build"""
    exe = graphscan()
    if not exe:
        raise RuntimeError("graphscan could not be built (needs g++ with C++17 and OpenMP)")
    os.makedirs(CACHE, exist_ok=True)
    plain = None
    try:
        if path.endswith(".xz"):
            import lzma, shutil, tempfile
            fd, plain = tempfile.mkstemp(suffix=".txt", dir=BUILD)
            with lzma.open(path, "rb") as src, os.fdopen(fd, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        st, so, se = run([exe] + list(opts) + [plain or path])
    finally:
        if plain:
            os.remove(plain)
    if st:
        raise RuntimeError("graphscan %s: %s" % (path, se))
    return so


def _graphscan(path):
    """run graphscan --on once on a list (summary, with the summed pairing counts of the O(N) factors, and canonical
    Nickel indices), cached in checks/build/cache"""
    summary, nickel = _scan_key(path)
    if not (os.path.exists(summary) and os.path.exists(nickel)):
        so = _run_graphscan(path, ["--on", "--nickel-out", nickel + ".tmp"])
        os.replace(nickel + ".tmp", nickel)
        with open(summary + ".tmp", "w") as fh:
            fh.write(so)
        os.replace(summary + ".tmp", summary)
    return summary, nickel


def scan(path):
    """graphscan summary of a list (cached): {key: value string}, with 'aut' -> [(E, |Aut|, graphs)] and
    'on' -> [(E, V, |Aut|, graphs, [pairing counts by closed loops, summed over those graphs])]."""
    out = {"aut": [], "on": []}
    with open(_graphscan(path)[0]) as fh:
        for line in fh:
            k, _, v = line.rstrip("\n").partition(" ")
            if k == "aut":
                E, a, n = v.split()
                out["aut"].append((int(E), int(a), int(n)))
            elif k == "on":
                E, V, a, n, c = v.split()
                out["on"].append((int(E), int(V), int(a), int(n), [int(x) for x in c.split(",")]))
            else:
                out[k] = v
    return out


def on_rows(path):
    """graphscan's pairing counts of every graph of a list, in list order, as listcheck prints them ('c0,c1,...';
    cached; meant for the lists that listcheck counts too)"""
    rows, _ = _scan_key(path, "graphscan-on")
    if not os.path.exists(rows):
        _run_graphscan(path, ["--on-out", rows + ".tmp"])
        os.replace(rows + ".tmp", rows)
    with open(rows) as fh:
        return fh.read().split()


def nickel_out(path):
    """canonical Nickel index of every graph of a list, in list order, by graphscan (cached)"""
    with open(_graphscan(path)[1]) as fh:
        return fh.read().split()


def listcheck_rows(path, V):
    """integrators/tropical/tools/lists/listcheck output for a Nickel list (cached): the integrator's own graph code
    (src/graph.cpp) on every graph, with its brute-force canonical check for V <= 7 and its own on_factor for
    V <= 8 (cost: 3^V pairings per graph; about 4 min for gamma4_L8 on 2 threads, not run for V = 10)."""
    exe = listcheck()
    if not exe:
        raise RuntimeError("listcheck could not be built (needs g++ with C++17 and OpenMP)")
    opts = ["--brute", "all" if V <= 7 else "none", "--proto-on", "all" if V <= 8 else "none"]
    srcs = [os.path.join(ITOOLS, "lists", "listcheck.cpp"), os.path.join(INTEGRATOR, "src", "graph.cpp"),
            os.path.join(INTEGRATOR, "src", "graph.h")]

    def compute():
        st, so, se = run([exe, path] + opts)
        return so + "".join("#stderr " + x + "\n" for x in se.splitlines()) + "#status %d\n" % st
    return cached("listcheck-" + os.path.basename(path) + "-" + "".join(opts), [path] + srcs, compute)


def groupweights():
    """groups/src compiled into checks/build/groupweights (the tensor weights of the cubic and O(n) x O(2) models),
    rebuilt when a source or the header changed; None if it cannot be built"""
    src = os.path.join(GROUPS, "src")
    out = os.path.join(BUILD, "groupweights")
    if os.path.exists(out) and os.path.getmtime(out) < os.path.getmtime(os.path.join(src, "tensors.h")):
        os.remove(out)
    return _compile(out, [os.path.join(src, f) for f in ("main.cpp", "tensors.cpp", "cubic.cpp", "onm.cpp")],
                    ["-O3", "-fopenmp"])


def zerodim(K=12):
    """exact zero-dimensional coefficients (integrators/tropical/tools/lists/zerodim_on.py, cached):
    {'c4' | 'c2' | 'c2B' | 'c4B': {L: [Fraction coefficients of N^0, N^1, ...]}}"""
    from fractions import Fraction
    src = os.path.join(ITOOLS, "lists", "zerodim_on.py")

    def compute():
        z = load("zerodim_on", src).series(K)
        return "".join("%s %d %s\n" % (fam, L, " ".join(str(c) for c in cs)) for fam in sorted(z) for L, cs in sorted(z[fam].items()))
    out = {}
    for line in cached("zerodim-%d" % K, [src], compute).splitlines():
        f = line.split()
        out.setdefault(f[0], {})[int(f[1])] = [Fraction(x) for x in f[2:]]
    return out


def histogram(text):
    """'4:27 5:3' -> {4: 27, 5: 3}"""
    return {int(a): int(b) for a, b in (x.split(":") for x in text.split())}


def pmap(fn, items, jobs=None):
    """map over REBAR_JOBS processes (fn must be a module-level function).  A pool whose worker dies (killed for
    memory, say) never returns: after REBAR_POOL_TIMEOUT seconds (default 7200) the map is abandoned with an error
    instead, so that a check fails and does not hang."""
    jobs = JOBS if jobs is None else jobs
    items = list(items)
    if jobs <= 1 or len(items) < 2:
        return [fn(x) for x in items]
    limit = float(os.environ.get("REBAR_POOL_TIMEOUT", "7200"))
    with multiprocessing.Pool(jobs) as pool:
        try:
            return pool.map_async(fn, items, chunksize=1).get(limit)
        except multiprocessing.TimeoutError:
            raise RuntimeError("no result from the %d worker processes in %g s (a worker lost? REBAR_JOBS=1 runs "
                               "without them)" % (jobs, limit))


def rel(path):
    return os.path.relpath(path, ROOT)


def _macros(gendir):
    """{name: value} of every \\newcommand*{\\name}{value} in gendir/*.tex (values with balanced braces)"""
    out = {}
    for p in sorted(glob.glob(os.path.join(gendir, "*.tex"))):
        with open(p) as fh:
            s = fh.read()
        for m in re.finditer(r"\\newcommand\*?\{\\([A-Za-z]+)\}\{", s):
            i, depth = m.end(), 1
            while depth and i < len(s):
                depth += {"{": 1, "}": -1}.get(s[i], 0)
                i += 1
            out[m.group(1)] = s[m.end():i - 1]
    return out


def paper_tex(path):
    """The text of a source file of a paper (papers/<name>/sections/*.tex) with the macros of the paper's generated
    files expanded, so that a check can compare the numbers the paper prints with its own"""
    with open(path) as fh:
        text = fh.read()
    macros = _macros(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(path))), "generated"))
    for name in sorted(macros, key=len, reverse=True):
        text = re.sub(r"\\%s(?![A-Za-z])" % name, lambda m, v=macros[name]: v, text)
    return text


def verdict(cid, ok, summary, skip=None):
    """Print the final line and exit: ok True -> PASS (0), False -> FAIL (1); skip='what' -> SKIP (2) if ok."""
    sys.stdout.flush()
    if not ok:
        print("FAIL %s: %s" % (cid, summary))
        sys.exit(1)
    if skip:
        print("SKIP %s: needs %s (%s)" % (cid, skip, summary))
        sys.exit(2)
    print("PASS %s: %s" % (cid, summary))
    sys.exit(0)

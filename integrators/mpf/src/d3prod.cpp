/*
    d3prod.cpp -- (c) 2026 Paolo Ribeca, <paolo.ribeca@gmail.com>

    The production driver of the tropical sampler on GPUs: the integrals of
    a list in replicas run in rounds on the device (CUDA, or emulated on
    the host), checkpointed class by class and resumable, with a start-up
    self-test of the device against the host reference, a reference check,
    a Neyman re-plan of the samples from the measured variances, and a rate
    probe.

      d3prod --list FILE --tab TABLE [options]
    runs the integrals of FILE with the propagator table TABLE; d3prod
    without arguments lists the options.

    This program was designed and developed by the author(s),
    with the assistance of the following AI tool(s):
      2026 Claude (Anthropic).
    The final logic and implementation were reviewed and verified in
    their entirety by the author(s).

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
*/

/* The host side is trop3p.cpp, included above with its main() renamed: the keys, the surrogates,
   the cross-entropy adaptation and, for the checks, its per-sample function sample().  The settings
   of the sampler are fixed: mode A, mu 0.4, soft 0.5, --adapt 3 with 10^4 pilot draws per round,
   --lamcap 1 and, for the subtracted terms, --subnu with the artificial root line at vertex 0 (mass
   1), one mixture component per distinct pair of points.
   A class is (integral, replica, component).  Replica r of an integral uses the key of trop3p
   --seed SEED + r (rb_class_key(SEED + r, FNV-1a(spec key))), component c its Philox stream c, and
   the same adaptation and sample indices as trop3p --seed SEED+r --n N (component c gets
   llround(pi_c N) samples).  The replicas are independent runs, and the error of an integral comes
   from their scatter.
   Phases:
   (1) the start-up self-test: per-sample weights of the device against trop3p's sample() on the
       host (replica FIRST, every component, samples 0..n-1): Hepp-sector hashes and validity flags
       identical, weights bitwise on the emulated devices and within a libm tolerance on the GPU; on
       failure the exit status is 3 (details in OUT/selftest.txt);
   (2) --refcheck: estimates on the device against trop3p's sequential host loop; --probe N: a rate
       probe only;
   (3) the production in rounds, round r = replica r of every integral (replicas FIRST..LAST-1 of
       this job): the classes of a round are adapted on the host (OpenMP) and run on the device one
       after the other; every finished class is appended to OUT/state.txt (its accumulators in full
       precision) and OUT/hist-state.txt, so that a killed job loses at most one class, and a
       restart with the same OUT skips what is there;
   (4) the plan: the samples per replica of each integral come from the list (the prior Neyman
       allocation of the manifest, times --scale) until --replan replicas of every integral are done
       in OUT, and are then planned again, once, by Neyman from the measured variances and device
       times for the target sigma of the correction (d3 or d4), --sigma (OUT/plan.txt, kept on restart);
   (5) OUT/results.txt (per integral, with the replica errors) and OUT/hist.txt are written again
       after every round; no new class starts once --tmax seconds of production would be exceeded.
   The log is OUT/run.log.  The caps are those of d3dev.h (8 points, 20 surrogate lines, 6
   mixture components, the compact subset table); the classes are adapted in batches of at most
   --hostmem MB of surrogate tables (a 20-line surrogate holds 28 MB of them), which changes
   neither the classes nor their keys and samples.  --leaf FILE loads the radial tables of the
   keys' integrated leaves (T<k>) before the list; the backend holds them with the kernel tables.
   OUT/adapt.txt has one line per integral and round, with the host seconds of its surrogates and
   of its adaptation.  With --rsurr the settings of results.txt and a '#' line of state.txt
   record the surrogate of the R lines, and a state file of another surrogate is refused. */

#define main trop3_main
#include "trop3p.cpp"
#undef main

#include "backend.h"

#include <cstdarg>
#include <map>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
struct Item {
  int id = 0, dim = 0;
  std::string cls, key;
  double budget = 0, cmax = 0; // prior samples (all replicas, scale 1); max |coef| in the correction (d3 or d4) at N = 4
  Spec s;
  int C = 1;
  double tabmb = 0; // host memory of the adapted surrogate tables (MB)
  std::vector<double> pi; // mixture shares
  uint64_t nrep = 0; // samples per replica (plan)
  double wall = 0;
};

// one finished class (integral, replica, component), as in OUT/state.txt
struct Done {
  int id = 0, rep = 0, comp = 0;
  uint64_t seed = 0, N = 0;
  D3Acc acc;
  double dev = 0, wall = 0;
};

struct POpt {
  std::string list, tab, out = "out", device = "emu", ids, leaf;
  double scale = 1, tmax = 0, sigma = 2, nmin = 1e6, floorf = 0.2, hostmem = 2048;
  int reps = 32, first = 0, last = -1, threads = 1, gpu = 0, selftest = 4096, aborts = 1, replan = 4;
  int rsurr = 0; // --rsurr: the surrogate of the R lines (trop3p's Opt::rsurr)
  long long nrep = 0, refcheck = 0, probe = 0;
  uint64_t seed = 1;
};

void usage_p() {
  fprintf(stderr,
      "usage: d3prod --list FILE --tab TABLE [options]\n"
      "  --out DIR        output directory (default out); a restart with the same DIR resumes\n"
      "  --device D       cuda | emu (host compiler) | emu-nvcc (nvcc host pass; GPU builds) (default emu)\n"
      "  --gpu K          CUDA device index (default 0)\n"
      "  --threads T      host threads (adaptation, emulated devices, host references) (default 1)\n"
      "  --reps R         replicas per integral in all (default 32): the plan's unit\n"
      "  --first A        first replica of this job (default 0)\n"
      "  --last B         one past the last replica of this job (default R): jobs on several GPUs take\n"
      "                   disjoint ranges, each with its own --out\n"
      "  --scale X        multiply the prior sample budgets of the list (default 1)\n"
      "  --nrep N         samples per replica of every integral, overriding the plan (tests)\n"
      "  --seed S         replica r uses trop3p's --seed S + r (default 1)\n"
      "  --ids a,b,...    only these integrals of the list\n"
      "  --tmax SECONDS   no new class once the production would exceed this (default 0: none)\n"
      "  --replan K       re-plan by Neyman once K replicas of every integral are done in OUT (default 4; 0: never)\n"
      "  --sigma S        target sigma of the correction in the re-plan (default 2)\n"
      "  --nmin N         re-plan floor: samples per replica (default 1e6)\n"
      "  --floor F        re-plan floor: fraction of the prior samples (default 0.2)\n"
      "  --selftest N     self-test samples per integral and component (default 4096; 0: skip)\n"
      "  --noabort        report a failed self-test / refcheck and go on\n"
      "  --refcheck N     N samples per integral on the device and in trop3p's host loop (default 0: skip)\n"
      "  --probe N        rate probe only: N samples of replica FIRST per integral (after the "
      "self-test)\n"
      "  --hostmem MB     adapt the classes in batches of at most MB of surrogate tables (default "
      "2048)\n"
      "  --leaf FILE      the leaf tables (leafbuild) of the keys' weight factors T<k>\n"
      "  --rsurr K        the surrogate of the R lines: 0 one line (default),\n"
      "                   1 two lines, 2 two lines and a line from the anchor to every other\n"
      "                   point tied to the mover, and a subG0 term's root line at the anchor;\n"
      "                   recorded in results.txt's settings and in a '#' line of state.txt\n"
      "                   (the cure of the sunset)\n");
  exit(1);
}

// The settings of results.txt, with the surrogate of the R lines when it is not the default; the '#'
// line of state.txt that records it (empty for the default: no line)
std::string settings_of(const POpt &po) {
  std::string s = "mode A mu 0.4 soft 0.5 adapt 3 lamcap 1, subG0: subnu artv 0 mart 1";
  if (po.rsurr) s += ", R: rsurr " + std::to_string(po.rsurr);
  return s;
}
const std::string STATE_TAG = "# d3prod state; settings: ";
std::string state_tag(const POpt &po) { return po.rsurr ? STATE_TAG + settings_of(po) : ""; }

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

FILE *g_log = nullptr;
void logf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void logf(const char *fmt, ...) {
  va_list a;
  va_start(a, fmt);
  char b[4096];
  vsnprintf(b, sizeof b, fmt, a);
  va_end(a);
  fputs(b, stdout);
  fflush(stdout);
  if (g_log) { fputs(b, g_log); fflush(g_log); }
}

// trop3p's adapted surrogates -> the device view of component c and its subset table (d3dev.h:
// d3_subs_bytes(E) bytes in subs)
void export_view(const Spec &s, const std::vector<Surr> &G, const std::vector<double> &pi, int c, D3View &v,
    std::vector<double> &subs) {
  memset(&v, 0, sizeof v);
  const Surr &g = G[c];
  v.n = s.n;
  v.np = (int)s.pr.size();
  v.sub = s.sub ? 1 : 0;
  for (int i = 0; i < s.n; ++i) {
    v.pw[i] = s.pw[i];
    v.ng0r[i] = s.ng0r[i];
    v.nx2[i] = s.nx2[i];
    v.nxd[i] = s.nxd[i];
    v.nh[i] = s.nH[i];
    v.nht[i] = s.nHT[i];
    v.nr1[i] = s.nr1[i];
    v.ntab[i] = (int)s.tab[i].size(); // the leaf tables (checked on reading)
    for (int q = 0; q < v.ntab[i]; ++q) {
      v.tid[i][q] = s.tab[i][q];
      v.tk[i][q] = s.tabk[i][q];
    }
  }
  // low: r2, dots, Y kernels, R lines (the sizes are checked by check_low)
  v.nr2 = (int)s.r2.size();
  for (int q = 0; q < v.nr2; ++q) { v.r2a[q] = s.r2[q].first; v.r2b[q] = s.r2[q].second; }
  v.ndot = (int)s.dots.size();
  for (int q = 0; q < v.ndot; ++q) { v.da[q] = s.dots[q].first; v.db[q] = s.dots[q].second; }
  for (size_t p = 0; p < s.pr.size(); ++p) v.pY[p] = s.pY[p];
  v.nR = (int)s.Rl.size();
  for (int q = 0; q < v.nR; ++q) { v.Ra[q] = s.Rl[q].first; v.Rb[q] = s.Rl[q].second; }
  for (int p = 0; p < v.np; ++p) {
    v.pa[p] = s.pr[p].first;
    v.pb[p] = s.pr[p].second;
    v.pmult[p] = s.pmult[p];
    v.phasL[p] = s.phasL[p];
    v.phasT[p] = s.phasT[p];
  }
  v.ne = 0;
  for (size_t e = 0; e < s.e.size(); ++e) {
    if (s.e[e].a == s.e[e].b || s.e[e].t == 6) continue;
    v.et[v.ne] = s.e[e].t;
    v.epair[v.ne] = s.epair[e];
    for (int k = 0; k < 3; ++k) v.ey[v.ne][k] = s.e[e].y[k];
    ++v.ne;
  }
  v.E = g.E;
  v.om = g.om;
  v.ki = (int)std::floor(g.om + 1e-9);
  v.half = g.om - v.ki > 0.25;
  v.logg0 = g.logg0;
  v.Jtop = g.Jtop;
  for (int e = 0; e < g.E; ++e) {
    v.lu[e] = g.ln[e].u;
    v.lv[e] = g.ln[e].v;
    v.lnu[e] = g.ln[e].nu;
    v.lm[e] = g.ln[e].m;
    v.topw[e] = g.topw[e];
    v.ltop[e] = g.logc + std::log(g.Jtop / g.ctop[e]); // trop3p's draw(): the first two terms of log w
  }
  v.C = (int)G.size();
  v.comp = c;
  for (int k = 0; k < v.C; ++k) {
    v.cE[k] = G[k].E;
    v.clogg0[k] = G[k].logg0;
    v.clogpi[k] = std::log(pi[k]); // trop3p's sample(): log(pi[k])
    for (int e = 0; e < G[k].E; ++e) {
      v.clu[k][e] = G[k].ln[e].u;
      v.clv[k][e] = G[k].ln[e].v;
      v.clnu[k][e] = G[k].ln[e].nu;
      v.clm[k][e] = G[k].ln[e].m;
    }
  }
  // JL = J/lambda (the quotients of trop3p's build_J()), lambda, 2 omega (a byte: omega
  // is a multiple of 1/2 in (0, 21] below the full set, which the chain never reads)
  const size_t NS = (size_t)1 << g.E;
  subs.assign((d3_subs_bytes(g.E) + 7) / 8, 0.0);
  double *JL = subs.data(), *lam = JL + NS;
  uint8_t *om2 = (uint8_t *)(lam + NS);
  for (size_t S = 0; S < NS; ++S) {
    JL[S] = S ? g.JL[S] : 0;
    lam[S] = g.lam[S];
    const double o2 = 2.0 * g.om_s[S];
    if (S == 0 || S + 1 == NS) om2[S] = 0;
    else if (o2 >= 1 && o2 <= 255 && o2 == std::floor(o2)) om2[S] = (uint8_t)o2;
    else {
      fprintf(stderr, "FATAL: spec %d: omega(S) = %g out of the byte table\n", s.id,
          (double)g.om_s[S]);
      exit(1);
    }
  }
  v.sJL = v.slam = nullptr;
  v.som2 = nullptr;
}

uint32_t host_hash(const Draw &D, int E) {
  uint32_t h = 2166136261u;
  h = (h ^ (uint32_t)D.top) * 16777619u;
  for (int k = E - 2; k >= 0; --k) h = (h ^ D.chS[k]) * 16777619u;
  return h;
}

double accmean(const D3Acc &a, int g) { return a.n > 0 ? (g ? a.s1 + a.c1 : a.s0 + a.c0) / a.n : 0; }
double accvar(const D3Acc &a, int g) {
  if (a.n <= 0) return 0;
  const double m = accmean(a, g);
  return std::max(0.0, (g ? a.q1 + a.qc1 : a.q0 + a.qc0) / a.n - m * m);
}

// one replica of one integral from its components: the stratified estimate sum_c pi_c mean_c, its
// naive variance sum_c pi_c^2 var_c / n_c, the per-sample variance of the plan (sum_c pi_c var_c),
// E|w|, E[w^2], device seconds
struct RepEst {
  bool full = false;
  double N = 0, m[2] = {0, 0}, v[2] = {0, 0}, vs = 0, ew1 = 0, ew2 = 0, ew2g1 = 0, dev = 0, wall = 0, nbad = 0,
         q4 = 0, n = 0, maxw = 0;
};
RepEst rep_est(const Item &it, const std::map<int, Done> &comps) {
  RepEst r;
  if ((int)comps.size() != it.C) return r;
  r.full = true;
  for (const auto &kv : comps) {
    const int c = kv.first;
    const Done &d = kv.second;
    const double pc = it.pi[c];
    r.N += (double)d.N;
    for (int g = 0; g < 2; ++g) {
      r.m[g] += pc * accmean(d.acc, g);
      if (d.acc.n > 0) r.v[g] += pc * pc * accvar(d.acc, g) / d.acc.n;
    }
    r.vs += pc * accvar(d.acc, 0);
    if (d.N > 0) {
      r.ew1 += pc * (d.acc.a + d.acc.ac) / (double)d.N;
      r.ew2 += pc * (d.acc.q0 + d.acc.qc0) / (double)d.N;
      r.ew2g1 += pc * (d.acc.q1 + d.acc.qc1) / (double)d.N;
    }
    r.dev += d.dev;
    r.wall += d.wall;
    r.nbad += d.acc.nbad;
    r.q4 += d.acc.q4;
    r.n += d.acc.n;
    r.maxw = std::max(r.maxw, d.acc.maxw);
  }
  return r;
}

typedef std::map<int, std::map<int, std::map<int, Done>>> DoneMap; // id -> replica -> component -> class

bool load_state(const std::string &fn, DoneMap &dm, std::string &err) {
  FILE *f = fopen(fn.c_str(), "r");
  if (!f) return true;
  char line[4096];
  int ln = 0;
  while (fgets(line, sizeof line, f)) {
    ++ln;
    if (line[0] == '#' || line[0] == '\n') continue;
    Done d;
    unsigned long long seed = 0, N = 0;
    D3Acc &a = d.acc;
    const int k = sscanf(line, "%d %d %d %llu %llu %lg %lg %lg %lg %lg %lg %lg %lg %lg %lg %lg %lg %lg %lg %lg %lg",
        &d.id, &d.rep, &d.comp, &seed, &N, &a.n, &a.nbad, &a.s0, &a.c0, &a.q0, &a.qc0, &a.s1, &a.c1, &a.q1, &a.qc1,
        &a.a, &a.ac, &a.q4, &a.maxw, &d.dev, &d.wall);
    if (k != 21) { // a line cut by a kill: ignore it (the class runs again)
      fprintf(stderr, "state %s line %d: incomplete, ignored\n", fn.c_str(), ln);
      continue;
    }
    d.seed = seed;
    d.N = N;
    dm[d.id][d.rep][d.comp] = d;
  }
  fclose(f);
  (void)err;
  return true;
}

void append_state(FILE *f, const Done &d) {
  const D3Acc &a = d.acc;
  fprintf(f, "%d %d %d %llu %llu %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g "
      "%.6f %.6f\n", d.id, d.rep, d.comp, (unsigned long long)d.seed, (unsigned long long)d.N, a.n, a.nbad, a.s0, a.c0,
      a.q0, a.qc0, a.s1, a.c1, a.q1, a.qc1, a.a, a.ac, a.q4, a.maxw, d.dev, d.wall);
  fflush(f);
}

void write_results(const POpt &po, const std::vector<Item> &items, const DoneMap &dm, const std::string &backend,
    const std::map<int, std::vector<double>> &hist) {
  const std::string fn = po.out + "/results.txt", tmp = fn + ".tmp";
  FILE *f = fopen(tmp.c_str(), "w");
  if (!f) return;
  fprintf(f, "# d3prod results (%s); settings: %s; seed %llu + replica; replicas weighted by their "
    "samples, err_rep from their scatter\n", backend.c_str(), settings_of(po).c_str(),
    (unsigned long long)po.seed);
  fprintf(f, "# id class dim C reps samples  dd err_rep err_naive  gd err_rep err_naive  Ew1 Ew2 Var Ew2g1 r k4 max1 "
      "nbad  dev_s rate_dev wall_s\n");
  for (const Item &it : items) {
    auto I = dm.find(it.id);
    if (I == dm.end()) continue;
    std::vector<RepEst> rs;
    for (const auto &kv : I->second) {
      RepEst r = rep_est(it, kv.second);
      if (r.full) rs.push_back(r);
    }
    if (rs.empty()) continue;
    const int R = (int)rs.size();
    double N = 0, sm[2] = {0, 0}, sv[2] = {0, 0}, ew1 = 0, ew2 = 0, ew2g1 = 0, vs = 0, dev = 0, wall = 0, nbad = 0,
           q4 = 0, n = 0, mx = 0;
    for (const RepEst &r : rs) {
      N += r.N;
      for (int g = 0; g < 2; ++g) { sm[g] += r.N * r.m[g]; sv[g] += r.N * r.N * r.v[g]; }
      ew1 += r.N * r.ew1;
      ew2 += r.N * r.ew2;
      ew2g1 += r.N * r.ew2g1;
      vs += r.N * r.vs;
      dev += r.dev;
      wall += r.wall;
      nbad += r.nbad;
      q4 += r.q4;
      n += r.n;
      mx = std::max(mx, r.maxw);
    }
    double m[2], er[2], en[2];
    for (int g = 0; g < 2; ++g) {
      m[g] = sm[g] / N;
      en[g] = std::sqrt(sv[g]) / N;
      double s2 = 0;
      for (const RepEst &r : rs) s2 += r.N * (r.m[g] - m[g]) * (r.m[g] - m[g]);
      er[g] = R > 1 ? std::sqrt(s2 / (R - 1) / N) : en[g];
    }
    ew1 /= N;
    ew2 /= N;
    ew2g1 /= N;
    vs /= N;
    fprintf(f, "%d %s %d %d %d %.0f  %+.10e %.3e %.3e  %+.10e %.3e %.3e  %.5e %.5e %.5e %.5e %.4e %.3e %.3e %.0f  "
        "%.2f %.4e %.2f\n", it.id, it.cls.c_str(), it.dim, it.C, R, N, m[0], er[0], en[0], m[1], er[1], en[1], ew1, ew2,
        vs, ew2g1, ew1 > 0 ? ew2 / (ew1 * ew1) : 0.0, ew2 > 0 && n > 0 ? (q4 / n) / (ew2 * ew2) : 0.0,
        ew2 > 0 ? mx * mx / (ew2 * N) : 0.0, nbad, dev, dev > 0 ? N / dev : 0.0, wall);
  }
  fclose(f);
  rename(tmp.c_str(), fn.c_str());
  const std::string fh = po.out + "/hist.txt", th = fh + ".tmp";
  FILE *h = fopen(th.c_str(), "w");
  if (!h) return;
  fprintf(h, "# id then per bin b = 0..199 (|w| in [10^(0.4 b - 40), 10^(0.4 (b+1) - 40)), gauge dd): count and sum "
      "w^2, as 'count:sumw2' (all classes in OUT)\n");
  for (const auto &kv : hist) {
    fprintf(h, "%d", kv.first);
    for (int b = 0; b < D3_NH; ++b) fprintf(h, " %.0f:%.6e", kv.second[b], kv.second[D3_NH + b]);
    fprintf(h, "\n");
  }
  fclose(h);
  rename(th.c_str(), fh.c_str());
}

// the plan: samples per replica of every integral
bool load_plan(const std::string &fn, std::map<int, uint64_t> &plan, std::string &src) {
  FILE *f = fopen(fn.c_str(), "r");
  if (!f) return false;
  char line[512];
  while (fgets(line, sizeof line, f)) {
    if (line[0] == '#') {
      if (!strncmp(line, "# source ", 9)) { src = line + 9; while (!src.empty() && src.back() == '\n') src.pop_back(); }
      continue;
    }
    int id;
    unsigned long long n;
    if (sscanf(line, "%d %llu", &id, &n) == 2) plan[id] = n;
  }
  fclose(f);
  return true;
}
void save_plan(const std::string &fn, const std::vector<Item> &items, const std::string &src, const std::string &note) {
  const std::string tmp = fn + ".tmp";
  FILE *f = fopen(tmp.c_str(), "w");
  if (!f) return;
  fprintf(f, "# source %s\n# %s\n# id samples_per_replica\n", src.c_str(), note.c_str());
  for (const Item &it : items) fprintf(f, "%d %llu\n", it.id, (unsigned long long)it.nrep);
  fclose(f);
  rename(tmp.c_str(), fn.c_str());
}
} // namespace

int main(int argc, char **argv) {
  POpt po;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto nx = [&]() -> std::string { if (i + 1 >= argc) usage_p(); return argv[++i]; };
    if (a == "--list") po.list = nx();
    else if (a == "--tab") po.tab = nx();
    else if (a == "--out") po.out = nx();
    else if (a == "--device") po.device = nx();
    else if (a == "--gpu") po.gpu = atoi(nx().c_str());
    else if (a == "--threads") po.threads = atoi(nx().c_str());
    else if (a == "--reps") po.reps = atoi(nx().c_str());
    else if (a == "--first") po.first = atoi(nx().c_str());
    else if (a == "--last") po.last = atoi(nx().c_str());
    else if (a == "--scale") po.scale = atof(nx().c_str());
    else if (a == "--nrep") po.nrep = (long long)atof(nx().c_str());
    else if (a == "--seed") po.seed = strtoull(nx().c_str(), 0, 10);
    else if (a == "--ids") po.ids = nx();
    else if (a == "--tmax") po.tmax = atof(nx().c_str());
    else if (a == "--replan") po.replan = atoi(nx().c_str());
    else if (a == "--sigma") po.sigma = atof(nx().c_str());
    else if (a == "--nmin") po.nmin = atof(nx().c_str());
    else if (a == "--floor") po.floorf = atof(nx().c_str());
    else if (a == "--selftest") po.selftest = atoi(nx().c_str());
    else if (a == "--noabort") po.aborts = 0;
    else if (a == "--refcheck") po.refcheck = (long long)atof(nx().c_str());
    else if (a == "--probe") po.probe = (long long)atof(nx().c_str());
    else if (a == "--hostmem") po.hostmem = atof(nx().c_str());
    else if (a == "--leaf") po.leaf = nx();
    else if (a == "--rsurr") po.rsurr = atoi(nx().c_str());
    else usage_p();
  }
  if (po.last < 0) po.last = po.reps;
  if (po.list.empty() || po.tab.empty() || po.reps < 1 || po.first < 0 || po.last > po.reps
      || po.first >= po.last || po.rsurr < 0 || po.rsurr > 2)
    usage_p();
  if (system(("mkdir -p '" + po.out + "'").c_str()) != 0) { fprintf(stderr, "cannot create %s\n", po.out.c_str()); return 1; }
  g_log = fopen((po.out + "/run.log").c_str(), "a");
  const double t00 = now_s();
  // trop3p's options: the settings of the runs; subG0 terms: the nu = 2 mixture over pairs, root at
  // vertex 0
  Opt o;
  o.d = 3;
  o.tab = po.tab;
  o.adapt = 3;
  o.mu = 0.4;
  o.soft = 0.5;
  o.lamcap = 1;
  o.subnu = true;
  o.artmix = false;
  o.artv = 0;
  o.mart = 1;
  o.rsurr = po.rsurr;
  static Kern kern;
  if (!kern.load(o.tab) || kern.d != 3 || kern.closed) { fprintf(stderr, "cannot load d = 3 table %s\n", o.tab.c_str()); return 1; }
  gK = &kern;
  gD = 3;
  D3Tabs T;
  memset(&T, 0, sizeof T);
  T.nr = kern.tl.nr;
  T.nth = kern.tl.nth;
  T.svar = kern.tl.svar;
  T.hsub = kern.tl.hsub;
  T.radn = kern.rad.n;
  T.h = kern.tl.h;
  T.dth = kern.tl.dth;
  T.c = kern.tl.c;
  T.mu = kern.tl.mu;
  T.A = kern.A;
  T.I2 = kern.I2;
  T.radh = kern.rad.h;
  T.cinf = kern.rad.cinf;
  T.rmax = kern.tl.rmax();
  T.radrmax = kern.rad.rmax();
  T.rb = kern.tl.r_of((kern.tl.nr - 3) * kern.tl.h); // trop3p's pairtail3
  T.tl = kern.tl.v.data();
  T.tt = kern.tt.v.data();
  T.rf = kern.rad.f.data();
  T.rfp = kern.rad.fp.data();
  // the leaf tables, before the keys that use them are parsed
  if (!po.leaf.empty()) {
    if (!gLeaf.load(po.leaf)) {
      fprintf(stderr, "cannot load the leaf tables %s\n", po.leaf.c_str());
      return 1;
    }
    T.lnt = gLeaf.ntab;
    T.ln = gLeaf.n;
    T.lim = gLeaf.im;
    T.lblk = gLeaf.blk;
    T.lh = gLeaf.h;
    T.lc = gLeaf.c;
    T.lv = gLeaf.v.data();
  }
  if (kern.tt.hsub != kern.tl.hsub || kern.tt.mu != kern.tl.mu) { fprintf(stderr, "table: L and L_T differ in hsub/mu\n"); return 1; }
  D3Backend *B = nullptr;
  if (po.device == "emu") B = d3_make_emu(po.threads);
  else if (po.device == "emu-nvcc") B = d3_make_emu_nvcc(po.threads);
  else if (po.device == "cuda") B = d3_make_cuda(po.gpu);
  if (!B) { fprintf(stderr, "FATAL: backend '%s' not available in this build / on this host\n", po.device.c_str()); return 2; }
  std::string err;
  if (!B->init(T, err)) { fprintf(stderr, "FATAL: backend init: %s\n", err.c_str()); return 2; }
  const bool emu = B->name() != "cuda";
  logf("d3prod: %s; list %s, table %s (nr %d nth %d h %g svar %d hsub %d mu %g), D3_BLOCK %d D3_SPT %d; replicas "
      "%d..%d of %d, seed %llu, out %s\n", B->info().c_str(), po.list.c_str(), po.tab.c_str(), T.nr, T.nth, T.h,
      T.svar, T.hsub, T.mu, D3_BLOCK, D3_SPT, po.first, po.last - 1, po.reps, (unsigned long long)po.seed,
      po.out.c_str());
  if (po.rsurr)
    logf("settings: %s (the cure of the sunset: the surrogate of the R lines, %s)\n",
      settings_of(po).c_str(), po.rsurr == 1 ? "two lines"
      : "two lines, a line from the anchor to every point tied to the mover, a subG0 term's root "
        "line at the anchor");
  // the list: "id class samples cmax key"
  std::set<int> want;
  if (!po.ids.empty())
    for (const std::string &x : split(po.ids, ',')) want.insert(atoi(x.c_str()));
  std::vector<Item> items;
  {
    std::ifstream in(po.list);
    if (!in) { fprintf(stderr, "cannot open %s\n", po.list.c_str()); return 1; }
    std::string line;
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::stringstream ls(line);
      Item it;
      ls >> it.id >> it.cls >> it.budget >> it.cmax >> it.key;
      if (!want.empty() && !want.count(it.id)) continue;
      it.s = parse_key(it.id, it.key);
      if (!it.s.d3ok) { fprintf(stderr, "spec %d: not a d = 3 spec of trop3p\n", it.id); return 1; }
      if ((int)it.s.r2.size() > D3_MAXR2 || (int)it.s.dots.size() > D3_MAXDOT || (int)it.s.pr.size() > D3_MAXP ||
          it.s.n > D3_MAXN) {
        fprintf(stderr, "spec %d: beyond the device limits (r2 %d, dots %d, pairs %d)\n", it.id, (int)it.s.r2.size(),
            (int)it.s.dots.size(), (int)it.s.pr.size());
        return 1;
      }
      int nl = 0; // lines of the integrand between distinct points (the device's et[], epair[])
      for (const Edge &e : it.s.e) nl += e.a != e.b && e.t != 6;
      if (nl > D3_MAXG || (int)it.s.Rl.size() > 2) {
        fprintf(stderr, "spec %d: beyond the device limits (%d lines, %d R lines)\n", it.id, nl,
            (int)it.s.Rl.size());
        return 1;
      }
      for (const std::vector<int> &tb : it.s.tab)
        if ((int)tb.size() > D3_MAXTV) {
          fprintf(stderr, "spec %d: %d leaf tables at a vertex > D3_MAXTV\n", it.id,
              (int)tb.size());
          return 1;
        }
      it.dim = 3 * (it.s.n - 1); // the sampled dimension (6-D to 21-D for 3 to 8 points)
      g_sizes_only = true; // the sizes, without the 2^E tables
      std::vector<Surr> G = surrogates(it.s, o, it.pi);
      g_sizes_only = false;
      it.C = (int)G.size();
      if (it.C > D3_MAXC) { fprintf(stderr, "spec %d: %d mixture components > D3_MAXC\n", it.id, it.C); return 1; }
      for (const Surr &g : G) {
        if (g.E > D3_MAXE) { fprintf(stderr, "spec %d: %d lines > D3_MAXE\n", it.id, g.E); return 1; }
        it.tabmb += 28.0 * (double)((size_t)1 << g.E) / 1048576; // lam, J, JL, om_s
      }
      items.push_back(it);
    }
  }
  // the plan
  std::map<int, uint64_t> plan;
  std::string psrc = "prior";
  const std::string planfn = po.out + "/plan.txt";
  const bool hadplan = po.nrep <= 0 && load_plan(planfn, plan, psrc);
  for (Item &it : items) {
    if (po.nrep > 0) it.nrep = (uint64_t)po.nrep;
    else if (hadplan && plan.count(it.id)) it.nrep = plan[it.id];
    else it.nrep = (uint64_t)std::llround(it.budget * po.scale / po.reps);
    if (it.nrep < 1) it.nrep = 1;
  }
  if (po.nrep <= 0 && !hadplan) {
    char note[256];
    snprintf(note, sizeof note, "the list's prior allocation x scale %g / %d replicas", po.scale, po.reps);
    save_plan(planfn, items, "prior", note);
  }
  double total = 0;
  for (const Item &it : items) total += (double)it.nrep * (po.last - po.first);
  logf("%zu integrals; plan (%s): %.4g samples for replicas %d..%d (%.2f h at 1e8 samples/s)\n", items.size(),
      psrc.c_str(), total, po.first, po.last - 1, total / 1e8 / 3600);
  // the checkpoint
  DoneMap dm;
  const std::string statefn = po.out + "/state.txt";
  load_state(statefn, dm, err);
  // A state file holds the classes of one surrogate of the R lines only, recorded in its '#' line
  // (none: the default)
  {
    std::string tag;
    if (FILE *f = fopen(statefn.c_str(), "r")) {
      char b[512];
      while (fgets(b, sizeof b, f))
        if (!strncmp(b, STATE_TAG.c_str(), STATE_TAG.size())) {
          tag = b;
          while (!tag.empty() && tag.back() == '\n') tag.pop_back();
          break;
        }
      fclose(f);
    }
    if (tag != state_tag(po) && (!tag.empty() || !dm.empty())) {
      fprintf(stderr, "FATAL: %s holds classes of the settings '%s', not '%s': use another --out\n",
        statefn.c_str(), tag.empty() ? settings_of(POpt()).c_str() : tag.c_str() + STATE_TAG.size(),
        settings_of(po).c_str());
      return 1;
    }
  }
  std::map<int, std::vector<double>> hist;
  {
    FILE *hf = fopen((po.out + "/hist-state.txt").c_str(), "r");
    if (hf) {
      char buf[16384];
      while (fgets(buf, sizeof buf, hf)) {
        if (buf[0] == '#') continue;
        int id, r, c, off = 0;
        if (sscanf(buf, "%d %d %d%n", &id, &r, &c, &off) != 3) continue;
        // only classes present in state.txt count (a kill between the two appends loses the
        // histogram line)
        auto I = dm.find(id);
        if (I == dm.end() || !I->second.count(r) || !I->second.at(r).count(c)) continue;
        std::vector<double> &H = hist[id];
        if (H.empty()) H.assign(2 * D3_NH, 0);
        const char *p = buf + off;
        int b, k;
        double n, w;
        while (sscanf(p, " %d:%lg:%lg%n", &b, &n, &w, &k) == 3) {
          if (b >= 0 && b < D3_NH) { H[b] += n; H[D3_NH + b] += w; }
          p += k;
        }
      }
      fclose(hf);
    }
  }
  int ndone = 0;
  for (const auto &a : dm)
    for (const auto &b : a.second) ndone += (int)b.second.size();
  if (ndone) logf("resuming: %d classes already in %s\n", ndone, statefn.c_str());
  // (1) self-test: device per-sample weights against trop3p's sample() on the host, replica FIRST.
  // The surrogates of a set of classes (serial: trop3p's surrogates() writes a global) and their
  // adaptation (OpenMP); GG, PP, KK are indexed by integral (items.size() entries) and hold the
  // classes of one batch at a time (release() frees them); tsur and tad are the host seconds of
  // every integral's surrogates (serial) and adaptation (one thread each), for OUT/adapt.txt
  std::vector<double> tsur(items.size(), 0), tad(items.size(), 0);
  auto adapt_into = [&](const std::vector<size_t> &idx, int r, std::vector<std::vector<Surr>> &GG,
                        std::vector<std::vector<double>> &PP, std::vector<uint64_t> &KK) {
    for (size_t i : idx) {
      const double t0 = now_s();
      GG[i] = surrogates(items[i].s, o, PP[i]);
      KK[i] = rb_class_key(po.seed + (uint64_t)r, fnv1a(items[i].key));
      tsur[i] = now_s() - t0;
    }
#pragma omp parallel for schedule(dynamic, 1) num_threads(po.threads)
    for (size_t q = 0; q < idx.size(); ++q) {
      const double t0 = now_s();
      adapt(items[idx[q]].s, GG[idx[q]], PP[idx[q]], o, KK[idx[q]]);
      tad[idx[q]] = now_s() - t0;
    }
  };
  auto release = [&](const std::vector<size_t> &idx, std::vector<std::vector<Surr>> &GG) {
    for (size_t i : idx) std::vector<Surr>().swap(GG[i]);
  };
  // Consecutive batches of integrals with at most --hostmem MB of surrogate tables (at least
  // one integral each)
  auto batches = [&](const std::vector<size_t> &idx) {
    std::vector<std::vector<size_t>> out;
    double mb = 0;
    for (size_t i : idx) {
      if (out.empty() || (!out.back().empty() && mb + items[i].tabmb > po.hostmem)) {
        out.emplace_back();
        mb = 0;
      }
      out.back().push_back(i);
      mb += items[i].tabmb;
    }
    return out;
  };
  bool fail = false;
  if (po.selftest > 0 || po.refcheck > 0 || po.probe > 0) {
    std::vector<size_t> all(items.size());
    for (size_t i = 0; i < items.size(); ++i) all[i] = i;
    std::vector<std::vector<Surr>> GG(items.size());
    std::vector<std::vector<double>> PP(items.size());
    std::vector<uint64_t> KK(items.size(), 0);
    const int n = po.selftest;
    FILE *sf = n > 0 ? fopen((po.out + "/selftest.txt").c_str(), "a") : nullptr;
    if (n > 0)
      logf("self-test (%s vs trop3p's sample(), replica %d, every component, samples 0..%d): %s\n", B->name().c_str(),
          po.first, n - 1, emu ? "bitwise" : "hash/ok identical, |dw| <= 1e-8 |w| + 1e-12 E|w| for >= 99.8%, sums to 1e-9 E|w|");
    // (2) refcheck: estimates on the device against trop3p's own sequential loop (component 0)
    const long long N = po.refcheck;
    if (N > 0)
      logf("refcheck: %lld samples of replica %d, component 0, per integral, device (%s) vs "
          "trop3p's host loop\n", N, po.first, B->name().c_str());
    std::vector<Acc> ha(items.size() * 2);
    int npass = 0, nfailc = 0, rpass = 0;
    bool rfail = false;
    auto summary = [&]() {
      if (n > 0)
        logf("self-test: %d classes PASS, %d FAIL (details in %s/selftest.txt)\n", npass, nfailc,
            po.out.c_str());
    };
    // Batch by batch (the self-test, refcheck and probe of a batch, then the next)
    for (const std::vector<size_t> &bt : batches(all)) {
      adapt_into(bt, po.first, GG, PP, KK);
      for (size_t i : bt)
        for (int c = 0; c < items[i].C && n > 0; ++c) {
          D3View v;
          std::vector<double> subs;
          export_view(items[i].s, GG[i], PP[i], c, v, subs);
          std::vector<double> d0(n), d1(n), h0(n), h1(n);
          std::vector<int> dok(n), hok(n);
          std::vector<uint32_t> dh(n), hh(n);
          if (!B->samples(v, subs.data(), d3_subs_bytes(v.E), KK[i], n, d0.data(), d1.data(),
                  dok.data(), dh.data(), err)) {
            fprintf(stderr, "FATAL: self-test launch: %s\n", err.c_str());
            return 2;
          }
#pragma omp parallel for schedule(static) num_threads(po.threads)
          for (int k = 0; k < n; ++k) {
            RbStream st;
            rb_stream_init(&st, KK[i], (uint32_t)c, (uint64_t)k);
            USrc rs;
            rs.rs = &st;
            Draw D;
            double wg[NG];
            hok[k] = sample(items[i].s, GG[i], PP[i], c, &rs, D, wg) ? 1 : 0;
            h0[k] = wg[0];
            h1[k] = wg[1];
            hh[k] = host_hash(D, GG[i][c].E);
          }
          int bad_hash = 0, bad_ok = 0, bitw = 0, nfail = 0, nv = 0;
          double sa = 0, sd0 = 0, sd1 = 0, maxrel = 0;
          for (int k = 0; k < n; ++k)
            if (hok[k]) { sa += std::fabs(h0[k]) + std::fabs(h1[k]); ++nv; }
          const double scale = nv ? sa / (2 * nv) : 0;
          for (int k = 0; k < n; ++k) {
            bad_hash += dh[k] != hh[k];
            bad_ok += dok[k] != hok[k];
            if (!hok[k] || !dok[k]) continue;
            const bool eq = memcmp(&d0[k], &h0[k], 8) == 0 && memcmp(&d1[k], &h1[k], 8) == 0;
            bitw += eq;
            const double e0 = std::fabs(d0[k] - h0[k]), e1 = std::fabs(d1[k] - h1[k]);
            sd0 += d0[k] - h0[k];
            sd1 += d1[k] - h1[k];
            const double r0 = e0 / (std::fabs(h0[k]) + 1e-300),
                         r1 = e1 / (std::fabs(h1[k]) + 1e-300);
            maxrel = std::max(maxrel, std::max(std::fabs(h0[k]) > 1e-3 * scale ? r0 : 0.0,
                std::fabs(h1[k]) > 1e-3 * scale ? r1 : 0.0));
            if (e0 > 1e-8 * std::fabs(h0[k]) + 1e-12 * scale ||
                e1 > 1e-8 * std::fabs(h1[k]) + 1e-12 * scale)
              ++nfail;
          }
          const double sumdev =
              scale > 0 ? std::max(std::fabs(sd0), std::fabs(sd1)) / (nv * scale) : 0;
          bool ok = bad_hash == 0 && bad_ok == 0 && nv > 0;
          if (emu) ok = ok && bitw == nv;
          else ok = ok && nfail <= 0.002 * n && sumdev <= 1e-9;
          char b[512];
          snprintf(b, sizeof b, "selftest %s id %d comp %d/%d n %d valid %d hash_mismatch %d "
              "ok_mismatch %d bitwise %d maxrel %.3e outside_tol %d sumdev %.3e  %s\n",
              B->name().c_str(), items[i].id, c, items[i].C, n, nv,
              bad_hash, bad_ok, bitw, maxrel, nfail, sumdev, ok ? "PASS" : "FAIL");
          if (sf) {
            fputs(b, sf);
            if (!ok) {
              int shown = 0;
              for (int k = 0; k < n && shown < 20; ++k) {
                const bool eq = hok[k] == dok[k] && hh[k] == dh[k] &&
                    (!hok[k] || (memcmp(&d0[k], &h0[k], 8) == 0 &&
                    memcmp(&d1[k], &h1[k], 8) == 0));
                if (eq) continue;
                fprintf(sf, "  sample %d ok %d/%d hash %08x/%08x dd %.17e/%.17e gd %.17e/%.17e "
                    "(device/host)\n", k,
                    dok[k], hok[k], dh[k], hh[k], d0[k], h0[k], d1[k], h1[k]);
                ++shown;
              }
            }
            fflush(sf);
          }
          if (!ok) logf("%s", b);
          (ok ? npass : nfailc)++;
          fail = fail || !ok;
        }
      if (fail && po.aborts) {
        if (sf) fclose(sf);
        summary();
        logf("FATAL: self-test failed: the device does not reproduce trop3p; aborting\n");
        return 3;
      }
      if (N > 0) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(po.threads)
        for (size_t q = 0; q < bt.size(); ++q)
          for (long long k = 0; k < N; ++k) {
            const size_t i = bt[q];
            RbStream st;
            rb_stream_init(&st, KK[i], 0u, (uint64_t)k);
            USrc rs;
            rs.rs = &st;
            Draw D;
            double wg[NG];
            if (!sample(items[i].s, GG[i], PP[i], 0, &rs, D, wg)) continue;
            ha[2 * i].add(wg[0]);
            ha[2 * i + 1].add(wg[1]);
          }
        for (size_t i : bt) {
          D3View v;
          std::vector<double> subs;
          export_view(items[i].s, GG[i], PP[i], 0, v, subs);
          D3RunOut out;
          if (!B->run(v, subs.data(), d3_subs_bytes(v.E), KK[i], 0, (uint64_t)N, out, err)) {
            fprintf(stderr, "FATAL: refcheck launch: %s\n", err.c_str());
            return 2;
          }
          const double m0 = accmean(out.acc, 0), m1 = accmean(out.acc, 1),
                       ew1 = (out.acc.a + out.acc.ac) / N;
          const double I0 = ha[2 * i].mean(), I1 = ha[2 * i + 1].mean();
          const double d0 = m0 - I0, d1 = m1 - I1;
          const bool ok = std::fabs(d0) <= 1e-9 * ew1 && std::fabs(d1) <= 1e-9 * ew1 &&
              out.acc.n == ha[2 * i].n;
          if (!ok)
            logf("refcheck id %d N %lld trop3p dd %+.15e gd %+.15e  device dd %+.15e gd %+.15e  "
                "diff/E|w| %.2e %.2e  FAIL\n",
                items[i].id, N, I0, I1, m0, m1, d0 / ew1, d1 / ew1);
          rfail = rfail || !ok;
          rpass += ok;
        }
        if (rfail && po.aborts) {
          logf("refcheck: %d integrals PASS, at least one FAIL\n", rpass);
          logf("FATAL: refcheck failed; aborting\n");
          return 3;
        }
      }
      // (2b) rate probe only
      if (po.probe > 0)
        for (size_t i : bt) {
          D3View v;
          std::vector<double> subs;
          export_view(items[i].s, GG[i], PP[i], 0, v, subs);
          D3RunOut out;
          const double tw = now_s();
          const std::clock_t c0 = std::clock(); // the host CPU time too (emulated devices)
          if (!B->run(v, subs.data(), d3_subs_bytes(v.E), KK[i], 0, (uint64_t)po.probe, out, err)) {
            fprintf(stderr, "FATAL: probe launch: %s\n", err.c_str());
            return 2;
          }
          const double cpu = (double)(std::clock() - c0) / CLOCKS_PER_SEC;
          logf("probe id %d %s dim %d N %lld dev %.3f s rate %.4e /s (wall %.3f s) dd %+.6e Var "
              "%.4e cpu %.3f s rate_cpu %.4e /s E %d\n", items[i].id, items[i].cls.c_str(),
              items[i].dim, po.probe, out.dev_seconds, po.probe / out.dev_seconds, now_s() - tw,
              accmean(out.acc, 0), accvar(out.acc, 0), cpu, po.probe / cpu, v.E);
        }
      release(bt, GG);
    }
    if (sf) fclose(sf);
    summary();
    if (N > 0) logf("refcheck: %d integrals PASS, %d FAIL\n", rpass, (int)items.size() - rpass);
    if (po.probe > 0) return 0;
  }
  // (3) production in rounds
  FILE *stf = fopen(statefn.c_str(), "a");
  FILE *hsf = fopen((po.out + "/hist-state.txt").c_str(), "a");
  FILE *adf = fopen((po.out + "/adapt.txt").c_str(), "a"); // the host cost per class
  if (!stf || !hsf || !adf) { fprintf(stderr, "cannot append to %s\n", statefn.c_str()); return 1; }
  // A new state file records the surrogate of the R lines (when not the default)
  if (po.rsurr && fseek(stf, 0, SEEK_END) == 0 && ftell(stf) == 0) {
    fprintf(stf, "%s\n", state_tag(po).c_str());
    fflush(stf);
  }
  const double tp = now_s();
  double tprod = 0;
  bool stop = false;
  // re-plan once REPLAN replicas of every integral are complete in OUT (before every round and at
  // the end)
  auto replan = [&]() {
    if (po.replan > 0 && po.nrep <= 0 && psrc == "prior") {
      bool ready = true;
      std::vector<double> vs(items.size(), 0), tau(items.size(), 0);
      for (size_t i = 0; i < items.size() && ready; ++i) {
        auto I = dm.find(items[i].id);
        int full = 0;
        double N = 0, dev = 0, v = 0;
        if (I != dm.end())
          for (const auto &kv : I->second) {
            RepEst e = rep_est(items[i], kv.second);
            if (!e.full) continue;
            ++full;
            N += e.N;
            dev += e.dev;
            v += e.N * e.vs;
          }
        if (full < po.replan) ready = false;
        else { vs[i] = v / N; tau[i] = dev / N; }
      }
      if (ready) {
        double S = 0, Tp = 0;
        for (size_t i = 0; i < items.size(); ++i) S += items[i].cmax * std::sqrt(vs[i] * tau[i]);
        double tot = 0, tdev = 0;
        for (size_t i = 0; i < items.size(); ++i) {
          const double nopt = tau[i] > 0 ? items[i].cmax * std::sqrt(vs[i] / tau[i]) * S / (po.sigma * po.sigma) : 0;
          const double nprior = items[i].budget * po.scale;
          const double n = std::max(nopt, std::max(po.nmin * po.reps, po.floorf * nprior));
          items[i].nrep = (uint64_t)std::llround(n / po.reps);
          tot += (double)items[i].nrep * po.reps;
          tdev += (double)items[i].nrep * po.reps * tau[i];
          Tp += nopt * tau[i];
        }
        char note[512];
        snprintf(note, sizeof note, "Neyman re-plan for sigma = %g from %d replicas: optimum %.4g device-hours, "
            "with the floors (%.3g per replica, %.2f x prior) %.4g samples = %.4g device-hours for all %d replicas",
            po.sigma, po.replan, Tp / 3600, po.nmin, po.floorf, tot, tdev / 3600, po.reps);
        psrc = "replan";
        save_plan(planfn, items, psrc, note);
        logf("plan: %s\n", note);
      }
    }
  };
  for (int r = po.first; r < po.last && !stop; ++r) {
    replan();
    // the classes of round r still to do
    std::vector<size_t> todo;
    for (size_t i = 0; i < items.size(); ++i) {
      auto I = dm.find(items[i].id);
      const bool full = I != dm.end() && I->second.count(r) && (int)I->second.at(r).size() == items[i].C;
      if (!full) todo.push_back(i);
    }
    if (todo.empty()) continue;
    const double tr = now_s();
    // adaptation of the round on the host, batch by batch
    std::vector<std::vector<Surr>> GG(items.size());
    std::vector<std::vector<double>> PP(items.size());
    std::vector<uint64_t> KK(items.size(), 0);
    double tadapt = 0, tlaunch = 0;
    int nrun = 0;
    for (const std::vector<size_t> &bt : batches(todo)) {
      if (stop) break;
      const double ta = now_s();
      adapt_into(bt, r, GG, PP, KK);
      tadapt += now_s() - ta;
      tprod += now_s() - ta;
      // OUT/adapt.txt: id replica components E(max) surrogates_s adapt_s threads
      for (size_t q : bt) {
        int emax = 0;
        for (const Surr &g : GG[q]) emax = std::max(emax, g.E);
        fprintf(adf, "%d %d %d %d %.4f %.4f %d\n", items[q].id, r, items[q].C, emax, tsur[q], tad[q],
            po.threads);
      }
      fflush(adf);
      for (size_t q : bt) {
        if (stop) break;
        Item &it = items[q];
        for (int c = 0; c < it.C && !stop; ++c) {
          if (dm.count(it.id) && dm[it.id].count(r) && dm[it.id][r].count(c)) continue;
          const uint64_t Nc = (uint64_t)std::llround(PP[q][c] * (double)it.nrep);
          // time estimate of this class from what this integral took so far (per sample)
          if (po.tmax > 0) {
            double ns = 0, ds = 0;
            auto I = dm.find(it.id);
            if (I != dm.end())
              for (const auto &a : I->second)
                for (const auto &b : a.second) { ns += (double)b.second.N; ds += b.second.wall; }
            const double est = ns > 0 ? ds / ns * (double)Nc : 0;
            if (tprod + est > po.tmax) {
              logf("time budget: %.0f s used, next class (id %d replica %d) ~%.0f s, --tmax %.0f "
                  "s: stopping (resume with the same --out)\n", tprod, it.id, r, est, po.tmax);
              stop = true;
              break;
            }
          }
          D3View v;
          std::vector<double> subs;
          export_view(it.s, GG[q], PP[q], c, v, subs);
          Done d;
          d.id = it.id;
          d.rep = r;
          d.comp = c;
          d.seed = po.seed + (uint64_t)r;
          d.N = Nc;
          D3RunOut out;
          const double tw = now_s();
          if (Nc > 0 && !B->run(v, subs.data(), d3_subs_bytes(v.E), KK[q], 0, Nc, out, err)) {
            logf("FATAL: launch failed (id %d replica %d component %d): %s\n", it.id, r, c,
                err.c_str());
            write_results(po, items, dm, B->name(), hist);
            return 2;
          }
          if (Nc == 0) {
            d3_acc_zero(&out.acc);
            memset(&out.hist, 0, sizeof out.hist);
            out.dev_seconds = 0;
          }
          d.wall = now_s() - tw;
          tprod += d.wall;
          tlaunch += d.wall;
          d.acc = out.acc;
          d.dev = out.dev_seconds;
          it.wall += d.wall;
          append_state(stf, d);
          fprintf(hsf, "%d %d %d", it.id, r, c);
          std::vector<double> &H = hist[it.id];
          if (H.empty()) H.assign(2 * D3_NH, 0);
          for (int b = 0; b < D3_NH; ++b)
            if (out.hist.n[b] > 0) {
              fprintf(hsf, " %d:%.0f:%.9e", b, out.hist.n[b], out.hist.w2[b]);
              H[b] += out.hist.n[b];
              H[D3_NH + b] += out.hist.w2[b];
            }
          fprintf(hsf, "\n");
          fflush(hsf);
          dm[it.id][r][c] = d;
          ++nrun;
        }
      }
      release(bt, GG);
    }
    write_results(po, items, dm, B->name(), hist);
    logf("round %d (replica %d): %d classes in %.1f s (adaptation %.1f s, device %.1f s); production %.1f s\n",
        r - po.first + 1, r, nrun, now_s() - tr, tadapt, tlaunch, tprod);
  }
  fclose(stf);
  fclose(hsf);
  fclose(adf);
  replan();
  write_results(po, items, dm, B->name(), hist);
  logf("%s: production %.1f s this job, total %.1f s; results in %s/results.txt\n", stop ? "stopped" : "done",
      now_s() - tp, now_s() - t00, po.out.c_str());
  return 0;
}

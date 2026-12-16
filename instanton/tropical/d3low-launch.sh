#!/bin/bash
# d3low-launch.sh -- the d3 LOW part on one GPU: the 3888 multi-point factors of the d = 3 integrals whose skeleton
# (leaves removed, two-valent points contracted: rule M of classify3.py) has 1 or 2 points (manifest/low.json, lists/low.txt: Y, R, (x_i - x_j)^2, x_hat . x_hat added to
# the production integrand) with the tropical sampler of trop3p.cpp on the GPU (src/d3dev.h); the production
# driver with the rules of d3prod-launch.sh (LIST = lists/low.txt).
# Steps: sha256 check of the package; CUDA builds in the MINBLOCKS variants VARIANTS (skipped if built); a rate probe
# of each on four representative integrals picks the fastest (or MB=k); the production (bin/d3prod-gpu-mbK): the
# start-up SELF-TEST (device vs the host reference trop3p, every integral and mixture component; exit 3 on failure),
# a refcheck, then rounds of replicas FIRST..LAST-1, checkpointed class by class in OUT/prod/state.txt; no new class
# after TMAX seconds; re-plan by Neyman after REPLAN replicas (OUT/prod/plan.txt); tools/merge.py; the tarball.
# A rerun with the same OUT resumes where the previous job stopped (chains of jobs).  Parallel jobs on several GPUs:
# disjoint FIRST/LAST ranges and their own OUT, seeded with the plan of a first job (PLAN=.../plan.txt).
# Needs nvcc (NVCC=... or on PATH; CUDA_MODULE=... to module-load) and a host compiler nvcc accepts (HOSTCXX).
# Variables: FIRST (0), LAST (32), REPS (32), TMAX (81000 s), SCALE (1), REPLAN (4), SIGMA (4), PLAN (none), MB (none),
# VARIANTS ("4 8"), PROBE (2e8), ARCH (90 = H100/H200), THREADS (SLURM_CPUS_PER_TASK or nproc), DEVICE (cuda),
# IDS (a comma list: only these integrals; tests), LIST (lists/low.txt), REFCHECK (2000).  The totals: the states of
# the runs go to instanton/data/d3-gpu-low.txt.xz, then instanton/higher/d3.py.
# usage: bash d3low-launch.sh [OUT]   (default out-d3low); send back OUT/d3low-results.tar.gz
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); OUT=${1:-$here/out-d3low}
FIRST=${FIRST:-0}; LAST=${LAST:-32}; REPS=${REPS:-32}; TMAX=${TMAX:-81000}; SCALE=${SCALE:-1}; REPLAN=${REPLAN:-4}
SIGMA=${SIGMA:-4}; PLAN=${PLAN:-}; MB=${MB:-}; VARIANTS=${VARIANTS:-"4 8"}; PROBE=${PROBE:-2e8}; ARCH=${ARCH:-90}
DEVICE=${DEVICE:-cuda}; THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-$(nproc)}}; IDS=${IDS:-}
LIST=${LIST:-lists/low.txt}; REFCHECK=${REFCHECK:-2000}
mkdir -p "$OUT/prod"; OUT=$(cd "$OUT" && pwd); log="$OUT/launch.log"
pack() { ( cd "$OUT" && tar czf d3low-results.tar.gz --ignore-failed-read launch.log $(ls merge.txt merged.json build-*.log ptxas-*.log \
  probe-*/run.log prod/run.log prod/selftest.txt prod/plan.txt prod/state.txt prod/hist-state.txt prod/results.txt \
  prod/hist.txt 2> /dev/null) ) || true; echo "send back $OUT/d3low-results.tar.gz" | tee -a "$log"; }
trap 'echo "FAILED (line $LINENO)" | tee -a "$log"; pack' ERR
type module > /dev/null 2>&1 || for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/Modules/init/bash /usr/share/lmod/lmod/init/bash; do [ -r "$f" ] && . "$f" && break; done
[ -n "${CUDA_MODULE:-}" ] && { module load "$CUDA_MODULE" || echo "module load $CUDA_MODULE failed"; }
NVCC=${NVCC:-$(command -v nvcc || true)}; HOSTCXX=${HOSTCXX:-g++}
{ echo "d3 low part, $(hostname), $(date -u +%FT%TZ)"; echo "nvcc: $NVCC; host compiler: $HOSTCXX; $(nproc) cores, $THREADS threads"
  echo "LIST $LIST FIRST $FIRST LAST $LAST REPS $REPS TMAX $TMAX SCALE $SCALE REPLAN $REPLAN SIGMA $SIGMA PLAN '$PLAN' MB '$MB' VARIANTS '$VARIANTS' ARCH $ARCH DEVICE $DEVICE"
  nvidia-smi -L 2> /dev/null | head -2 || true; } | tee -a "$log"
( cd "$here" && sha256sum -c --quiet PACKAGE.sha256 ) 2>&1 | tee -a "$log"
( cd "$here" && make -s table CXX="$HOSTCXX" && sha256sum build/s3-h025.bin ) 2>&1 | tee -a "$log"
cd "$here"
[ -n "$MB" ] && VARIANTS=$MB
built=""
for mb in $VARIANTS; do
  if [ -x bin/d3prod-gpu-mb$mb ] || make gpu TAG=-mb$mb MINBLOCKS=$mb NVCC="$NVCC" HOSTCXX="$HOSTCXX" CUDA_ARCH="$ARCH" > "$OUT/build-mb$mb.log" 2>&1; then
    [ -f build/gpu-mb$mb/ptxas.log ] && cp build/gpu-mb$mb/ptxas.log "$OUT/ptxas-mb$mb.log"; built="$built $mb"
    echo "built MINBLOCKS $mb: $(grep -h 'registers' build/gpu-mb$mb/ptxas.log 2> /dev/null | tail -1 | sed 's/ptxas info *: //')" | tee -a "$log"
  else tail -20 "$OUT/build-mb$mb.log"; echo "build MINBLOCKS $mb failed" | tee -a "$log"; fi
done
[ -n "$built" ] || { echo "GPU build failed (see $OUT/build-mb*.log)" | tee -a "$log"; pack; exit 1; }
best=$(echo $built | awk '{print $1}')
if [ "$DEVICE" = cuda ] && [ $(echo $built | wc -w) -gt 1 ]; then
  # four representative integrals: the largest sample budget of the classes 3p, 4p, 5p, 6p (plain ones)
  ids=$(awk '!/^#/ && ($2 == "3p" || $2 == "4p" || $2 == "5p" || $2 == "6p") && $3 > b[$2] {b[$2] = $3; i[$2] = $1}
    END {print i["3p"] "," i["4p"] "," i["5p"] "," i["6p"]}' "$LIST")
  bestr=0
  for mb in $built; do
    rm -rf "$OUT/probe-mb$mb"; mkdir -p "$OUT/probe-mb$mb"
    echo "== rate probe MINBLOCKS $mb: ids $ids, $PROBE samples each ($(date -u +%T))" | tee -a "$log"
    if bin/d3prod-gpu-mb$mb --list "$LIST" --tab build/s3-h025.bin --out "$OUT/probe-mb$mb" --device cuda \
        --threads "$THREADS" --ids "$ids" --selftest 1024 --probe "$PROBE" --noabort > "$OUT/probe-mb$mb/stdout.log" 2>&1; then
      grep -E "^(cuda|d3prod|probe|self-test)" "$OUT/probe-mb$mb/run.log" | tee -a "$log"
      r=$(awk '/^probe id/ {for (i = 1; i < NF; ++i) if ($i == "rate") {s += log($(i + 1)); n++}} END {print n ? exp(s / n) : 0}' "$OUT/probe-mb$mb/run.log")
      echo "MINBLOCKS $mb: geometric-mean rate $r /s" | tee -a "$log"
      if awk -v a="$r" -v b="$bestr" 'BEGIN {exit !(a > b)}'; then best=$mb; bestr=$r; fi
    else tail -5 "$OUT/probe-mb$mb/run.log" 2> /dev/null | tee -a "$log"; echo "probe MINBLOCKS $mb failed" | tee -a "$log"; fi
  done
fi
if [ -n "$PLAN" ] && [ ! -f "$OUT/prod/plan.txt" ]; then cp "$PLAN" "$OUT/prod/plan.txt"; echo "plan seeded from $PLAN" | tee -a "$log"; fi
echo "== production with MINBLOCKS $best ($(date -u +%T)): replicas $FIRST..$((LAST - 1)) of $REPS, TMAX $TMAX s" | tee -a "$log"
trap - ERR
set +e
bin/d3prod-gpu-mb$best --list "$LIST" --tab build/s3-h025.bin --out "$OUT/prod" --device "$DEVICE" --threads "$THREADS" \
  --reps "$REPS" --first "$FIRST" --last "$LAST" --scale "$SCALE" --tmax "$TMAX" --replan "$REPLAN" --sigma "$SIGMA" \
  --selftest 4096 --refcheck "$REFCHECK" ${IDS:+--ids "$IDS"} 2>&1 | grep --line-buffered -v "^selftest " | tee -a "$log"
rc=${PIPESTATUS[0]}
set -e
trap 'echo "FAILED (line $LINENO)" | tee -a "$log"; pack' ERR
echo "production exit code $rc ($(date -u +%T))" | tee -a "$log"
trap - ERR
pack
exit $rc

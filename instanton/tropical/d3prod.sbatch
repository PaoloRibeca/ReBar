#!/bin/bash -l
#SBATCH --job-name=d3prod
#SBATCH --partition=@PART@
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=@GRES@
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=d3prod-%j.out
# Submit from the unpacked package directory (README: chains of jobs, several GPUs):
#   sed "s/@PART@/<gpu partition>/; s|@GRES@|gpu:nvidia_h200:1|" d3prod.sbatch | sbatch
# cluster-specific: CUDA_MODULE (e.g. cuda/12.4), NVCC (path), HOSTCXX (a g++ the nvcc accepts), exported to the job;
# FIRST / LAST / TMAX / PLAN / MB / OUTDIR as in d3prod-launch.sh (TMAX 81000 s = 22.5 h fits --time 24 h).
cd "$SLURM_SUBMIT_DIR" || exit 1
bash d3prod-launch.sh "${OUTDIR:-out-d3prod}"

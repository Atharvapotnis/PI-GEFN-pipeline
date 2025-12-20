#!/bin/bash
#SBATCH --job-name=gnn_mechanics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=24:00:00

# ---- GPU settings (edit as per your cluster) ----
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

# Optional (uncomment if your cluster needs it)
##SBATCH --cpus-per-task=8
##SBATCH --mem=32G

set -euo pipefail

# ---------------------------
# User-editable parameters
# ---------------------------
IMAGE="${IMAGE:-bayesianmdisc.sif}"            # container image name
PY_SCRIPT="${PY_SCRIPT:-main.py}"             # python entrypoint inside repo
PY_ARGS="${PY_ARGS:-}"                        # extra args passed to python

# Recommended: run from repo root
REPO_DIR="${REPO_DIR:-$SLURM_SUBMIT_DIR}"

# ---------------------------
# Print some debug info
# ---------------------------
echo "Job running on node(s): ${SLURM_NODELIST}"
echo "Working directory     : ${REPO_DIR}"
echo "Container image       : ${IMAGE}"
echo "Python script         : ${PY_SCRIPT}"
echo "Python args           : ${PY_ARGS}"
echo "CUDA_VISIBLE_DEVICES  : ${CUDA_VISIBLE_DEVICES:-<not set>}"

cd "${REPO_DIR}"

# ---------------------------
# Run
# ---------------------------
# Notes:
# - --nv enables NVIDIA GPU passthrough.
# - --cleanenv prevents host env leaking into container (good for reproducibility).
# - --env passes selected env vars.
#
# Some clusters use Apptainer instead of Singularity; replace the command accordingly.
srun singularity run \
  --cleanenv \
  --nv \
  --env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
  "${IMAGE}" \
  "${PY_SCRIPT}" ${PY_ARGS}

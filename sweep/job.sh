#!/usr/bin/env bash
# Cluster job wrapper: run `python <args>` from the repo root inside the conda environment.
#   qsub ... sweep/job.sh train.py --model utae --lr 1e-3 --epochs 10 --seed 0
# CONDA_ENV (default mining-lcc) and CONDA_SH (path to etc/profile.d/conda.sh) can be overridden.
set -euo pipefail
cd "${SGE_O_WORKDIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"

CONDA_SH="${CONDA_SH:-}"
if [[ -z "${CONDA_SH}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
  else
    for base in "${HOME}/miniforge3" "${HOME}/miniconda3"; do
      [[ -f "${base}/etc/profile.d/conda.sh" ]] && CONDA_SH="${base}/etc/profile.d/conda.sh" && break
    done
  fi
fi
[[ -n "${CONDA_SH}" ]] || { echo "Could not find conda.sh; set CONDA_SH." >&2; exit 1; }
source "${CONDA_SH}"
set +u
conda activate "${CONDA_ENV:-mining-lcc}"
set -u
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
exec python "$@"

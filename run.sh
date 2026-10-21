#!/bin/bash -l
#SBATCH --job-name=GLARE-pyfeat-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --time=01:00:00
#SBATCH --partition=compute
#SBATCH --output=slurm-%j.out

# Smoke-test both AU detectors on 60 source frames before performance tuning.
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the participant face-video root}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-GLARE-py-feat-extractor.sif}"
output_folder="${PWD}/exports/test-300-${SLURM_JOB_ID}"
mkdir -p "${PWD}/exports"
# Refuse to reuse an output folder: this job must perform real inference.
mkdir "${output_folder}"

# Limit native thread pools to the requested CPUs before importing PyTorch.
# Nyx does not enforce core binding; these limits do not claim CPU affinity.
export APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

printf 'Image: %s\nOutput: %s\n' "${CONTAINER_IMAGE}" "${output_folder}"
time srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    apptainer exec --cleanenv \
    --bind "${PWD}:/workspace:ro" \
    --bind "${DATA_ROOT}:/data:ro" \
    --bind "${output_folder}:/exports" \
    "${CONTAINER_IMAGE}" \
    /app/.venv/bin/python /workspace/extract_action_units.py \
    --data-folder /data/300 --output-folder /exports \
    --outputs v1 v2 --device cpu --batch-size 8 \
    --test-start-frame 0 --test-duration-frames 60

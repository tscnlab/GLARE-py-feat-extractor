#!/bin/bash -l
#SBATCH --job-name=GLARE-pyfeat-scaling
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:00:00
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out

# Compare one and four GPU workers using the first 2000 frames of four videos.
set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT to the participant face-video root}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-${PWD}/GLARE-py-feat-extractor.sif}"
if [[ ! -r "${CONTAINER_IMAGE}" || ! -f "${CONTAINER_IMAGE}" ]]; then
    printf 'Cannot read container image: %s\n' "${CONTAINER_IMAGE}" >&2
    exit 2
fi
if (( SLURM_CPUS_PER_TASK < 32 )); then
    printf 'This benchmark needs 32 CPUs: four workers with eight threads each.\n' >&2
    exit 2
fi
output_folder="${PWD}/exports/scaling-${SLURM_JOB_ID}"
mkdir -p "${PWD}/exports"
mkdir "${output_folder}"

# Make all node GPUs available; the launcher assigns one GPU to each worker.
unset APPTAINERENV_CUDA_VISIBLE_DEVICES
export APPTAINERENV_OMP_NUM_THREADS=8
export APPTAINERENV_MKL_NUM_THREADS=8
export APPTAINERENV_OPENBLAS_NUM_THREADS=8
export APPTAINERENV_NUMEXPR_NUM_THREADS=8
export APPTAINERENV_SLURM_JOB_ID="${SLURM_JOB_ID}"
export APPTAINERENV_SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"

printf 'Image and SHA-256:\n'
sha256sum "${CONTAINER_IMAGE}"
srun --ntasks=1 --cpus-per-task=32 nvidia-smi
srun --ntasks=1 --cpus-per-task=32 \
    apptainer exec --cleanenv --nv \
    --bind "${PWD}:/workspace:ro" \
    --bind "${DATA_ROOT}:/data:ro" \
    --bind "${output_folder}:/exports" \
    "${CONTAINER_IMAGE}" \
    /app/.venv/bin/python /workspace/benchmarks/benchmark_parallel.py run \
    --data-folder /data --output-folder /exports/results \
    --batch-size 16 --threads 8 "$@"

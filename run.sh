#!/bin/bash -l
#SBATCH --job-name=GLARE-pyfeat-full
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out

# One node by default. --nodes=2 launches the same controller once per node;
# both nodes must see the same checkout, image, inputs, and output filesystem.
set -euo pipefail
: "${DATA_ROOT:?Set DATA_ROOT to the participant face-video root}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-${PWD}/GLARE-py-feat-extractor.sif}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PWD}/exports/full-${SLURM_JOB_ID}}"
WORKERS_PER_NODE="${WORKERS_PER_NODE:-4}"
THREADS_PER_WORKER="${THREADS_PER_WORKER:-8}"
if [[ "${CONTAINER_IMAGE}" != /* ]]; then CONTAINER_IMAGE="${PWD}/${CONTAINER_IMAGE}"; fi
if [[ "${OUTPUT_ROOT}" != /* ]]; then OUTPUT_ROOT="${PWD}/${OUTPUT_ROOT}"; fi
if [[ ! -f "${CONTAINER_IMAGE}" || ! -r "${CONTAINER_IMAGE}" ]]; then
    printf 'Cannot read container image: %s\n' "${CONTAINER_IMAGE}" >&2
    exit 2
fi
if [[ ! "${WORKERS_PER_NODE}" =~ ^[1-9][0-9]*$ || ! "${THREADS_PER_WORKER}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'Worker and thread counts must be positive integers.\n' >&2
    exit 2
fi
if (( WORKERS_PER_NODE * THREADS_PER_WORKER > SLURM_CPUS_PER_TASK )); then
    printf 'Worker thread limits exceed the CPU allocation per node.\n' >&2
    exit 2
fi
export CONTAINER_IMAGE OUTPUT_ROOT WORKERS_PER_NODE THREADS_PER_WORKER

if [[ "${1:-}" != --node ]]; then
    mkdir -p "${PWD}/exports"
    if [[ "${RESUME:-0}" == 1 ]]; then
        test -d "${OUTPUT_ROOT}"
    else
        mkdir "${OUTPUT_ROOT}"
    fi
    printf 'Image and SHA-256:\n'
    sha256sum "${CONTAINER_IMAGE}"
    exec srun --ntasks="${SLURM_JOB_NUM_NODES}" --ntasks-per-node=1 \
        --cpus-per-task="${SLURM_CPUS_PER_TASK}" --kill-on-bad-exit=1 \
        bash "${PWD}/run.sh" --node "$@"
fi
shift

# Each Slurm task gets its node index here, before entering the clean image.
unset APPTAINERENV_CUDA_VISIBLE_DEVICES
export APPTAINERENV_OMP_NUM_THREADS="${THREADS_PER_WORKER}"
export APPTAINERENV_MKL_NUM_THREADS="${THREADS_PER_WORKER}"
export APPTAINERENV_OPENBLAS_NUM_THREADS="${THREADS_PER_WORKER}"
export APPTAINERENV_NUMEXPR_NUM_THREADS="${THREADS_PER_WORKER}"
export APPTAINERENV_SLURM_JOB_ID="${SLURM_JOB_ID}"
export APPTAINERENV_SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"
if [[ "${RESUME:-0}" == 1 ]]; then set -- --resume "$@"; fi
nvidia-smi
exec apptainer exec --cleanenv --nv \
    --bind "${PWD}:/workspace:ro" --bind "${DATA_ROOT}:/data:ro" \
    --bind "${OUTPUT_ROOT}:/exports" "${CONTAINER_IMAGE}" \
    /app/.venv/bin/python /workspace/extract_parallel.py run \
    --data-folder /data --output-folder /exports \
    --workers "${WORKERS_PER_NODE}" --threads "${THREADS_PER_WORKER}" \
    --node-index "${SLURM_NODEID}" --node-count "${SLURM_JOB_NUM_NODES}" \
    --batch-size 16 --expected-participants 24 "$@"

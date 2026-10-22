#!/bin/bash -l
#SBATCH --job-name=GLARE-pyfeat-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --time=01:00:00
#SBATCH --partition=compute
#SBATCH --output=slurm-%j.out

# Test both AU detectors on the same frame window; defaults are a smoke test.
set -euo pipefail

: "${DATA_ROOT:?Set DATA_ROOT to the participant face-video root}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-GLARE-py-feat-extractor.sif}"
DEVICE="${DEVICE:-cpu}"
BATCH_SIZE="${BATCH_SIZE:-8}"
TEST_START_FRAME="${TEST_START_FRAME:-0}"
TEST_DURATION_FRAMES="${TEST_DURATION_FRAMES:-60}"
apptainer_options=(--cleanenv)
case "${DEVICE}" in
    cpu) ;;
    cuda) apptainer_options+=(--nv) ;;
    *) printf 'DEVICE must be cpu or cuda\n' >&2; exit 2 ;;
esac

# Resolve local image paths before creating outputs or running GPU diagnostics.
if [[ "${CONTAINER_IMAGE}" != /* ]]; then
    CONTAINER_IMAGE="${PWD}/${CONTAINER_IMAGE}"
fi
if [[ ! -f "${CONTAINER_IMAGE}" || ! -r "${CONTAINER_IMAGE}" ]]; then
    printf 'Cannot read container image: %s\n' "${CONTAINER_IMAGE}" >&2
    printf 'Set CONTAINER_IMAGE to the full path of the rebuilt CUDA 12.8 SIF.\n' >&2
    exit 2
fi

# A sequential benchmark can give each trial its own folder within one job.
output_folder="${OUTPUT_FOLDER:-${PWD}/exports/test-300-${SLURM_JOB_ID}}"
mkdir -p "${PWD}/exports"
# Refuse to reuse an output folder: this job must perform real inference.
mkdir "${output_folder}"

# Limit native thread pools to the requested CPUs before importing PyTorch.
# Nyx does not enforce core binding; these limits do not claim CPU affinity.
export APPTAINERENV_OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export APPTAINERENV_NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

printf 'Image: %s\nDevice: %s\nOutput: %s\n' "${CONTAINER_IMAGE}" "${DEVICE}" "${output_folder}"
printf 'Batch size: %s\nStart frame: %s\nFrame count: %s\n' \
    "${BATCH_SIZE}" "${TEST_START_FRAME}" "${TEST_DURATION_FRAMES}"
if [[ "${DEVICE}" == cuda ]]; then
    # Inspect the host driver and verify an actual CUDA kernel in the image.
    srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" nvidia-smi
    srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
        apptainer exec "${apptainer_options[@]}" "${CONTAINER_IMAGE}" \
        /app/.venv/bin/python -c '
import torch
print("PyTorch:", torch.__version__, "CUDA build:", torch.version.cuda, flush=True)
print("CUDA available:", torch.cuda.is_available(), flush=True)
print("GPU:", torch.cuda.get_device_properties(0), flush=True)
value = torch.ones(1, device="cuda") + 1
torch.cuda.synchronize()
print("CUDA kernel result:", value.item(), flush=True)
'
fi

time srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    apptainer exec "${apptainer_options[@]}" \
    --bind "${PWD}:/workspace:ro" \
    --bind "${DATA_ROOT}:/data:ro" \
    --bind "${output_folder}:/exports" \
    "${CONTAINER_IMAGE}" \
    /app/.venv/bin/python /workspace/extract_action_units.py \
    --data-folder /data/300 --output-folder /exports \
    --outputs v1 v2 --device "${DEVICE}" --batch-size "${BATCH_SIZE}" \
    --test-start-frame "${TEST_START_FRAME}" \
    --test-duration-frames "${TEST_DURATION_FRAMES}"

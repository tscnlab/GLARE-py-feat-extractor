#!/bin/bash -l
#SBATCH --job-name=GLARE-pyfeat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --exclusive
#SBATCH --output=slurm-%j.out

# Benchmarked one-node settings; keep all frames and both detectors.
set -euo pipefail
# Report shell failures even when extraction has not started or stdout is redirected.
trap 'status=$?; printf "ERROR: %s:%s: %s (exit %s)\n" "$0" "$LINENO" "$BASH_COMMAND" "$status" >&2; exit "$status"' ERR
WORKERS=4
THREADS=8
BATCH_SIZE=16
EXPECTED_PARTICIPANTS=24
: "${DATA_ROOT:?Set DATA_ROOT to the participant face-video root}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT to a new publication export directory}"
: "${SLURM_JOB_ID:?Submit with sbatch}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:-${PWD}/GLARE-py-feat-extractor.sif}"
LOG_ROOT="${PWD}/logs/pyfeat-${SLURM_JOB_ID}"
for name in DATA_ROOT OUTPUT_ROOT CONTAINER_IMAGE; do
    if [[ "${!name}" != /* ]]; then printf -v "$name" '%s/%s' "$PWD" "${!name}"; fi
done
printf 'Job %s on %s\nInput: %s\nOutput: %s\nImage: %s\n' \
    "$SLURM_JOB_ID" "${HOSTNAME:-unknown}" "$DATA_ROOT" "$OUTPUT_ROOT" "$CONTAINER_IMAGE"
if [[ ! -d "$DATA_ROOT" ]]; then
    printf 'ERROR: Input directory does not exist or is inaccessible: %s\n' "$DATA_ROOT" >&2
    exit 2
fi
if [[ ! -f "$CONTAINER_IMAGE" || ! -r "$CONTAINER_IMAGE" ]]; then
    printf 'ERROR: Container image is missing or unreadable: %s\n' "$CONTAINER_IMAGE" >&2
    exit 2
fi
[[ "${SLURM_JOB_NUM_NODES:-1}" == 1 ]]
(( WORKERS * THREADS <= SLURM_CPUS_PER_TASK ))
mkdir -p "$(dirname "$OUTPUT_ROOT")" "$(dirname "$LOG_ROOT")"
mkdir "$OUTPUT_ROOT" "$LOG_ROOT"
cp run.sh "$LOG_ROOT/run.sh"
printf 'DATA_ROOT=%q OUTPUT_ROOT=%q CONTAINER_IMAGE=%q sbatch run.sh ' \
    "$DATA_ROOT" "$OUTPUT_ROOT" "$CONTAINER_IMAGE" > "$LOG_ROOT/command.txt"
if (( $# )); then
    printf '%q ' "$@" >> "$LOG_ROOT/command.txt"
fi
printf '\n' >> "$LOG_ROOT/command.txt"
sha256sum "$CONTAINER_IMAGE" > "$LOG_ROOT/container.sha256"
nvidia-smi > "$LOG_ROOT/nvidia-smi.txt"
# Child processes each select one GPU and cap native threads before importing Torch.
export APPTAINERENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export APPTAINERENV_SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK"
exec srun --exact --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    apptainer exec --cleanenv --nv --bind "$PWD:/workspace:ro" \
    --bind "$DATA_ROOT:/data:ro" --bind "$OUTPUT_ROOT:/exports" --bind "$LOG_ROOT:/logs" \
    "$CONTAINER_IMAGE" /app/.venv/bin/python /workspace/extract_parallel.py run \
    --data-folder /data --output-folder /exports --log-folder /logs \
    --workers "$WORKERS" --threads "$THREADS" --batch-size "$BATCH_SIZE" \
    --expected-participants "$EXPECTED_PARTICIPANTS" "$@"

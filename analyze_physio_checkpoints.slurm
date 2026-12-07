#!/bin/bash
#SBATCH --job-name=eeg-ckpt-analysis
#SBATCH --account=duant
#SBATCH --partition=short-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/checkpoint-analysis-%j.out

set -euo pipefail

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

export CUDA_VISIBLE_DEVICES=""

BASE_DIR="checkpoints/physio_resume_verify_842428"

CHECKPOINT_A="${BASE_DIR}/uninterrupted/latest_checkpoint.pth"
CHECKPOINT_B="${BASE_DIR}/resumed/latest_checkpoint.pth"

OUTPUT_DIR="${BASE_DIR}/analysis_${SLURM_JOB_ID}/A_vs_B"

echo "===== EEGMAMBA CHECKPOINT ANALYSIS ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Checkpoint A: ${CHECKPOINT_A}"
echo "Checkpoint B: ${CHECKPOINT_B}"
echo "Output directory: ${OUTPUT_DIR}"

status=0

python -u analyze_checkpoint_differences.py \
    "${CHECKPOINT_A}" \
    "${CHECKPOINT_B}" \
    --output-dir "${OUTPUT_DIR}" || status=$?

echo "Analyzer exit code: ${status}"

if [[ "${status}" != "0" && "${status}" != "1" ]]; then
    echo "ERROR: Analyzer execution failed"
    exit "${status}"
fi

for report in tensor_differences.csv component_summary.csv comparison_issues.csv
do
    if [[ ! -s "${OUTPUT_DIR}/${report}" ]]; then
        echo "ERROR: Missing or empty report: ${report}"
        exit 2
    fi
done

echo "===== GENERATED REPORTS ====="
ls -lh "${OUTPUT_DIR}"

echo "End time: $(date)"

exit "${status}"

#!/bin/bash
#SBATCH --job-name=eeg-pair-analysis
#SBATCH --account=duant
#SBATCH --partition=short-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/pair-analysis-%j.out

set -euo pipefail

if [[ "$#" -ne 3 ]]; then
    echo "Usage: $0 CHECKPOINT_A CHECKPOINT_B COMPARISON_NAME"
    exit 2
fi

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

export CUDA_VISIBLE_DEVICES=""

CHECKPOINT_A="$1"
CHECKPOINT_B="$2"
COMPARISON_NAME="$3"

if [[ ! "${COMPARISON_NAME}" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "ERROR: Invalid comparison name"
    exit 2
fi

for checkpoint in "${CHECKPOINT_A}" "${CHECKPOINT_B}"
do
    if [[ ! -f "${checkpoint}" || ! -r "${checkpoint}" || ! -s "${checkpoint}" ]]; then
        echo "ERROR: Invalid checkpoint: ${checkpoint}"
        exit 2
    fi
done

OUTPUT_DIR="checkpoints/pair_analysis_${SLURM_JOB_ID}/${COMPARISON_NAME}"

echo "===== EEGMAMBA PAIRWISE CHECKPOINT ANALYSIS ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Start time: $(date)"
echo "Comparison: ${COMPARISON_NAME}"
echo "Checkpoint A: ${CHECKPOINT_A}"
echo "Reference checkpoint: ${CHECKPOINT_B}"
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

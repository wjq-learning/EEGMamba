#!/bin/bash
#SBATCH --job-name=eeg-repeat-verify
#SBATCH --account=duant
#SBATCH --partition=short-gpu
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/repeat-verify-%j.out

set -euo pipefail

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

echo "Starting independent GPU repeat verification"
echo "Node: $(hostname)"
echo "Time: $(date)"

nvidia-smi

BASE_DIR="checkpoints/physio_repeat_verify_${SLURM_JOB_ID}"
RUN_C="${BASE_DIR}/uninterrupted"

COMMON_ARGS=(
    --downstream_dataset PhysioNet-MI
    --datasets_dir /mnt/projects/duant_project/chotan_project/datasets/PhysioNet-MI/processed
    --foundation_dir pretrained_weights/pretrained_weights.pth
    --cuda 0
    --epochs 4
    --batch_size 32
    --num_of_classes 4
    --num_workers 0
    --lr 0.0001
    --seed 3407
    --skip_test
)

echo "===== EXPERIMENT C: INDEPENDENT UNINTERRUPTED RUN ====="

python -u finetune_main_clipper.py \
    "${COMMON_ARGS[@]}" \
    --model_dir "$RUN_C"

echo "===== GENERATED FILES ====="

ls -lh "$RUN_C"

echo "Independent GPU repeat training completed"
echo "Time: $(date)"

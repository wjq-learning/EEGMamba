#!/bin/bash
#SBATCH --job-name=eeg-resume-verify
#SBATCH --account=duant
#SBATCH --partition=short-gpu
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/resume-verify-%j.out

set -euo pipefail

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

echo "Starting GPU resume verification"
echo "Node: $(hostname)"
echo "Time: $(date)"

nvidia-smi

BASE_DIR="checkpoints/physio_resume_verify_${SLURM_JOB_ID}"
RUN_A="${BASE_DIR}/uninterrupted"
RUN_B="${BASE_DIR}/resumed"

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

echo "===== EXPERIMENT A: UNINTERRUPTED ====="

python -u finetune_main_clipper.py \
    "${COMMON_ARGS[@]}" \
    --model_dir "$RUN_A"

echo "===== EXPERIMENT B1: CONTROLLED STOP ====="

python -u finetune_main_clipper.py \
    "${COMMON_ARGS[@]}" \
    --model_dir "$RUN_B" \
    --stop_after_epoch 2

echo "===== EXPERIMENT B2: RESUME TRAINING ====="

python -u finetune_main_clipper.py \
    "${COMMON_ARGS[@]}" \
    --model_dir "$RUN_B" \
    --resume "${RUN_B}/latest_checkpoint.pth"

echo "===== GENERATED FILES ====="

ls -lh "$RUN_A"
ls -lh "$RUN_B"

echo "===== CHECKPOINT COMPARISON ====="

CUDA_VISIBLE_DEVICES="" python -u compare_training_checkpoints.py "$BASE_DIR"

echo "GPU resume training runs completed"
echo "GPU resume verification passed"
echo "Time: $(date)"

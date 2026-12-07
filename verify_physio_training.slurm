#!/bin/bash
#SBATCH --job-name=eeg-train-verify
#SBATCH --account=duant
#SBATCH --partition=short-gpu
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=logs/training-verify-%j.out

set -e

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

echo "Starting training pipeline verification"
echo "Node: $(hostname)"
echo "Time: $(date)"

nvidia-smi

python -u finetune_main_clipper.py \
    --downstream_dataset PhysioNet-MI \
    --datasets_dir /mnt/projects/duant_project/chotan_project/datasets/PhysioNet-MI/processed \
    --foundation_dir pretrained_weights/pretrained_weights.pth \
    --model_dir checkpoints/physio_training_verify_${SLURM_JOB_ID} \
    --cuda 0 \
    --epochs 1 \
    --batch_size 32 \
    --num_of_classes 4 \
    --num_workers 0 \
    --lr 0.0001 \
    --skip_test

echo "Training pipeline verification completed"
echo "Time: $(date)"

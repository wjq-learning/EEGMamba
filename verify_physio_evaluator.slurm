#!/bin/bash
#SBATCH --job-name=eeg-eval-verify
#SBATCH --account=duant
#SBATCH --partition=short-gpu
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/evaluator-verify-%j.out

set -e

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

echo "Starting evaluator verification"
echo "Node: $(hostname)"
echo "Time: $(date)"

nvidia-smi

python -u verify_physio_evaluator.py

echo "Evaluator verification completed"
echo "Time: $(date)"

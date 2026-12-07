#!/bin/bash
#SBATCH --job-name=eeg-ckpt-verify
#SBATCH --account=duant
#SBATCH --partition=short-gpu
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/checkpoint-verify-%j.out

set -e

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

echo "Starting checkpoint verification"
echo "Node: $(hostname)"
echo "Time: $(date)"

nvidia-smi

python -u verify_physio_checkpoint.py "$@"

echo "Checkpoint verification completed"
echo "Time: $(date)"

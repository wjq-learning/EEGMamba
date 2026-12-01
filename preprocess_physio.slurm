#!/bin/bash
#SBATCH --job-name=eeg-preprocess
#SBATCH --account=duant
#SBATCH --partition=short-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/projects/duant_project/chotan_project/datasets/PhysioNet-MI/slurm-%j.out

set -e

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

echo "Starting EEG preprocessing"
echo "Node: $(hostname)"
echo "Time: $(date)"

python -u preprocessing/preprocessing_for_finetuning/preprocessing_physio_clipper.py

echo "Preprocessing completed"
echo "Time: $(date)"

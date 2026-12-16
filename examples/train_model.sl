#!/usr/bin/env bash
#SBATCH --account=nesi99999
#SBATCH --time=00-00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8GB
#SBATCH --gpus-per-node=l4:1

# load required environment modules
module purge
module load Python/3.14.4-foss-2026

# activate the virtual environment
source /nesi/project/nesi99999/ml102_pytorch/venv/bin/activate

# execute the script
python train_model.py

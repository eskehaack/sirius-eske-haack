#!/bin/bash
#SBATCH --job-name=ec_earth_data_preprocess
#SBATCH --account=project_465002687
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=./hpc_outputs/preprocess/%x-%j.out
#SBATCH --error=./hpc_outputs/preprocess/%x-%j.err

set -euo pipefail

cd "/scratch/project_465002687/sirius/"

SIF="/scratch/project_465002687/ec_earth/containers/dockerv7.sif"

pwd

srun --account=project_465002687 singularity exec \
    --bind /scratch/project_465002687 \
    "$SIF" \
    python ./src/data_builders/preproces.py

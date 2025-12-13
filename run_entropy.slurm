#!/bin/bash
#SBATCH --job-name=entropy_compute
#SBATCH --output=entropy_%j.log
#SBATCH --error=entropy_%j.err
#SBATCH --partition=gpu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00

# Ensure we are in the right directory
cd $SLURM_SUBMIT_DIR

echo "Starting entropy computation on $HOSTNAME"
echo "Allocated GPUs: $CUDA_VISIBLE_DEVICES"

# Run the script using uv via srun to launch one task per node
srun uv run compute_entropy.py

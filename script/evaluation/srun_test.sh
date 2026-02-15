#!/bin/bash

# ======== Slurm setting
#SBATCH -J zf_eval
#SBATCH -o zf_eval_%j.out
#SBATCH -e zf_eval_%j.err
#SBATCH -D /dss/dsshome1/07/di54rur/kim_he/ZeroFlood
#SBATCH --time=5:00:00

# ======== General resourece setting
#SBATCH --mem=50gb
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_compute_gpu
#SBATCH --cpus-per-task=4

# ======== GPU resource setting
#SBATCH --gres=gpu:1

# load required modules
module load slurm_setup  
eval "$(conda shell.bash hook)"
conda activate zeroflood
# export PYTHONNOUSERSITE=1

SOURCE_ROOT=/dss/dsshome1/07/di54rur/kim_he/ZeroFlood
OUTPUT_ROOT=/dss/dsstbyfs02/scratch/07/di54rur/zeroflood
DATASET_ROOT=/dss/dsstbyfs02/scratch/07/di54rur/zeroflood/ZeroFlood

export PYTHONPATH="$SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MASTER_PORT=$((12000 + SLURM_JOB_ID % 20000))

srun torchrun --nnodes=1 --nproc_per_node=1 --master_port $MASTER_PORT \
   entrypoint/evaluation/test.py \
   --output_root $OUTPUT_ROOT \
   --data_root $DATASET_ROOT \
   --batch_size 16 \
   --modality 'S1RTC' \
   --is_prithvi 0 \
   --is_large_model 0 \
   --tim 'S1RTC' 'DEM' 'LULC'
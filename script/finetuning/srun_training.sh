#!/bin/bash

# ======== Slurm setting
#SBATCH -J zf_ft
#SBATCH -o zf_ft_%j.out
#SBATCH -e zf_ft_%j.err
#SBATCH -D /dss/dsshome1/07/di54rur/kim_he/ZeroFlood
#SBATCH --time=1-12:00:00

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
   entrypoint/finetuning/training.py \
   --output_root $OUTPUT_ROOT \
   --data_root $DATASET_ROOT \
   --batch_size 16 \
   --max_epochs 80 \
   --modality 'S2L2A' \
   --is_prithvi 1 \
   --is_large_model 0 \
   --early_stopping 1 \
   # --tim 'DEM' 'LULC'

# Experiment Plan

# Round 1-1. Decoder: UPerNet
# --------------------------------------------------------------------
# training     modality       is_prithvi     large_model    tim
# Done         S1RTC          0              0              DEM LULC        
# Done        S2L2A          0              1              None           

# Round 1-2. EarlyStopping ON
# --------------------------------------------------------------------
# training     modality       is_prithvi     large_model    tim
# Done         S1RTC          0              0              DEM LULC        
# Done         S2L2A          0              1              None           
# Done         S2L2A          1              0              None           

# Round 1. Baseline
# TerraMind w/ S2L2A (16) channel logit explosion issue
# Therefore, constant_scale : 1 -> 0.1
# --------------------------------------------------------------------
# training     modality       is_prithvi     large_model    tim
# Done         S1RTC          0              0              None        
# Done         S2L2A          0              0              None        
# Done         S1RTC          0              1              None        
# Done         S2L2A          0              1              None        
# Done         S2L2A          1              0              None        
# Done         S2L2A          1              1              None        

# Round 2. S1RTC + TiM
# --------------------------------------------------------------------
# Done         S1RTC          0              0              S2L2A    
# Done         S1RTC          0              0              DEM        
# Done         S1RTC          0              0              LULC        
# Done         S1RTC          0              0              S2L2A DEM    
# Done         S1RTC          0              0              S2L2A LULC        
# Done         S1RTC          0              0              DEM LULC        
# Done         S1RTC          0              0              S2L2A DEM LULC    

# Done         S1RTC          0              1              S2L2A        
# Done         S1RTC          0              1              DEM        
# Done         S1RTC          0              1              LULC     
# Done         S1RTC          0              1              S2L2A DEM        
# Done         S1RTC          0              1              S2L2A LULC        
# Done         S1RTC          0              1              DEM LULC    
# Done         S1RTC          0              1              S2L2A DEM LULC   

# Round 3. S2L2A + TiM
# --------------------------------------------------------------------
# Done         S2L2A          0              0              S1RTC    
# Done         S2L2A          0              0              DEM        
# Done         S2L2A          0              0              LULC        
# Done         S2L2A          0              0              S1RTC DEM    
# Done         S2L2A          0              0              S1RTC LULC        
# Done         S2L2A          0              0              DEM LULC        
# Done         S2L2A          0              0              S1RTC DEM LULC    

# Done            S2L2A          0              1              S1RTC        
# Done            S2L2A          0              1              DEM        
# Done            S2L2A          0              1              LULC     
# Done            S2L2A          0              1              S1RTC DEM        
# Done            S2L2A          0              1              S1RTC LULC        
# Done            S2L2A          0              1              DEM LULC    
# Done            S2L2A          0              1              S1RTC DEM LULC   
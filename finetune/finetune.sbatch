#!/bin/bash
#SBATCH -J Qwen-Geo-FT
#SBATCH --output=logs/finetune_%j.out                                          
#SBATCH -t 12:00:00                       
#SBATCH --mail-type=BEGIN,END,FAIL              
#SBATCH --mail-user=nvasan7@gatech.edu 
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G                    # ← CRITICAL: 64GB CPU RAM
#SBATCH --gres=gpu:V100:1            # 1 V100 GPU

# make logs if it doesn't exist
mkdir -p logs

# Load any necessary modules
module anaconda3

source /usr/local/pace-apps/manual/packages/anaconda3/2023.03/etc/profile.d/conda.sh
conda activate DLT-FP-2
module load cuda/12.1.1

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"

# Run your training script
srun python finetune.py \
  --train_batch_size 1 \
  --eval_batch_size 2 \
  --gradient_accumulation_steps 32 \
  --lora_r 16 \
  --lora_alpha 32 \
  --num_workers 2 \
  --fp16 \
  --stage1_epochs 1 \
  --stage2_epochs 0 \
  --stage3_epochs 0
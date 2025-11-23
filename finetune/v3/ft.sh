#!/bin/bash
#SBATCH -J Qwen3-COORDGeo-FT                                        
#SBATCH -t 8:00:00                       
#SBATCH --mail-type=BEGIN,END,FAIL              
#SBATCH --mail-user=nvasan7@gatech.edu 
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G   
#SBATCH --partition=ice-gpu                 
#SBATCH --gres=gpu:H200:1       

# Load any necessary modules
module anaconda3

source /usr/local/pace-apps/manual/packages/anaconda3/2023.03/etc/profile.d/conda.sh
conda activate DLT-FP-2
module load cuda/11.8.0

# Cache directories
export HF_HOME=/storage/ice1/5/7/nvasan7/huggingface_cache
export TRANSFORMERS_CACHE=/storage/ice1/5/7/nvasan7/huggingface_cache
export HF_DATASETS_CACHE=/storage/ice1/5/7/nvasan7/huggingface_cache
export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"

# Run your training script
# torchrun --nproc_per_node=2 run.py
python run.py
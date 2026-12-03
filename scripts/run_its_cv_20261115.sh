#!/bin/bash
# SLURM job array: one fold per GPU task. Tasks 0-9 -> k=6, 10-19 -> k=8.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-19
#SBATCH --job-name=its_20261115
#SBATCH --output=its_20261115_task%a_%j.log
source /path/to/venv/bin/activate
cd /path/to/FISHNET-ITS
if [ $SLURM_ARRAY_TASK_ID -lt 10 ]; then K=6; else K=8; fi
FOLD=$((SLURM_ARRAY_TASK_ID % 10))
export BASE_PATH=$PWD/models_20261115/k$K
python scripts/train_models_its.py --input reference/its_references_mixed_20261115.txt \
  --k $K --method CNN --folds 10 --epochs 60 --batch_size 128 --fold_ids $FOLD --augment 5 --patience 10

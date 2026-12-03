#!/bin/bash
# Classify a FASTA with the 10-fold k=8 ensemble on a GPU node.
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --job-name=fishnet_its
source /path/to/venv/bin/activate
cd /path/to/FISHNET-ITS
export BASE_PATH=$PWD/models_20261115/k8/ITS_CV
python scripts/classify_unknown_its.py --input "$1" --k 8 --method CNN --fold all --min-prob 0.4 \
       --out-prefix "results/$(basename ${1%.*})_FISHNET-ITS"

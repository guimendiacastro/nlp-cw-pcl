#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --partition=a100
#SBATCH --job-name=pcl_ensemble
#SBATCH --output=pcl_ensemble_%j.out
#SBATCH --mail-type=ALL
#SBATCH --mail-user=gb1625

echo "=== Job started at $(date) ==="
echo "Node: $(hostname)"
echo "Job ID: $SLURM_JOB_ID"

. /vol/cuda/12.0.0/setup.sh
export PATH=/vol/bitbucket/gb1625/nlp_env/bin/:$PATH
source activate

nvidia-smi
echo "Python: $(which python3)"

DATA_DIR="/vol/gpudata/gb1625-imaging/nlp-courswork/data"
CODE_DIR="/vol/gpudata/gb1625-imaging/nlp-courswork/BestModel"
OUTPUT_DIR="/vol/gpudata/gb1625-imaging/nlp-courswork/ensemble_output"

export HF_HOME=/vol/gpudata/gb1625-imaging/nlp-courswork/hf_cache

cd ${CODE_DIR}

# python3 train.py \
#     --data_dir ${DATA_DIR} \
#     --output_dir ${OUTPUT_DIR} \
#     --model_name roberta-large \
#     --max_length 256 \
#     --batch_size 8 \
#     --lr 1e-5 \
#     --epochs 7 \
#     --focal_gamma 2.0 \
#     --focal_alpha 0.75 \
#     --patience 3 \
#     --ensemble

# python3 error_analysis.py \
#     --data_dir /vol/gpudata/gb1625-imaging/nlp-courswork/data \
#     --pred_file /vol/gpudata/gb1625-imaging/nlp-courswork/ensemble_output/final/dev.txt \
#     --output_dir /vol/gpudata/gb1625-imaging/nlp-courswork/error_analysis

# Ablation 1: No keyword, single seed
python3 train.py \
    --data_dir ${DATA_DIR} \
    --output_dir /vol/gpudata/gb1625-imaging/nlp-courswork/ablation_no_kw \
    --model_name roberta-large \
    --max_length 256 \
    --batch_size 8 \
    --lr 1e-5 \
    --epochs 7 \
    --focal_gamma 2.0 \
    --focal_alpha 0.75 \
    --patience 3 \
    --seed 42 \
    --no_keyword

echo "=== Job finished at $(date) ==="
#!/bin/bash
#SBATCH --partition=ml4chem
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --constraint="gpu1_model:NVIDIA_RTX_A6000|gpu1_model:NVIDIA_RTX_A5000"
#SBATCH --mem=120G
#SBATCH --job-name=TDPP_T3_ESOpt_631Gd_4GPU
#SBATCH --output=/vast/home/akhanna2/data/software/gpu4pyscf/tdpp/results/6-31Gd/logs/t3_631Gd_4gpu.%j.out
#SBATCH --error=/vast/home/akhanna2/data/software/gpu4pyscf/tdpp/results/6-31Gd/logs/t3_631Gd_4gpu.%j.err
#SBATCH --export=ALL
#SBATCH --signal=TERM@60
#SBATCH --qos=long

# DEPENDS ON TEST 1: submit only after gs_opt_6-31gs.xyz exists
set -euo pipefail

module load cuda/11.8.0
export CUPY_ACCELERATORS=cub,cutensor
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Create output directories
mkdir -p /vast/home/akhanna2/data/software/gpu4pyscf/tdpp/results/6-31Gd/logs

echo "=========================================="
echo " Job       : TDPP_T3_ESOpt_631Gd_4GPU"
echo " Job ID    : ${SLURM_JOB_ID:-local}"
echo " Node      : $(hostname)"
echo " GPUs      : 4  (CUDA_VISIBLE_DEVICES=0,1,2,3)"
echo " Basis     : 6-31g*"
echo " Started   : $(date)"
echo "=========================================="

/usr/projects/cint/anaconda3/gpu4pyscf/bin/python3 /vast/home/akhanna2/data/software/gpu4pyscf/tdpp/scripts/test3_es_opt.py --basis 6-31g* --xyz /vast/home/akhanna2/data/software/gpu4pyscf/tdpp/results/6-31Gd/gs_opt_6-31gs.xyz --output-dir /vast/home/akhanna2/data/software/gpu4pyscf/tdpp/results/6-31Gd --states 1 2 3 4 5 --maxsteps 150

echo ""
echo "=========================================="
echo " Finished  : $(date)"
echo "=========================================="

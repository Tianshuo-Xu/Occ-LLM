#!/bin/bash
# OccVAE Training Script
# 
# Usage: ./lazy_run.sh <config_file> <work_dir> [cuda_devices]
# Example: ./lazy_run.sh config/train_vqvae.py ./outputs/occvae_v1 "0,1,2,3"
#          ./lazy_run.sh config/train_vqvae_small.py ./outputs/small_model

# Default CUDA devices (can be overridden by third argument)
if [ -z "$3" ]; then
    CUDA_DEVICES="0,1,2,3"  # Modify this to your available GPUs
else
    CUDA_DEVICES="$3"
fi

export CUDA_VISIBLE_DEVICES=$CUDA_DEVICES

# Check if arguments provided
if [ -z "$1" ] || [ -z "$2" ]; then
    echo "Usage: ./lazy_run.sh <config_file> <work_dir> [cuda_devices]"
    echo ""
    echo "Arguments:"
    echo "  config_file    - Path to configuration file (e.g., config/train_vqvae.py)"
    echo "  work_dir       - Working directory for outputs and logs"
    echo "  cuda_devices   - (Optional) CUDA device IDs, default: 0,1,2,3 (e.g., '0,1')"
    echo ""
    echo "Examples:"
    echo "  ./lazy_run.sh config/train_vqvae.py ./outputs/occvae_training"
    echo "  ./lazy_run.sh config/train_vqvae_small.py ./outputs/small_model '0,1'"
    exit 1
fi

echo "Starting training with config: $1"
echo "Work directory: $2"
echo "CUDA devices: $CUDA_DEVICES"
echo ""

python train.py --py-config "$1" --work-dir "$2"
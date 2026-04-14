#!/usr/bin/env bash
# Run get_stats_production_modelstream_length.py for all 16 Galacticus trees.
# Run from the project root:  bash scripts/run_all_trees.sh

set -e

# Initialize Conda for this script's shell session
source "$(conda info --base)/etc/profile.d/conda.sh"

# Activate the environment
conda activate streamsculptor_env

for i in $(seq 1 16); do
    echo "=============================="
    echo " Tree $i / 16"
    echo "=============================="
    python scripts/get_stats_production_modelstream_length.py \
        --interp_path "data/galacticus_interp_tree${i}.npy" \
        --output_name  "rates_galacticus_tree${i}.pkl"
done

echo "All trees done. Results in stats/rates_galacticus_tree{1..16}.pkl"

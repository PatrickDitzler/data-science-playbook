#!/usr/bin/env bash
# EXAMPLE ONLY: a batch job for a cluster that uses the Slurm scheduler.
# It has not been run on a real cluster. Check the #SBATCH lines with your cluster's guide.
#
# What it does: runs one template on CPUs, reading data from and writing results to
# shared folders, with CONFIG values set from here instead of editing the notebook.
# A GPU helps only neural network and fine-tuning templates. For those, add
# "#SBATCH --gres=gpu:1" and set DSKIT_DEVICE=gpu.
#
# What to change:
#   - the #SBATCH lines: time, memory, and partition names differ per cluster
#   - PROJECT_DIR: where you cloned the repo on the cluster (run setup.sh there once)
#   - DSKIT_DATA_DIR and DSKIT_OUTPUT_DIR: shared folders your cluster gives you
#   - the notebook file and the --set values
#
# Submit it with:  sbatch cloud/cluster-job.sh
#
#SBATCH --job-name=dskit-run
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=dskit-run-%j.log

set -euo pipefail

PROJECT_DIR="$HOME/data-science-playbook"          # change this
export DSKIT_DATA_DIR="/shared/$USER/data"         # change this
export DSKIT_OUTPUT_DIR="/shared/$USER/outputs"    # change this
export DSKIT_DEVICE=cpu                            # a scikit-learn template needs no GPU

cd "$PROJECT_DIR"
uv run dskit run projects/my-project/tabular_regression.py --set TEST_SIZE=0.2
echo "Done. Results are in $DSKIT_OUTPUT_DIR and next to the notebook."

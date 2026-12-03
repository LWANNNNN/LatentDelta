#!/bin/bash
# Adapt these resource requests to your own scheduler/partition.
#SBATCH --job-name=latentdelta
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
set -euo pipefail
# Submit from the repository root with an activated installed environment:
# sbatch examples/train.slurm configs/my_run.yaml
config_path="${1:?Pass a configuration file}"
latentdelta run --config "$config_path"

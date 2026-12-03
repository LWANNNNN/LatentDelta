#!/bin/bash
# Execute the complete public CPU example after installing the package.
# Invoke from the repository root. Use a fresh destination for each run.
set -euo pipefail
demo_dir="${1:-outputs/demo}"
python examples/make_synthetic.py --output "$demo_dir"
latentdelta run --config "$demo_dir/config.yaml"
latentdelta evaluate --config "$demo_dir/config.yaml" --split val --output "$demo_dir/validation"
latentdelta evaluate --config "$demo_dir/config.yaml" --split test --output "$demo_dir/test"
latentdelta predict --config "$demo_dir/config.yaml" --query "$demo_dir/query" \
  --target target_a --output "$demo_dir/prediction"

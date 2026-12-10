#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export CUDA_VISIBLE_DEVICES="6,7"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export TZ=Asia/Shanghai

PYTHON=/home/jizy/anaconda3/envs/env/bin/python
ACCELERATE=/home/jizy/anaconda3/envs/env/bin/accelerate

for arg in "$@"; do
  if [[ "$arg" == "-h" || "$arg" == "--help" ]]; then
    exec "$PYTHON" train.py "$@"
  fi
done

# Reserve one directory before launching workers so startup errors are logged too.
# Read the selected config on every launch; keep its experiment name and root.
RUN_DIR=$("$PYTHON" - "$@" <<'PY'
import argparse
import datetime
from pathlib import Path

from omegaconf import OmegaConf

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="configs/train-unified-B.yaml")
args = parser.parse_args()
config = OmegaConf.load(args.config)
timestamp = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
run_dir = Path(config.output_dir).resolve() / f"{config.exp_name}-{config.model_type}_{timestamp}"
run_dir.mkdir(parents=True, exist_ok=False)
print(run_dir)
PY
)

{
  printf 'Output directory: %s\nTraining log: %s/train.log\n' "$RUN_DIR" "$RUN_DIR"
  "$ACCELERATE" launch \
    --multi_gpu --num_processes 2 --mixed_precision bf16 \
    train.py "$@" --run-dir "$RUN_DIR"
} 2>&1 | tee -a "$RUN_DIR/train.log"

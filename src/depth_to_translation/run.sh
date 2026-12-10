#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONPATH="${ROOT}/project/src:${PYTHONPATH:-}"
exec conda run --no-capture-output -n env python -m depth_to_translation.train \
  --config "${ROOT}/project/src/depth_to_translation/config.yaml" "$@"
# 多 GPU：
PYTHONPATH=/home/jizy/project/phys_world/project/src \
python -m depth_to_translation.train --gpus 0,1,2,3,4,5,6
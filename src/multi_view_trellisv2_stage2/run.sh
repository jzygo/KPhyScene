#!/usr/bin/env bash
set -euo pipefail

cd /home/jizy/project/phys_world/project
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

python \
  -m multi_view_trellisv2_stage2.train \
  --gpus 0,1,2,3,4,5

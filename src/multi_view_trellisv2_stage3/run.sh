#!/usr/bin/env bash
set -euo pipefail

cd /home/jizy/project/phys_world/project
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
prepare_args=()
# With no separate pool, every training rank prepares on its own GPU.
prepare_gpus="${TRELLIS_STAGE3_PREPARE_GPUS-}"
if [[ -n "$prepare_gpus" ]]; then
  prepare_args=(--prepare-gpus "$prepare_gpus")
fi
render_args=()
if [[ -n "${TRELLIS_STAGE3_RENDER_GPUS-}" ]]; then
  render_args=(--render-gpus "$TRELLIS_STAGE3_RENDER_GPUS")
fi
exec conda run --no-capture-output -n env python \
  -m multi_view_trellisv2_stage3.train \
  --config src/multi_view_trellisv2_stage3/config.yaml \
  --gpus "${TRELLIS_STAGE3_GPUS:-0,1,2,3,4,5,6,7}" \
  "${render_args[@]}" \
  "${prepare_args[@]}" \
  "$@"

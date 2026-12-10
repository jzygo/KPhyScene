#!/usr/bin/env bash
set -euo pipefail
exec "$(dirname -- "${BASH_SOURCE[0]}")/run.sh" \
  --config src/pipeline/configs/ours_3DFRONT.yaml "$@"

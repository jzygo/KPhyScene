#!/usr/bin/env bash
set -euo pipefail
PIPELINE_PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PIPELINE_PROJECT"
export PYTHONPATH="$PIPELINE_PROJECT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
exec conda run --no-capture-output -n env python -m pipeline "$@"

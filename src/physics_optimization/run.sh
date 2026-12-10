#!/usr/bin/env bash
set -euo pipefail
PHYSICS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${PHYSICS_ROOT}:$(dirname "${PHYSICS_ROOT}")${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
exec "${PHYSICS_ROOT}/.venv/bin/python" -m scene_physics "$@"

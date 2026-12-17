#!/usr/bin/env bash
# Student observation checks: no privileged terms, placement invariance, depth renders.
#   student/scripts/check.sh [--num-envs 64]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$STUDENT_ROOT"
exec env -u PYTHONPATH PYTHONPATH="$STUDENT_PYTHONPATH" MUJOCO_GL=egl \
  "$PY" -m student.scripts.check "$@"

#!/usr/bin/env bash
# Two-skill student checks: obs layouts, no privileged terms, depth, action spaces, teacher router.
#   student/scripts/check_multi.sh [--num-envs 32]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$STUDENT_ROOT"
exec env -u PYTHONPATH PYTHONPATH="$STUDENT_MULTI_PYTHONPATH" MUJOCO_GL=egl \
  "$PY" -m student.scripts.check_multi "$@"

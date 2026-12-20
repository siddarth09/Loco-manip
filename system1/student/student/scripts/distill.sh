#!/usr/bin/env bash
# Distillation of the teacher(s) into the depth student with rsl_rl's DistillationRunner.
#
#   student/scripts/train.sh --run-id <id> [--num-envs 2048] [--max-iters 3000] [--seed 42]
#       [--resume logs/rsl_rl/fridge_g1_student/<run>/model_N.pt] [--wandb] [--teacher <model.pt>]
#
# Config: student/config/student.yaml (teacher checkpoint, depth, network, DAgger schedule).
# Logs: logs/rsl_rl/fridge_g1_student/<stamp>_<run-id>/ (params/*.yaml, model_*.pt, tfevents).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
RUN=""
for ((i = 1; i <= $#; i++)); do [[ "${!i}" == --run-id ]] && { j=$((i + 1)); RUN="${!j:-}"; }; done
[[ -n "$RUN" ]] || { echo "--run-id required (log it in docs/experiment_log.md)"; exit 2; }
echo "python: $(command -v "$PY" || echo "$PY")"
cd "$STUDENT_ROOT"
exec env -u PYTHONPATH PYTHONPATH="$STUDENT_PYTHONPATH" MUJOCO_GL=egl \
  "$PY" -m student.scripts.distill "$@"

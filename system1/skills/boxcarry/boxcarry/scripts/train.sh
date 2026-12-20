#!/usr/bin/env bash
# Train a boxcarry task.
#
#   boxcarry/scripts/train.sh --run-id <id> [--task Boxcarry-G1-Teacher] [--num-envs N]
#       [--seed 42] [--max-iters 30000] [--wandb] [--video [--video-every-iters 5000]]
#       [--resume <run_dir>/model_N.pt] [--live-rewards]
#       [-- <extra mjlab train args>]
#
# --resume: warm start (weights, optimizer, iteration counter) from a checkpoint under
# logs/rsl_rl/boxcarry_g1_teacher/. rsl_rl continues the counter: --max-iters K runs
# iterations N .. N+K-1 (last checkpoint model_<N+K-1>.pt).
#
# --video: 400-frame clip every --video-every-iters PPO iterations (default 5000), starting at
# the first env step of this process. mjlab's --video-interval counts env steps of
# VideoRecorder.step_count (starts at 0 per process, not restored on resume), so interval =
# iters * num_steps_per_env, read from the task's agent cfg.
#
# --live-rewards: reward weights editable while training in logs/live_rewards/<run-id>.yaml
# (tasks/live_rewards.py; changes logged to <file>.log, rejected edits to <file>.error).
#
# num_envs default: boxcarry/tasks/config/boxcarry.yaml (set from docs/vram_benchmark.md).
# Logs: logs/rsl_rl/boxcarry_g1_teacher/<stamp>_<run-id>/ (params/*.yaml, model_*.pt, tfevents).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
SRC="$PLUTO_PARENT"

TASK=Boxcarry-G1-Teacher; ENVS=""; SEED=42; RUN=""; ITERS=""; LOGGER=tensorboard; VIDEO=(); RESUME=""; VIDEO_ON=0; VIDEO_ITERS=5000; VIDEO_ITERS_SET=0; LIVE=0
EXP_DIR="$REPO/logs/rsl_rl/boxcarry_g1_teacher"
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --task) TASK=$2; shift 2;;
    --num-envs) ENVS=$2; shift 2;;
    --seed) SEED=$2; shift 2;;
    --run-id) RUN=$2; shift 2;;
    --max-iters) ITERS=$2; shift 2;;
    --wandb) LOGGER=wandb; shift;;
    --video) VIDEO_ON=1; shift;;
    --video-every-iters) VIDEO_ITERS=$2; VIDEO_ITERS_SET=1; shift 2;;
    --resume) RESUME=$2; shift 2;;
    --live-rewards) LIVE=1; shift;;
    --) shift; EXTRA=("$@"); break;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
[[ -n "$RUN" ]] || { echo "--run-id required (log it in docs/experiment_log.md)"; exit 2; }
[[ -f "$REPO/boxcarry/data/split.yaml" && -d "$REPO/boxcarry/data/motions" ]] || {
  echo "motions missing: run python -m boxcarry.data.build_dataset"; exit 1; }

ARGS=("$TASK" --agent.seed "$SEED" --agent.run-name "$RUN" --agent.logger "$LOGGER"
      --log-root "$REPO/logs/rsl_rl")
[[ -n "$ENVS" ]] && ARGS+=(--env.scene.num-envs "$ENVS")
[[ -n "$ITERS" ]] && ARGS+=(--agent.max-iterations "$ITERS")
[[ "$VIDEO_ITERS" =~ ^[1-9][0-9]*$ ]] || { echo "--video-every-iters must be a positive integer"; exit 2; }
[[ "$VIDEO_ON" == 1 || "$VIDEO_ITERS_SET" == 0 ]] || echo "warning: --video-every-iters ignored without --video"
if [[ "$VIDEO_ON" == 1 ]]; then
  for a in "${EXTRA[@]}"; do [[ "$a" == --agent.num-steps-per-env* ]] && {
    echo "--video with --agent.num-steps-per-env override is not supported"; exit 2; }; done
  NSTEPS=$(cd "$REPO" && env -u PYTHONPATH PYTHONPATH="$REPO:$SRC" "$PY" -c \
    "import boxcarry.tasks; from mjlab.tasks.registry import load_rl_cfg; print('NSTEPS', load_rl_cfg('$TASK').num_steps_per_env)" \
    2>/dev/null | awk '$1=="NSTEPS"{print $2}')
  [[ "$NSTEPS" =~ ^[0-9]+$ ]] || { echo "could not read num_steps_per_env for $TASK"; exit 1; }
  VIDEO=(--video True --video-interval $((VIDEO_ITERS * NSTEPS)) --video-length 400)
  echo "video every $VIDEO_ITERS iterations = $((VIDEO_ITERS * NSTEPS)) env steps (num_steps_per_env $NSTEPS)"
fi
if [[ -n "$RESUME" ]]; then
  CK="$(realpath "$RESUME")"
  [[ -f "$CK" && "$(dirname "$(dirname "$CK")")" == "$(realpath "$EXP_DIR")" ]] || {
    echo "--resume must be an existing $EXP_DIR/<run>/model_N.pt"; exit 2; }
  esc() { printf '%s' "$1" | sed 's/[.[\*^$()+?{}|]/\\&/g'; }
  ARGS+=(--agent.resume True --agent.load-run "^$(esc "$(basename "$(dirname "$CK")")")\$"
         --agent.load-checkpoint "^$(esc "$(basename "$CK")")\$")
fi

echo "task $TASK | run $RUN | seed $SEED | envs ${ENVS:-yaml default} | iters ${ITERS:-cfg default} | logger $LOGGER | resume ${RESUME:-none}"
LIVE_ENV=()
if [[ "$LIVE" == 1 ]]; then
  LIVE_ENV=(S2_LIVE_REWARDS="$REPO/logs/live_rewards/$RUN.yaml")
  echo "live rewards: $REPO/logs/live_rewards/$RUN.yaml"
fi
cd "$REPO"
exec env -u PYTHONPATH "${LIVE_ENV[@]}" PYTHONPATH="$REPO:$SRC" MUJOCO_GL=egl \
  "$PY" -m boxcarry.scripts.train "${ARGS[@]}" "${VIDEO[@]}" "${EXTRA[@]}"

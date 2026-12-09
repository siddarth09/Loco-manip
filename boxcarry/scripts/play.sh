#!/usr/bin/env bash
# Play a boxcarry checkpoint. Args: see boxcarry/scripts/play.py.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
GL=(); [[ " $* " == *" --video "* ]] && GL=(MUJOCO_GL=egl)
exec env -u PYTHONPATH PYTHONPATH="$REPO:$(dirname "$REPO")" "${GL[@]}" \
  /home/sid/bheema_rl_env/bin/python -m boxcarry.scripts.play "$@"

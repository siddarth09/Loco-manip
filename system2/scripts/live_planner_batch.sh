#!/usr/bin/env bash
# scripts/live_planner_batch.sh <out_dir>: headless live.py runs (VLM + local LLM planner) over fixed task phrasings and spawns.
set -uo pipefail
SYS2="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${1:?usage: live_planner_batch.sh <out_dir>}"
mkdir -p "$out"
tasks=(
  "open the fridge, then bring the box next to it"
  "Please open the refrigerator door."
  "bring the box over to the fridge"
  "carry the box next to the fridge, and also open the fridge"
  "put the box inside the fridge"
)
spawns=("1.2 -3.9 0.0" "0.9 -2.0 2.5" "2.6 -4.6 1.4" "1.5 -1.6 -1.6" "2.2 -3.4 3.0")
for i in "${!tasks[@]}"; do
  # shellcheck disable=SC2086
  "$SYS2/scripts/live.sh" --task "${tasks[$i]}" --viewer none --spawn ${spawns[$i]} \
    --video "$out/run_$i/live.mp4" --out "$out/run_$i" 2>&1 | grep '^\[' | tee "$out/run_$i.log"
done

#!/usr/bin/env bash
# evals/sweep.sh <boxcarry|fridge|fridge_student> <ckpt> [extra evals/run.py args, e.g. --num-envs 500 --start-dist train]
# nominal, noise sweep, delay sweep, freeze, zero, held-out physics; then report.py.
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
skill="${1:?usage: evals/sweep.sh <boxcarry|fridge|fridge_student> <ckpt> [args]}"; ckpt="${2:?ckpt}"; shift 2
case "$skill" in
  boxcarry) PHYS=("mass:0.75,1.25" "mass:5.5,6.5") ;;          # outside the training mass ranges (at most 1.3-5.3 kg)
  fridge)   PHYS=("seal:1.4,1.6" "damping:2.5,3.5" "seal:1.4,1.6+damping:2.5,3.5") ;;  # outside training: seal 0.6-1.35, damping 0.5-2.4
  fridge_student) PHYS=("seal:1.4,1.6" "damping:2.5,3.5" "seal:1.4,1.6+damping:2.5,3.5") ;;
  *) echo "unknown skill $skill"; exit 1 ;;
esac
CONDS=(nominal noise:0.01 noise:0.02 noise:0.05 noise:0.10 delay:20 delay:60 delay:100 delay:200 freeze zero "${PHYS[@]}")
[[ "$skill" == fridge_student ]] && CONDS=(nominal freeze zero "${PHYS[@]}")   # freeze/zero = depth ablation
for c in "${CONDS[@]}"; do
  echo "=== $skill $c"
  "$D/run.sh" "$skill" --ckpt "$ckpt" --condition "$c" "$@" || echo "FAILED: $c (exists? use --force)"
done
"${PYTHON:-python}" "$D/report.py" "$skill"

#!/usr/bin/env bash
# Fetch pinned mjlab and PLUTO into external/ and install mjlab into the active env (no deps).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
MJLAB_REV=5a433e83fb27dc2b44b21863b47d3dae6e4dc211
PLUTO_BRANCH=v3
mkdir -p external
if [[ ! -d external/mjlab ]]; then
  git clone https://github.com/mujocolab/mjlab.git external/mjlab
  git -C external/mjlab checkout -q "$MJLAB_REV"
fi
python -c "import mjlab" 2>/dev/null || python -m pip install -q --no-deps -e external/mjlab
[[ -d external/pluto ]] || git clone -q --branch "$PLUTO_BRANCH" https://github.com/siddarth09/pluto.git external/pluto

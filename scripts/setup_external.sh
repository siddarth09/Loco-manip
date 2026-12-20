#!/usr/bin/env bash
# Fetch pinned mjlab and PLUTO into external/ and install mjlab into the active env (no deps).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MJLAB_REV=5a433e83fb27dc2b44b21863b47d3dae6e4dc211
PLUTO_REV=9f3a246d04fde365e305f5a677d016059e8bf5fe
mkdir -p external
if [[ ! -d external/mjlab ]]; then
  git clone -q https://github.com/mujocolab/mjlab.git external/mjlab
  git -C external/mjlab checkout -q "$MJLAB_REV"
fi
python -c "import mjlab" 2>/dev/null || python -m pip install -q --no-deps -e external/mjlab
if [[ ! -d external/pluto ]]; then
  git clone -q --branch v3 https://github.com/siddarth09/pluto.git external/pluto
  git -C external/pluto checkout -q "$PLUTO_REV"
fi

"""GPU smoke test: one real episode per teacher through the runtime.

    scripts/run.sh tests/gpu_smoke.py [--seed 0]

Checks wiring, not skill quality: each call must return a result with a
valid category (success or a failure phase), and exit code 0 means no call
raised. Prints env construction and episode times.
"""

from __future__ import annotations

import argparse
import sys

from s2sys import contract
from s2sys.runlog import RunLog
from s2sys.runtime import Runtime
from s2sys.skills import teacher_registry
from s2sys.world import WorldState

SCENE = "examples/kitchen_basic/scene.json"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    registry = teacher_registry()
    calls = [("open_fridge_door", {"fridge_id": "fridge_0"}),
             ("carry_box", {"box_id": "box_0",
                            "destination_id": "counter_0"})]
    bad = 0
    for name, params in calls:
        runtime = Runtime(registry, WorldState.load(SCENE), RunLog(None),
                          base_seed=args.seed)
        result = runtime.call(name, params)
        skill = registry.get(name)
        valid = result.success or (
            result.failure_category in skill.failure_categories
            + (contract.TIMEOUT,))
        bad += not valid
        print(f"{name}: success={result.success} "
              f"category={result.failure_category or '-'} "
              f"construct_s={result.construct_s or 0.0:.1f} "
              f"episode_s={result.duration_s:.1f} steps={result.sim_steps} "
              f"clip={result.metrics.get('clip')} valid={valid}\n"
              f"  {result.reason}")
    registry.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

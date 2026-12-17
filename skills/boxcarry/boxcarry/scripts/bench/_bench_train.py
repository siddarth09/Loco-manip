"""mjlab train with Pluto-Mimic-* and Boxcarry-* registered; logs peak memory.

Used by vram_benchmark.py. The env var BOXCARRY_TORCH_PEAK_OUT names the JSON
file for torch.cuda.max_memory_{allocated,reserved}, written at exit.
"""

import atexit
import json
import os

from mjlab.scripts.train import main
import pluto.mimic  # noqa: F401  Registers Pluto-Mimic-*.
import torch

import boxcarry.tasks  # noqa: F401  Registers Boxcarry-*.


def _dump() -> None:
    out = os.environ.get("BOXCARRY_TORCH_PEAK_OUT")
    if not out or not torch.cuda.is_available():
        return
    with open(out, "w") as f:
        json.dump(
            dict(
                max_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                max_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            ),
            f,
        )


atexit.register(_dump)

if __name__ == "__main__":
    main()

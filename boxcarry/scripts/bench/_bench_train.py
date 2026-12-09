"""mjlab train (Pluto-Mimic-* and Boxcarry-* registered) + torch peak-memory dump at exit.

Used by vram_benchmark.py.

Env var BOXCARRY_TORCH_PEAK_OUT: json path for torch.cuda.max_memory_{allocated,reserved}.
"""

import atexit
import json
import os

import torch

import pluto.mimic  # noqa: F401  registers Pluto-Mimic-*
import boxcarry.tasks  # noqa: F401  registers Boxcarry-*
from mjlab.scripts.train import main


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

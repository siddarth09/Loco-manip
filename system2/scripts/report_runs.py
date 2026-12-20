"""Markdown table of task runs, generated from runs/*/summary.json.

    python scripts/report_runs.py [runs_dir]
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

SYSTEM2 = Path(__file__).resolve().parents[1]


def _call_text(call: dict) -> str:
    status = "ok" if call["success"] else call["failure_category"]
    return f"{call['skill']}:{status} ({call['duration_s']:.1f} s)"


def main() -> None:
    """Prints the markdown table for the runs directory."""
    runs = Path(sys.argv[1]) if len(sys.argv) > 1 else SYSTEM2 / "runs"
    print("| run | task | planner | seed | scene | calls | task success | "
          "attribution | env build s | wall s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for path in sorted(runs.glob("*/summary.json")):
        s = json.loads(path.read_text())
        build = ", ".join(f"{k} {v:.1f}"
                          for k, v in s["env_construct_s"].items())
        calls = "; ".join(_call_text(c) for c in s["calls"]) or "none"
        print(f"| {path.parent.name} | {s['task']} | {s['planner']} | "
              f"{s['seed']} | {s['scene']['source'][:20]} | {calls} | "
              f"{s['task_success']} | {s['failure_attribution'] or '-'} | "
              f"{build or '-'} | {s['wall_s']:.1f} |")
    print("\nAll results are in simulation; each skill call is its own "
          "episode and world state is carried symbolically (see README).")


if __name__ == "__main__":
    main()

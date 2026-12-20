"""Checks a run's TensorBoard scalars: required tags present, none NaN/Inf.

Prints every scalar tag. Exits 1 on failure.

    python -m boxcarry.scripts.checks.check_tb_tags <run_dir>

Required: Episode_Reward/<term> for every reward term in the run's
params/env.yaml, plus REQUIRED_METRICS.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
import sys

from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator,
)

REQUIRED_METRICS = (
    "Episode_Metrics/nonhand_links_in_contact",
    "Episode_Metrics/nonhand_links_x_lifted",
    "Episode_Metrics/multi_link_x_lifted",
    "Episode_Metrics/box_lifted",
    "Episode_Metrics/success",
    "Episode_Metrics/box_off_floor",
    "Episode_Metrics/squeeze_gate",
    "Episode_Metrics/box_height_progress",
)


def reward_terms(run: Path) -> list[str]:
    """Top-level keys of the `rewards:` block in params/env.yaml.

    Parsed as text because the file contains python-object YAML tags.
    """
    lines = (run / "params" / "env.yaml").read_text().splitlines()
    i = lines.index("rewards:")
    out = []
    for ln in lines[i + 1:]:
        if ln and not ln.startswith(" "):
            break
        m = re.match(r"^  ([A-Za-z0-9_]+):\s*$", ln)
        if m:
            out.append(m.group(1))
    return out


def main() -> int:
    """Returns the process exit code."""
    run = Path(sys.argv[1])
    files = sorted(run.glob("events.out.tfevents.*"))
    assert files, f"no event files in {run}"
    tags: dict[str, list[float]] = {}
    for f in files:
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for t in ea.Tags()["scalars"]:
            tags.setdefault(t, []).extend(e.value for e in ea.Scalars(t))
    print(f"{len(tags)} scalar tags in {len(files)} event file(s):")
    for t in sorted(tags):
        v = tags[t]
        print(f"  {t:55s} n={len(v):4d} last={v[-1]: .4g}")
    ok = True
    terms = reward_terms(run)
    print(f"reward terms in params/env.yaml: {len(terms)}")
    for t in [f"Episode_Reward/{k}" for k in terms] + list(REQUIRED_METRICS):
        if t not in tags:
            print(f"MISSING {t}")
            ok = False
    bad = [t for t, v in tags.items() if any(not math.isfinite(x) for x in v)]
    for t in bad:
        print(f"NON-FINITE {t}")
    ok &= not bad
    print("TB CHECK PASSED" if ok else "TB CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

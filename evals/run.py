"""One eval condition: N envs, one episode each. Run via evals/run.sh (sets PYTHONPATH).

  evals/run.sh boxcarry --ckpt <model.pt> --condition noise:0.02 [--num-envs 500] [--tag T]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from evals import adapters
from evals.core import conditions
from evals.core.runner import RESULTS, ckpt_id, run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", required=True, choices=adapters.SKILLS)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--condition", default="nominal")
    ap.add_argument("--num-envs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--task")
    ap.add_argument("--tag", help="results/<skill>/<tag>; default <ckpt id>__<condition>[__<start dist>]")
    ap.add_argument("--start-dist", choices=("nominal", "train"), default="nominal",
                    help="train: the skill's training pre-contact start noise (see README)")
    ap.add_argument("--actuator-delay", choices=("zero", "play"), default="zero",
                    help="boxcarry only: play keeps the play cfg's random 0-4 physics-step actuator delay")
    ap.add_argument("--check-obs", type=int, default=0, metavar="STEPS",
                    help="log obs-vs-clean diffs for the first STEPS steps to obs_check.csv")
    ap.add_argument("--out-root", type=Path, default=RESULTS)
    ap.add_argument("--force", action="store_true", help="overwrite an existing result dir")
    a = ap.parse_args()

    if not a.ckpt.is_absolute():
        a.ckpt = Path(os.environ.get("EVALS_CWD", ".")) / a.ckpt
    ad = adapters.load(a.skill)
    cond = conditions.parse(a.condition, ad.PHYSICS_KEYS)
    opts = {"start_dist": a.start_dist}
    if a.skill == "boxcarry":
        opts["actuator_delay"] = a.actuator_delay
    elif a.actuator_delay != "zero":
        ap.error("--actuator-delay applies to boxcarry only (fridge eval cfg fixes delay at 0)")
    tag = a.tag or "__".join([ckpt_id(a.ckpt), cond.tag]
                             + ([f"start-{a.start_dist}"] if a.start_dist != "nominal" else [])
                             + ([f"actdelay-{a.actuator_delay}"] if a.actuator_delay != "zero" else []))
    out = a.out_root / a.skill / tag
    if out.exists():
        if not a.force:
            raise SystemExit(f"{out} exists (use --force)")
        shutil.rmtree(out)
    s = run(ad, a.ckpt.resolve(), cond, a.num_envs, a.seed, a.task or ad.DEFAULT_TASK, out, opts,
            check_obs_steps=a.check_obs)
    print(json.dumps({k: s[k] for k in ("condition", "success", "fail_phase", "checks")}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

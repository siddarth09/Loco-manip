"""Runs one eval condition: N envs, one episode each.

Run via evals/run.sh, which sets PYTHONPATH:

  evals/run.sh boxcarry --ckpt <model.pt> --condition noise:0.02
      [--num-envs 500] [--tag T]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

from evals import adapters
from evals.core import conditions
from evals.core.runner import RESULTS, ckpt_id, run


def _parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skill", required=True, choices=adapters.SKILLS)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--condition", default="nominal")
    parser.add_argument("--num-envs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--task")
    parser.add_argument(
        "--tag",
        help="results/<skill>/<tag>; default "
             "<ckpt id>__<condition>[__<start dist>]")
    parser.add_argument(
        "--start-dist", choices=("nominal", "train"), default="nominal",
        help="train: the skill's training pre-contact start noise "
             "(see README)")
    parser.add_argument(
        "--actuator-delay", choices=("zero", "play"), default="zero",
        help="boxcarry only: play keeps the play cfg's random 0-4 "
             "physics-step actuator delay")
    parser.add_argument(
        "--check-obs", type=int, default=0, metavar="STEPS",
        help="log obs-vs-clean diffs for the first STEPS steps to "
             "obs_check.csv")
    parser.add_argument("--out-root", type=Path, default=RESULTS)
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing result dir")
    return parser, parser.parse_args()


def main() -> None:
    """Runs one eval condition and writes summary.json and episodes.csv."""
    parser, args = _parse_args()
    if not args.ckpt.is_absolute():
        args.ckpt = Path(os.environ.get("EVALS_CWD", ".")) / args.ckpt
    adapter = adapters.load(args.skill)
    cond = conditions.parse(args.condition, adapter.PHYSICS_KEYS)
    opts = {"start_dist": args.start_dist}
    if args.skill.endswith("boxcarry"):
        opts["actuator_delay"] = args.actuator_delay
    elif args.actuator_delay != "zero":
        parser.error("--actuator-delay applies to boxcarry only "
                     "(fridge eval cfg fixes delay at 0)")
    tag_parts = [ckpt_id(args.ckpt), cond.tag]
    if args.start_dist != "nominal":
        tag_parts.append(f"start-{args.start_dist}")
    if args.actuator_delay != "zero":
        tag_parts.append(f"actdelay-{args.actuator_delay}")
    tag = args.tag or "__".join(tag_parts)
    out = args.out_root / args.skill / tag
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists (use --force)")
        shutil.rmtree(out)
    summary = run(adapter, args.ckpt.resolve(), cond, args.num_envs,
                  args.seed, args.task or adapter.DEFAULT_TASK, out, opts,
                  check_obs_steps=args.check_obs)
    keys = ("condition", "success", "fail_phase", "checks")
    print(json.dumps({k: summary[k] for k in keys}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

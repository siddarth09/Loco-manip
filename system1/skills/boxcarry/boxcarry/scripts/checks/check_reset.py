"""Reset distribution check (no policy, one zero-action step).

Prints the fraction of resets with an away offset, applied offset stats,
clearance scaling, robot-box contact after the first step split by away and
no-away, the anchoring residual |box - ref_box| right after reset (about one
frame of reference box motion), per-clip pre-grasp start windows, the coupled
reset fraction (0 with pre-grasp starts) and the summed robot-box contact force
after the first step.

    python -m boxcarry.scripts.checks.check_reset [--num-envs 2048]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import torch

import boxcarry.tasks  # noqa: F401  Registers the tasks.
from boxcarry.tasks.env_cfg import BOX_CONTACT_SENSOR


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--task", default="Boxcarry-G1-Teacher")
    args = ap.parse_args()
    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    # Drop interval events (pushes).
    cfg.events = {
        k: v for k, v in cfg.events.items() if v.mode != "interval"}
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    command = env.command_manager.get_term("motion")
    names = [Path(f).stem for f in command.cfg.motion_files]
    lo, hi = command.start_lo.tolist(), command.start_hi.tolist()
    print(f"pre-grasp windows: {len(command.valid_clips)}/{command.num_clips} "
          "clips have one")
    clips = zip(names, lo, hi, command.clip_len.tolist(), strict=True)
    for name, first, last, n_frames in clips:
        if "__" in name:
            continue
        if first >= 0:
            print(f"  {name}: frames [{first}, {last}] of {n_frames}")
        else:
            print(f"  {name}: NONE (not sampled)")
    metrics = command.metrics
    coupled = metrics["reset_coupled"].clone()
    away = metrics["box_offset_away_m"].clone()
    applied = metrics["box_offset_applied_m"].clone()
    scale = metrics["box_offset_scale"].clone()
    t0 = command.time_steps.clone()
    anchor_res = torch.norm(
        command.box.data.root_link_pos_w - command.box_ref_pos_w, dim=-1)
    env.step(torch.zeros(args.num_envs, 29, device=env.device))
    force = torch.norm(env.scene[BOX_CONTACT_SENSOR].data.force, dim=-1)
    touch = force.amax(-1) > 1.0
    force_sum = force.sum(-1)
    has_away = away > 0
    n = args.num_envs
    print(f"envs {n}; start frame 0: {(t0 <= 1).float().mean():.3f}")
    print(f"away offset applied: {has_away.float().mean():.3f} of resets; "
          f"away m mean {away[has_away].mean():.3f} max {away.max():.3f}")
    print(f"total applied xy offset m: mean {applied.mean():.4f} "
          f"p90 {applied.quantile(0.9):.4f}")
    print(f"clearance scale of (dx,dy,dyaw): mean {scale.mean():.3f}, "
          f"frac==1 {(scale >= 0.999).float().mean():.3f}")
    print(f"robot-box contact >1N after step 1: "
          f"away {touch[has_away].float().mean():.3f} "
          f"(n={int(has_away.sum())}), "
          f"no-away {touch[~has_away].float().mean():.3f} "
          f"(n={int((~has_away).sum())})")
    print(f"coupled resets: {coupled.mean():.4f} ({int(coupled.sum())}/{n})")
    print(f"sum robot-box force after step 1 N: "
          f"median {force_sum.median():.2f} "
          f"p90 {force_sum.quantile(0.9):.2f} "
          f"p99 {force_sum.quantile(0.99):.2f} max {force_sum.max():.2f}; "
          f"frac > 1 N {(force_sum > 1).float().mean():.4f}")
    print(f"|box - ref_box| right after reset: "
          f"median {anchor_res.median():.4f} max {anchor_res.max():.4f} m")
    env.close()


if __name__ == "__main__":
    main()

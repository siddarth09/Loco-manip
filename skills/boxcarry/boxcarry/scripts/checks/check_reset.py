"""Reset distribution check for Boxcarry-G1-Teacher (no policy, one zero-action step).

Prints: fraction of resets with an away offset, applied offset stats, clearance scaling,
robot-box contact after the first step split by away/no-away, and the anchoring residual
|box - ref_box| right after reset (should be ~ one frame of reference box motion),
per-clip pre-grasp start windows, coupled-reset fraction (should be 0 with pre-grasp
starts) and the summed robot-box contact force after the first step.

    python -m boxcarry.scripts.checks.check_reset [--num-envs 2048]
"""

from __future__ import annotations

import argparse

import torch

import boxcarry.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

from boxcarry.tasks.env_cfg import BOX_CONTACT_SENSOR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--task", default="Boxcarry-G1-Teacher")
    args = ap.parse_args()
    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.events = {k: v for k, v in cfg.events.items() if v.mode != "interval"}  # no pushes
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env.reset()
    c = env.command_manager.get_term("motion")
    from pathlib import Path
    names = [Path(f).stem for f in c.cfg.motion_files]
    lo, hi = c.start_lo.tolist(), c.start_hi.tolist()
    print(f"pre-grasp windows: {len(c.valid_clips)}/{c.num_clips} clips have one")
    for n, a_, b_, T in zip(names, lo, hi, c.clip_len.tolist(), strict=True):
        if "__" not in n:
            print(f"  {n}: frames [{a_}, {b_}] of {T}" if a_ >= 0 else f"  {n}: NONE (not sampled)")
    coupled = c.metrics["reset_coupled"].clone()
    away = c.metrics["box_offset_away_m"].clone()
    applied = c.metrics["box_offset_applied_m"].clone()
    scale = c.metrics["box_offset_scale"].clone()
    t0 = c.time_steps.clone()
    anchor_res = torch.norm(c.box.data.root_link_pos_w - c.box_ref_pos_w, dim=-1)
    env.step(torch.zeros(args.num_envs, 29, device=env.device))
    s = env.scene[BOX_CONTACT_SENSOR]
    f = torch.norm(s.data.force, dim=-1).amax(-1)
    fsum = torch.norm(s.data.force, dim=-1).sum(-1)
    touch = f > 1.0
    a = away > 0
    print(f"envs {args.num_envs}; start frame 0: {(t0 <= 1).float().mean():.3f}")
    print(f"away offset applied: {a.float().mean():.3f} of resets; away m mean {away[a].mean():.3f} "
          f"max {away.max():.3f}")
    print(f"total applied xy offset m: mean {applied.mean():.4f} p90 {applied.quantile(0.9):.4f}")
    print(f"clearance scale of (dx,dy,dyaw): mean {scale.mean():.3f}, frac==1 {(scale >= 0.999).float().mean():.3f}")
    print(f"robot-box contact >1N after step 1: away {touch[a].float().mean():.3f} "
          f"(n={int(a.sum())}), no-away {touch[~a].float().mean():.3f} (n={int((~a).sum())})")
    print(f"coupled resets: {coupled.mean():.4f} ({int(coupled.sum())}/{args.num_envs})")
    print(f"sum robot-box force after step 1 N: median {fsum.median():.2f} p90 {fsum.quantile(0.9):.2f} "
          f"p99 {fsum.quantile(0.99):.2f} max {fsum.max():.2f}; frac > 1 N {(fsum > 1).float().mean():.4f}")
    print(f"|box - ref_box| right after reset: median {anchor_res.median():.4f} max {anchor_res.max():.4f} m")
    env.close()


if __name__ == "__main__":
    main()

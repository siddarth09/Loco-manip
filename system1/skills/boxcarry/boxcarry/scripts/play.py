"""Plays a boxcarry checkpoint in an interactive viewer or to a headless mp4.

  boxcarry/scripts/play.sh <model_N.pt> [--task Boxcarry-G1-Teacher-Eval]
      [--num-envs 1] [--video [--steps 1000] [--out DIR]]
      [--viewer native|viser]

Play cfg: no DR, no reset noise, no carry starts (every episode starts before
the grasp). The default task uses the held-out eval clips (sub7). Videos go to
<ckpt dir>/videos/play_<ckpt stem>_<task> unless --out is given.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import torch

import boxcarry.tasks  # noqa: F401  Registers the tasks.


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--task", default="Boxcarry-G1-Teacher-Eval")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--viewer", choices=("native", "viser"), default="native")
    a = ap.parse_args()

    dev = "cuda:0"
    env_cfg = load_env_cfg(a.task, play=True)
    agent = load_rl_cfg(a.task)
    env_cfg.scene.num_envs = a.num_envs
    render_mode = "rgb_array" if a.video else None
    env = ManagerBasedRlEnv(cfg=env_cfg, device=dev, render_mode=render_mode)
    if a.video:
        from mjlab.utils.wrappers import VideoRecorder

        out = a.out or a.ckpt.parent / "videos" / f"play_{a.ckpt.stem}_{a.task}"
        env = VideoRecorder(
            env, video_folder=out, step_trigger=lambda step: step == 0,
            video_length=a.steps, disable_logger=True)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device=dev)
    runner.load(str(a.ckpt), load_cfg={"actor": True}, strict=True,
                map_location=dev)
    policy = runner.get_inference_policy(device=dev)

    if a.video:
        obs = wrapped.get_observations()
        with torch.inference_mode():
            for _ in range(a.steps + 1):
                obs, *_ = wrapped.step(policy(obs))
        wrapped.close()
        print(f"wrote {out}")
        return
    if a.viewer == "native":
        from mjlab.viewer import NativeMujocoViewer

        NativeMujocoViewer(wrapped, policy).run()
    else:
        from mjlab.viewer import ViserPlayViewer

        ViserPlayViewer(wrapped, policy).run()


if __name__ == "__main__":
    main()

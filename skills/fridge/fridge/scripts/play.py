"""Play a fridge checkpoint: interactive viewer or headless mp4.

  fridge/scripts/play.sh <model_N.pt> [--task Fridge-G1-Teacher-Eval] [--num-envs 1]
      [--video [--steps 1000] [--out DIR]] [--viewer native|viser]

Play cfg: nominal physics, no reset noise, no mid-task starts (every episode starts before contact).
Default task = held-out eval clips (split.yaml eval). Video default out: <ckpt dir>/videos/play_<ckpt stem>_<task>.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

import fridge.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--task", default="Fridge-G1-Teacher-Eval")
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
    env = ManagerBasedRlEnv(cfg=env_cfg, device=dev, render_mode="rgb_array" if a.video else None)
    if a.video:
        from mjlab.utils.wrappers import VideoRecorder

        out = a.out or a.ckpt.parent / "videos" / f"play_{a.ckpt.stem}_{a.task}"
        env = VideoRecorder(env, video_folder=out, step_trigger=lambda s: s == 0,
                            video_length=a.steps, disable_logger=True)
    w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(w, asdict(agent), device=dev)
    runner.load(str(a.ckpt), load_cfg={"actor": True}, strict=True, map_location=dev)
    policy = runner.get_inference_policy(device=dev)

    if a.video:
        obs = w.get_observations()
        with torch.inference_mode():
            for _ in range(a.steps + 1):
                obs, *_ = w.step(policy(obs))
        w.close()
        print(f"wrote {out}")
        return
    if a.viewer == "native":
        from mjlab.viewer import NativeMujocoViewer

        NativeMujocoViewer(w, policy).run()
    else:
        from mjlab.viewer import ViserPlayViewer

        ViserPlayViewer(w, policy).run()


if __name__ == "__main__":
    main()

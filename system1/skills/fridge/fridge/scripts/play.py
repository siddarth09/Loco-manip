"""Play a fridge checkpoint: interactive viewer or headless mp4.

    fridge/scripts/play.sh <model_N.pt> [--task Fridge-G1-Teacher-Eval]
        [--num-envs 1] [--video [--steps 1000] [--out DIR]]
        [--viewer native|viser] [--depth-cam]

--depth-cam: head depth camera at the D435 mount. The viser viewer streams it
live; with --video it also writes head_depth.mp4 (0-3 m, near = bright) and
head_depth_first.png next to the main video.

Play cfg: nominal physics, no reset noise, no mid-task starts (every episode
starts before contact). Default task = held-out eval clips (split.yaml eval).
Default video dir: <ckpt dir>/videos/play_<ckpt stem>_<task>.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import fridge.tasks  # noqa: F401  Registers the tasks.
from fridge.tasks.cfg.camera import HEAD_DEPTH, add_head_depth_camera


def main() -> None:
    """Parses args, loads the checkpoint and runs the viewer or recorder."""
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--task", default="Fridge-G1-Teacher-Eval")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--viewer", choices=("native", "viser"), default="native")
    ap.add_argument("--depth-cam", action="store_true")
    ap.add_argument("--depth-max-m", type=float, default=3.0)
    args = ap.parse_args()

    dev = "cuda:0"
    env_cfg = load_env_cfg(args.task, play=True)
    agent = load_rl_cfg(args.task)
    env_cfg.scene.num_envs = args.num_envs
    if args.depth_cam:
        add_head_depth_camera(env_cfg, rgb=args.video)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=dev,
                            render_mode="rgb_array" if args.video else None)
    if args.video:
        from mjlab.utils.wrappers import VideoRecorder

        out = args.out or (args.ckpt.parent / "videos"
                           / f"play_{args.ckpt.stem}_{args.task}")
        env = VideoRecorder(env, video_folder=out,
                            step_trigger=lambda step: step == 0,
                            video_length=args.steps, disable_logger=True)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(vec_env, asdict(agent), device=dev)
    runner.load(str(args.ckpt), load_cfg={"actor": True}, strict=True,
                map_location=dev)
    policy = runner.get_inference_policy(device=dev)

    if args.video:
        frames = []
        obs = vec_env.get_observations()
        with torch.inference_mode():
            for _ in range(args.steps + 1):
                obs, *_ = vec_env.step(policy(obs))
                if args.depth_cam:
                    frames.append(
                        _depth_frame(env.unwrapped, args.depth_max_m))
        vec_env.close()
        if frames:
            _write_depth(out, frames, round(1.0 / env.unwrapped.step_dt))
        print(f"wrote {out}")
        return
    if args.viewer == "native":
        from mjlab.viewer import NativeMujocoViewer

        NativeMujocoViewer(vec_env, policy).run()
    else:
        from mjlab.viewer import ViserPlayViewer

        ViserPlayViewer(vec_env, policy).run()


def _depth_frame(env: ManagerBasedRlEnv, max_m: float) -> np.ndarray:
    """Env 0 depth above RGB, uint8 HxWx3; near = bright, > max_m = black."""
    data = env.scene[HEAD_DEPTH].data
    z = data.depth[0, ..., 0].cpu().numpy()
    gray = np.where((z > 0) & (z < max_m), 1.0 - z / max_m, 0.0)
    depth = (np.repeat(gray[..., None], 3, -1) * 255).astype(np.uint8)
    if data.rgb is None:
        return depth
    return np.concatenate([depth, data.rgb[0].cpu().numpy()], 0)


def _write_depth(out: Path, frames: list[np.ndarray], fps: int) -> None:
    import imageio.v2 as imageio

    out.mkdir(parents=True, exist_ok=True)
    big = [np.kron(f, np.ones((4, 4, 1), dtype=np.uint8)) for f in frames]
    imageio.imwrite(out / "head_depth_first.png", big[0])
    imageio.mimwrite(out / "head_depth.mp4", big, fps=fps, macro_block_size=1)


if __name__ == "__main__":
    main()

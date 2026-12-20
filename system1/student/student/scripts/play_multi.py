"""Play a two-skill depth student: interactive viewer or headless mp4.

    student/scripts/play_multi.sh <model_N.pt> --skill fridge|boxcarry
        [--clips eval|train] [--num-envs 1] [--viewer native|viser]
        [--video [--steps 1000] [--out DIR]] [--no-depth-window]

Live: a second window shows env 0's depth input, the exact image the student
acts on (64x36, latest frame, near = bright, >= 3 m = black), scaled 8x.
--video: also writes head_depth.mp4 next to the scene video.

The student acts from head depth + proprioception + the skill one-hot; the
privileged object observations exist in the env but are not inputs.
--clips eval: held-out clips (default); train: training clips.
Play cfg: nominal physics, no reset noise, no mid-task starts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from student.multi import EVAL_TASKS, TASKS
from student.multi.env_cfg import multi_yaml
from student.policy import check_obs_layout, load_student


def main() -> None:
    """Parses args, loads the student and runs the viewer or recorder."""
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--skill", choices=tuple(TASKS), required=True)
    ap.add_argument("--clips", choices=("eval", "train"), default="eval")
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--viewer", choices=("native", "viser"), default="native")
    ap.add_argument("--no-depth-window", action="store_true")
    args = ap.parse_args()
    args.ckpt = args.ckpt.resolve()  # Relative to the caller's cwd.

    dev = "cuda:0"
    task = (EVAL_TASKS if args.clips == "eval" else TASKS)[args.skill]
    env_cfg = load_env_cfg(task, play=True)
    agent = load_rl_cfg(task)
    env_cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=env_cfg, device=dev,
                            render_mode="rgb_array" if args.video else None)
    out = None
    if args.video:
        from mjlab.utils.wrappers import VideoRecorder

        out = args.out or (args.ckpt.parent / "videos"
                           / f"play_{args.ckpt.stem}_{task}")
        env = VideoRecorder(env, video_folder=out,
                            step_trigger=lambda step: step == 0,
                            video_length=args.steps, disable_logger=True)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    obs = vec_env.get_observations()
    student, ck = load_student(obs, args.ckpt, dev)
    check_obs_layout(obs, ck, multi_yaml())
    index = ck["skills"].index(args.skill)
    assert bool((obs["skill"].argmax(-1) == index).all()), args.skill
    base = vec_env.unwrapped

    frames: list[np.ndarray] = []
    show = not args.video and not args.no_depth_window

    def policy(o):
        image = depth_image(o["depth"][0])
        if args.video:
            frames.append(image)
        elif show:
            import cv2

            cv2.imshow("student depth input", image)
            cv2.waitKey(1)
        with torch.no_grad():
            student.reset(base.episode_length_buf == 0)  # Recurrent only.
            return student(o)

    if args.video:
        with torch.inference_mode():
            for _ in range(args.steps + 1):
                obs, *_ = vec_env.step(policy(obs))
        vec_env.close()
        write_depth_video(out, frames, round(1.0 / base.step_dt))
        print(f"wrote {out}")
        return
    if args.viewer == "native":
        from mjlab.viewer import NativeMujocoViewer

        NativeMujocoViewer(vec_env, policy).run()
    else:
        from mjlab.viewer import ViserPlayViewer

        ViserPlayViewer(vec_env, policy).run()


def depth_image(depth: torch.Tensor, scale: int = 8) -> np.ndarray:
    """Latest depth frame of one env as uint8 HxWx3; near = bright.

    Args:
        depth: (frames, H, W) normalized depth obs, 1 = at or beyond max_m.
        scale: Integer upscaling factor.
    """
    x = depth.reshape(-1, *depth.shape[-2:])[-1].float().cpu().numpy()
    gray = ((1.0 - x) * 255).clip(0, 255).astype(np.uint8)
    big = np.kron(gray, np.ones((scale, scale), dtype=np.uint8))
    return np.repeat(big[..., None], 3, -1)


def write_depth_video(out: Path, frames: list[np.ndarray], fps: int) -> None:
    """Writes head_depth.mp4 and head_depth_first.png into out."""
    import imageio.v2 as imageio

    out.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(out / "head_depth_first.png", frames[0])
    imageio.mimwrite(out / "head_depth.mp4", frames, fps=fps,
                     macro_block_size=1)


if __name__ == "__main__":
    main()

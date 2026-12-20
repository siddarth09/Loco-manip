"""Kinematic replay of a converted clip (robot + box) to mp4, offscreen CPU.

No physics: qpos is set from the reference each frame. The box is drawn at the
reference box pose with this project's box geometry, so hand/box overlap in the
video is the hand-model mismatch documented in docs/data_report.md, not a
rendering error.

    python -m boxcarry.scripts.checks.render_reference [clip ...]
        [--out logs/videos]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mediapy
import mujoco
import numpy as np
import yaml

from boxcarry.data import diplo
from boxcarry.tasks.robot import REPO


def render(clip: str, out_dir: Path, w: int = 640, h: int = 480) -> Path:
    """Renders clip to out_dir/reference_<clip>.mp4 and returns the path."""
    m = diplo.replay_model()
    d = mujoco.MjData(m)
    z = np.load(diplo.path("motions_out") / f"{clip}.npz")
    qa = m.jnt_qposadr[m.joint("box_joint").id]
    r = mujoco.Renderer(m, height=h, width=w)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 3.0, -15.0, 135.0
    opt = mujoco.MjvOption()
    frames = []
    for t in range(z["joint_pos"].shape[0]):
        d.qpos[:3] = z["body_pos_w"][t, 0]
        d.qpos[3:7] = z["body_quat_w"][t, 0]
        d.qpos[7:36] = z["joint_pos"][t]
        d.qpos[qa:qa + 3] = z["object_pos_w"][t]
        d.qpos[qa + 3:qa + 7] = z["object_quat_w"][t]
        mujoco.mj_forward(m, d)
        cam.lookat[:] = 0.5 * (d.xpos[1] + z["object_pos_w"][t])
        cam.lookat[2] = 0.5
        r.update_scene(d, camera=cam, scene_option=opt)
        frames.append(r.render())
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"reference_{clip}.mp4"
    mediapy.write_video(dst, frames, fps=float(z["fps"][0]))
    r.close()
    return dst


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--out", type=Path, default=REPO / "logs" / "videos")
    args = ap.parse_args()
    clips = args.clips
    if not clips:
        split = yaml.safe_load(diplo.path("split_file").read_text())
        clips = [split["train"][0], split["eval"][0]]
    for c in clips:
        print(render(c, args.out))


if __name__ == "__main__":
    main()

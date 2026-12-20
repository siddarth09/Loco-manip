"""Exports a checkpoint for release: ONNX actor, weights, I/O layout, config.

    python -m fridge.scripts.export_policy <run_dir>/model_N.pt <out_dir>

Writes policy.onnx (obs normalizer included, deterministic mean action),
actor.pt, io_layout.json (actor obs terms in order, joint order, action scale,
default joint pos) and params/*.yaml from the run. Checks ONNX against torch
on observations from the env.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import fridge.tasks  # noqa: F401  Registers the tasks.
from fridge.tasks import TEACHER_EVAL_TASK

TASK = TEACHER_EVAL_TASK
NUM_ENVS = 16


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=200)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = NUM_ENVS
    agent = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(cfg=cfg, device=dev)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(vec_env, asdict(agent), device=dev)
    runner.load(str(args.ckpt), load_cfg={"actor": True}, strict=True,
                map_location=dev)
    policy = runner.get_inference_policy(device=dev)

    runner.export_policy_to_onnx(str(args.out), "policy.onnx")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    torch.save({"actor_state_dict": ck["actor_state_dict"],
                "iter": ck["iter"], "infos": None}, args.out / "actor.pt")

    obs_manager = env.observation_manager
    action_term = env.action_manager.get_term("joint_pos")
    robot = env.scene["robot"]
    term_dims = obs_manager.group_obs_term_dim["actor"]
    layout = {
        "task": TASK,
        "policy_rate_hz": 1.0 / env.step_dt,
        "actor_obs": [
            {"name": n, "dim": int(np.prod(d))}
            for n, d in zip(obs_manager.active_terms["actor"], term_dims,
                            strict=True)
        ],
        "actor_obs_dim": int(sum(np.prod(d) for d in term_dims)),
        "action_dim": int(env.action_manager.total_action_dim),
        "joint_names": list(robot.joint_names),
        "action_scale": action_term._scale[0].tolist(),
        "default_joint_pos": robot.data.default_joint_pos[0].tolist(),
        "q_target": "default_joint_pos + action_scale * action",
        "checkpoint_iteration": int(ck["iter"]),
    }
    (args.out / "io_layout.json").write_text(json.dumps(layout, indent=2))

    params = args.ckpt.parent / "params"
    if params.is_dir():
        shutil.copytree(params, args.out / "params", dirs_exist_ok=True)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(args.out / "policy.onnx"),
                                providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    obs = vec_env.get_observations()
    err = 0.0
    with torch.inference_mode():
        for _ in range(args.steps):
            x = obs["actor"].float().cpu().numpy()
            y_onnx = np.concatenate([sess.run(None, {input_name: x[i:i + 1]})[0]
                                     for i in range(len(x))])
            y = policy(obs)
            err = max(err, float(np.abs(y.cpu().numpy() - y_onnx).max()))
            obs, *_ = vec_env.step(y)
    env.close()
    print(f"onnx vs torch max |da| over {args.steps} steps x {NUM_ENVS} "
          f"envs: {err:.2e}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

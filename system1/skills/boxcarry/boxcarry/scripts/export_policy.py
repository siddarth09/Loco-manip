"""Exports a checkpoint for release: ONNX actor, weights, I/O layout, config.

  python -m boxcarry.scripts.export_policy <run_dir>/model_N.pt <out_dir>

Writes policy.onnx (obs normalizer included, deterministic mean action),
actor.pt, io_layout.json (actor obs terms in order, joint order, action scale,
default joint pos) and the run's params/*.yaml. Checks ONNX against torch on
observations from the env.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
import numpy as np
import torch

import boxcarry.tasks  # noqa: F401  Registers the tasks.

TASK = "Boxcarry-G1-Teacher-Eval"
NUM_ENVS = 16


def main() -> None:
    """Entry point; see the module docstring."""
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=200)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = NUM_ENVS
    agent = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(cfg=cfg, device=dev)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, asdict(agent), device=dev)
    runner.load(str(a.ckpt), load_cfg={"actor": True}, strict=True,
                map_location=dev)
    policy = runner.get_inference_policy(device=dev)

    runner.export_policy_to_onnx(str(a.out), "policy.onnx")
    ckpt = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    torch.save({"actor_state_dict": ckpt["actor_state_dict"],
                "iter": ckpt["iter"], "infos": None},
               a.out / "actor.pt")

    om = env.observation_manager
    action_term = env.action_manager.get_term("joint_pos")
    robot = env.scene["robot"]
    actor_dims = om.group_obs_term_dim["actor"]
    layout = {
        "task": TASK,
        "policy_rate_hz": 1.0 / env.step_dt,
        "actor_obs": [
            {"name": name, "dim": int(np.prod(dim))}
            for name, dim in zip(om.active_terms["actor"], actor_dims,
                                 strict=True)
        ],
        "actor_obs_dim": int(sum(np.prod(d) for d in actor_dims)),
        "action_dim": int(env.action_manager.total_action_dim),
        "joint_names": list(robot.joint_names),
        "action_scale": action_term._scale[0].tolist(),
        "default_joint_pos": robot.data.default_joint_pos[0].tolist(),
        "q_target": "default_joint_pos + action_scale * action",
        "checkpoint_iteration": int(ckpt["iter"]),
    }
    (a.out / "io_layout.json").write_text(json.dumps(layout, indent=2))

    params = a.ckpt.parent / "params"
    if params.is_dir():
        shutil.copytree(params, a.out / "params", dirs_exist_ok=True)

    import onnxruntime as ort

    sess = ort.InferenceSession(
        str(a.out / "policy.onnx"), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    obs = wrapped.get_observations()
    err = 0.0
    with torch.inference_mode():
        for _ in range(a.steps):
            x = obs["actor"].float().cpu().numpy()
            y_onnx = np.concatenate(
                [sess.run(None, {input_name: x[i:i + 1]})[0]
                 for i in range(len(x))])
            y = policy(obs)
            err = max(err, float(np.abs(y.cpu().numpy() - y_onnx).max()))
            obs, *_ = wrapped.step(y)
    env.close()
    print(f"onnx vs torch max |da| over {a.steps} steps x {NUM_ENVS} envs: "
          f"{err:.2e}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

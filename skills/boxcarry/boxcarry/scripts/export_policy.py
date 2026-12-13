"""Export a checkpoint for release: ONNX actor, actor-only weights, I/O layout, resolved config.

  python -m boxcarry.scripts.export_policy <run_dir>/model_N.pt <out_dir>

Writes policy.onnx (obs normalizer included, deterministic mean action), actor.pt,
io_layout.json (actor obs terms in order, joint order, action scale, default joint pos),
params/*.yaml from the run. Checks ONNX against torch on observations from the env.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import boxcarry.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

TASK = "Boxcarry-G1-Teacher-Eval"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=200)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = 16
    agent = load_rl_cfg(TASK)
    env = ManagerBasedRlEnv(cfg=cfg, device=dev)
    w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(w, asdict(agent), device=dev)
    runner.load(str(a.ckpt), load_cfg={"actor": True}, strict=True, map_location=dev)
    policy = runner.get_inference_policy(device=dev)

    runner.export_policy_to_onnx(str(a.out), "policy.onnx")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    torch.save({"actor_state_dict": ck["actor_state_dict"], "iter": ck["iter"], "infos": None},
               a.out / "actor.pt")

    om = env.observation_manager
    act = env.action_manager.get_term("joint_pos")
    rob = env.scene["robot"]
    layout = {
        "task": TASK,
        "policy_rate_hz": 1.0 / env.step_dt,
        "actor_obs": [
            {"name": n, "dim": int(np.prod(d))}
            for n, d in zip(om.active_terms["actor"], om.group_obs_term_dim["actor"], strict=True)
        ],
        "actor_obs_dim": int(sum(np.prod(d) for d in om.group_obs_term_dim["actor"])),
        "action_dim": int(env.action_manager.total_action_dim),
        "joint_names": list(rob.joint_names),
        "action_scale": act._scale[0].tolist(),
        "default_joint_pos": rob.data.default_joint_pos[0].tolist(),
        "q_target": "default_joint_pos + action_scale * action",
        "checkpoint_iteration": int(ck["iter"]),
    }
    (a.out / "io_layout.json").write_text(json.dumps(layout, indent=2))

    params = a.ckpt.parent / "params"
    if params.is_dir():
        shutil.copytree(params, a.out / "params", dirs_exist_ok=True)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(a.out / "policy.onnx"), providers=["CPUExecutionProvider"])
    obs = w.get_observations()
    err = 0.0
    with torch.inference_mode():
        for _ in range(a.steps):
            x = obs["actor"].float().cpu().numpy()
            name = sess.get_inputs()[0].name
            y_onnx = np.concatenate([sess.run(None, {name: x[i:i + 1]})[0] for i in range(len(x))])
            y = policy(obs)
            err = max(err, float(np.abs(y.cpu().numpy() - y_onnx).max()))
            obs, *_ = w.step(y)
    env.close()
    print(f"onnx vs torch max |da| over {a.steps} steps x 16 envs: {err:.2e}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

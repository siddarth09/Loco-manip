"""Distills the fridge teacher into the depth student with rsl_rl's DistillationRunner.

    python -m student.scripts.distill --run-id S1-xxx [--num-envs N]
        [--max-iters K] [--seed 42] [--resume <student run>/model_N.pt]
        [--wandb] [--teacher <model.pt>]

DAgger as implemented by rsl_rl: the student acts at every step (mean action
plus fixed Gaussian noise), the frozen teacher labels every step with its mean
action from the privileged "actor" group, and the student is trained by MSE
on those labels. Settings: the `distill` section of student/config/student.yaml.
Logs: student/logs/rsl_rl/fridge_g1_student/<stamp>_<run-id>/.
"""

from __future__ import annotations

import argparse
import copy
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml
from rsl_rl.runners import DistillationRunner

import fridge.tasks  # noqa: F401  Registers the teacher tasks.
from student import STUDENT_TASK
from student.env_cfg import student_yaml
from student.paths import LOG_ROOT
from student.policy import (
    STUDENT_GROUPS,
    check_env_cfg_match,
    resolve,
    student_model_cfg,
)
from student.scripts.train import EXPERIMENT, _write_params

TEACHER_MODEL_KEYS = ("hidden_dims", "activation", "obs_normalization",
                      "distribution_cfg")


class StudentDistillationRunner(DistillationRunner):
    """DistillationRunner whose checkpoints also carry the student metadata.

    The extra keys let the eval adapter rebuild the student and check its
    observation layout and student.yaml against the checkpoint.
    """

    def __init__(self, env, train_cfg: dict, log_dir: str | None,
                 device: str, meta: dict):
        super().__init__(env, train_cfg, log_dir, device)
        self.meta = meta

    def save(self, path: str, infos: dict | None = None) -> None:
        saved = self.alg.save()
        saved.update(self.meta, iter=self.current_learning_iteration,
                     infos=infos)
        torch.save(saved, path)
        self.logger.save_model(path, self.current_learning_iteration)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--task", default=STUDENT_TASK)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--max-iters", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=Path,
                    help="student model_N.pt; continues its iteration counter")
    ap.add_argument("--teacher",
                    help="override student.yaml teacher.checkpoint")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--log-root", type=Path, default=LOG_ROOT / "rsl_rl")
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def runner_cfg(teacher_agent, student_cfg: dict, num_envs: int,
               run_name: str, logger: str) -> dict:
    """rsl_rl train cfg for Distillation from the teacher's PPO runner cfg."""
    distill = student_cfg["distill"]
    actor = asdict(teacher_agent)["actor"]
    assert actor["class_name"] == "MLPModel" and actor["rnn_type"] is None
    noise = {"class_name": "GaussianDistribution",
             "init_std": float(distill["student_noise_std"]),
             "std_type": "scalar", "learn_std": False}
    return {
        "seed": None,
        "num_steps_per_env": int(distill["num_steps_per_env"]),
        "save_interval": int(distill["save_interval"]),
        "obs_groups": {"student": list(STUDENT_GROUPS), "teacher": ["actor"]},
        "algorithm": {
            "class_name": "Distillation",
            "num_learning_epochs": int(distill["num_learning_epochs"]),
            "gradient_length": int(distill["gradient_length"]),
            "learning_rate": float(distill["learning_rate"]),
            "max_grad_norm": float(distill["max_grad_norm"]),
            "loss_type": distill["loss_type"],
            "optimizer": "adam",
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
        "student": {"class_name": "CNNModel",
                    **student_model_cfg(student_cfg, noise)},
        "teacher": {"class_name": "MLPModel",
                    **{k: actor[k] for k in TEACHER_MODEL_KEYS}},
        "logger": logger,
        "wandb_project": "fridge",
        "experiment_name": EXPERIMENT,
        "run_name": run_name,
        "check_for_nan": True,
        "torch_compile_mode": None,
        "num_envs": num_envs,
    }


def main() -> None:
    """Distills the fridge teacher into the depth student (rsl_rl Distillation)."""
    args = _parse_args()
    student_cfg = student_yaml()
    teacher_ckpt = args.teacher or student_cfg["teacher"]["checkpoint"]
    torch.manual_seed(args.seed)

    env_cfg = load_env_cfg(args.task)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    agent = load_rl_cfg(student_cfg["teacher"]["task"])
    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    obs = vec_env.get_observations()

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"{stamp}_{args.run_id}"
    log_dir = args.log_root / EXPERIMENT / run_name
    cfg = runner_cfg(agent, student_cfg, args.num_envs, run_name,
                     "wandb" if args.wandb else "tensorboard")
    meta = {"student_cfg": student_cfg,
            # Copied: rsl_rl pops class_name from the cfg dict it is given.
            "student_distribution_cfg": copy.deepcopy(
                cfg["student"]["distribution_cfg"]),
            "num_actions": vec_env.num_actions,
            "obs_shapes": {g: list(obs[g].shape[1:]) for g in STUDENT_GROUPS},
            "teacher_checkpoint": str(teacher_ckpt),
            "task": args.task,
            "trainer": "rsl_rl.DistillationRunner"}
    run_meta = {"run_id": args.run_id, "task": args.task,
                "num_envs": args.num_envs, "seed": args.seed,
                "max_iters": args.max_iters,
                "teacher_checkpoint": str(teacher_ckpt),
                "resume": str(args.resume) if args.resume else None,
                "trainer": meta["trainer"]}
    _write_params(log_dir, env_cfg, run_meta)
    dump_yaml(log_dir / "params" / "runner.yaml", cfg)
    os.environ.setdefault("WANDB_DIR", str(log_dir))

    runner = StudentDistillationRunner(vec_env, cfg, str(log_dir),
                                       args.device, meta)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=args.device,
                                weights_only=False)
        check_env_cfg_match(checkpoint, student_cfg)
        assert resolve(checkpoint["teacher_checkpoint"]) == resolve(
            teacher_ckpt), (checkpoint["teacher_checkpoint"], teacher_ckpt)
        runner.load(str(args.resume), map_location=args.device)
    else:
        # A PPO checkpoint: rsl_rl loads its actor into the teacher only.
        runner.load(str(resolve(teacher_ckpt)), map_location=args.device)
    print(f"[distill] envs {args.num_envs} | log {log_dir}", flush=True)
    runner.learn(num_learning_iterations=args.max_iters)
    env.close()


if __name__ == "__main__":
    main()

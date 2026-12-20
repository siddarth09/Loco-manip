"""DAgger distillation of the fridge teacher into the depth student.

    python -m student.scripts.train --run-id S1-xxx [--num-envs N]
        [--max-iters K] [--seed 42] [--resume <student run>/model_N.pt]
        [--wandb] [--teacher <model.pt>]

Per iteration: num_steps_per_env env steps. Each episode is driven either by
the teacher (with probability beta, sampled per env at episode start) or by the
student; the teacher labels every step from the clean "actor" group. Then
MSE(student, teacher mean action) over the rollout, for num_learning_epochs x
num_mini_batches.
Logs: student/logs/rsl_rl/fridge_g1_student/<stamp>_<run-id>/ (params/, model_*.pt,
tfevents).
"""

from __future__ import annotations

import argparse
import shutil
import statistics
import time
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
import yaml
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.os import dump_yaml
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter

import fridge.tasks  # noqa: F401  Registers the tasks.
from fridge.tasks.cfg.common import TASK_YAML, task_yaml
from student import STUDENT_TASK
from student.env_cfg import STUDENT_YAML, student_yaml
from fridge.tasks.robot import REPO as FRIDGE_ROOT
from fridge.tasks.robot import ROBOT_YAML
from student.paths import LOG_ROOT
from student.policy import (
    STUDENT_GROUPS,
    build_student,
    build_teacher,
    check_env_cfg_match,
    resolve,
)

EXPERIMENT = "fridge_g1_student"


def beta_at(it: int, dagger: dict) -> float:
    """Teacher-episode probability at iteration it (linear decay)."""
    n = int(dagger["beta_decay_iters"])
    start, end = float(dagger["beta_start"]), float(dagger["beta_end"])
    if n <= 0 or it >= n:
        return end
    return start + (end - start) * it / n


def mean_extras(episode_logs: list[dict]) -> dict[str, float]:
    """Per key, mean over the concatenated per-step values (rsl_rl logger)."""
    acc: dict[str, list[torch.Tensor]] = defaultdict(list)
    for log in episode_logs:
        for key, value in log.items():
            if not isinstance(value, torch.Tensor):
                value = torch.tensor([float(value)])
            acc[key].append(value.reshape(-1).float().cpu())
    return {k: float(torch.cat(v).mean()) for k, v in acc.items()}


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--task", default=STUDENT_TASK)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--max-iters", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=Path,
                    help="student model_N.pt; continues its iteration counter")
    ap.add_argument("--teacher",
                    help="override student.yaml teacher.checkpoint")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--log-root", type=Path, default=LOG_ROOT / "rsl_rl")
    ap.add_argument("--device", default="cuda:0")
    return ap.parse_args()


def _write_params(log_dir: Path, env_cfg, run_meta: dict) -> None:
    params = log_dir / "params"
    params.mkdir(parents=True, exist_ok=True)
    shutil.copy(STUDENT_YAML, params / "student.yaml")
    shutil.copy(TASK_YAML, params / "fridge.yaml")
    shutil.copy(ROBOT_YAML, params / "robot.yaml")
    shutil.copy(FRIDGE_ROOT / task_yaml()["clips"]["split_file"],
                params / "split.yaml")
    dump_yaml(params / "env.yaml", asdict(env_cfg))
    (params / "run.yaml").write_text(yaml.safe_dump(run_meta, sort_keys=False))


class _RolloutBuffer:
    """Student obs, depth (fp16) and teacher labels of one rollout."""

    def __init__(self, obs: TensorDict, num_steps: int, num_envs: int,
                 num_actions: int, device: str):
        self.student_dim = obs["student"].shape[-1]
        self.depth_shape = tuple(obs["depth"].shape[1:])
        self.num_actions = num_actions
        self.size = num_steps * num_envs
        self.student = torch.zeros(num_steps, num_envs, self.student_dim,
                                   device=device)
        self.depth = torch.zeros(num_steps, num_envs, *self.depth_shape,
                                 device=device, dtype=torch.float16)
        self.labels = torch.zeros(num_steps, num_envs, num_actions,
                                  device=device)

    def add(self, t: int, obs: TensorDict, labels: torch.Tensor) -> None:
        self.student[t] = obs["student"]
        self.depth[t] = obs["depth"].half()
        self.labels[t] = labels

    def flat(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.student.view(self.size, self.student_dim),
                self.depth.view(self.size, *self.depth_shape),
                self.labels.view(self.size, self.num_actions))


def main() -> None:
    """Trains the depth student with DAgger."""
    args = _parse_args()
    student_cfg = student_yaml()
    dagger = student_cfg["dagger"]
    teacher_ckpt = args.teacher or student_cfg["teacher"]["checkpoint"]
    dev = args.device
    torch.manual_seed(args.seed)

    env_cfg = load_env_cfg(args.task)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    agent = load_rl_cfg(student_cfg["teacher"]["task"])
    env = ManagerBasedRlEnv(cfg=env_cfg, device=dev)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    obs = vec_env.get_observations()
    num_actions = vec_env.num_actions

    teacher = build_teacher(obs, teacher_ckpt, agent, num_actions, dev)
    student = build_student(obs, student_cfg, num_actions, dev)
    opt = torch.optim.Adam(student.parameters(),
                           lr=float(dagger["learning_rate"]))
    start_it = 0
    if args.resume:
        ck = torch.load(args.resume, map_location=dev, weights_only=False)
        check_env_cfg_match(ck, student_cfg)
        assert (str(resolve(ck["teacher_checkpoint"]))
                == str(resolve(teacher_ckpt))), (
            ck["teacher_checkpoint"], str(teacher_ckpt))
        student.load_state_dict(ck["student_state_dict"], strict=True)
        opt.load_state_dict(ck["optimizer_state_dict"])
        start_it = int(ck["iter"]) + 1

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = args.log_root / EXPERIMENT / f"{stamp}_{args.run_id}"
    run_meta = {"run_id": args.run_id, "task": args.task,
                "num_envs": args.num_envs, "seed": args.seed,
                "max_iters": args.max_iters, "start_iter": start_it,
                "teacher_checkpoint": str(teacher_ckpt),
                "resume": str(args.resume) if args.resume else None}
    _write_params(log_dir, env_cfg, run_meta)
    writer = SummaryWriter(log_dir=str(log_dir))
    if args.wandb:
        import wandb

        wandb.init(project="fridge", name=f"{stamp}_{args.run_id}",
                   dir=str(log_dir), sync_tensorboard=True,
                   config={"student": student_cfg, **run_meta})

    num_steps, num_envs = int(dagger["num_steps_per_env"]), args.num_envs
    buf = _RolloutBuffer(obs, num_steps, num_envs, num_actions, dev)
    obs_shapes = {g: list(obs[g].shape[1:]) for g in STUDENT_GROUPS}
    num_params = sum(x.numel() for x in student.parameters())
    print(f"[student] envs {num_envs} | student obs {buf.student_dim} | "
          f"depth {buf.depth_shape} | params {num_params} | log {log_dir}")

    def save(it: int) -> None:
        torch.save({"student_state_dict": student.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                    "iter": it, "student_cfg": student_cfg,
                    "num_actions": num_actions, "obs_shapes": obs_shapes,
                    "teacher_checkpoint": str(teacher_ckpt),
                    "task": args.task},
                   log_dir / f"model_{it}.pt")

    num_mini_batches = int(dagger["num_mini_batches"])
    it = start_it
    for it in range(start_it, start_it + args.max_iters):
        t0 = time.time()
        beta = beta_at(it, dagger)
        episode_logs: list[dict] = []
        rollout_err = torch.zeros((), device=dev)
        teacher_frac = torch.zeros((), device=dev)
        student.train()
        if it == start_it:
            teacher_episode = torch.rand(num_envs, device=dev) < beta
        with torch.no_grad():
            for t in range(num_steps):
                labels = teacher(obs)
                student.update_normalization(obs)
                student_action = student(obs)
                buf.add(t, obs, labels)
                action = torch.where(teacher_episode[:, None], labels,
                                     student_action)
                rollout_err += ((student_action - labels) ** 2).mean()
                teacher_frac += teacher_episode.float().mean()
                obs, _, dones, extras = vec_env.step(action)
                # Resample the driver of envs whose episode just ended.
                teacher_episode = torch.where(
                    dones.bool(), torch.rand(num_envs, device=dev) < beta,
                    teacher_episode)
                if "log" in extras:
                    episode_logs.append(extras["log"])
        rollout_err, teacher_frac = float(rollout_err), float(teacher_frac)
        t1 = time.time()

        losses = []
        xs, xd, ys = buf.flat()
        for _ in range(int(dagger["num_learning_epochs"])):
            perm = torch.randperm(buf.size, device=dev)
            for idx in perm.chunk(num_mini_batches):
                batch = TensorDict(
                    {"student": xs[idx], "depth": xd[idx].float()},
                    batch_size=[len(idx)])
                loss = torch.nn.functional.mse_loss(student(batch), ys[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    student.parameters(), float(dagger["max_grad_norm"]))
                opt.step()
                losses.append(loss.detach())
        mean_loss = statistics.fmean(float(x) for x in losses)
        t2 = time.time()

        steps_per_s = buf.size / (t1 - t0)
        writer.add_scalar("Loss/mse", mean_loss, it)
        writer.add_scalar("Loss/rollout_action_mse", rollout_err / num_steps,
                          it)
        writer.add_scalar("DAgger/beta", beta, it)
        writer.add_scalar("DAgger/teacher_action_frac",
                          teacher_frac / num_steps, it)
        writer.add_scalar("Perf/steps_per_s", steps_per_s, it)
        writer.add_scalar("Perf/collect_s", t1 - t0, it)
        writer.add_scalar("Perf/learn_s", t2 - t1, it)
        extras_mean = mean_extras(episode_logs)
        for key, value in extras_mean.items():
            writer.add_scalar(key if "/" in key else f"Episode/{key}", value,
                              it)
        success_pg = extras_mean.get("Episode_Metrics/success_pg",
                                     float("nan"))
        print(f"[student] it {it} | beta {beta:.3f} | loss {mean_loss:.5f} | "
              f"roll mse {rollout_err / num_steps:.5f} | "
              f"success_pg {success_pg:.3f} | {steps_per_s:.0f} steps/s | "
              f"collect {t1 - t0:.1f}s learn {t2 - t1:.1f}s")
        save_interval = int(dagger["save_interval"])
        if (it + 1 - start_it) % save_interval == 0 or it == start_it:
            save(it)
    save(it)
    writer.close()
    vec_env.close()
    print(f"[student] done, last checkpoint {log_dir / f'model_{it}.pt'}")


if __name__ == "__main__":
    main()

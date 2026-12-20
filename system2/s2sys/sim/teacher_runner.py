"""Runs single episodes of a System 1 teacher in its skill's eval env.

Reuses system1/evals: the eval cfg (`runner.build_cfg`, nominal condition),
the adapter's episode recorder, success definition and failure-phase label.
The env is built once (num_envs=1) and reset for every episode.

Needs the GPU stack on PYTHONPATH (see scripts/run.sh); imports are lazy so
the rest of s2sys stays importable without it.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import time
from typing import Any

FALL_TERMS = ("fall_height", "fall_orientation")
VIDEO_SIZE = (640, 480)


@dataclasses.dataclass(frozen=True)
class TeacherSpec:
    """Which teacher to run.

    Attributes:
        skill: evals adapter name ("fridge" or "boxcarry").
        ckpt: Teacher checkpoint (rsl_rl model_N.pt).
        task: Registered mjlab eval task id.
        tracked_entities: Scene entities whose root position is recorded at
            episode start and end (env frame, metres).
    """

    skill: str
    ckpt: Path
    task: str
    tracked_entities: tuple[str, ...] = ("robot",)


@dataclasses.dataclass
class EpisodeOutcome:
    """One teacher episode.

    Attributes:
        record: The evals recorder row plus 'clip' and 'fail_phase'
            ('' on success). Positions are [x, y, z] lists.
        steps: Policy steps run.
        wall_s: Episode wall time (excludes env construction).
        timed_out: The wall-clock budget ran out before the episode ended.
        fell: A fall termination fired.
        video: mp4 path when recorded.
    """

    record: dict[str, Any]
    steps: int
    wall_s: float
    timed_out: bool
    fell: bool
    video: Path | None = None


def _position_recorder(base: type, entities: tuple[str, ...]) -> type:
    """Subclasses an evals recorder to add entity root positions."""

    def positions(env, prefix: str):
        return {f"{prefix}_{name}_pos": (
                    env.scene[name].data.root_link_pos_w
                    - env.scene.env_origins)
                for name in entities}

    class PositionRecorder(base):
        """evals recorder plus start/end root positions."""

        def start_state(self, env):
            out = super().start_state(env)
            out.update(positions(env, "start"))
            return out

        def finalize(self, env, ids, fired):
            cols = super().finalize(env, ids, fired)
            cols.update({k: v[ids] for k, v in positions(env, "end").items()})
            return cols

    return PositionRecorder


class TeacherRunner:
    """Owns one eval env + teacher policy and runs episodes on demand."""

    def __init__(self, spec: TeacherSpec, device: str = "cuda:0",
                 render: bool = False):
        """Stores the spec; the env is built on first use.

        Args:
            spec: Teacher to run.
            device: Torch device.
            render: Build an offscreen renderer so episodes can be recorded.
        """
        self.spec = spec
        self.device = device
        self.render = render
        self.construct_s: float | None = None
        self._env = None
        self._wrapped = None
        self._policy = None
        self._adapter = None
        self._recorder = None

    @property
    def built(self) -> bool:
        """True once the env and policy are built."""
        return self._env is not None

    def build(self, seed: int = 0) -> float:
        """Builds the env and loads the policy.

        Args:
            seed: Seed placed on the env cfg (episodes reseed anyway).

        Returns:
            Construction wall time in seconds.
        """
        if self.built:
            return self.construct_s
        t0 = time.time()
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_rl_cfg

        from evals import adapters
        from evals.core import conditions, recorder
        from evals.core.runner import build_cfg

        adapter = adapters.load(self.spec.skill)
        cond = conditions.parse("nominal", adapter.PHYSICS_KEYS)
        opts = {"start_dist": "nominal"}
        if self.spec.skill == "boxcarry":
            opts["actuator_delay"] = "zero"
        cfg, _, _ = build_cfg(adapter, self.spec.task, cond, 1, seed, opts)
        cfg.metrics[recorder.TERM].func = _position_recorder(
            adapter.Recorder, self.spec.tracked_entities)
        cfg.viewer.width, cfg.viewer.height = VIDEO_SIZE
        agent = load_rl_cfg(self.spec.task)
        env = ManagerBasedRlEnv(
            cfg=cfg, device=self.device,
            render_mode="rgb_array" if self.render else None)
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        runner = MjlabOnPolicyRunner(wrapped, dataclasses.asdict(agent),
                                     device=self.device)
        runner.load(str(self.spec.ckpt), load_cfg={"actor": True},
                    strict=True, map_location=self.device)
        self._policy = runner.get_inference_policy(device=self.device)
        self._env, self._wrapped, self._adapter = env, wrapped, adapter
        self._recorder = recorder
        self.construct_s = time.time() - t0
        return self.construct_s

    def run_episode(self, seed: int, max_wall_s: float,
                    video: Path | None = None) -> EpisodeOutcome:
        """Resets with seed and runs one episode to its end or the budget.

        The eval command picks the clip from the seeded RNG (uniform over
        the eval clips), exactly as in the 500-episode eval.

        Args:
            seed: Episode seed.
            max_wall_s: Wall-clock budget; exceeded -> force-finished,
                timed_out=True.
            video: Write an mp4 here (requires render=True).

        Returns:
            The episode outcome.
        """
        import torch

        self.build(seed)
        env, wrapped, adapter = self._env, self._wrapped, self._adapter
        rec = self._recorder.get(env)
        cap = adapter.step_cap(env)
        timed_out = False
        steps = 0
        t0 = time.time()
        # Reset inside inference mode too: sensor buffers become inference
        # tensors after the first episode.
        with torch.inference_mode():
            env.seed(seed)
            obs, _ = wrapped.reset()
            rec.arm(env)
            frames = [env.render()] if video is not None else None
            for steps in range(1, cap + 1):
                obs, *_ = wrapped.step(self._policy(obs))
                if frames is not None and not bool(rec.recorded.all()):
                    frames.append(env.render())
                if bool(rec.recorded.all()):
                    break
                if time.time() - t0 > max_wall_s:
                    timed_out = True
                    break
            rec.force_finish(env, "wall_timeout" if timed_out else "step_cap")
        wall = time.time() - t0
        row = dict(rec.records[0])
        row["clip"] = adapter.clip_names(env)[int(row["clip_idx"])]
        row["fail_phase"] = "" if row["success"] else adapter.label(row)
        fired = set(row["terms_fired"].split("|"))
        path = None
        if frames is not None:
            path = _write_mp4(video, frames, round(1.0 / env.step_dt))
        return EpisodeOutcome(record=row, steps=steps, wall_s=wall,
                              timed_out=timed_out,
                              fell=bool(fired & set(FALL_TERMS)), video=path)

    def close(self) -> None:
        """Closes the env."""
        if self._wrapped is not None:
            self._wrapped.close()
        self._env = self._wrapped = self._policy = None


def _write_mp4(path: Path, frames: list, fps: int) -> Path:
    import imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)
    return path

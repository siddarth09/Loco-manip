"""mjlab env cfgs for the live kitchen: walk, fridge teacher, box teacher.

All three envs hold the same entities in the same order (robot, fridge, box,
kitchen) in the kitchen frame K (num_envs = 1, env origin 0), so a world
state read from one env can be written into another. Each env keeps the
observation, action and termination managers its policy was trained with.

The teacher envs are the evals' nominal play cfgs (evals.core.runner
.build_cfg, same recorder and success definition) with the motion command
replaced by a subclass that anchors the reference to a fixed object pose in K
instead of the env origin.

Needs the GPU stack and both skills on PYTHONPATH (scripts/live.sh).
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass

import torch
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul

from s2sys.live import layout, scene

ENTITY_ORDER = ("robot", "fridge", "box", "kitchen")
WALK_TASK = "Mjlab-Velocity-Flat-Unitree-G1"
PLUTO_WALK_TASK = "Pluto-Velocity-Flat-G1-Identified-DR"
FRIDGE_TASK = "Fridge-G1-Teacher"
BOX_TASK = "Boxcarry-G1-Teacher"
NCONMAX = 256
NJMAX = 1200


def _yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(yaw)
    return quat_from_euler_xyz(zero, zero, yaw)


def _placement(command, env_ids: torch.Tensor, pose: layout.Pose2):
    n = len(env_ids)
    yaw = torch.full((n,), pose.yaw, device=command.device)
    q_e = _yaw_quat(yaw)
    t_e = torch.tensor([pose.x, pose.y, 0.0], device=command.device).expand(
        n, 3) + command._env.scene.env_origins[env_ids]
    command.xf_q[env_ids] = q_e
    command.xf_t[env_ids] = t_e
    return q_e, t_e


def _cfg_fields(cfg) -> dict:
    return {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}


# Fridge.


def _fridge_command_classes():
    from fridge.tasks.motion import FridgeMotionCommand, FridgeMotionCommandCfg

    class LiveFridgeMotionCommand(FridgeMotionCommand):
        """Fridge and reference at a fixed K pose; robot at E * ref(t0)."""

        def _sample_placement(self, env_ids):
            q_e, t_e = _placement(self, env_ids, self.cfg.placement)
            self.place[env_ids] = 0.0
            self.metrics["placement_xy_m"][env_ids] = 0.0
            return q_e, t_e

        def _reset_robot(self, env_ids, mid, g0, q_e, t_e):
            super()._reset_robot(env_ids, torch.ones_like(mid), g0, q_e, t_e)

    @dataclass(kw_only=True)
    class LiveFridgeMotionCommandCfg(FridgeMotionCommandCfg):
        """Fridge motion command anchored at a kitchen placement (K <- F)."""
        placement: layout.Pose2

        def build(self, env):
            """Builds the command term for env."""
            return LiveFridgeMotionCommand(self, env)

    return LiveFridgeMotionCommandCfg


def fridge_env_cfg(placement: layout.Pose2, clip: str = layout.FRIDGE_CLIP,
                   seed: int = 0,
                   max_texture: int | None = None) -> ManagerBasedRlEnvCfg:
    """Fridge teacher env (train clip, nominal eval cfg) in the kitchen."""
    from evals import adapters
    from evals.core import conditions
    from evals.core.runner import build_cfg
    adapter = adapters.load("fridge")
    cond = conditions.parse("nominal", adapter.PHYSICS_KEYS)
    cfg, _, _ = build_cfg(adapter, FRIDGE_TASK, cond, 1, seed,
                          {"start_dist": "nominal"})
    old = cfg.commands["motion"]
    files = [f for f in old.motion_files if f.endswith(f"/{clip}.npz")]
    assert len(files) == 1, f"{clip} not a {FRIDGE_TASK} clip"
    cls = _fridge_command_classes()
    cfg.commands["motion"] = cls(**{**_cfg_fields(old),
                                    "motion_files": tuple(files),
                                    "debug_vis": False},
                                 placement=placement)
    _finish(cfg, max_texture)
    return cfg


# Box.


def _box_command_classes():
    from boxcarry.tasks.motion import (
        MultiClipMotionCommand,
        MultiClipMotionCommandCfg,
    )

    class LiveBoxMotionCommand(MultiClipMotionCommand):
        """Reference (robot + box) at the K pose `placement` (settable)."""

        placement: layout.Pose2

        def _sample_box_offset(self, env_ids, rows):
            q_e, t_e = _placement(self, env_ids, self.placement)
            for k in ("box_offset_applied_m", "box_offset_away_m"):
                self.metrics[k][env_ids] = 0.0
            self.metrics["box_offset_scale"][env_ids] = 1.0
            return q_e, t_e

        def _resample_command(self, env_ids):
            self._sample_start(env_ids)
            rows = self.clip_off[self.clip[env_ids]] + self.time_steps[env_ids]
            q_e, t_e = self._sample_box_offset(env_ids, rows)
            rate = self.rate[env_ids][:, None]
            box = torch.cat([
                quat_apply(q_e, self.m_box_pos[rows]) + t_e,
                quat_mul(q_e, self.m_box_quat[rows]),
                quat_apply(q_e, self.m_box_lin_vel[rows]) * rate,
                quat_apply(q_e, self.m_box_ang_vel[rows]) * rate], -1)
            self.box.write_root_state_to_sim(box, env_ids=env_ids)
            self.box.reset(env_ids=env_ids)
            self.metrics["reset_coupled"][env_ids] = 0.0
            self._write_reference_state_to_sim(
                env_ids,
                quat_apply(q_e, self.m_body_pos[rows, 0]) + t_e,
                quat_mul(q_e, self.m_body_quat[rows, 0]),
                quat_apply(q_e, self.m_body_lin_vel[rows, 0]) * rate,
                quat_apply(q_e, self.m_body_ang_vel[rows, 0]) * rate,
                self.m_joint_pos[rows], self.m_joint_vel[rows] * rate)

    @dataclass(kw_only=True)
    class LiveBoxMotionCommandCfg(MultiClipMotionCommandCfg):
        """Box motion command anchored at a kitchen placement (K <- C)."""
        placement: layout.Pose2

        def build(self, env):
            """Builds the command term for env."""
            term = LiveBoxMotionCommand(self, env)
            term.placement = self.placement
            return term

    return LiveBoxMotionCommandCfg


def box_env_cfg(placement: layout.Pose2, clip: str = layout.BOX_CLIP,
                seed: int = 0,
                max_texture: int | None = None) -> ManagerBasedRlEnvCfg:
    """Box-carry teacher env (train clip, nominal eval cfg) in the kitchen.

    Args:
        placement: Initial K <- clip transform; the controller resets it from
            the box's actual pose before every carry.
    """
    from evals import adapters
    from evals.core import conditions
    from evals.core.runner import build_cfg

    adapter = adapters.load("boxcarry")
    cond = conditions.parse("nominal", adapter.PHYSICS_KEYS)
    cfg, _, _ = build_cfg(adapter, BOX_TASK, cond, 1, seed,
                          {"start_dist": "nominal", "actuator_delay": "zero"})
    old = cfg.commands["motion"]
    files = [f for f in old.motion_files if f.endswith(f"/{clip}.npz")]
    assert len(files) == 1, f"{clip} not a {BOX_TASK} clip"
    cls = _box_command_classes()
    cfg.commands["motion"] = cls(**{**_cfg_fields(old),
                                    "motion_files": tuple(files),
                                    "debug_vis": False},
                                 placement=placement)
    _finish(cfg, max_texture)
    return cfg


# Walk.


class SetpointVelocityCommand(CommandTerm):
    """Body-frame (vx, vy, wz) twist set by the caller; never resampled."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.twist = torch.zeros(self.num_envs, 3, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        """Velocity setpoint (vx, vy, wz), body frame, per env."""
        return self.twist

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, env_ids) -> None:
        pass

    def _update_command(self) -> None:
        pass


@dataclass(kw_only=True)
class SetpointVelocityCommandCfg(CommandTermCfg):
    """Velocity command term whose setpoint is written by the walk controller."""
    entity_name: str = "robot"

    def build(self, env):
        """Builds the command term for env."""
        return SetpointVelocityCommand(self, env)


WALKERS = {
    "pluto": (PLUTO_WALK_TASK, layout.PLUTO_WALK_CKPT),
    "mjlab": (WALK_TASK, layout.WALK_CKPT),
}


def walk_env_cfg(walker: str = "pluto",
                 max_texture: int | None = None) -> ManagerBasedRlEnvCfg:
    """Flat velocity play cfg of the walking policy, in the kitchen.

    Args:
        walker: "pluto": PLUTO's velocity policy on the identified G1 (the
            teachers' leg actuators). "mjlab": stock mjlab G1 velocity policy
            on the stock G1 actuators.
    """
    if walker == "pluto":
        import pluto.mjlab_g1  # noqa: F401  Registers the PLUTO tasks.
        from pluto.mjlab_g1.env_cfgs import pluto_g1_flat_env_cfg

        cfg = pluto_g1_flat_env_cfg(play=True)
    else:
        from mjlab.tasks.velocity.config.g1.env_cfgs import (
            unitree_g1_flat_env_cfg,
        )

        cfg = unitree_g1_flat_env_cfg(play=True)
    cfg.events = {}
    cfg.curriculum = {}
    cfg.rewards = {}
    cfg.metrics = {}
    cfg.commands = {"twist": SetpointVelocityCommandCfg(
        resampling_time_range=(1.0e9, 1.0e9))}
    cfg.terminations = {k: v for k, v in cfg.terminations.items()
                        if k != "time_out"}
    cfg.episode_length_s = 1.0e9
    _finish(cfg, max_texture)
    return cfg


# Shared.


def _finish(cfg: ManagerBasedRlEnvCfg,
            max_texture: int | None = None) -> None:
    """Adds the shared entities in ENTITY_ORDER and sizes the contact pool."""
    from boxcarry.tasks.cfg.scene import box_spec
    from fridge.assets.fridge import fridge_entity_cfg

    ents = dict(cfg.scene.entities)
    ents.setdefault("fridge", fridge_entity_cfg())
    ents.setdefault("box", EntityCfg(spec_fn=box_spec))
    ents["kitchen"] = EntityCfg(
        spec_fn=functools.partial(scene.kitchen_spec, max_texture=max_texture))
    assert set(ents) == set(ENTITY_ORDER), ents.keys()
    cfg.scene.entities = {k: ents[k] for k in ENTITY_ORDER}
    cfg.scene.num_envs = 1
    cfg.scene.env_spacing = 0.0
    cfg.sim.nconmax = NCONMAX
    cfg.sim.njmax = NJMAX
    cfg.viewer.width, cfg.viewer.height = 960, 540

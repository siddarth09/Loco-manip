"""Multi-clip motion command with a box, reference anchored to the box.

Subclasses mjlab's MotionCommand so tracking rewards/obs/terminations (which read
body_pos_w, anchor_*, body_*_relative_w, robot_*) work unchanged. Differences:
  - N clips on GPU, one sampled per episode. Start frame only in the clip's pre-grasp window
    (before the first reference robot-box contact, box at rest); earliest frame with
    start_frame_zero_prob, else uniform in the window. With carry_start_prob, start instead
    uniform in the clip's carry window (reference box center > rest + carry_min_lift_m);
    carry_start marks those episodes.
  - Per-env rigid transform E = (yaw q_e, translation t_e) applied to the whole reference
    (robot + box). E = box offset (dx, dy, dyaw about the start-frame box xy) + env origin.
  - Box spawned at E * ref_box(t0). Robot spawned at ref_robot(t0) (box-only offset). The
    (dx, dy, dyaw) part is scaled down to fit the replay clearance box_clearance(t0) so they do
    not intersect; if the box rests untouched at t0, an extra "away" shift along the reference
    pelvis->box horizontal direction is added (the robot must approach).
  - Reset noise: if the box is touched (clearance <= margin) or off the floor at t0, the
    root pose/velocity noise is applied rigidly to robot and box together, joint noise off.
  - No wrap-around: the clip end is a time_out termination (terminations.motion_end).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_from_euler_xyz,
    quat_mul,
    sample_uniform,
)

from boxcarry.data.diplo import DIPLO_BODIES, DIPLO_JOINTS

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class MultiClipMotionCommand(MotionCommand):
    cfg: MultiClipMotionCommandCfg

    def __init__(self, cfg: MultiClipMotionCommandCfg, env: ManagerBasedRlEnv):
        CommandTerm.__init__(self, cfg, env)
        self.robot = env.scene[cfg.entity_name]
        self.box = env.scene[cfg.box_entity_name]
        if tuple(self.robot.joint_names) != DIPLO_JOINTS:
            raise RuntimeError("entity joint order != DiPLO joint order")
        if tuple(self.robot.body_names) != DIPLO_BODIES:
            raise RuntimeError("entity body order != DiPLO body order")
        self.robot_anchor_body_index = self.robot.body_names.index(cfg.anchor_body_name)
        self.motion_anchor_body_index = cfg.body_names.index(cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(cfg.body_names, preserve_order=True)[0],
            dtype=torch.long, device=self.device,
        )
        self._load(cfg.motion_files)

        n = self.num_envs
        self.clip = torch.zeros(n, dtype=torch.long, device=self.device)
        self.time_steps = torch.zeros(n, dtype=torch.long, device=self.device)
        self.xf_q = torch.zeros(n, 4, device=self.device)
        self.xf_q[:, 0] = 1.0
        self.xf_t = env.scene.env_origins.clone()
        nb = len(cfg.body_names)
        self.body_pos_relative_w = torch.zeros(n, nb, 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(n, nb, 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0
        self.half_diag = float(np.hypot(*cfg.box_half_extents[:2]))
        for k in (
            "error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel",
            "error_anchor_ang_vel", "error_body_pos", "error_body_rot", "error_joint_pos",
            "error_joint_vel", "error_box_pos", "box_offset_applied_m", "box_offset_scale",
            "box_offset_away_m", "reset_coupled",
        ):
            self.metrics[k] = torch.zeros(n, device=self.device)
        self._ghost_model = None
        self._ghost_color = np.array(cfg.viz.ghost_color, dtype=np.float32)

    def _load(self, files: tuple[str, ...]) -> None:
        if not files:
            raise ValueError("no motion files")
        keys = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w",
                "body_ang_vel_w", "object_pos_w", "object_quat_w", "object_lin_vel_w",
                "object_ang_vel_w", "box_clearance")
        acc: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        lengths = []
        for f in files:
            z = np.load(f)
            assert float(z["fps"][0]) == 1.0 / self._env.step_dt, (f, z["fps"])
            assert z["joint_pos"].shape[1] == len(DIPLO_JOINTS), f
            assert z["body_pos_w"].shape[1] == len(DIPLO_BODIES), f
            T = z["joint_pos"].shape[0]
            for k in keys:
                assert z[k].shape[0] == T, (f, k)
                acc[k].append(z[k])
            lengths.append(T)

        def cat(k, sel=None):
            a = np.concatenate(acc[k], 0)
            if sel is not None:
                a = a[:, sel]
            return torch.tensor(a, dtype=torch.float32, device=self.device)

        bi = self.body_indexes.cpu().numpy()
        self.m_joint_pos, self.m_joint_vel = cat("joint_pos"), cat("joint_vel")
        self.m_body_pos, self.m_body_quat = cat("body_pos_w", bi), cat("body_quat_w", bi)
        self.m_body_lin_vel = cat("body_lin_vel_w", bi)
        self.m_body_ang_vel = cat("body_ang_vel_w", bi)
        self.m_box_pos, self.m_box_quat = cat("object_pos_w"), cat("object_quat_w")
        self.m_box_lin_vel, self.m_box_ang_vel = cat("object_lin_vel_w"), cat("object_ang_vel_w")
        self.m_clearance = cat("box_clearance")
        self.clip_len = torch.tensor(lengths, dtype=torch.long, device=self.device)
        self.clip_off = torch.cumsum(self.clip_len, 0) - self.clip_len
        self.num_clips = len(lengths)
        self._pregrasp_windows(files, acc)

    def _pregrasp_windows(self, files: tuple[str, ...], acc: dict[str, list[np.ndarray]]) -> None:
        """Per clip [lo, hi]: frames before the first frame with clearance <= margin, box at rest."""
        margin = self.cfg.offset_clearance_margin
        rest = self.cfg.box_half_extents[2] + self.cfg.rest_tol_m
        lo, hi, bad = [], [], []
        for f, cl, bp in zip(files, acc["box_clearance"], acc["object_pos_w"], strict=True):
            hit = np.nonzero(cl <= margin)[0]
            fc = int(hit[0]) if len(hit) else len(cl)
            fc = min(fc, len(cl) - self.cfg.min_remaining_frames)
            v = np.nonzero(bp[:max(fc, 0), 2] < rest)[0]
            if len(v) == 0:
                bad.append(f)
                lo.append(-1)
                hi.append(-1)
                continue
            assert np.all(np.diff(v) == 1), (f, v)
            lo.append(int(v[0]))
            hi.append(int(v[-1]))
        self.clips_without_pregrasp = bad
        if bad and not self.cfg.drop_clips_without_pregrasp:
            raise RuntimeError(f"{len(bad)} clips have no pre-grasp start frame: {bad}")
        self.start_lo = torch.tensor(lo, dtype=torch.long, device=self.device)
        self.start_hi = torch.tensor(hi, dtype=torch.long, device=self.device)
        self.valid_clips = torch.nonzero(self.start_lo >= 0).squeeze(-1)
        if len(self.valid_clips) == 0:
            raise RuntimeError("no clip has a pre-grasp start frame")
        clo, chi = [], []
        for bp in acc["object_pos_w"]:
            last = len(bp) - self.cfg.min_remaining_frames
            v = np.nonzero(bp[:max(last, 0), 2] > rest - self.cfg.rest_tol_m + self.cfg.carry_min_lift_m)[0]
            if len(v) == 0:
                clo.append(-1)
                chi.append(-1)
                continue
            brk = np.nonzero(np.diff(v) != 1)[0]
            end = int(v[brk[0]]) if len(brk) else int(v[-1])
            clo.append(int(v[0]))
            chi.append(end)
        self.carry_lo = torch.tensor(clo, dtype=torch.long, device=self.device)
        self.carry_hi = torch.tensor(chi, dtype=torch.long, device=self.device)
        self.carry_start = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    # Reference, transformed by the per-env rigid offset.

    @property
    def gidx(self) -> torch.Tensor:
        return self.clip_off[self.clip] + self.time_steps

    def _xp(self, p: torch.Tensor) -> torch.Tensor:
        q = self.xf_q.view(-1, *([1] * (p.dim() - 2)), 4).expand(*p.shape[:-1], 4)
        t = self.xf_t.view(-1, *([1] * (p.dim() - 2)), 3)
        return quat_apply(q, p) + t

    def _xv(self, v: torch.Tensor) -> torch.Tensor:
        q = self.xf_q.view(-1, *([1] * (v.dim() - 2)), 4).expand(*v.shape[:-1], 4)
        return quat_apply(q, v)

    def _xq(self, r: torch.Tensor) -> torch.Tensor:
        q = self.xf_q.view(-1, *([1] * (r.dim() - 2)), 4).expand(*r.shape[:-1], 4)
        return quat_mul(q, r)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.m_joint_pos[self.gidx]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.m_joint_vel[self.gidx]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._xp(self.m_body_pos[self.gidx])

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._xq(self.m_body_quat[self.gidx])

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._xv(self.m_body_lin_vel[self.gidx])

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._xv(self.m_body_ang_vel[self.gidx])

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self._xp(self.m_body_pos[self.gidx, self.motion_anchor_body_index])

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self._xq(self.m_body_quat[self.gidx, self.motion_anchor_body_index])

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self._xv(self.m_body_lin_vel[self.gidx, self.motion_anchor_body_index])

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self._xv(self.m_body_ang_vel[self.gidx, self.motion_anchor_body_index])

    @property
    def box_ref_pos_w(self) -> torch.Tensor:
        return self._xp(self.m_box_pos[self.gidx])

    @property
    def box_ref_quat_w(self) -> torch.Tensor:
        return self._xq(self.m_box_quat[self.gidx])

    @property
    def box_ref_lin_vel_w(self) -> torch.Tensor:
        return self._xv(self.m_box_lin_vel[self.gidx])

    @property
    def ref_clearance(self) -> torch.Tensor:
        """Reference robot-box clearance at the current frame, m (negative = penetration)."""
        return self.m_clearance[self.gidx]

    @property
    def at_clip_end(self) -> torch.Tensor:
        return self.time_steps >= self.clip_len[self.clip] - 1

    def _update_metrics(self):
        super()._update_metrics()
        self.metrics["error_box_pos"] = torch.norm(
            self.box.data.root_link_pos_w - self.box_ref_pos_w, dim=-1
        )

    # Reset.

    def _sample_start(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        clip = self.valid_clips[torch.randint(0, len(self.valid_clips), (n,), device=self.device)]
        T = self.clip_len[clip]
        lo, hi = self.start_lo[clip], self.start_hi[clip]
        if self.cfg.sampling_mode == "start":
            t0 = lo
        else:
            t0 = lo + (torch.rand(n, device=self.device) * (hi - lo + 1)).long()
            t0 = torch.where(
                torch.rand(n, device=self.device) < self.cfg.start_frame_zero_prob, lo, t0)
        clo, chi = self.carry_lo[clip], self.carry_hi[clip]
        carry = (torch.rand(n, device=self.device) < self.cfg.carry_start_prob) & (clo >= 0)
        tc = clo + (torch.rand(n, device=self.device) * (chi - clo + 1)).long()
        t0 = torch.where(carry, tc, t0)
        self.carry_start[env_ids] = carry
        self.clip[env_ids] = clip
        self.time_steps[env_ids] = torch.minimum(t0, T - 2)

    def _resample_command(self, env_ids: torch.Tensor):
        self._sample_start(env_ids)
        n = len(env_ids)
        g0 = self.clip_off[self.clip[env_ids]] + self.time_steps[env_ids]
        origin = self._env.scene.env_origins[env_ids]

        lo = torch.tensor([self.cfg.box_offset_x[0], self.cfg.box_offset_y[0],
                           self.cfg.box_offset_yaw[0]], device=self.device)
        hi = torch.tensor([self.cfg.box_offset_x[1], self.cfg.box_offset_y[1],
                           self.cfg.box_offset_yaw[1]], device=self.device)
        off = sample_uniform(lo, hi, (n, 3), device=self.device)
        disp = torch.norm(off[:, :2], dim=-1) + off[:, 2].abs() * self.half_diag
        room = (self.m_clearance[g0] - self.cfg.offset_clearance_margin).clamp(min=0.0)
        scale = torch.where(disp > room, room / disp.clamp(min=1e-6), torch.ones_like(disp))
        off = off * scale[:, None]
        # Away offset: box resting and not touched in the replay -> push it along pelvis->box.
        eligible = (self.m_clearance[g0] > self.cfg.offset_clearance_margin) & (
            self.m_box_pos[g0, 2] < self.cfg.box_half_extents[2] + self.cfg.rest_tol_m
        )
        away = sample_uniform(self.cfg.box_offset_away[0], self.cfg.box_offset_away[1],
                              (n,), device=self.device) * eligible
        dirn = self.m_box_pos[g0, :2] - self.m_body_pos[g0, 0, :2]
        dirn = dirn / torch.norm(dirn, dim=-1, keepdim=True).clamp(min=1e-6)
        off[:, :2] += away[:, None] * dirn

        zero = torch.zeros(n, device=self.device)
        q_e = quat_from_euler_xyz(zero, zero, off[:, 2])
        c = self.m_box_pos[g0].clone()
        c[:, 2] = 0.0
        d = torch.cat([off[:, :2], zero[:, None]], -1)
        t_e = c + d - quat_apply(q_e, c) + origin
        self.xf_q[env_ids] = q_e
        self.xf_t[env_ids] = t_e
        self.metrics["box_offset_applied_m"][env_ids] = torch.norm(off[:, :2], dim=-1)
        self.metrics["box_offset_scale"][env_ids] = scale
        self.metrics["box_offset_away_m"][env_ids] = away

        # Box at E * ref_box(t0).
        box_pos = quat_apply(q_e, self.m_box_pos[g0]) + t_e
        box_quat = quat_mul(q_e, self.m_box_quat[g0])
        box_lin_vel = quat_apply(q_e, self.m_box_lin_vel[g0])
        box_ang_vel = quat_apply(q_e, self.m_box_ang_vel[g0])

        # Robot at ref_robot(t0) + env origin (not offset), plus mjlab tracking noise.
        ref_root_pos = self.m_body_pos[g0, 0] + origin
        root_ori = self.m_body_quat[g0, 0].clone()
        root_lin_vel = self.m_body_lin_vel[g0, 0].clone()
        root_ang_vel = self.m_body_ang_vel[g0, 0].clone()
        keys = ("x", "y", "z", "roll", "pitch", "yaw")
        r = torch.tensor([self.cfg.pose_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
        s = sample_uniform(r[:, 0], r[:, 1], (n, 6), device=self.device)
        dq = quat_from_euler_xyz(s[:, 3], s[:, 4], s[:, 5])
        root_pos = ref_root_pos + s[:, 0:3]
        root_ori = quat_mul(dq, root_ori)
        r = torch.tensor([self.cfg.velocity_range.get(k, (0.0, 0.0)) for k in keys], device=self.device)
        sv = sample_uniform(r[:, 0], r[:, 1], (n, 6), device=self.device)
        joint_noise = sample_uniform(
            self.cfg.joint_position_range[0], self.cfg.joint_position_range[1],
            (n, self.m_joint_pos.shape[1]), device=self.device,
        )
        # Box touched or off the floor at t0: root pose/vel noise is a rigid perturbation of
        # robot + box about the pelvis; no joint noise.
        coupled = (self.m_clearance[g0] <= self.cfg.offset_clearance_margin) | (
            self.m_box_pos[g0, 2] >= self.cfg.box_half_extents[2] + self.cfg.rest_tol_m
        )
        cm = coupled[:, None]
        root_lin_vel = torch.where(cm, quat_apply(dq, root_lin_vel), root_lin_vel) + sv[:, :3]
        root_ang_vel = torch.where(cm, quat_apply(dq, root_ang_vel), root_ang_vel) + sv[:, 3:]
        rb_pos = quat_apply(dq, box_pos - ref_root_pos) + root_pos
        rb_lin = (quat_apply(dq, box_lin_vel) + sv[:, :3]
                  + torch.cross(sv[:, 3:], rb_pos - root_pos, dim=-1))
        box_pos = torch.where(cm, rb_pos, box_pos)
        box_quat = torch.where(cm, quat_mul(dq, box_quat), box_quat)
        box_lin_vel = torch.where(cm, rb_lin, box_lin_vel)
        box_ang_vel = torch.where(cm, quat_apply(dq, box_ang_vel) + sv[:, 3:], box_ang_vel)
        joint_pos = self.m_joint_pos[g0] + joint_noise * (~cm)
        self.metrics["reset_coupled"][env_ids] = coupled.float()

        self.box.write_root_state_to_sim(
            torch.cat([box_pos, box_quat, box_lin_vel, box_ang_vel], -1), env_ids=env_ids)
        self.box.reset(env_ids=env_ids)
        self._write_reference_state_to_sim(
            env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel,
            joint_pos, self.m_joint_vel[g0],
        )

    def _update_command(self):
        self.time_steps = torch.minimum(self.time_steps + 1, self.clip_len[self.clip] - 1)
        self.update_relative_body_poses()

    def create_gui(self, *args, **kwargs) -> None:
        pass

    def apply_gui_reset(self, env_ids: torch.Tensor) -> bool:
        return False


@dataclass(kw_only=True)
class MultiClipMotionCommandCfg(CommandTermCfg):
    motion_files: tuple[str, ...]
    anchor_body_name: str
    body_names: tuple[str, ...]
    entity_name: str = "robot"
    box_entity_name: str = "box"
    box_half_extents: tuple[float, float, float] = (0.168, 0.168, 0.170)
    sampling_mode: Literal["random", "start"] = "random"
    start_frame_zero_prob: float = 0.25
    min_remaining_frames: int = 50
    drop_clips_without_pregrasp: bool = False
    carry_start_prob: float = 0.0
    carry_min_lift_m: float = 0.10
    box_offset_x: tuple[float, float] = (0.0, 0.0)
    box_offset_y: tuple[float, float] = (0.0, 0.0)
    box_offset_yaw: tuple[float, float] = (0.0, 0.0)
    offset_clearance_margin: float = 0.02
    box_offset_away: tuple[float, float] = (0.0, 0.0)
    rest_tol_m: float = 0.02
    pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    joint_position_range: tuple[float, float] = (0.0, 0.0)
    viz: MotionCommandCfg.VizCfg = field(default_factory=MotionCommandCfg.VizCfg)

    def build(self, env: ManagerBasedRlEnv) -> MultiClipMotionCommand:
        return MultiClipMotionCommand(self, env)


def deg2rad(r: tuple[float, float]) -> tuple[float, float]:
    return (math.radians(r[0]), math.radians(r[1]))

"""Multi-clip motion command with a box; the reference is anchored to the box.

Subclasses mjlab's MotionCommand so the tracking rewards, observations and
terminations (which read body_pos_w, anchor_*, body_*_relative_w, robot_*) work
unchanged. Differences from the single-clip command:

- N clips on the GPU, one sampled per episode (uniform, or clip_weights set
  by the ClipSampling curriculum term). The start frame lies in the
  clip's pre-grasp window (before the first reference robot-box contact, box at
  rest): the window's first frame with probability start_frame_zero_prob, else
  uniform in the window. With carry_start_prob the start is instead uniform in
  the clip's carry window (reference box center > rest + carry_min_lift_m), and
  carry_start marks those episodes. With prelift_start_prob (of all resets) the
  start is uniform in the pre-lift window [onset - prelift_window_s, onset],
  onset = first frame the reference box lowest corner exceeds prelift_onset_m;
  prelift_start marks them, with no box offset. midtask_start = carry or
  pre-lift start.
- Per-clip playback rate factor clip_rate (base clip name -> factor, all D4
  variants), multiplied into the per-episode rate.
- A per-env rigid transform E = (yaw q_e, translation t_e) is applied to the
  whole reference (robot and box): a box offset (dx, dy, dyaw about the
  start-frame box xy) plus the env origin.
- The box spawns at E * ref_box(t0) and the robot at ref_robot(t0), so only
  the box is offset. (dx, dy, dyaw) is scaled down to fit the replay clearance
  box_clearance(t0) so robot and box do not intersect. If the box rests
  untouched at t0, an extra "away" shift along the reference pelvis-to-box
  direction is added, so the robot has to approach.
- Reset noise: if the box is touched (clearance <= margin) or off the floor at
  t0, the root pose and velocity noise is applied rigidly to robot and box
  together, with no joint noise; a touched box at rest keeps its reference
  velocity.
- No wrap-around: the clip end is a time_out termination (motion_end).
- Playback rate r per episode: a float phase advances by r per step, the frame
  is round(phase), and reference velocities are scaled by r.
  r ~ U(1 - L * rate_dev[0], 1 + L * rate_dev[1]) and the box offset ranges
  lerp from box_offset_* (L = 0) to robust_box_offset_* (L = 1), with L =
  robust_level set by the robustness curriculum. At L = 0, r = 1 and no extra
  random numbers are drawn, which keeps the fixed-rate behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_from_euler_xyz,
    quat_mul,
    sample_uniform,
)
import numpy as np
import torch

from boxcarry.data.diplo import DIPLO_BODIES, DIPLO_JOINTS

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_CLIP_KEYS = (
    "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w",
    "body_ang_vel_w", "object_pos_w", "object_quat_w", "object_lin_vel_w",
    "object_ang_vel_w", "box_clearance",
)
_METRICS = (
    "error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel",
    "error_anchor_ang_vel", "error_body_pos", "error_body_rot",
    "error_joint_pos", "error_joint_vel", "error_box_pos",
    "box_offset_applied_m", "box_offset_scale", "box_offset_away_m",
    "reset_coupled", "rate",
)
_POSE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")


class MultiClipMotionCommand(MotionCommand):
    """Box-anchored reference over many clips; see the module docstring."""

    cfg: MultiClipMotionCommandCfg

    def __init__(self, cfg: MultiClipMotionCommandCfg, env: ManagerBasedRlEnv):
        CommandTerm.__init__(self, cfg, env)
        self.robot = env.scene[cfg.entity_name]
        self.box = env.scene[cfg.box_entity_name]
        if tuple(self.robot.joint_names) != DIPLO_JOINTS:
            raise RuntimeError("entity joint order != DiPLO joint order")
        if tuple(self.robot.body_names) != DIPLO_BODIES:
            raise RuntimeError("entity body order != DiPLO body order")
        self.robot_anchor_body_index = self.robot.body_names.index(
            cfg.anchor_body_name)
        self.motion_anchor_body_index = cfg.body_names.index(
            cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(cfg.body_names, preserve_order=True)[0],
            dtype=torch.long, device=self.device,
        )
        self._load(cfg.motion_files)
        assert cfg.carry_start_prob + cfg.prelift_start_prob <= 1.0
        # Slowest playback from the earliest start must reach the clip end.
        valid = self.valid_clips
        remaining = (self.clip_len[valid] - 1 - self.start_lo[valid]).float()
        rate_min = (1.0 - cfg.rate_dev[0]) * self.clip_rate[valid]
        need = (remaining / rate_min).max().item()
        if need > env.max_episode_length:
            raise ValueError(f"episode {env.max_episode_length} steps < "
                             f"{need:.0f} steps to the slowest clip end")

        n = self.num_envs
        dev = self.device
        self.clip = torch.zeros(n, dtype=torch.long, device=dev)
        self.time_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.phase = torch.zeros(n, device=dev)
        self.rate = torch.ones(n, device=dev)
        self.robust_level = 0.0
        # Probabilities over valid_clips (ClipSampling); None = uniform.
        self.clip_weights: torch.Tensor | None = None
        self.xf_q = torch.zeros(n, 4, device=dev)
        self.xf_q[:, 0] = 1.0
        self.xf_t = env.scene.env_origins.clone()
        n_bodies = len(cfg.body_names)
        self.body_pos_relative_w = torch.zeros(n, n_bodies, 3, device=dev)
        self.body_quat_relative_w = torch.zeros(n, n_bodies, 4, device=dev)
        self.body_quat_relative_w[:, :, 0] = 1.0
        self.half_diag = float(np.hypot(*cfg.box_half_extents[:2]))
        for k in _METRICS:
            self.metrics[k] = torch.zeros(n, device=dev)
        self._ghost_model = None
        self._ghost_color = np.array(cfg.viz.ghost_color, dtype=np.float32)

    def _load(self, files: tuple[str, ...]) -> None:
        """Concatenates all clips; clip c starts at row clip_off[c]."""
        if not files:
            raise ValueError("no motion files")
        acc: dict[str, list[np.ndarray]] = {k: [] for k in _CLIP_KEYS}
        lengths = []
        for f in files:
            clip = np.load(f)
            fps = float(clip["fps"][0])
            assert fps == 1.0 / self._env.step_dt, (f, clip["fps"])
            assert clip["joint_pos"].shape[1] == len(DIPLO_JOINTS), f
            assert clip["body_pos_w"].shape[1] == len(DIPLO_BODIES), f
            n_frames = clip["joint_pos"].shape[0]
            for k in _CLIP_KEYS:
                assert clip[k].shape[0] == n_frames, (f, k)
                acc[k].append(clip[k])
            lengths.append(n_frames)

        def cat(key: str, bodies: np.ndarray | None = None) -> torch.Tensor:
            a = np.concatenate(acc[key], 0)
            if bodies is not None:
                a = a[:, bodies]
            return torch.tensor(a, dtype=torch.float32, device=self.device)

        bodies = self.body_indexes.cpu().numpy()
        self.m_joint_pos = cat("joint_pos")
        self.m_joint_vel = cat("joint_vel")
        self.m_body_pos = cat("body_pos_w", bodies)
        self.m_body_quat = cat("body_quat_w", bodies)
        self.m_body_lin_vel = cat("body_lin_vel_w", bodies)
        self.m_body_ang_vel = cat("body_ang_vel_w", bodies)
        self.m_box_pos = cat("object_pos_w")
        self.m_box_quat = cat("object_quat_w")
        self.m_box_lin_vel = cat("object_lin_vel_w")
        self.m_box_ang_vel = cat("object_ang_vel_w")
        self.m_clearance = cat("box_clearance")
        self.clip_len = torch.tensor(
            lengths, dtype=torch.long, device=self.device)
        self.clip_off = torch.cumsum(self.clip_len, 0) - self.clip_len
        self.num_clips = len(lengths)
        self._pregrasp_windows(files, acc)
        self._carry_windows(acc)
        self._prelift_windows(acc)
        self.clip_rate = torch.ones(self.num_clips, device=self.device)
        for i, f in enumerate(files):
            base = Path(f).stem.split("__")[0]
            for key, factor in self.cfg.clip_rate.items():
                if base in (key, f"{key}_original"):
                    self.clip_rate[i] = float(factor)

    def _pregrasp_windows(
        self, files: tuple[str, ...], acc: dict[str, list[np.ndarray]]
    ) -> None:
        """Per clip [lo, hi]: box at rest, before clearance first <= margin."""
        margin = self.cfg.offset_clearance_margin
        rest = self.cfg.box_half_extents[2] + self.cfg.rest_tol_m
        lo, hi, bad = [], [], []
        clips = zip(
            files, acc["box_clearance"], acc["object_pos_w"], strict=True)
        for f, clearance, box_pos in clips:
            hit = np.nonzero(clearance <= margin)[0]
            first_contact = int(hit[0]) if len(hit) else len(clearance)
            first_contact = min(
                first_contact, len(clearance) - self.cfg.min_remaining_frames)
            frames = np.nonzero(box_pos[:max(first_contact, 0), 2] < rest)[0]
            if len(frames) == 0:
                bad.append(f)
                lo.append(-1)
                hi.append(-1)
                continue
            assert np.all(np.diff(frames) == 1), (f, frames)
            lo.append(int(frames[0]))
            hi.append(int(frames[-1]))
        self.clips_without_pregrasp = bad
        if bad and not self.cfg.drop_clips_without_pregrasp:
            raise RuntimeError(
                f"{len(bad)} clips have no pre-grasp start frame: {bad}")
        self.start_lo = torch.tensor(lo, dtype=torch.long, device=self.device)
        self.start_hi = torch.tensor(hi, dtype=torch.long, device=self.device)
        self.valid_clips = torch.nonzero(self.start_lo >= 0).squeeze(-1)
        if len(self.valid_clips) == 0:
            raise RuntimeError("no clip has a pre-grasp start frame")

    def _carry_windows(self, acc: dict[str, list[np.ndarray]]) -> None:
        """Per clip [lo, hi]: first run of frames with the box center lifted."""
        rest = self.cfg.box_half_extents[2] + self.cfg.rest_tol_m
        lift_z = rest - self.cfg.rest_tol_m + self.cfg.carry_min_lift_m
        lo, hi = [], []
        for box_pos in acc["object_pos_w"]:
            last = len(box_pos) - self.cfg.min_remaining_frames
            frames = np.nonzero(box_pos[:max(last, 0), 2] > lift_z)[0]
            if len(frames) == 0:
                lo.append(-1)
                hi.append(-1)
                continue
            breaks = np.nonzero(np.diff(frames) != 1)[0]
            end = int(frames[breaks[0]]) if len(breaks) else int(frames[-1])
            lo.append(int(frames[0]))
            hi.append(end)
        self.carry_lo = torch.tensor(lo, dtype=torch.long, device=self.device)
        self.carry_hi = torch.tensor(hi, dtype=torch.long, device=self.device)
        self.carry_start = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device)

    def _prelift_windows(self, acc: dict[str, list[np.ndarray]]) -> None:
        """Per clip [lo, hi]: prelift_window_s up to the reference lift onset."""
        half = np.asarray(self.cfg.box_half_extents)
        span = round(self.cfg.prelift_window_s / self._env.step_dt)
        lo, hi = [], []
        for box_pos, box_quat in zip(
                acc["object_pos_w"], acc["object_quat_w"], strict=True):
            w, x, y, z = box_quat.T
            rot_z = np.stack([2 * (x * z - w * y), 2 * (y * z + w * x),
                              1 - 2 * (x * x + y * y)], -1)
            low = box_pos[:, 2] - np.abs(rot_z) @ half
            last = len(box_pos) - self.cfg.min_remaining_frames
            up = np.nonzero(low[:max(last, 0)] > self.cfg.prelift_onset_m)[0]
            if len(up) == 0:
                lo.append(-1)
                hi.append(-1)
                continue
            lo.append(max(int(up[0]) - span, 0))
            hi.append(int(up[0]))
        self.prelift_lo = torch.tensor(
            lo, dtype=torch.long, device=self.device)
        self.prelift_hi = torch.tensor(
            hi, dtype=torch.long, device=self.device)
        self.prelift_start = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device)

    @property
    def midtask_start(self) -> torch.Tensor:
        """Carry or pre-lift start (excluded from *_pg metrics and curricula)."""
        return self.carry_start | self.prelift_start

    # Reference, transformed by the per-env rigid offset.

    @property
    def gidx(self) -> torch.Tensor:
        """Row of the current frame in the concatenated clip arrays."""
        return self.clip_off[self.clip] + self.time_steps

    def _xf_quat(self, x: torch.Tensor) -> torch.Tensor:
        """Per-env offset rotation broadcast to x's leading dims."""
        shape = (-1, *([1] * (x.dim() - 2)), 4)
        return self.xf_q.view(shape).expand(*x.shape[:-1], 4)

    def _xp(self, p: torch.Tensor) -> torch.Tensor:
        t = self.xf_t.view(-1, *([1] * (p.dim() - 2)), 3)
        return quat_apply(self._xf_quat(p), p) + t

    def _xv(self, v: torch.Tensor) -> torch.Tensor:
        return quat_apply(self._xf_quat(v), v)

    def _xq(self, r: torch.Tensor) -> torch.Tensor:
        return quat_mul(self._xf_quat(r), r)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.m_joint_pos[self.gidx]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.m_joint_vel[self.gidx] * self.rate[:, None]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._xp(self.m_body_pos[self.gidx])

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._xq(self.m_body_quat[self.gidx])

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        vel = self._xv(self.m_body_lin_vel[self.gidx])
        return vel * self.rate[:, None, None]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        vel = self._xv(self.m_body_ang_vel[self.gidx])
        return vel * self.rate[:, None, None]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        anchor = self.motion_anchor_body_index
        return self._xp(self.m_body_pos[self.gidx, anchor])

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        anchor = self.motion_anchor_body_index
        return self._xq(self.m_body_quat[self.gidx, anchor])

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        anchor = self.motion_anchor_body_index
        vel = self._xv(self.m_body_lin_vel[self.gidx, anchor])
        return vel * self.rate[:, None]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        anchor = self.motion_anchor_body_index
        vel = self._xv(self.m_body_ang_vel[self.gidx, anchor])
        return vel * self.rate[:, None]

    @property
    def box_ref_pos_w(self) -> torch.Tensor:
        return self._xp(self.m_box_pos[self.gidx])

    @property
    def box_ref_quat_w(self) -> torch.Tensor:
        return self._xq(self.m_box_quat[self.gidx])

    @property
    def box_ref_lin_vel_w(self) -> torch.Tensor:
        return self._xv(self.m_box_lin_vel[self.gidx]) * self.rate[:, None]

    @property
    def ref_clearance(self) -> torch.Tensor:
        """Reference robot-box clearance now, m (negative means overlap)."""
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

    def set_robust_level(self, level: float) -> None:
        """Sets L, clamped to [0, 1]; takes effect at the next reset."""
        self.robust_level = float(min(max(level, 0.0), 1.0))

    def _lerp_range(
        self,
        base: tuple[float, float],
        robust: tuple[float, float] | None,
    ) -> tuple[float, float]:
        if robust is None:
            return base
        level = self.robust_level
        return (base[0] + level * (robust[0] - base[0]),
                base[1] + level * (robust[1] - base[1]))

    def rate_range(self) -> tuple[float, float]:
        """Current playback-rate sampling range (lo, hi)."""
        level = self.robust_level
        return (1.0 - level * self.cfg.rate_dev[0],
                1.0 + level * self.cfg.rate_dev[1])

    def _sample_rate(self, n: int) -> torch.Tensor:
        lo, hi = self.rate_range()
        if lo == 1.0 and hi == 1.0:
            return torch.ones(n, device=self.device)
        return lo + (hi - lo) * torch.rand(n, device=self.device)

    def _box_at_rest(self, rows: torch.Tensor) -> torch.Tensor:
        rest_z = self.cfg.box_half_extents[2] + self.cfg.rest_tol_m
        return self.m_box_pos[rows, 2] < rest_z

    def _sample_start(self, env_ids: torch.Tensor) -> None:
        """Samples clip, start frame, start flags and rate for env_ids."""
        n = len(env_ids)
        dev = self.device
        if self.clip_weights is None:
            pick = torch.randint(0, len(self.valid_clips), (n,), device=dev)
        else:
            pick = torch.multinomial(self.clip_weights, n, replacement=True)
        clip = self.valid_clips[pick]
        n_frames = self.clip_len[clip]
        lo, hi = self.start_lo[clip], self.start_hi[clip]
        if self.cfg.sampling_mode == "start":
            t0 = lo
        else:
            t0 = lo + (torch.rand(n, device=dev) * (hi - lo + 1)).long()
            first = torch.rand(n, device=dev) < self.cfg.start_frame_zero_prob
            t0 = torch.where(first, lo, t0)
        carry_lo, carry_hi = self.carry_lo[clip], self.carry_hi[clip]
        carry = ((torch.rand(n, device=dev) < self.cfg.carry_start_prob)
                 & (carry_lo >= 0))
        span = carry_hi - carry_lo + 1
        t_carry = carry_lo + (torch.rand(n, device=dev) * span).long()
        t0 = torch.where(carry, t_carry, t0)
        prelift = torch.zeros_like(carry)
        p_pre = self.cfg.prelift_start_prob
        if p_pre > 0.0:
            # Conditional on not carry, so prelift_start_prob is of all resets.
            p_cond = p_pre / max(1.0 - self.cfg.carry_start_prob, 1e-6)
            pre_lo, pre_hi = self.prelift_lo[clip], self.prelift_hi[clip]
            prelift = (~carry & (pre_lo >= 0)
                       & (torch.rand(n, device=dev) < p_cond))
            t_pre = pre_lo + (
                torch.rand(n, device=dev) * (pre_hi - pre_lo + 1)).long()
            t0 = torch.where(prelift, t_pre, t0)
        self.carry_start[env_ids] = carry
        self.prelift_start[env_ids] = prelift
        self.clip[env_ids] = clip
        self.time_steps[env_ids] = torch.minimum(t0, n_frames - 2)
        self.phase[env_ids] = self.time_steps[env_ids].float()
        self.rate[env_ids] = self._sample_rate(n) * self.clip_rate[clip]
        self.metrics["rate"][env_ids] = self.rate[env_ids]

    def _sample_box_offset(
        self, env_ids: torch.Tensor, rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Samples the per-env rigid transform E and stores it in xf_q, xf_t.

        Args:
            env_ids: Envs being reset.
            rows: Start-frame rows in the clip arrays, one per env.

        Returns:
            (q_e, t_e), the yaw quaternion and translation of E.
        """
        n = len(env_ids)
        dev = self.device
        cfg = self.cfg
        origin = self._env.scene.env_origins[env_ids]
        off_x = self._lerp_range(cfg.box_offset_x, cfg.robust_box_offset_x)
        off_y = self._lerp_range(cfg.box_offset_y, cfg.robust_box_offset_y)
        off_yaw = self._lerp_range(
            cfg.box_offset_yaw, cfg.robust_box_offset_yaw)
        off_away = self._lerp_range(
            cfg.box_offset_away, cfg.robust_box_offset_away)
        lo = torch.tensor([off_x[0], off_y[0], off_yaw[0]], device=dev)
        hi = torch.tensor([off_x[1], off_y[1], off_yaw[1]], device=dev)
        off = sample_uniform(lo, hi, (n, 3), device=dev)
        disp = torch.norm(off[:, :2], dim=-1) + off[:, 2].abs() * self.half_diag
        clearance = self.m_clearance[rows]
        room = (clearance - cfg.offset_clearance_margin).clamp(min=0.0)
        scale = torch.where(
            disp > room, room / disp.clamp(min=1e-6), torch.ones_like(disp))
        off = off * scale[:, None]
        off = off * (~self.prelift_start[env_ids])[:, None]
        # Untouched resting box: push it away along pelvis->box so the robot
        # has to approach.
        eligible = ((clearance > cfg.offset_clearance_margin)
                    & self._box_at_rest(rows))
        away = sample_uniform(off_away[0], off_away[1], (n,), device=dev)
        away = away * eligible * ~self.prelift_start[env_ids]
        direction = self.m_box_pos[rows, :2] - self.m_body_pos[rows, 0, :2]
        direction = direction / torch.norm(
            direction, dim=-1, keepdim=True).clamp(min=1e-6)
        off[:, :2] += away[:, None] * direction

        zero = torch.zeros(n, device=dev)
        q_e = quat_from_euler_xyz(zero, zero, off[:, 2])
        center = self.m_box_pos[rows].clone()
        center[:, 2] = 0.0
        shift = torch.cat([off[:, :2], zero[:, None]], -1)
        t_e = center + shift - quat_apply(q_e, center) + origin
        self.xf_q[env_ids] = q_e
        self.xf_t[env_ids] = t_e
        self.metrics["box_offset_applied_m"][env_ids] = torch.norm(
            off[:, :2], dim=-1)
        self.metrics["box_offset_scale"][env_ids] = scale
        self.metrics["box_offset_away_m"][env_ids] = away
        return q_e, t_e

    def _resample_command(self, env_ids: torch.Tensor):
        self._sample_start(env_ids)
        n = len(env_ids)
        dev = self.device
        cfg = self.cfg
        rows = self.clip_off[self.clip[env_ids]] + self.time_steps[env_ids]
        origin = self._env.scene.env_origins[env_ids]
        q_e, t_e = self._sample_box_offset(env_ids, rows)

        # Box at E * ref_box(t0).
        box_pos = quat_apply(q_e, self.m_box_pos[rows]) + t_e
        box_quat = quat_mul(q_e, self.m_box_quat[rows])
        rate = self.rate[env_ids][:, None]
        box_lin_vel = quat_apply(q_e, self.m_box_lin_vel[rows]) * rate
        box_ang_vel = quat_apply(q_e, self.m_box_ang_vel[rows]) * rate

        # Robot at ref_robot(t0) + env origin (not offset), plus tracking noise.
        ref_root_pos = self.m_body_pos[rows, 0] + origin
        root_ori = self.m_body_quat[rows, 0].clone()
        root_lin_vel = self.m_body_lin_vel[rows, 0] * rate
        root_ang_vel = self.m_body_ang_vel[rows, 0] * rate
        pose_rng = torch.tensor(
            [cfg.pose_range.get(k, (0.0, 0.0)) for k in _POSE_KEYS], device=dev)
        pose_noise = sample_uniform(
            pose_rng[:, 0], pose_rng[:, 1], (n, 6), device=dev)
        dq = quat_from_euler_xyz(
            pose_noise[:, 3], pose_noise[:, 4], pose_noise[:, 5])
        root_pos = ref_root_pos + pose_noise[:, 0:3]
        root_ori = quat_mul(dq, root_ori)
        vel_rng = torch.tensor(
            [cfg.velocity_range.get(k, (0.0, 0.0)) for k in _POSE_KEYS],
            device=dev)
        vel_noise = sample_uniform(
            vel_rng[:, 0], vel_rng[:, 1], (n, 6), device=dev)
        joint_noise = sample_uniform(
            cfg.joint_position_range[0], cfg.joint_position_range[1],
            (n, self.m_joint_pos.shape[1]), device=dev,
        )
        lin_noise, ang_noise = vel_noise[:, :3], vel_noise[:, 3:]
        # Box touched or off the floor at t0: perturb robot and box rigidly
        # about the pelvis so their relative pose stays the reference's, and
        # skip joint noise.
        coupled = ((self.m_clearance[rows] <= cfg.offset_clearance_margin)
                   | ~self._box_at_rest(rows))
        cm = coupled[:, None]
        root_lin_vel = torch.where(
            cm, quat_apply(dq, root_lin_vel), root_lin_vel) + lin_noise
        root_ang_vel = torch.where(
            cm, quat_apply(dq, root_ang_vel), root_ang_vel) + ang_noise
        rigid_pos = quat_apply(dq, box_pos - ref_root_pos) + root_pos
        rigid_lin = (quat_apply(dq, box_lin_vel) + lin_noise
                     + torch.cross(ang_noise, rigid_pos - root_pos, dim=-1))
        box_pos = torch.where(cm, rigid_pos, box_pos)
        box_quat = torch.where(cm, quat_mul(dq, box_quat), box_quat)
        # A box resting on the floor (coupled pre-lift starts) keeps its
        # reference velocity: rigid z/roll/pitch noise would pop it off.
        cm_moving = (coupled & ~self._box_at_rest(rows))[:, None]
        box_lin_vel = torch.where(cm_moving, rigid_lin, box_lin_vel)
        box_ang_vel = torch.where(
            cm_moving, quat_apply(dq, box_ang_vel) + ang_noise, box_ang_vel)
        joint_pos = self.m_joint_pos[rows] + joint_noise * (~cm)
        self.metrics["reset_coupled"][env_ids] = coupled.float()

        self.box.write_root_state_to_sim(
            torch.cat([box_pos, box_quat, box_lin_vel, box_ang_vel], -1),
            env_ids=env_ids)
        self.box.reset(env_ids=env_ids)
        self._write_reference_state_to_sim(
            env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel,
            joint_pos, self.m_joint_vel[rows] * rate,
        )

    def _update_command(self):
        last = (self.clip_len[self.clip] - 1).float()
        self.phase = torch.minimum(self.phase + self.rate, last)
        self.time_steps = torch.floor(self.phase + 0.5).long()
        self.update_relative_body_poses()

    def create_gui(self, *args, **kwargs) -> None:
        pass

    def apply_gui_reset(self, env_ids: torch.Tensor) -> bool:
        return False


@dataclass(kw_only=True)
class MultiClipMotionCommandCfg(CommandTermCfg):
    """Cfg of MultiClipMotionCommand; fields are described in the module doc."""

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
    prelift_start_prob: float = 0.0
    prelift_window_s: float = 0.5
    prelift_onset_m: float = 0.02
    clip_rate: dict[str, float] = field(default_factory=dict)
    box_offset_x: tuple[float, float] = (0.0, 0.0)
    box_offset_y: tuple[float, float] = (0.0, 0.0)
    box_offset_yaw: tuple[float, float] = (0.0, 0.0)
    offset_clearance_margin: float = 0.02
    box_offset_away: tuple[float, float] = (0.0, 0.0)
    rest_tol_m: float = 0.02
    pose_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    velocity_range: dict[str, tuple[float, float]] = field(default_factory=dict)
    joint_position_range: tuple[float, float] = (0.0, 0.0)
    # Ranges at robustness level L = 1 (RobustnessCurriculum).
    rate_dev: tuple[float, float] = (0.0, 0.0)
    robust_box_offset_x: tuple[float, float] | None = None
    robust_box_offset_y: tuple[float, float] | None = None
    robust_box_offset_yaw: tuple[float, float] | None = None
    robust_box_offset_away: tuple[float, float] | None = None
    viz: MotionCommandCfg.VizCfg = field(
        default_factory=MotionCommandCfg.VizCfg)

    def build(self, env: ManagerBasedRlEnv) -> MultiClipMotionCommand:
        return MultiClipMotionCommand(self, env)


def deg2rad(r: tuple[float, float]) -> tuple[float, float]:
    """Converts a (lo, hi) range from degrees to radians."""
    return (math.radians(r[0]), math.radians(r[1]))

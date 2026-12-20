"""Multi-clip fridge motion command: reference in the fridge frame F.

Subclasses mjlab's MotionCommand so the tracking rewards, observations and
terminations work unchanged.

- N clips on GPU, one per episode. time_steps runs past the clip:
  frame = min(time_steps, T - 1) is the reference shown; time_steps > T - 1 is
  the free phase (free_steps long), where the reference holds the last frame.
  The episode ends at time_steps = T - 1 + free_steps (motion_end).
- Per-env rigid transform E (yaw q_e about the hinge axis, translation t_e
  including the env origin): the fridge (mocap root) is placed at E and every
  reference quantity is E applied to the clip.
- Pre-contact start: frame 0, door closed at rest, robot at ref(0) + env origin
  (not E), root velocity noise. Mid-task start (midtask_start_prob): frame
  uniform in the reference contact window, robot at E * ref(t0), door at the
  reference angle/velocity, no noise.
- Episode tracker (track()): latched per-episode door/hand facts, updated once
  per env step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.managers import CommandTerm, CommandTermCfg
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_apply_inverse,
    quat_from_euler_xyz,
    quat_mul,
    sample_uniform,
)

from fridge.assets.fridge import DOOR_JOINT, HANDLE_SITE, FridgeParams
from fridge.assets.seal import Q1
from fridge.tasks.joints import G1_BODIES, G1_JOINTS
from fridge.tasks.links import HAND_GEOMS

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_NPZ_KEYS = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
             "body_lin_vel_w", "body_ang_vel_w", "door_angle", "door_vel")
_VELOCITY_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")
_METRIC_KEYS = (
    "error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel",
    "error_anchor_ang_vel", "error_body_pos", "error_body_rot",
    "error_joint_pos", "error_joint_vel", "error_door_angle", "midtask_start",
    "placement_xy_m",
)


def _yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros_like(yaw)
    return quat_from_euler_xyz(zero, zero, yaw)


class FridgeMotionCommand(MotionCommand):
    """Clip reference placed by E, door state and the per-episode tracker."""

    cfg: FridgeMotionCommandCfg

    def __init__(self, cfg: FridgeMotionCommandCfg, env: ManagerBasedRlEnv):
        CommandTerm.__init__(self, cfg, env)
        self.robot = env.scene[cfg.entity_name]
        self.fridge = env.scene[cfg.fridge_entity_name]
        if tuple(self.robot.joint_names) != G1_JOINTS:
            raise RuntimeError("entity joint order != npz joint order")
        if tuple(self.robot.body_names) != G1_BODIES:
            raise RuntimeError("entity body order != npz body order")
        if tuple(self.fridge.joint_names) != (DOOR_JOINT,):
            raise RuntimeError(
                f"fridge joints {self.fridge.joint_names} != ({DOOR_JOINT},)")
        self.robot_anchor_body_index = self.robot.body_names.index(
            cfg.anchor_body_name)
        self.motion_anchor_body_index = cfg.body_names.index(
            cfg.anchor_body_name)
        self.body_indexes = torch.tensor(
            self.robot.find_bodies(cfg.body_names, preserve_order=True)[0],
            dtype=torch.long, device=self.device,
        )
        self.hand_geom_idx = torch.tensor(
            self.robot.find_geoms(HAND_GEOMS, preserve_order=True)[0],
            dtype=torch.long, device=self.device)
        self.handle_site_idx = self.fridge.find_sites((HANDLE_SITE,))[0][0]
        self.free_steps = int(round(cfg.free_phase_s / env.step_dt))
        self._geometry(cfg.fridge_params or FridgeParams())
        self._load(cfg.motion_files)

        n = self.num_envs

        def zeros(dtype=torch.float) -> torch.Tensor:
            return torch.zeros(n, dtype=dtype, device=self.device)

        self.clip = zeros(torch.long)
        self.time_steps = zeros(torch.long)
        self.xf_q = torch.zeros(n, 4, device=self.device)
        self.xf_q[:, 0] = 1.0
        self.xf_t = env.scene.env_origins.clone()
        self.place = torch.zeros(n, 3, device=self.device)  # dx, dy, dyaw
        self.handle_dz = zeros()  # Written by the handle_height DR event.
        self.midtask = zeros(torch.bool)
        num_bodies = len(cfg.body_names)
        self.body_pos_relative_w = torch.zeros(
            n, num_bodies, 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(
            n, num_bodies, 4, device=self.device)
        self.body_quat_relative_w[:, :, 0] = 1.0
        # Episode tracker.
        self._stamp = -1
        self.door_max = zeros()
        self.door_max_prev = zeros()
        self.touched = zeros(torch.bool)
        self.reached = zeros(torch.bool)
        self.hooked = zeros(torch.bool)
        for key in _METRIC_KEYS:
            self.metrics[key] = torch.zeros(n, device=self.device)
        self._ghost_model = None
        self._ghost_color = np.array(cfg.viz.ghost_color, dtype=np.float32)

    # Geometry in the door frame D (= F at q = 0).

    def _geometry(self, params: FridgeParams) -> None:
        face = float(params.geometry["lower_door"]["max"][0])
        bar_x = face + params.handle_gap + params.handle_bar_radius
        z0 = params.handle_center_z - params.handle_length / 2
        z1 = params.handle_center_z + params.handle_length / 2
        y = -params.handle_dist
        gap_y = self.cfg.gap_y_half_m
        self.handle_dist = params.handle_dist
        self.site_D = torch.tensor(
            [bar_x, y, params.grasp_z], device=self.device)
        self.hook_D = torch.tensor(
            [face + params.handle_gap / 2, y, params.grasp_z],
            device=self.device)
        # Handle gap box, same as retarget.py retreat_needed: face < x < bar
        # outer surface, |y + handle_dist| < gap_y_half, z within the bar.
        self.gap_lo = torch.tensor([face, y - gap_y, z0], device=self.device)
        self.gap_hi = torch.tensor(
            [bar_x + params.handle_bar_radius, y + gap_y, z1],
            device=self.device)

    def _load(self, files: tuple[str, ...]) -> None:
        if not files:
            raise ValueError("no motion files")
        arrays: dict[str, list[np.ndarray]] = {k: [] for k in _NPZ_KEYS}
        lengths, windows, hands = [], [], []
        for path in files:
            clip = np.load(path)
            assert float(clip["fps"][0]) == 1.0 / self._env.step_dt, (
                path, clip["fps"])
            assert clip["joint_pos"].shape[1] == len(G1_JOINTS), path
            assert clip["body_pos_w"].shape[1] == len(G1_BODIES), path
            num_frames = clip["joint_pos"].shape[0]
            for key in _NPZ_KEYS:
                assert clip[key].shape[0] == num_frames, (path, key)
                arrays[key].append(clip[key])
            lo, hi = (int(x) for x in clip["ref_contact_window"])
            assert 0 < lo <= hi <= num_frames - 1, (path, lo, hi, num_frames)
            windows.append((lo, hi))
            hands.append({"left": 0, "right": 1}[str(clip["contact_hand"])])
            lengths.append(num_frames)

        def cat(key: str, cols=None) -> torch.Tensor:
            a = np.concatenate(arrays[key], 0)
            if cols is not None:
                a = a[:, cols]
            return torch.tensor(a, dtype=torch.float32, device=self.device)

        def long_tensor(values) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.long, device=self.device)

        bodies = self.body_indexes.cpu().numpy()
        self.m_joint_pos = cat("joint_pos")
        self.m_joint_vel = cat("joint_vel")
        self.m_body_pos = cat("body_pos_w", bodies)
        self.m_body_quat = cat("body_quat_w", bodies)
        self.m_body_lin_vel = cat("body_lin_vel_w", bodies)
        self.m_body_ang_vel = cat("body_ang_vel_w", bodies)
        self.m_root_pos = cat("body_pos_w")[:, 0]
        self.m_root_quat = cat("body_quat_w")[:, 0]
        self.m_root_lin_vel = cat("body_lin_vel_w")[:, 0]
        self.m_root_ang_vel = cat("body_ang_vel_w")[:, 0]
        self.m_door = cat("door_angle")
        self.m_door_vel = cat("door_vel")
        self.clip_len = long_tensor(lengths)
        self.clip_off = torch.cumsum(self.clip_len, 0) - self.clip_len
        self.rc_lo = long_tensor([lo for lo, _ in windows])
        self.rc_hi = long_tensor([hi for _, hi in windows])
        self.clip_hand = long_tensor(hands)
        self.num_clips = len(lengths)
        self.clip_names = tuple(
            f.rsplit("/", 1)[-1].removesuffix(".npz") for f in files)

    # Phase.

    @property
    def last_frame(self) -> torch.Tensor:
        return self.clip_len[self.clip] - 1

    @property
    def frame(self) -> torch.Tensor:
        return torch.minimum(self.time_steps, self.last_frame)

    @property
    def free(self) -> torch.Tensor:
        return self.time_steps > self.last_frame

    @property
    def in_clip(self) -> torch.Tensor:
        return ~self.free

    @property
    def at_episode_end(self) -> torch.Tensor:
        return self.time_steps >= self.last_frame + self.free_steps

    @property
    def clip_progress(self) -> torch.Tensor:
        return self.frame.float() / self.last_frame.clamp(min=1).float()

    @property
    def free_progress(self) -> torch.Tensor:
        steps = (self.time_steps - self.last_frame).clamp(min=0).float()
        return (steps / self.free_steps).clamp(max=1.0)

    @property
    def ref_contact_window(self) -> torch.Tensor:
        frame = self.frame
        return ((frame >= self.rc_lo[self.clip])
                & (frame <= self.rc_hi[self.clip]) & self.in_clip)

    @property
    def precontact(self) -> torch.Tensor:
        return ~self.midtask

    @property
    def active_hand(self) -> torch.Tensor:
        return self.clip_hand[self.clip]

    # Reference, transformed by E.

    @property
    def gidx(self) -> torch.Tensor:
        """Index of the current frame in the concatenated clip arrays."""
        return self.clip_off[self.clip] + self.frame

    def _xf_q_like(self, x: torch.Tensor) -> torch.Tensor:
        """E rotation broadcast to x [n, ..., 3|4]."""
        shape = (-1, *([1] * (x.dim() - 2)), 4)
        return self.xf_q.view(shape).expand(*x.shape[:-1], 4)

    def _xp(self, p: torch.Tensor) -> torch.Tensor:
        t = self.xf_t.view(-1, *([1] * (p.dim() - 2)), 3)
        return quat_apply(self._xf_q_like(p), p) + t

    def _xv(self, v: torch.Tensor) -> torch.Tensor:
        return quat_apply(self._xf_q_like(v), v)

    def _xq(self, r: torch.Tensor) -> torch.Tensor:
        return quat_mul(self._xf_q_like(r), r)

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
        anchor = self.motion_anchor_body_index
        return self._xp(self.m_body_pos[self.gidx, anchor])

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        anchor = self.motion_anchor_body_index
        return self._xq(self.m_body_quat[self.gidx, anchor])

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        anchor = self.motion_anchor_body_index
        return self._xv(self.m_body_lin_vel[self.gidx, anchor])

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        anchor = self.motion_anchor_body_index
        return self._xv(self.m_body_ang_vel[self.gidx, anchor])

    @property
    def ref_door_angle(self) -> torch.Tensor:
        return self.m_door[self.gidx]

    @property
    def ref_door_vel(self) -> torch.Tensor:
        """Reference door velocity; 0 in the free phase (last frame held)."""
        zero = torch.zeros_like(self.time_steps, dtype=torch.float)
        return torch.where(self.free, zero, self.m_door_vel[self.gidx])

    # Fridge state.

    @property
    def door_q(self) -> torch.Tensor:
        return self.fridge.data.joint_pos[:, 0]

    @property
    def door_qd(self) -> torch.Tensor:
        return self.fridge.data.joint_vel[:, 0]

    def door_frame_w(
        self, q: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the world pose (pos, quat) of the door frame D at angle q."""
        return self.xf_t, quat_mul(self.xf_q, _yaw_quat(q))

    def to_door(
        self, p_w: torch.Tensor, q: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Maps world points [n, 3] to D at the current (or given) angle."""
        t, r = self.door_frame_w(self.door_q if q is None else q)
        return quat_apply_inverse(r, p_w - t)

    def from_door(
        self, p_d: torch.Tensor, q: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Maps points [n, 3] in D at the current (or given) angle to world."""
        t, r = self.door_frame_w(self.door_q if q is None else q)
        return quat_apply(r, p_d) + t

    def _dz3(self) -> torch.Tensor:
        dz = torch.zeros(self.num_envs, 3, device=self.device)
        dz[:, 2] = self.handle_dz
        return dz

    @property
    def hook_point_w(self) -> torch.Tensor:
        return self.from_door(self.hook_D + self._dz3())

    @property
    def ref_handle_pos_w(self) -> torch.Tensor:
        return self.from_door(self.site_D + self._dz3(), self.ref_door_angle)

    @property
    def ref_handle_quat_w(self) -> torch.Tensor:
        return self.door_frame_w(self.ref_door_angle)[1]

    @property
    def handle_pos_w(self) -> torch.Tensor:
        return self.fridge.data.site_pos_w[:, self.handle_site_idx]

    @property
    def handle_quat_w(self) -> torch.Tensor:
        return self.fridge.data.site_quat_w[:, self.handle_site_idx]

    @property
    def hand_centres_w(self) -> torch.Tensor:
        """Rubber-hand capsule centres [n, 2, 3] (left, right)."""
        return self.robot.data.geom_pos_w[:, self.hand_geom_idx]

    @property
    def active_hand_w(self) -> torch.Tensor:
        envs = torch.arange(self.num_envs, device=self.device)
        return self.hand_centres_w[envs, self.active_hand]

    @property
    def active_hand_in_gap(self) -> torch.Tensor:
        p = self.to_door(self.active_hand_w) - self._dz3()
        return ((p > self.gap_lo) & (p < self.gap_hi)).all(-1)

    # Episode tracker.

    def track(self) -> None:
        """Updates the latched episode facts, at most once per env step.

        Called by terminations, rewards and metrics; whichever runs first in
        a step does the update.
        """
        step = self._env.common_step_counter
        if step == self._stamp:
            return
        self._stamp = step
        self.door_max_prev = self.door_max.clone()
        self.door_max = torch.maximum(self.door_max, self.door_q)
        # Local import: fridge.tasks.mdp imports this module.
        from fridge.tasks.mdp import active_hand_bar_contact

        contact = active_hand_bar_contact(self._env, self.cfg.contact_force_n)
        hand_to_hook = torch.norm(
            self.active_hand_w - self.hook_point_w, dim=-1)
        self.touched |= contact
        self.reached |= hand_to_hook < self.cfg.reach_m
        self.hooked |= contact & self.active_hand_in_gap

    @property
    def seal_broken(self) -> torch.Tensor:
        return self.door_max > Q1

    def _update_metrics(self):
        super()._update_metrics()
        self.metrics["error_door_angle"] = (
            self.door_q - self.ref_door_angle).abs()

    # Reset.

    def _sample_start(self, env_ids: torch.Tensor) -> torch.Tensor:
        n = len(env_ids)
        clip = torch.randint(0, self.num_clips, (n,), device=self.device)
        num_frames = self.clip_len[clip]
        lo = self.rc_lo[clip]
        hi = torch.minimum(self.rc_hi[clip], num_frames - 2)
        mid = torch.rand(n, device=self.device) < self.cfg.midtask_start_prob
        span = (hi - lo + 1).float()
        t_mid = lo + (torch.rand(n, device=self.device) * span).long()
        t0 = torch.where(mid, t_mid, torch.zeros_like(t_mid))
        self.clip[env_ids] = clip
        self.time_steps[env_ids] = t0
        self.midtask[env_ids] = mid
        return mid

    def _resample_command(self, env_ids: torch.Tensor):
        mid = self._sample_start(env_ids)
        g0 = self.clip_off[self.clip[env_ids]] + self.time_steps[env_ids]
        q_e, t_e = self._sample_placement(env_ids)
        self.metrics["midtask_start"][env_ids] = mid.float()
        door_q0 = self._reset_fridge(env_ids, mid, g0, q_e, t_e)
        self._reset_robot(env_ids, mid, g0, q_e, t_e)
        self.door_max[env_ids] = door_q0
        self.door_max_prev[env_ids] = door_q0
        self.touched[env_ids] = False
        self.reached[env_ids] = False
        self.hooked[env_ids] = False

    def _sample_placement(
        self, env_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Samples E: yaw q_e about the hinge axis, translation t_e."""
        n = len(env_ids)
        a, b = self.cfg.offset_xy_m, self.cfg.offset_yaw_rad
        lo = torch.tensor([-a, -a, -b], device=self.device)
        off = sample_uniform(lo, -lo, (n, 3), device=self.device)
        q_e = _yaw_quat(off[:, 2])
        dz = torch.zeros(n, 1, device=self.device)
        t_e = (torch.cat([off[:, :2], dz], -1)
               + self._env.scene.env_origins[env_ids])
        self.xf_q[env_ids] = q_e
        self.xf_t[env_ids] = t_e
        self.place[env_ids] = off
        self.metrics["placement_xy_m"][env_ids] = torch.norm(
            off[:, :2], dim=-1)
        return q_e, t_e

    def _reset_fridge(self, env_ids, mid, g0, q_e, t_e) -> torch.Tensor:
        """Places the fridge at E and sets the door; returns the door angle.

        Door closed at rest for pre-contact starts, at the reference state for
        mid-task starts.
        """
        zero = torch.zeros(len(env_ids), device=self.device)
        self.fridge.write_mocap_pose_to_sim(
            torch.cat([t_e, q_e], -1), env_ids=env_ids)
        door_q = torch.where(mid, self.m_door[g0], zero)
        door_qd = torch.where(mid, self.m_door_vel[g0], zero)
        self.fridge.write_joint_state_to_sim(
            door_q[:, None], door_qd[:, None], env_ids=env_ids)
        self.fridge.reset(env_ids=env_ids)
        return door_q

    def _reset_robot(self, env_ids, mid, g0, q_e, t_e) -> None:
        """Pre-contact: ref(t0) + origin, root velocity noise.

        Mid-task: E * ref(t0), no noise.
        """
        mid = mid[:, None]
        origin = self._env.scene.env_origins[env_ids]
        root_pos = torch.where(
            mid, quat_apply(q_e, self.m_root_pos[g0]) + t_e,
            self.m_root_pos[g0] + origin)
        root_ori = torch.where(
            mid, quat_mul(q_e, self.m_root_quat[g0]), self.m_root_quat[g0])
        lin = torch.where(
            mid, quat_apply(q_e, self.m_root_lin_vel[g0]),
            self.m_root_lin_vel[g0])
        ang = torch.where(
            mid, quat_apply(q_e, self.m_root_ang_vel[g0]),
            self.m_root_ang_vel[g0])
        ranges = torch.tensor(
            [self.cfg.velocity_range.get(k, (0.0, 0.0))
             for k in _VELOCITY_KEYS],
            device=self.device)
        noise = sample_uniform(
            ranges[:, 0], ranges[:, 1], (len(env_ids), 6),
            device=self.device) * (~mid)
        self._write_reference_state_to_sim(
            env_ids, root_pos, root_ori, lin + noise[:, :3],
            ang + noise[:, 3:], self.m_joint_pos[g0], self.m_joint_vel[g0],
        )

    def _update_command(self):
        self.time_steps = torch.minimum(
            self.time_steps + 1, self.last_frame + self.free_steps)
        self.update_relative_body_poses()

    def create_gui(self, *args, **kwargs) -> None:
        pass

    def apply_gui_reset(self, env_ids: torch.Tensor) -> bool:
        return False


@dataclass(kw_only=True)
class FridgeMotionCommandCfg(CommandTermCfg):
    """Config for FridgeMotionCommand; distances in m, angles in rad."""

    motion_files: tuple[str, ...]
    anchor_body_name: str
    body_names: tuple[str, ...]
    entity_name: str = "robot"
    fridge_entity_name: str = "fridge"
    fridge_params: FridgeParams | None = None
    free_phase_s: float = 2.0
    midtask_start_prob: float = 0.0
    offset_xy_m: float = 0.0
    offset_yaw_rad: float = 0.0
    reach_m: float = 0.06
    contact_force_n: float = 1.0
    gap_y_half_m: float = 0.06
    velocity_range: dict[str, tuple[float, float]] = field(
        default_factory=dict)
    viz: MotionCommandCfg.VizCfg = field(
        default_factory=MotionCommandCfg.VizCfg)

    def build(self, env: ManagerBasedRlEnv) -> FridgeMotionCommand:
        return FridgeMotionCommand(self, env)

"""One G1 in one kitchen: walk, fridge and box-carry policies on a shared state.

Three mjlab envs (s2sys.live.envs) hold identical entities; the world state
(qpos, qvel, mocap) is copied into whichever env runs the next skill. The
walk policy drives the robot with a velocity command from nav.twist_to; the
teachers start their reference clip from frame t0 with the robot's actual
(walked-to) state, the reference anchored to the object in the kitchen.
"""

from __future__ import annotations

import dataclasses
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from s2sys.live import envs, layout, nav
from s2sys.live.skills import SkillOutcome
from s2sys.live.layout import Pose2

ROBOT_NQ = 36
ROBOT_NV = 35
FALL_PELVIS_Z_M = 0.45


@dataclasses.dataclass
class Snapshot:
    """Full sim state of env 0 (identical layout in every live env)."""

    qpos: torch.Tensor
    qvel: torch.Tensor
    mocap_pos: torch.Tensor
    mocap_quat: torch.Tensor


class LiveKitchen:
    """Builds the envs and policies; runs walk / fridge / box on demand."""

    def __init__(self, device: str = "cuda:0", walker: str = "pluto",
                 settle_s: float = 0.5,
                 on_step: Callable[[Any], None] | None = None,
                 max_texture: int | None = None):
        self.device = device
        self.max_texture = max_texture
        self.walker = walker
        self.settle_s = settle_s
        self.on_step = on_step
        self.gains = nav.WalkGains()
        self.snap: Snapshot | None = None
        self.sim_time = 0.0

    # Construction.

    def build(self) -> float:
        """Builds the three envs and loads the three policies; returns s."""
        t0 = time.time()
        from mjlab.envs import ManagerBasedRlEnv

        import mjlab.tasks  # noqa: F401  Registers the velocity tasks.
        from fridge.assets.fridge import FridgeParams

        self.kitchen = layout.load_kitchen()
        self.fridge_params = FridgeParams()
        self.fridge_pose = layout.fridge_placement(
            self.kitchen["removed_robocasa_fridge"],
            self.fridge_params.geometry)
        box_clip = np.load(
            layout.SYSTEM1 / "skills/boxcarry/boxcarry/data/motions"
            / f"{layout.BOX_CLIP}.npz")
        self.box_plan = layout.box_placement(box_clip["object_pos_w"][-1])

        cfgs = {
            "walk": envs.walk_env_cfg(self.walker,
                                      max_texture=self.max_texture),
            "fridge": envs.fridge_env_cfg(self.fridge_pose,
                                          max_texture=self.max_texture),
            "box": envs.box_env_cfg(self.box_plan,
                                    max_texture=self.max_texture),
        }
        tasks = {"walk": envs.WALKERS[self.walker][0], "fridge": envs.FRIDGE_TASK,
                 "box": envs.BOX_TASK}
        ckpts = {"walk": envs.WALKERS[self.walker][1], "fridge": layout.FRIDGE_CKPT,
                 "box": layout.BOX_CKPT}
        self.env: dict[str, Any] = {}
        self.wrapped: dict[str, Any] = {}
        self.policy: dict[str, Any] = {}
        for key, cfg in cfgs.items():
            cfg.auto_reset = False
            env = ManagerBasedRlEnv(cfg=cfg, device=self.device)
            self.env[key] = env
            self.wrapped[key], self.policy[key] = _load_policy(
                env, tasks[key], ckpts[key], self.device)
        self._check_layouts()
        self._clip_refs()
        self.step_dt = self.env["walk"].step_dt
        return time.time() - t0

    def _check_layouts(self) -> None:
        import mujoco

        names = None
        for key, env in self.env.items():
            m = env.sim.mj_model
            n = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i)
                 for i in range(m.njnt)]
            sizes = (m.nq, m.nv, m.nmocap)
            if names is None:
                names, ref = n, sizes
            assert n == names and sizes == ref, f"{key} layout differs"
        robot_joints = [j for j in names if j.startswith("robot/")]
        assert len(robot_joints) == 30 and names[:30] == robot_joints

    def _clip_refs(self) -> None:
        """Start poses of the clips in their object frames."""
        with torch.inference_mode():
            fc = self.env["fridge"].command_manager.get_term("motion")
            g = int(fc.clip_off[0])
            self.fridge_start_F = Pose2(
                float(fc.m_root_pos[g, 0]), float(fc.m_root_pos[g, 1]),
                layout.yaw_of(fc.m_root_quat[g].cpu().numpy()))
            bc = self.env["box"].command_manager.get_term("motion")
            clip = int(bc.valid_clips[0])
            row = int(bc.clip_off[clip] + bc.start_lo[clip])
            self.box_t0 = int(bc.start_lo[clip])
            self.box_ref_C = Pose2(
                float(bc.m_box_pos[row, 0]), float(bc.m_box_pos[row, 1]),
                layout.yaw_of(bc.m_box_quat[row].cpu().numpy()))
            self.box_robot_C = Pose2(
                float(bc.m_body_pos[row, 0, 0]), float(bc.m_body_pos[row, 0, 1]),
                layout.yaw_of(bc.m_body_quat[row, 0].cpu().numpy()))
            self.box_end_C = bc.m_box_pos[int(bc.clip_off[clip]
                                              + bc.clip_len[clip] - 1)].cpu(
                                              ).numpy()

    # World state.

    def reset_world(self, spawn: tuple[float, float, float] = layout.ROBOT_SPAWN
                    ) -> None:
        """Robot standing at spawn, fridge closed, box at its planned pose."""
        env = self.env["walk"]
        with torch.inference_mode():
            env.reset()
            robot = env.scene["robot"]
            root = robot.data.default_root_state.clone()
            x, y, yaw = spawn
            root[:, 0:3] = torch.tensor([x, y, float(root[0, 2])],
                                        device=self.device)
            root[:, 3:7] = torch.tensor(Pose2(x, y, yaw).quat(),
                                        device=self.device)
            root[:, 7:] = 0.0
            robot.write_root_state_to_sim(root)
            robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(),
                                           torch.zeros_like(
                                               robot.data.default_joint_vel))
            fridge = env.scene["fridge"]
            fridge.write_mocap_pose_to_sim(torch.tensor(
                [[self.fridge_pose.x, self.fridge_pose.y, 0.0,
                  *self.fridge_pose.quat()]], device=self.device))
            fridge.write_joint_state_to_sim(
                torch.zeros(1, 1, device=self.device),
                torch.zeros(1, 1, device=self.device))
            box_pose = self.box_plan.compose(self.box_ref_C)
            box = env.scene["box"]
            z = float(self.env["box"].command_manager.get_term(
                "motion").cfg.box_half_extents[2])
            box.write_root_state_to_sim(torch.tensor(
                [[box_pose.x, box_pose.y, z, *box_pose.quat(), 0, 0, 0, 0, 0, 0]],
                dtype=torch.float, device=self.device))
            env.sim.forward()
            self.snap = _read(env)
        self.sim_time = 0.0
        self._emit(env)

    def robot_pose(self) -> Pose2:
        """Robot pelvis pose on the floor plane, kitchen frame."""
        q = self.snap.qpos.cpu().numpy()
        return Pose2(float(q[0]), float(q[1]), layout.yaw_of(q[3:7]))

    def pelvis_z(self) -> float:
        """Pelvis height in metres."""
        return float(self.snap.qpos[2])

    def door_deg(self) -> float:
        """Fridge door hinge angle in degrees (0 = closed)."""
        return math.degrees(float(self.snap.qpos[ROBOT_NQ]))

    def box_pose(self) -> tuple[Pose2, float]:
        """Box planar pose and centre height."""
        q = self.snap.qpos.cpu().numpy()[ROBOT_NQ + 1:ROBOT_NQ + 8]
        return Pose2(float(q[0]), float(q[1]), layout.yaw_of(q[3:7])), float(
            q[2])

    def fallen(self) -> bool:
        """True if the pelvis is below FALL_PELVIS_Z_M."""
        return self.pelvis_z() < FALL_PELVIS_Z_M

    # Skill start poses.

    def fridge_start(self) -> Pose2:
        """Pelvis pose where the fridge clip starts, kitchen frame."""
        return self.fridge_pose.compose(self.fridge_start_F)

    def box_anchor(self) -> Pose2:
        """K <- clip transform that puts the clip's t0 box on the actual box.

        The box is symmetric under 90 deg yaw; the representative closest to
        the planned carry heading is used.
        """
        box, _ = self.box_pose()
        best = None
        for k in range(4):
            cand = Pose2(box.x, box.y, layout.wrap(box.yaw + k * math.pi / 2))
            anchor = cand.compose(self.box_ref_C.inverse())
            err = abs(layout.wrap(anchor.yaw - self.box_plan.yaw))
            if best is None or err < best[0]:
                best = (err, anchor)
        return best[1]

    def box_start(self) -> Pose2:
        """Pelvis pose where the box clip starts, for the current box pose."""
        return self.box_anchor().compose(self.box_robot_C)

    def box_destination(self) -> np.ndarray:
        """Kitchen-frame xy where the box clip puts the box down."""
        return self.box_anchor().apply(self.box_end_C)

    # Obstacles.

    def obstacles(self, ignore_box: bool = False) -> list[nav.Rect]:
        """Floor obstacles: fixtures, fridge, open door and (unless ignore_box) the box."""
        rects = [nav.Rect(float(c[0]), float(c[1]), yaw, hx, hy)
                 for c, yaw, hx, hy in layout.fixture_footprints(self.kitchen)]
        g = self.fridge_params.geometry
        bmin, bmax = g["body"]["min"], g["body"]["max"]
        dmin, dmax = g["lower_door"]["min"], g["lower_door"]["max"]
        f = self.fridge_pose
        c = f.apply(np.array([(bmin[0] + dmax[0]) / 2, (bmin[1] + bmax[1]) / 2]))
        rects.append(nav.Rect(float(c[0]), float(c[1]), f.yaw,
                              (dmax[0] - bmin[0]) / 2, (bmax[1] - bmin[1]) / 2))
        q = math.radians(self.door_deg())
        door = Pose2(f.x, f.y, f.yaw + q)
        c = door.apply(np.array([(dmin[0] + dmax[0]) / 2 + 0.06,
                                 (dmin[1] + dmax[1]) / 2]))
        rects.append(nav.Rect(float(c[0]), float(c[1]), door.yaw,
                              (dmax[0] - dmin[0]) / 2 + 0.06,
                              (dmax[1] - dmin[1]) / 2))
        if not ignore_box:
            box, _ = self.box_pose()
            rects.append(nav.Rect(box.x, box.y, box.yaw, 0.17, 0.17))
        return rects

    # Skills.

    def walk_to(self, goal: Pose2, max_sim_s: float = 60.0,
                pregoal_m: float = 0.6) -> SkillOutcome:
        """Walks to goal (pelvis xy, yaw), then stands still for settle_s.

        Phases: follow an A* path to a pre-goal point pregoal_m behind the
        goal, turn in place to the goal heading, walk forward onto the goal
        point, turn in place to the goal heading again, stand.
        """
        t_wall = time.time()
        env, wrapped, policy = self._enter("walk")
        start = self.robot_pose()
        pre = np.array([goal.x - pregoal_m * math.cos(goal.yaw),
                        goal.y - pregoal_m * math.sin(goal.yaw)])
        grid = nav.Grid(self.obstacles())
        path = grid.astar([start.x, start.y], pre)
        if path is None:
            return SkillOutcome(False, "no_path", "no collision-free path to "
                                f"({goal.x:.2f}, {goal.y:.2f})", 0.0,
                                time.time() - t_wall, {})
        waypoints = list(path[1:])
        if math.hypot(start.x - pre[0], start.y - pre[1]) < pregoal_m:
            waypoints = []
        twist_cmd = env.command_manager.get_term("twist")
        obs = wrapped.get_observations()
        g = self.gains
        steps, wp, settle = 0, 0, 0
        phase = "path" if waypoints else "align"
        settle_steps = int(round(self.settle_s / self.step_dt))
        max_steps = int(max_sim_s / self.step_dt)
        fell = False
        with torch.inference_mode():
            while steps < max_steps:
                pose = self._pose_of(env)
                yaw_err = layout.wrap(goal.yaw - pose.yaw)
                twist = np.zeros(3)
                if phase == "path":
                    target = waypoints[wp]
                    dist = math.hypot(target[0] - pose.x, target[1] - pose.y)
                    if dist < g.waypoint_tol_m:
                        wp += 1
                        if wp == len(waypoints):
                            phase = "align"
                        continue
                    twist = nav.follow_twist(pose, target, g)
                elif phase in ("align", "final_align"):
                    if abs(yaw_err) < g.yaw_tol_rad:
                        phase = "approach" if phase == "align" else "settle"
                        continue
                    twist = nav.turn_twist(yaw_err, g)
                elif phase == "approach":
                    twist, along = nav.approach_twist(pose, goal, g)
                    if along < g.stop_lead_m:
                        phase = "final_align"
                        continue
                else:
                    settle += 1
                twist_cmd.twist[0] = torch.tensor(twist, dtype=torch.float,
                                                  device=self.device)
                obs, _, dones, _ = wrapped.step(policy(obs))
                steps += 1
                self._emit(env)
                if bool(dones[0]) or self._pose_z(env) < FALL_PELVIS_Z_M:
                    fell = True
                    break
                if settle >= settle_steps:
                    break
            twist_cmd.twist[0] = 0.0
            self.snap = _read(env)
        waypoints = waypoints + [np.array([goal.x, goal.y])]
        sim_s = steps * self.step_dt
        self.sim_time += sim_s
        end = self.robot_pose()
        err = math.hypot(goal.x - end.x, goal.y - end.y)
        yaw_err = math.degrees(abs(layout.wrap(goal.yaw - end.yaw)))
        metrics = {"pos_err_m": round(err, 3), "yaw_err_deg": round(yaw_err, 1),
                   "path_m": round(_path_len([[start.x, start.y]] + waypoints),
                                   2),
                   "waypoints": len(waypoints)}
        if fell:
            return SkillOutcome(False, "fell", "the robot fell while walking",
                                sim_s, time.time() - t_wall, metrics)
        if not settle:
            return SkillOutcome(False, "timeout", f"did not reach the goal in "
                                f"{max_sim_s:.0f} s (off by {err:.2f} m)",
                                sim_s, time.time() - t_wall, metrics)
        return SkillOutcome(True, "", f"reached ({end.x:.2f}, {end.y:.2f}), "
                            f"off by {err * 100:.0f} cm / {yaw_err:.0f} deg",
                            sim_s, time.time() - t_wall, metrics)

    def open_fridge(self, teleport: bool = False) -> SkillOutcome:
        """Runs the fridge teacher clip from the robot's current state.

        Args:
            teleport: Start the robot exactly at the clip's start state
                (teacher-only check) instead of where it stands.
        """
        return self._run_teacher("fridge", teleport)

    def carry_box(self, teleport: bool = False) -> SkillOutcome:
        """Runs the box-carry teacher clip anchored at the box's pose."""
        cmd = self.env["box"].command_manager.get_term("motion")
        cmd.placement = self.box_anchor()
        return self._run_teacher("box", teleport)

    def _run_teacher(self, key: str, teleport: bool) -> SkillOutcome:
        from evals import adapters
        from evals.core import recorder

        t_wall = time.time()
        env, wrapped, policy = self._enter(key, keep_reference_robot=teleport)
        adapter = adapters.load("fridge" if key == "fridge" else "boxcarry")
        rec = recorder.get(env)
        cap = adapter.step_cap(env)
        steps = 0
        with torch.inference_mode():
            rec.arm(env)
            obs = wrapped.get_observations()
            for steps in range(1, cap + 1):
                obs, *_ = wrapped.step(policy(obs))
                self._emit(env)
                if bool(rec.recorded.all()):
                    break
            rec.force_finish(env, "step_cap")
            self.snap = _read(env)
        sim_s = steps * self.step_dt
        self.sim_time += sim_s
        row = dict(rec.records[0])
        success = bool(row["success"])
        category = "" if success else adapter.label(row)
        keys = (("door_max_deg", "door_final_deg", "touched", "hooked",
                 "opened", "end_upright", "end_retreat", "time_to_open_s")
                if key == "fridge" else
                ("success_carry", "placed", "touched", "off_floor",
                 "max_box_center_lift_m", "final_box_pos_err_m",
                 "final_box_low_z_m", "time_to_off_floor_s"))
        metrics = {k: row[k] for k in keys if k in row}
        metrics.update(term=row["term"], terms_fired=row["terms_fired"])
        return SkillOutcome(success, category, _teacher_reason(key, row,
                                                               category),
                            sim_s, time.time() - t_wall, metrics)

    # Env plumbing.

    def _enter(self, key: str, keep_reference_robot: bool = False):
        """Resets env `key`, then loads the current world state into it.

        Teacher envs: the reset writes the reference start state; that robot
        state is kept only with keep_reference_robot.
        """
        env, wrapped = self.env[key], self.wrapped[key]
        with torch.inference_mode():
            env.reset()
            ref_q = env.sim.data.qpos[0, :ROBOT_NQ].clone()
            ref_v = env.sim.data.qvel[0, :ROBOT_NV].clone()
            _write(env, self.snap)
            if keep_reference_robot:
                env.sim.data.qpos[0, :ROBOT_NQ] = ref_q
                env.sim.data.qvel[0, :ROBOT_NV] = ref_v
            env.sim.forward()
            if key != "walk":
                cmd = env.command_manager.get_term("motion")
                cmd.update_relative_body_poses()
            env.sim.sense()
            env.obs_buf = env.observation_manager.compute(update_history=True)
        self._emit(env)
        return env, wrapped, self.policy[key]

    def _pose_of(self, env) -> Pose2:
        q = env.sim.data.qpos[0, :7].cpu().numpy()
        return Pose2(float(q[0]), float(q[1]), layout.yaw_of(q[3:7]))

    def _pose_z(self, env) -> float:
        return float(env.sim.data.qpos[0, 2])

    def _emit(self, env) -> None:
        if self.on_step is not None:
            self.on_step(env)

    def close(self) -> None:
        """Closes every env."""
        for env in getattr(self, "env", {}).values():
            env.close()


def _read(env) -> Snapshot:
    d = env.sim.data
    return Snapshot(d.qpos[0].clone(), d.qvel[0].clone(),
                    d.mocap_pos[0].clone(), d.mocap_quat[0].clone())


def _write(env, snap: Snapshot) -> None:
    d = env.sim.data
    d.qpos[0] = snap.qpos
    d.qvel[0] = snap.qvel
    d.mocap_pos[0] = snap.mocap_pos
    d.mocap_quat[0] = snap.mocap_quat


def _path_len(points) -> float:
    p = np.asarray(points, float)
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def _load_policy(env, task: str, ckpt: Path, device: str):
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg

    agent = load_rl_cfg(task)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = MjlabOnPolicyRunner(wrapped, dataclasses.asdict(agent),
                                 device=device)
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True,
                map_location=device)
    return wrapped, runner.get_inference_policy(device=device)


def _teacher_reason(key: str, row: dict, category: str) -> str:
    if key == "fridge":
        door = (f"door max {row['door_max_deg']:.0f} deg, final "
                f"{row['door_final_deg']:.0f} deg")
        if row["success"]:
            return f"door opened ({door}), robot upright, hand clear"
        return f"failed in phase {category} ({door}; ended by {row['term']})"
    if row["success"]:
        return (f"box carried and put down {row['final_box_pos_err_m']:.2f} m "
                "from the clip's end point")
    return (f"failed in phase {category} (max lift "
            f"{row.get('max_box_center_lift_m', 0):.2f} m; ended by "
            f"{row['term']})")

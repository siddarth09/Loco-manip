"""Scene: delayed identified G1, box, action scale and box contact sensor."""

from __future__ import annotations

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
import mujoco
from pluto.mimic.env_cfgs import _delay_every_actuator

from boxcarry.data import diplo
from boxcarry.tasks.cfg.common import BOX_CONTACT_SENSOR, task_yaml
from boxcarry.tasks.links import CONTACT_OBS_BODIES, NONHAND_BODIES
from boxcarry.tasks.robot import boxcarry_action_scale, get_boxcarry_robot_cfg


def box_spec() -> mujoco.MjSpec:
    """MjSpec with the DiPLO box at the nominal mass."""
    spec = mujoco.MjSpec()
    diplo.add_box(spec, mass=float(task_yaml()["box"]["mass_nominal_kg"]))
    return spec


def set_scene(cfg: ManagerBasedRlEnvCfg, y: dict, play: bool = False) -> None:
    """Sets the delayed robot and box entities and the action scale.

    Args:
        cfg: Env cfg to modify.
        y: Task YAML (boxcarry.yaml).
        play: Use dr.play_delay_steps instead of dr.delay_steps.
    """
    # Lag unit is physics steps (5 ms).
    lo, hi = y["dr"]["play_delay_steps" if play else "delay_steps"]
    robot = _delay_every_actuator(get_boxcarry_robot_cfg(), int(lo), int(hi))
    cfg.scene.entities = {"robot": robot, "box": EntityCfg(spec_fn=box_spec)}
    action = cfg.actions["joint_pos"]
    assert isinstance(action, JointPositionActionCfg)
    action.scale = boxcarry_action_scale()


def add_box_contact_sensor(cfg: ManagerBasedRlEnvCfg) -> None:
    """Adds the robot-link vs box net-force contact sensor."""
    bodies = CONTACT_OBS_BODIES + tuple(
        b for b in NONHAND_BODIES if b not in CONTACT_OBS_BODIES)
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (
        ContactSensorCfg(
            name=BOX_CONTACT_SENSOR,
            primary=ContactMatch(mode="body", pattern=bodies, entity="robot"),
            secondary=ContactMatch(
                mode="body", pattern=diplo.BOX_BODY, entity="box"),
            fields=("found", "force"),
            reduce="netforce",
        ),
    )

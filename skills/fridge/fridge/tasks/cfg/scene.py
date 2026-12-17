"""Scene: identified G1 with actuator delay, fixed fridge, seal, sensors."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from pluto.mimic.env_cfgs import _delay_every_actuator

from fridge.assets.fridge import DOOR_BODY, HANDLE_BAR, fridge_entity_cfg
from fridge.tasks.links import ALL_COLLISION_BODIES, HAND_LINKS
from fridge.tasks.mdp import DOOR_SENSOR, HAND_BAR_SENSOR
from fridge.tasks.robot import fridge_action_scale, get_fridge_robot_cfg
from fridge.tasks.seal_action import SealActionCfg


def set_scene(cfg: ManagerBasedRlEnvCfg,
              delay_steps: tuple[int, int]) -> None:
    """Sets robot + fridge entities, action scale and the seal action.

    Args:
        cfg: Env cfg, modified in place.
        delay_steps: (min, max) actuator delay in physics steps (5 ms).
    """
    robot = _delay_every_actuator(
        get_fridge_robot_cfg(), int(delay_steps[0]), int(delay_steps[1]))
    cfg.scene.entities = {"robot": robot, "fridge": fridge_entity_cfg()}
    action = cfg.actions["joint_pos"]
    assert isinstance(action, JointPositionActionCfg)
    action.scale = fridge_action_scale()
    cfg.actions["seal"] = SealActionCfg(entity_name="fridge")


def add_contact_sensors(cfg: ManagerBasedRlEnvCfg) -> None:
    """Adds the hand-bar and robot-door net-force contact sensors."""
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (
        ContactSensorCfg(
            name=HAND_BAR_SENSOR,
            primary=ContactMatch(mode="body", pattern=HAND_LINKS,
                                 entity="robot"),
            secondary=ContactMatch(mode="geom", pattern=HANDLE_BAR,
                                   entity="fridge"),
            fields=("found", "force"),
            reduce="netforce",
        ),
        ContactSensorCfg(
            name=DOOR_SENSOR,
            primary=ContactMatch(mode="body", pattern=ALL_COLLISION_BODIES,
                                 entity="robot"),
            secondary=ContactMatch(mode="body", pattern=DOOR_BODY,
                                   entity="fridge"),
            fields=("found", "force"),
            reduce="netforce",
        ),
    )

"""Axeva robot configuration for flat velocity tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mjlab_axeva.robot.axeva_cfg import get_robot_spec, make_axeva_robot_cfg
from mjlab_axeva.robot.axeva_constants import HOME_JOINT_POS

if TYPE_CHECKING:
    import mujoco
    from mjlab.entity import EntityCfg


def get_velocity_robot_spec() -> mujoco.MjSpec:
    return get_robot_spec(required_poses={"HOME": HOME_JOINT_POS})


def make_velocity_robot_cfg() -> EntityCfg:
    from mjlab.utils.spec_config import CollisionCfg

    collision = CollisionCfg(
        geom_names_expr=(".*_collision",),
        condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
        priority={r"^(left|right)_foot_collision$": 1},
        friction={r"^(left|right)_foot_collision$": (1.0,)},
    )
    return make_axeva_robot_cfg(spec_fn=get_velocity_robot_spec, collision=collision)

"""Geometry and taught pose references for the Axeva stand-up task."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco

from mjlab_axeva.robot.axeva_cfg import FOOT_GEOM_NAMES, get_robot_spec, make_axeva_robot_cfg

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg


_MODEL_DIR = Path(__file__).with_name("axeva")
_REFERENCE = json.loads((_MODEL_DIR / "standup_reference.json").read_text())

INIT_ROOT_POSE = tuple(_REFERENCE["init_root_pose_wxyz"])
STAND_ROOT_POSE = tuple(_REFERENCE["stand_root_pose_wxyz"])
STAND_ROOT_HEIGHT = STAND_ROOT_POSE[2]
INIT_JOINT_POS = _REFERENCE["joint_pos_rad"]["init"]
TAUGHT_STAND_JOINT_POS = _REFERENCE["joint_pos_rad"]["stand"]
PLATE_EDGE_GEOM = "standup_plate_edge_collision"


def get_standup_robot_spec() -> mujoco.MjSpec:
    """Add the inboard support edge to the stand-up model only."""
    spec = get_robot_spec(required_poses={"init": INIT_JOINT_POS, "stand": TAUGHT_STAND_JOINT_POS})
    # The current mesh derives from a 52 mm-wide inboard edge at Y=-43 mm.
    # Extend its contact proxy 2.5 mm down to model the three-point support.
    # The explicit backpack inertial remains the source of its mass properties.
    spec.body("backpack").add_geom(
        name=PLATE_EDGE_GEOM,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=(0.0, -0.04425, 0.0015),
        size=(0.026, 0.00125, 0.0015),
        rgba=(0.74, 0.50, 0.13, 1.0),
        group=3,
        density=0.0,
        condim=3,
        friction=(1.0, 0.005, 0.0001),
    )
    # Use the existing bearing and motor CAD meshes at their authored mount locations.
    for side, body_name in (("left", "yaw2roll"), ("right", "bearing_roll")):
        for geom in spec.body(body_name).geoms:
            if geom.meshname in ("bearing_roll", "xl330"):
                geom.name = f"{side}_hip_ground_{geom.meshname}"
    return spec


def make_standup_robot_cfg() -> EntityCfg:
    from mjlab.utils.spec_config import CollisionCfg

    collision = CollisionCfg(
        geom_names_expr=(*FOOT_GEOM_NAMES, PLATE_EDGE_GEOM, ".*_hip_ground_.*"),
        # Terrain uses bit 1. Preserve foot-to-plate contacts on bit 8 and
        # reserve bit 4 for the housings, so they can contact terrain only.
        contype={".*_hip_ground_.*": 4, ".*_(foot|edge)_collision": 8},
        conaffinity={".*_hip_ground_.*": 1, ".*_(foot|edge)_collision": 9},
        condim=3,
        priority=1,
        friction=(1.0, 0.005, 0.0001),
    )
    return make_axeva_robot_cfg(spec_fn=get_standup_robot_spec, collision=collision)

"""Shared Axeva MJCF, initial state and actuator configuration."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco

from mjlab_axeva.robot.axeva_constants import HOME_JOINT_POS

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg
    from mjlab.utils.spec_config import CollisionCfg

_ROBOT_DIR = Path(__file__).resolve().parent / "axeva"
_ROBOT_XML = _ROBOT_DIR / "robot.xml"
_HD1910_PARAMS = _ROBOT_DIR / "1910_m6.json"


def get_robot_spec() -> mujoco.MjSpec:
    """Return a fresh spec for each mjlab scene."""
    return mujoco.MjSpec.from_file(str(_ROBOT_XML))


FOOT_GEOM_NAMES = ("left_foot_collision", "right_foot_collision")


def make_axeva_robot_cfg(
    *, spec_fn: Callable[[], mujoco.MjSpec], collision: CollisionCfg
) -> EntityCfg:
    """Build a fresh robot with the shared actuator model and home pose."""
    # Import after module initialization: mjlab discovers Axeva tasks on first import.
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    from mjlab_axeva.robot.feetech_bam import FeetechBamActuatorCfg

    return EntityCfg(
        spec_fn=spec_fn,
        init_state=EntityCfg.InitialStateCfg(
            joint_pos=HOME_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
        collisions=(collision,),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                FeetechBamActuatorCfg(
                    json_path=str(_HD1910_PARAMS),
                    target_names_expr=(
                        r"^(left|right)_(hip_yaw|hip_roll|hip_pitch|knee|ankle)$",
                        r"^(neck_pitch|head_pitch|head_yaw|head_roll)$",
                    ),
                    kp_fw=5.0,
                    vin_range=(7.4, 8.0),
                    vin_drop_gain_range=(0.0, 0.2),
                    vin_min=7.0,
                    delay_min_lag=3,
                    delay_max_lag=6,
                ),
            ),
            soft_joint_pos_limit_factor=0.9,
        ),
    )

"""The Rescuer MJCF exposed as a mjlab articulated entity."""

from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg


_ROBOT_XML = Path(__file__).resolve().parent / "rescuer" / "robot.xml"


def get_robot_spec() -> mujoco.MjSpec:
    """Load a fresh spec so mjlab can edit it for each scene."""
    return mujoco.MjSpec.from_file(str(_ROBOT_XML))


HOME_JOINT_POS = {
    "front_left_hip": -0.3,
    "front_left_knee": 0.3,
    "front_right_hip": -0.3,
    "front_right_knee": 0.3,
    "rear_left_hip": 0.3,
    "rear_left_knee": -0.3,
    "rear_right_hip": 0.3,
    "rear_right_knee": -0.3,
}

RESCUER_ROBOT_CFG = EntityCfg(
    spec_fn=get_robot_spec,
    init_state=EntityCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.095),
        joint_pos=HOME_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(
        actuators=(XmlActuatorCfg(target_names_expr=tuple(HOME_JOINT_POS)),),
        # Soft limits sit at 90% of the mechanical range (microduck/go1 value),
        # feeding the dof_pos_limits reward before the hard stop is reached.
        soft_joint_pos_limit_factor=0.9,
    ),
)

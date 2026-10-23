"""The Rescuer MJCF exposed as a mjlab articulated entity."""

from pathlib import Path

import mujoco
from mjlab.actuator import DcMotorActuatorCfg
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
        # z=0.098, NOT 0.095: at 0.095 the box feet end 2 mm INSIDE the ground
        # and MJWarp's contact solver ejects the robot violently on the first
        # step of every episode (probe: z exploded to ±1.9 m, 100% falls).
        # CPU MuJoCo settles the same penetration gently, which is why the
        # plain-MuJoCo sanity never saw it. 0.098 leaves 1 mm clearance.
        pos=(0.0, 0.0, 0.098),
        joint_pos=HOME_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(
        actuators=(
            # Linear torque-speed curve (stall torque at zero speed, zero
            # torque at velocity_limit) — replaces the unlimited-torque PD
            # that hammered the robot over. velocity_limit=10 rad/s ≈ 600
            # deg/s is a sesame-class placeholder; confirm the no-load speed
            # from the datasheet.
            DcMotorActuatorCfg(
                target_names_expr=tuple(HOME_JOINT_POS),
                stiffness=10.0,
                damping=0.2,
                effort_limit=0.363,
                saturation_effort=1.47,
                velocity_limit=10.0,
            ),


        ),
        # Soft limits sit at 90% of the mechanical range (microduck/go1 value),
        # feeding the dof_pos_limits reward before the hard stop is reached.
        soft_joint_pos_limit_factor=0.9,
    ),
)

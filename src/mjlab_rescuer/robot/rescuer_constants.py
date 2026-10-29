"""MicroDuck-shaped Rescuer with an HD-1910 actuator baseline."""

from pathlib import Path

import mujoco
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from mjlab_rescuer.robot.feetech_bam import FeetechBamActuatorCfg


_ROBOT_DIR = Path(__file__).resolve().parent / "rescuer"
_ROBOT_XML = _ROBOT_DIR / "robot.xml"
_HD1910_PARAMS = _ROBOT_DIR / "1910_m6.json"


def get_robot_spec() -> mujoco.MjSpec:
    """Return a fresh spec for each mjlab scene."""
    return mujoco.MjSpec.from_file(str(_ROBOT_XML))


# STAND2 joint targets from the MicroDuck walking model. Verify servo zero
# offsets and joint directions on the assembled machine before deployment.
HOME_JOINT_POS = {
    r".*hip_yaw.*": 0.0,
    r".*left_hip_roll.*": -0.0873,
    r".*right_hip_roll.*": 0.0873,
    r".*left_hip_pitch.*": -0.4579,
    r".*right_hip_pitch.*": 0.4579,
    r".*left_knee.*": -0.0049,
    r".*right_knee.*": 0.0049,
    r".*left_ankle.*": 0.4530,
    r".*right_ankle.*": -0.4530,
    r".*neck_pitch.*": 0.3491,
    r".*head_pitch.*": 0.3491,
    r".*head_yaw.*": 0.0,
    r".*head_roll.*": 0.0,
}

FOOT_COLLISIONS = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={r"^(left|right)_foot_collision$": 3, ".*_collision": 1},
    priority={r"^(left|right)_foot_collision$": 1},
    friction={r"^(left|right)_foot_collision$": (1.0,)},
)

RESCUER_ROBOT_CFG = EntityCfg(
    spec_fn=get_robot_spec,
    init_state=EntityCfg.InitialStateCfg(
        joint_pos=HOME_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    collisions=(FOOT_COLLISIONS,),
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

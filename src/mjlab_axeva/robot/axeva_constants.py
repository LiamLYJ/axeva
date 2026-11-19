"""MicroDuck-shaped Axeva with an HD-1910 actuator baseline.

Constants and pure geometry helpers only. The mjlab EntityCfg (actuators,
collisions, init state) lives in axeva_cfg.py so this module stays
importable without the mjlab/torch training stack.
"""

from pathlib import Path
import re

import mujoco
import numpy as np


_ROBOT_DIR = Path(__file__).resolve().parent / "axeva"
_ROBOT_XML = _ROBOT_DIR / "robot.xml"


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


def model_reference(model: mujoco.MjModel) -> np.ndarray:
    """Reference qpos from HOME_JOINT_POS, planar fixture with hip_roll zeroed.

    The deployed/training HOME is unchanged; only hip_roll is forced to 0 so
    the pose is exactly planar and left/right sagittal joints mirror each
    other. Every model joint must match exactly one HOME pattern.
    """
    data = mujoco.MjData(model)
    for j in range(1, model.njnt):
        name = model.joint(j).name
        values = [v for pattern, v in HOME_JOINT_POS.items() if re.fullmatch(pattern, name)]
        if len(values) != 1:
            raise ValueError(f"ambiguous model reference for {name}")
        # A planar numerical fixture: the deployed/training HOME is unchanged.
        data.qpos[model.jnt_qposadr[j]] = 0 if "hip_roll" in name else values[0]
    return data.qpos.copy()

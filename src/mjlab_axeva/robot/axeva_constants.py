"""MicroDuck-shaped Axeva with an HD-1910 actuator baseline.

Constants and pure geometry helpers only. The mjlab EntityCfg (actuators,
collisions, init state) lives in axeva_cfg.py so this module stays
importable without the mjlab/torch training stack.
"""

import hashlib
import json
import os
from pathlib import Path
import re

import mujoco
import numpy as np

from mjlab_axeva.robot.imu_calibration import ImuCalibration


_ROBOT_DIR = Path(__file__).resolve().parent / "axeva"
_ROBOT_XML = _ROBOT_DIR / "robot.xml"
_ACTUATOR_IDS = (10, 11, 12, 13, 14, 30, 31, 32, 33, 20, 21, 22, 23, 24)


def get_robot_spec() -> mujoco.MjSpec:
    """Apply optional workbench IMU and servo calibration exports."""
    spec = mujoco.MjSpec.from_file(str(_ROBOT_XML))

    imu_filename = os.environ.get("AXEVA_IMU_CALIBRATION")
    if imu_filename:
        calibration = ImuCalibration.load(imu_filename)
        spec.site("imu").quat = list(calibration.body_from_sensor_wxyz)

    filename = os.environ.get("AXEVA_SERVO_RANGES")
    if not filename:
        return spec
    payload = json.loads(Path(filename).read_text(encoding="utf-8"))
    if (payload.get("schema") != "axeva_tool.servo_ranges"
            or payload.get("schema_version") != 1 or payload.get("units") != "rad"):
        raise ValueError("Expected an Axeva servo range export in radians")
    if payload.get("model_sha256") != hashlib.sha256(_ROBOT_XML.read_bytes()).hexdigest():
        raise ValueError("Servo range export belongs to another MJCF")
    names = [motor.target for motor in spec.actuators]
    rows = payload["joints"]
    if not isinstance(rows, list) or len(rows) != len(names):
        raise ValueError("Servo range export must cover each MJCF actuator exactly once")
    for name, sid, row in zip(names, _ACTUATOR_IDS, rows, strict=True):
        if not isinstance(row, dict) or row.get("joint") != name or row.get("id") != sid:
            raise ValueError("Servo name/ID differs from the MJCF actuator mapping")
        joint = spec.joint(row["joint"])
        bounds = row.get("valid_range_rad", row.get("range_rad"))
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(type(x) not in (float, int) or not np.isfinite(x) for x in bounds)):
            raise ValueError(f"Invalid angular range for {joint.name}")
        lo, hi = max(joint.range[0], bounds[0]), min(joint.range[1], bounds[1])
        if lo >= hi:
            raise ValueError(f"Empty range for {joint.name}")
        joint.range = [lo, hi]
    return spec


# STAND joint targets from the MicroDuck walking model. Verify servo zero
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

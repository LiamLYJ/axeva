"""Shared Axeva MJCF, initial state and actuator configuration."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from mjlab_axeva.robot.axeva_constants import HOME_JOINT_POS
from mjlab_axeva.robot.imu_calibration import ImuCalibration

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg
    from mjlab.utils.spec_config import CollisionCfg

_ROBOT_DIR = Path(__file__).resolve().parent / "axeva"
_ROBOT_XML = _ROBOT_DIR / "robot.xml"
_HD1910_PARAMS = _ROBOT_DIR / "1910_m6.json"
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
    model_hash = hashlib.sha256(_ROBOT_XML.read_bytes()).hexdigest()
    if payload.get("model_sha256") != model_hash:
        raise ValueError("Servo range export belongs to another MJCF")
    names = [motor.target for motor in spec.actuators]
    rows = payload["joints"]
    if not isinstance(rows, list) or len(rows) != len(names):
        raise ValueError("Servo range export must cover each MJCF actuator exactly once")
    for name, servo_id, row in zip(names, _ACTUATOR_IDS, rows, strict=True):
        if not isinstance(row, dict) or row.get("joint") != name or row.get("id") != servo_id:
            raise ValueError("Servo name/ID differs from the MJCF actuator mapping")
        joint = spec.joint(name)
        bounds = row.get("valid_range_rad", row.get("range_rad"))
        if (not isinstance(bounds, list) or len(bounds) != 2
                or any(type(value) not in (float, int) or not np.isfinite(value)
                       for value in bounds)):
            raise ValueError(f"Invalid angular range for {joint.name}")
        lower = max(joint.range[0], bounds[0])
        upper = min(joint.range[1], bounds[1])
        if lower >= upper:
            raise ValueError(f"Empty range for {joint.name}")
        joint.range = [lower, upper]
    return spec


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

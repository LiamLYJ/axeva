"""Check the packaged hardware calibration through the normal model builder."""

import hashlib
import json
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from mjlab_axeva.robot.axeva_cfg import get_robot_spec
from mjlab_axeva.robot.standup_robot_cfg import get_standup_robot_spec, TAUGHT_POSE_SHA256
from mjlab_axeva.robot.velocity_robot_cfg import get_velocity_robot_spec


PROFILE = (Path(__file__).resolve().parents[1] / "src/mjlab_axeva/robot/axeva"
           / "robot-calibration.json")


class HardwareCalibrationTest(unittest.TestCase):
    def test_packaged_profile_matches_firmware_and_uses_model_angles(self):
        self.assertEqual(hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
                         TAUGHT_POSE_SHA256["robot-calibration.json"])
        calibration = json.loads(PROFILE.read_bytes())
        with patch.dict(os.environ, AXEVA_IMU_CALIBRATION="", AXEVA_SERVO_RANGES=""):
            original = get_robot_spec()
        with patch.dict(os.environ, AXEVA_IMU_CALIBRATION=str(PROFILE),
                        AXEVA_SERVO_RANGES=str(PROFILE)):
            calibrated = get_robot_spec()
        np.testing.assert_allclose(calibrated.site("imu").quat,
                                   calibration["imu"]["body_from_sensor_wxyz"])
        for row in calibration["joints"]:
            with self.subTest(joint=row["name"]):
                model_lo, model_hi = original.joint(row["name"]).range
                safe_lo, safe_hi = row["safe_range_rad"]
                expected = (max(model_lo, safe_lo), min(model_hi, safe_hi))
                np.testing.assert_allclose(calibrated.joint(row["name"]).range, expected)
        np.testing.assert_allclose(calibrated.joint("head_roll").range,
                                   np.array([-131, 174]) * math.tau / 4096)

    def test_configured_ranges_admit_taught_poses_and_velocity_home(self):
        with patch.dict(os.environ, AXEVA_SERVO_RANGES=str(PROFILE)):
            get_standup_robot_spec()
            get_velocity_robot_spec()

    def test_incompatible_model_ranges_report_joints_for_each_required_pose(self):
        calibration = json.loads(PROFILE.read_bytes())
        for joint in calibration["joints"]:
            if joint["id"] in (12, 22):
                counts = [joint["workbench"][end] for end in ("b_count", "c_count")]
                joint["safe_range_rad"] = sorted(
                    joint["sign"] * (count - joint["zero_count"]) * math.tau / 4096
                    for count in counts
                )
        with patch.dict(os.environ, AXEVA_SERVO_RANGES=str(PROFILE), AXEVA_IMU_CALIBRATION=""):
            with patch("mjlab_axeva.robot.axeva_cfg.json.loads", return_value=calibration):
                with self.assertRaisesRegex(ValueError, r"init: .*left_hip_pitch.*stand: .*right_hip_pitch"):
                    get_standup_robot_spec()
                with self.assertRaisesRegex(ValueError, r"HOME: left_hip_pitch, right_hip_pitch$"):
                    get_velocity_robot_spec()

    def test_operator_zero_export_cannot_supply_model_ranges(self):
        own_zero = {"schema_version": 1, "schema": "axeva_tool.three_pose_encoder_ranges"}
        with patch.dict(os.environ, AXEVA_SERVO_RANGES=str(PROFILE), AXEVA_IMU_CALIBRATION=""):
            with patch("mjlab_axeva.robot.axeva_cfg.json.loads", return_value=own_zero):
                with self.assertRaisesRegex(ValueError, "model-frame"):
                    get_robot_spec()

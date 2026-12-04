"""Check the packaged hardware calibration through the normal model builder."""

import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from mjlab_axeva.robot.axeva_cfg import get_robot_spec
from mjlab_axeva.robot.standup_robot_cfg import get_standup_robot_spec
from mjlab_axeva.robot.velocity_robot_cfg import get_velocity_robot_spec


PROFILE = (Path(__file__).resolve().parents[1] / "src/mjlab_axeva/robot/axeva"
           / "robot-calibration.json")


class HardwareCalibrationTest(unittest.TestCase):
    def test_packaged_profile_uses_model_angles(self):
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
                name = row["name"]
                limits = original.joint(name).range
                self.assertLess(limits[0], 0)
                self.assertGreater(limits[1], 0)
                np.testing.assert_allclose(limits, row["safe_range_rad"])
                np.testing.assert_allclose(calibrated.joint(name).range, limits)
                if name.startswith("left_"):
                    right = name.replace("left_", "right_", 1)
                    np.testing.assert_allclose(limits, original.joint(right).range)

    def test_taught_poses_and_home_fit_xml_and_packaged_profile(self):
        for selected in ("", str(PROFILE)):
            with self.subTest(profile=selected), patch.dict(os.environ, AXEVA_SERVO_RANGES=selected):
                get_standup_robot_spec()
                get_velocity_robot_spec()

    def test_incompatible_model_ranges_report_joints_for_each_required_pose(self):
        calibration = json.loads(PROFILE.read_bytes())
        for joint in calibration["joints"]:
            if joint["id"] in (12, 22):
                joint["safe_range_rad"] = [-0.1, 0.1]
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

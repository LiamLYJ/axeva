"""Offline checks of the firmware encoder frame and MuJoCo joint mapping."""

import math
import unittest

import mujoco

from mjlab_axeva.analysis.taught_poses import decode_taught_pose


MODEL = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body pos="0 0 0.12">
      <freejoint/>
      <geom type="sphere" size="0.05"/>
      <body>
        <joint name="hip" range="-0.1 0.1"/>
        <geom type="sphere" size="0.02"/>
      </body>
      <body>
        <joint name="knee" range="-1 1"/>
        <geom type="sphere" size="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="hip"/>
    <motor joint="knee"/>
  </actuator>
</mujoco>
"""


class TaughtPoseTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(MODEL)
        self.pose = {
            "schema_version": 1,
            "units": "encoder_counts",
            "joints": [
                {"id": 13, "position_raw": 32, "offset_bytes": [0, 0]},
                {"id": 12, "position_raw": 1920, "offset_bytes": [4, 7]},
            ],
        }
        self.calibration = {
            "schema_version": 1,
            "status": "calibrated",
            "joints": [
                {
                    "id": 12, "name": "hip", "zero_count": 2048, "sign": -1,
                    "safe_range_rad": [-0.15, 0.15], "offset_bytes": [4, 7],
                },
                {
                    "id": 13, "name": "knee", "zero_count": 4064, "sign": -1,
                    "safe_range_rad": [-0.5, 0.5], "offset_bytes": [0, 0],
                },
            ],
        }

    def test_servo_id_mapping_wrap_and_unclipped_angles(self):
        pose = decode_taught_pose(self.model, self.pose, self.calibration)
        hip = self.model.joint("hip").qposadr[0]
        knee = self.model.joint("knee").qposadr[0]
        self.assertAlmostEqual(pose.qpos[hip], math.pi / 16)
        self.assertAlmostEqual(pose.qpos[knee], -math.pi / 32)
        self.assertEqual(list(pose.qpos[:7]), list(self.model.qpos0[:7]))
        self.assertEqual(pose.outside_mjcf_limits, ("hip",))
        self.assertEqual(pose.outside_board_ranges, ("hip",))

    def test_rejects_changed_encoder_frame(self):
        self.pose["joints"][0]["offset_bytes"] = [1, 0]
        with self.assertRaisesRegex(ValueError, "offset bytes"):
            decode_taught_pose(self.model, self.pose, self.calibration)

"""Offline checks of the firmware encoder frame and MuJoCo joint mapping."""

import math
import unittest

import mujoco
import numpy as np

from mjlab_axeva.analysis.taught_poses import decode_taught_pose, workbench_calibration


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

    def test_signed_multi_turn_zero_preserves_the_taught_branch(self):
        self.calibration["reference"] = "operator_zero_at_A"
        self.calibration["joints"][0].update(zero_count=4112, sign=1, safe_range_rad=[-3.6, -0.02])
        self.pose["joints"][1]["position_raw"] = 1943
        pose = decode_taught_pose(self.model, self.pose, self.calibration)
        angle = pose.qpos[self.model.joint("hip").qposadr[0]]
        self.assertAlmostEqual(math.degrees(angle), -190.634765625)
        self.assertNotIn("hip", pose.outside_board_ranges)

    def test_leg_pair_combines_measured_travel_and_individual_board_ranges(self):
        scale = math.tau / 4096
        archive = {"schema": "axeva_tool.three_pose_encoder_ranges", "reference": "operator_zero_at_A",
                   "counts_per_turn": 4096, "all_ranges_ready": True, "joints": []}
        firmware = {"joints": []}
        for sid, side, sign, b, c, bounds in (
            (12, "left", 1, 98, 105, [-6, 1]),
            (22, "right", -1, 92, 104, [-2, 4]),
        ):
            name = f"{side}_hip_pitch"
            frame = dict(id=sid, zero_count=100, sign=sign, offset_bytes=[0, 0])
            archive["joints"].append(dict(frame, joint=name, status="ok", b_count=b, c_count=c))
            firmware["joints"].append(dict(frame, name=name, safe_range_rad=[v * scale for v in bounds]))

        # The lower end comes from left board travel, the upper end from right B.
        for joint, board in zip(workbench_calibration(archive, firmware)["joints"], firmware["joints"], strict=True):
            np.testing.assert_allclose(joint["simulation_range_rad"], np.array([-6, 8]) * scale)
            np.testing.assert_allclose(joint["safe_range_rad"], board["safe_range_rad"])
        archive["joints"][0]["c_count"] = 99
        with self.assertRaisesRegex(ValueError, "opposite sides of A"):
            workbench_calibration(archive, firmware)

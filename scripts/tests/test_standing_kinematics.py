"""Deterministic model geometry checks; no robot, GPU, or calibration inference."""
import sys
from pathlib import Path
import unittest

import mujoco
import numpy as np

from mjlab_axeva.standing_kinematics import fixed_feet_height_path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_standing_structure import model_reference


class StandingKinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(ROOT / "src/mjlab_axeva/robot/axeva/robot.xml"))
        cls.q = model_reference(cls.model)

    def test_fixed_feet_rise_and_mirrored_joints(self):
        q = self.q.copy()
        path = fixed_feet_height_path(self.model, q, [-.015, -.01, -.005, 0])
        np.testing.assert_array_equal(q, self.q)
        self.assertLess(max(p["feet_position_error_m"] for p in path), 1e-6)
        self.assertLess(max(p["feet_rotation_error_rad"] for p in path), 1e-6)
        for p in path:
            for joint in ("hip_pitch", "knee", "ankle"):
                self.assertAlmostEqual(p["joint_angles_rad"]["left_"+joint],
                                       -p["joint_angles_rad"]["right_"+joint], places=6)
        np.testing.assert_allclose(
            [path[0]["joint_angles_rad"]["left_"+j] for j in ("hip_pitch", "knee", "ankle")],
            [-.15003323, .58298131, .73301453], atol=1e-6)
        self.assertLess(path[-1]["joint_angles_rad"]["left_knee"], path[0]["joint_angles_rad"]["left_knee"])

    def test_infeasible_height_is_not_returned_as_success(self):
        with self.assertRaises(ValueError):
            fixed_feet_height_path(self.model, self.q, [.1])

    def test_invalid_input_and_nonlevel_feet(self):
        for h in ([], [float("nan")], [[0.0]]):
            with self.assertRaises(ValueError): fixed_feet_height_path(self.model, self.q, h)
        for q in (self.q[:-1], np.full(self.model.nq, float("nan"))):
            with self.assertRaises(ValueError): fixed_feet_height_path(self.model, q, [0])
        q = self.q.copy(); q[self.model.joint("left_hip_roll").qposadr[0]] = .1
        with self.assertRaises(ValueError): fixed_feet_height_path(self.model, q, [0])


if __name__ == "__main__":
    unittest.main()

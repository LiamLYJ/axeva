"""Deterministic model geometry checks; no robot, GPU, or calibration inference."""
import json
from pathlib import Path
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from mjlab_axeva.analysis.standing_kinematics import (
    fixed_feet_height_path,
    model_reference,
)

ROOT = Path(__file__).resolve().parents[1]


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
                left, right = (f"{side}_{joint}" for side in ("left", "right"))
                rotations = [p["joint_angles_rad"][name] - self.model.qpos0[self.model.joint(name).qposadr[0]]
                             for name in (left, right)]
                self.assertAlmostEqual(*rotations, places=6)
        np.testing.assert_allclose(path[-1]["qpos"], q, atol=1e-6, rtol=0)
        self.assertLess(path[-1]["joint_angles_rad"]["left_knee"], path[0]["joint_angles_rad"]["left_knee"])

    def test_sagittal_axis_directions_at_workbench_zero(self):
        data = mujoco.MjData(self.model)
        hinges = self.model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE
        data.qpos[self.model.jnt_qposadr[hinges]] = 0.0
        mujoco.mj_forward(self.model, data)
        # The roll link carries the sagittal plane as yaw and roll move. The
        # local +X direction is lateral on the left and medial on the right.
        for side, roll_body, sign in (("left", "hip_l", -1), ("right", "hip_l_2", 1)):
            expected_axis = sign * data.body(roll_body).xmat.reshape(3, 3)[:, 0]
            for axis in ("hip_pitch", "knee", "ankle"):
                name = f"{side}_{axis}"
                joint = self.model.joint(name)
                with self.subTest(joint=name):
                    index = joint.qposadr[0]
                    child = joint.bodyid[0]
                    before = data.xmat[child].reshape(3, 3).copy()
                    eps = 1e-5
                    data.qpos[index] = eps
                    mujoco.mj_forward(self.model, data)
                    after = data.xmat[child].reshape(3, 3)
                    observed_axis = Rotation.from_matrix(after @ before.T).as_rotvec() / eps
                    np.testing.assert_allclose(observed_axis, expected_axis, atol=1e-9)
                    data.qpos[index] = 0.0
                    mujoco.mj_forward(self.model, data)

    def test_right_knee_matches_supported_measurements(self):
        reference = ROOT / "src/mjlab_axeva/robot/axeva/standup_reference.json"
        poses = json.loads(reference.read_text())["joint_pos_rad"]
        data = mujoco.MjData(self.model)
        for pose, measured in (("init", 50), ("stand", 135)):
            with self.subTest(pose=pose):
                for name, angle in poses[pose].items():
                    data.qpos[self.model.joint(name).qposadr[0]] = angle
                mujoco.mj_forward(self.model, data)
                hip, knee, ankle = [self.model.joint("right_" + n).id
                                    for n in ("hip_pitch", "knee", "ankle")]
                axis = data.xaxis[knee]
                thigh = data.xanchor[hip] - data.xanchor[knee]
                shank = data.xanchor[ankle] - data.xanchor[knee]
                thigh -= (thigh @ axis) * axis
                shank -= (shank @ axis) * axis
                interior = np.arctan2(np.linalg.norm(np.cross(thigh, shank)), thigh @ shank)
                self.assertAlmostEqual(np.rad2deg(interior), measured, delta=5)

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

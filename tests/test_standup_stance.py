"""Check deterministic stance generation against the validated physical model."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mjlab_axeva.training.standup.stance import StanceFitCfg, generate_stance


ROOT = Path(__file__).resolve().parents[1]


class StandupStanceTests(unittest.TestCase):
    def test_recreates_validated_standing_bias(self):
        # Independent values retained from the 2026-12-04 accepted demonstration.
        expected = {
            "left_hip_yaw": -0.04364489611713827,
            "left_hip_roll": -0.0815956108874235,
            "left_hip_pitch": 0.11865545071265493,
            "left_knee": -0.04443291054621645,
            "left_ankle": -0.0998839937573031,
            "right_hip_yaw": -0.02819014228569841,
            "right_hip_roll": 0.03455863420399024,
            "right_hip_pitch": -0.07521895230785258,
            "right_knee": -0.016670121971308127,
            "right_ankle": -0.09036625289214317,
        }
        (ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as directory:
            output = Path(directory) / "standing-target.json"
            generated = generate_stance(output)
            self.assertEqual(json.loads(output.read_text()), generated)
        fit = generated["standing_fit"]
        for name, offset in expected.items():
            self.assertAlmostEqual(fit["joint_offset_rad"][name], offset, delta=1e-7)
        for name in ("neck_pitch", "head_pitch", "head_yaw", "head_roll"):
            self.assertEqual(fit["joint_offset_rad"][name], 0.0)
        self.assertAlmostEqual(generated["stand_root_pose_wxyz"][2], 0.11739751753432773, delta=1e-8)
        self.assertLess(abs(fit["sole_height_difference_m"]), 5e-6)
        self.assertLess(np.linalg.norm(fit["center_of_mass_offset_xy_m"]), 5e-5)
        self.assertGreater(np.min(np.asarray(fit["sole_up_normals"])[:, 2]), 0.99999)

    def test_rejects_invalid_joint_bounds(self):
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            generate_stance(ROOT / "tmp" / "invalid-stance.json", StanceFitCfg(max_joint_offset_rad=-0.1))


if __name__ == "__main__":
    unittest.main()

"""Regression coverage for mjlab task discovery in a fresh interpreter."""

import importlib.util
import subprocess
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("mjlab"), "requires the training dependencies")
class TaskRegistrationTests(unittest.TestCase):
    def test_robot_config_can_be_imported_before_mjlab(self):
        # Task registration only happens on mjlab's first import in a process.
        probe = """
import importlib
import sys

importlib.import_module(sys.argv[1])
from mjlab.tasks.registry import load_env_cfg

for task in ("Mjlab-Velocity-Flat-Axeva", "Mjlab-Init-To-Stand-Axeva"):
    load_env_cfg(task)
"""
        for name in ("axeva_cfg", "velocity_robot_cfg", "standup_robot_cfg"):
            module = f"mjlab_axeva.robot.{name}"
            with self.subTest(module=module):
                run = subprocess.run(
                    [sys.executable, "-B", "-c", probe, module],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

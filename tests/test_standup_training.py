"""Checkpoint selection and parameter validation for the reproducible trainer."""

from dataclasses import replace
import unittest

from mjlab_axeva.training.standup.config import TrainingConfig
from mjlab_axeva.training.standup.train import select_round


class StandupTrainingTests(unittest.TestCase):
    def test_latest_perfect_round_precedes_held_out_evaluation(self):
        rows = [{"round": index, "n": 4, "cycle": count}
                for index, count in enumerate((3, 4, 4, 3))]
        self.assertEqual(select_round(rows, cold=False), 2)

    def test_cold_cycle_failure_disqualifies_an_otherwise_good_round(self):
        rows = [dict(round=i, n=4, cycle=4, cold_init=4, cold_cycle=passed)
                for i, passed in enumerate((4, 3, 3))]
        self.assertEqual(select_round(rows, cold=True), 0)
        with self.assertRaisesRegex(RuntimeError, "No training round"):
            select_round(rows[1:], cold=True)

    def test_smoke_can_only_bypass_selection_when_explicit(self):
        rows = [dict(round=0, n=4, cycle=0)]
        with self.assertRaises(RuntimeError):
            select_round(rows, cold=False)
        self.assertEqual(select_round(rows, cold=False, smoke=True), 0)

    def test_invalid_config_is_rejected_before_training(self):
        config = TrainingConfig()
        config.validate()
        config.smoke().validate()
        for options in (dict(actor_rounds=7), dict(cold_envs=0), dict(actor_seed=-1),
                        dict(actor_updates=1.5), dict(rise_generation=12)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                replace(config, **options).validate()


if __name__ == "__main__":
    unittest.main()

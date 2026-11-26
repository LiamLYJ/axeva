# Hardware and model contract

Live servo control belongs to the sibling `axeva_fw` repository. Its
`calibration/init.json` and `calibration/stand.json` are the sole maintained taught
hardware poses; this repository does not duplicate them. Runtime sensing and
control logs stay in firmware `tmp/`, outside version control.

## Joint mapping

| Model joint | Servo ID |
| --- | --- |
| left_hip_yaw / roll / pitch | 10 / 11 / 12 |
| left_knee / ankle | 13 / 14 |
| neck_pitch / head_pitch / head_yaw / head_roll | 30 / 31 / 32 / 33 |
| right_hip_yaw / roll / pitch | 20 / 21 / 22 |
| right_knee / ankle | 23 / 24 |

MJCF actuator order is left leg, head/neck, right leg. Firmware bus scans use
10–14, 20–24, 30–34 instead. ID 34 is the unmodeled mouth and excluded from pose
commands. `scripts/check_model.py` checks model joint ordering, while the
firmware `scripts/check-model.py` checks the cross-repository model contract.

Encoder counts/offsets are not model radians. Mechanical zero, sign and full
travel limits remain uncalibrated; coordinate recentering is not that calibration.
The fixed IMU is on the blue belly board; the yellow external board translates
UART levels. Its mounting rotation into body axes is not calibrated. These
facts prevent treating saved counts or sensor vectors as policy inputs directly.

## Offline kinematics

```sh
uv run --frozen python scripts/check_model.py --training-scene
uv run --frozen python -m unittest discover -s tests
uv run --frozen python scripts/analyze_standing_structure.py
```

[`standing_kinematics.py`](../src/mjlab_axeva/analysis/standing_kinematics.py)
computes a model-only fixed-feet sagittal height path
using bounded least squares and MuJoCo forward kinematics. The analysis script
uses a deterministic model fixture and writes plots/JSON beneath `tmp/structure`.
Its tests cover mirrored motion, fixed feet, infeasible heights and invalid inputs.
This is a geometric baseline; it is not a balance controller or executable
hardware trajectory. It does not alter training HOME, rewards or evaluation.

The obsolete bench-capture analyzer and chronological hardware reports have
been retired. Current motion outcomes and release checks are owned and tested
by the firmware controller. CAD and mesh/inertia validation remain in their
respective source directories rather than in duplicated hardware trial records.

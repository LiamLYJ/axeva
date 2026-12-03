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

The fixed IMU is on the blue belly board. The yellow external board translates
UART levels. The firmware calibration provides an estimated IMU mounting
rotation into body axes.

## Measured parameters for ax650n-qmi8658a

The packaged [robot-calibration.json](../src/mjlab_axeva/robot/axeva/robot-calibration.json)
is a snapshot of `axeva_fw/calibration/robot-calibration.json`. Its
`workbench` header identifies the session and SHA-256 hashes of the source
encoder and IMU exports in `axeva_tool/calibration/ax650n-qmi8658a/`.
Each firmware joint stores its measured A/B/C counts and operator direction
under `workbench`. Use `q_operator = sign_operator × (count − A) × 2π/4096`
for these signed counts. For MJCF positions use the calibrated model `zero_count`
and `sign`. For example, the head-roll right and left endpoints are −12.66°
and +14.15° relative to the operator's A, or −11.51° and +15.29° in MJCF.

The following settings are independent. Use the first for IMU observations.
The second applies the intersection of firmware `safe_range_rad` (configured
single-turn operating travel) and the original MJCF
range to each hinge. Firmware command-only caps apply when producing board
goals. Raw `axeva-encoder-ranges.json` uses the operator frame and requires
conversion through the firmware mapping before use as joint limits.

```sh
profile="$PWD/src/mjlab_axeva/robot/axeva/robot-calibration.json"
export AXEVA_IMU_CALIBRATION="$profile"
export AXEVA_SERVO_RANGES="$profile"
```

The measured gyro bias and six-face correction are active in this profile.
The separate mounting estimate from this workbench session had a 10.17°
independent gravity-direction error, so the profile retains the firmware's
previous body-from-sensor estimate.

The operator extended one encoder bound each on IDs 12, 13, 22, 23 and 30
on 2026-12-02. The packaged profile retains the original A/B/C measurements.
The configured ranges admit the taught init, stand and velocity HOME when
intersected with the MJCF. To reproduce the original MJCF limits,
unset `AXEVA_SERVO_RANGES`.

## Preview firmware-taught poses in MuJoCo

From the Axeva simulation checkout:

```sh
uv run --frozen python scripts/view_robot.py --pose init
uv run --frozen python scripts/view_robot.py --pose stand
```

Use `--calibration-dir` if the firmware checkout is elsewhere, or `--check-only`
to report the imported pose without a window. The preview reads the original
pose files and `robot-calibration.json`, verifies the encoder offset bytes, and
uses the firmware's wrap, sign, and zero count to map each servo ID to a named
MJCF joint. The joint zeros are estimated from taught stand and training STAND.

The viewer keeps the MJCF base position and orientation and uses forward
kinematics. It reports angles outside the MJCF limits and the calibrated
board ranges without clipping. The taught snapshots were captured with support.
Root pose and contact conditions for a dynamic training reset need separate
validation.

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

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

All 14 MJCF hinge angles use the second A from the axeva_tool three-pose
archive as zero. In that frame the angle is `sign * (count - A) * 2π / 4096`,
using continuous signed counts. Each archived pose also provides a single-turn
display in `single_turn_counts` (0–4095). For example, ID 12 at A displays
16 and its continuous reading is 4112. The firmware calibration lists A/B/C
single-turn counts by servo ID. Its init and stand files already use counts in this interval. First combine each joint's measured B/C travel
and its full init ↔ stand command interval, including the operator-set margins.
For each left/right leg pair, both simulated hinges take the lower of the two
lower bounds and the higher of the two upper bounds. For example, left hip
pitch contributes −203.20° (ID 12, count 1800 relative to A=4112) and right
hip pitch contributes +32.34° (ID 22, count 923 relative to A=1291, sign −1).
Both hinges use that interval in the MJCF and packaged simulation profile.
Firmware command checks use each individual servo's single-turn bounds.

MJCF hinge positions use the same signed workbench radians as the firmware.
A hinge rotates the CAD assembly through `qpos - ref`. Its `ref` is the
workbench angle that places that hinge in its authored CAD configuration.
The calibration survey's simultaneous `captures.servo_snapshots` record
`90cd9bb92fd84e9eab01aa4ef94c9dfe` supplies old-CAD angles and encoder readings
for all 14 axes. For a surveyed position, compute `ref = q_workbench - s * q_CAD`,
where `s` is the new hinge axis dotted with the old CAD hinge axis.

The left thigh was also measured at count 3621 (20° backward) and count 3608
(25° backward). The fit averages the two left hip pitch estimates and preserves
the simultaneously observed vertical shank. The right knee's interior angle
was measured at approximately 135° at count 1321 and 50° at count 2386.
Together with the thigh/shank survey (right knee count 1065), these
measurements give the rotation sense and mean reference for the right knee.
The measured body geometry, bilateral flexion direction and nearly upright
seated support constrain the hip directions and left knee fit. Hip motion
across the full trajectory and the seated left knee angle have no independent
absolute measurement. B/C describe travel in the operator's frame. The
corrected model reproduces both independently measured right knee angles to
within 5°. Head and other leg references use the simultaneous survey. All
command counts and angle limits still use A.

Both settings are optional. Use either one independently from the repository root.

```sh
profile="$PWD/src/mjlab_axeva/robot/axeva/robot-calibration.json"
export AXEVA_IMU_CALIBRATION="$profile"  # Estimate body-frame gravity from IMU readings
export AXEVA_SERVO_RANGES="$profile"     # Intersect MJCF hinge limits with safe_range_rad
```

The packaged range profile duplicates the default XML limits. The optional loader
checks actuator names, IDs and overlapping angular ranges. Task construction checks that
init, stand and walking HOME lie inside the selected joint ranges.
The IMU uses measured gyro bias, six-face accelerometer correction and the
earlier firmware mounting estimate.

## Preview firmware-taught poses in MuJoCo

From the Axeva simulation checkout:

```sh
uv run --frozen python scripts/view_robot.py --pose init
uv run --frozen python scripts/view_robot.py --pose stand
```

Use `--calibration-dir` and `--encoder-archive` for non-sibling checkouts.
The preview checks encoder offsets against the workbench archive and uses the
original taught counts. It reports out-of-range angles without clipping.
The reset base placement is fitted to both soles and the inboard plate edge
for init and to both soles with level trunk pitch for stand. In the stand-up
task, the authored hip-roll bearing and servo meshes on each side can also
contact the table as the unpowered joints settle. Their collision mask
excludes contact with robot parts, and the existing body inertias remain
in use. The viewer shows forward kinematics. Use the native stand-up check
to measure loaded contacts and free-body drift.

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

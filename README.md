# Axeva

One flat-ground velocity tracking task for the assembled MicroDuck-shaped
Axeva. The MJCF contains 14 actuated joints, two feet and an IMU. Training
uses mjlab, RSL-RL and a BAM M6 model for the Feetech HD-1910 servos.

```bash
uv sync --frozen
uv run --frozen python scripts/check_model.py --training-scene
uv run --frozen python scripts/view_robot.py  # desktop GUI, static home pose
uv run --frozen python scripts/simulate_squat.py  # squat, stand, then squat
uv run --frozen list-envs
uv run --frozen train Mjlab-Velocity-Flat-Axeva --env.scene.num-envs 4096
```

On macOS, `view_robot.py` automatically restarts under the virtual environment's
`mjpython` when opening the viewer.

The registered train/play tasks load `src/mjlab_axeva/robot/axeva/robot.xml`
and its `assets/backpack_box.stl` directly. The current plate shifts the outer
25 mm strips of its bottom 20 mm rearward by 16 mm, keeping the central 52 mm
in the original plane. The provisional backpack mass is 163.81 g: 53.81 g
printed mount, 80 g AX650N and 30 g UnoQ, with COM and inertia recomputed from
the revised mesh. RX DPHY, USB devices and metal spacers still need weighing.
`check_model.py --training-scene` checks CAD/runtime STL identity and compiles
both registered scenes on CPU to verify the loaded mesh, pose and inertia;
it does not run PPO or test a trained policy. Existing running processes must
be restarted to load the revised model.

Backpack/PCB geometries currently provide visuals and explicit body inertia.
The task collision filter enables only the two foot collision geometries,
so the self-collision reward does not detect leg-to-backpack interference.
The mechanical clearance change alone does not teach the policy to avoid
this contact; dedicated collision proxies are still needed for that behavior.

The first policy controls joint position residuals around the STAND pose and
tracks a body twist command `(vx, vy, wz)` on flat ground. Its actor input is
51 values and output is 14 actions. Checkpoints from the previous 8-joint
quadruped task and MicroDuck's 61-input policy are not compatible.

The 1910 M6 values are a public starting point, not measurements of this
robot. The MJCF still uses MicroDuck's XL330-era visual meshes and link mass
properties. Before hardware use, measure mass/inertia and servo response, and
verify every joint zero, sign, limit, firmware gain, voltage and IMU frame.
The standalone `scene.xml` is a geometry preview; its motors require a
controller and will not hold a standing pose by themselves.

Use mjlab's `play` command for a trained Axeva policy.

To exercise the measured AX650N IMU in `train` or `play`, set the path from
the repository root before launching the task.

```sh
export AXEVA_IMU_CALIBRATION="$PWD/src/mjlab_axeva/robot/axeva/robot-calibration.json"
```

This firmware-format file contains the measured gyro bias and six-face
accelerometer correction. Its mounting quaternion comes from the earlier
firmware estimate. The simulation models the raw sensor and applies the
correction to actor and critic observations. The default observation path is
used when the variable is unset. The same file supports optional physical
joint limits via `AXEVA_SERVO_RANGES`. See the configured limits and their
compatibility with taught poses in [the hardware contract](hardware/README.md).

`scripts/simulate_squat.py` plays a MuJoCo pose trajectory from a 50 mm squat
to the existing stand pose and back. It uses the bounded fixed-foot sagittal IK
path and model joint limits. The trajectory is kinematic playback with MuJoCo
rendering and contact geometry, not a dynamics or balance test and not a trained
policy. Use `--headless` for a command-line geometry check, or adjust
`--squat-depth`, `--transition-seconds`, `--hold-seconds` and `--cycles`.

## Init and stand transitions

`Mjlab-Init-To-Stand-Axeva` learns both directions between the hardware-taught
init and stand poses. The actor takes 49 values and outputs 14 joint actions.
The final observation slot, `obs[48]`, takes three values. `-1` requests
the taught init pose, `0` holds the current endpoint, and `1` requests the
taught stand pose. The policy keeps the existing joint order and STAND-relative
action offset.

Training changes direction within an episode, preserving the full simulated
state and action history. After an endpoint settles, the task either reverses
directly or first sends `0` for a hold. A six-second timeout also reverses an
incomplete transition so the policy can practice recovery. The velocity task
uses its separate 51-value interface.

The pose snapshot contains model radians and source hashes from axeva_fw.
The init base placement is fitted to the two soles and the mounting plate's
52 mm inboard lower edge. This task extends the edge's contact proxy by 2.5 mm
to accommodate the current model geometry. Run the native MuJoCo stability
check before training after any change to masses, pose or geometry.

```bash
uv run --frozen python scripts/check_standup_init.py --calibration-dir ../axeva_fw/calibration
uv run --frozen train Mjlab-Init-To-Stand-Axeva --env.scene.num-envs 64 --agent.max-iterations 12 --agent.save-interval 6 --agent.logger tensorboard --agent.seed 42
```

The small run checks the training pipeline and ONNX export. Sustained standing
needs a separate policy evaluation after training.

To correct a policy that can rise but folds into the wrong seated pose, use the
existing PPO checkpoint as the rising teacher. The CUDA trainer fits the same
actor on continuous rollouts, using the measured joint positions and the taught
init pose for seated examples. The six rounds progressively hand control to
the student. The exported network runs on its own.

```bash
uv run --frozen python scripts/train_standup_recovery.py path/to/model_599.pt logs/seat-recovery
uv run --frozen python scripts/eval_standup_cycle.py logs/seat-recovery/round_5.onnx logs/seat-recovery/cycle.json
uv run --frozen python scripts/play_standup_onnx.py logs/seat-recovery/round_5.onnx
```

The evaluator exercises direct reversals and zero-command holds without
resetting. It reports uninterrupted endpoint stability, settling times, both
soles and backplate contact, and the largest joint error.

Source and license details: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Hardware/model joint mapping and offline kinematics:
[hardware/README.md](hardware/README.md). Taught hardware poses are maintained only in the firmware repository and do not replace STAND or calibrate model joint angles.

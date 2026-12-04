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
The velocity task enables the two foot collision geometries,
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

Training uses the default simulated observations and MJCF limits. To exercise
the measured IMU or apply the calibrated joint ranges, enable the corresponding
setting in the [hardware guide](hardware/README.md#measured-parameters-for-ax650n-qmi8658a).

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

The task reads its endpoint joint angles in radians from the pose snapshot.
The check below compares them with the firmware poses using the workbench calibration.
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

The complete feedback-demonstration training recipe is available as
`train-standup`. Run it on the NVIDIA server using a separate Linux environment.
The source checkout supplies all inputs, including the MJCF, taught poses,
stance-fit objective, search parameters and random seeds.

```bash
cd ~/src/mac_local
export UV_PROJECT_ENVIRONMENT="$HOME/src/axeva-training/envs/standup-linux"
uv sync --frozen
CUDA_VISIBLE_DEVICES=1 uv run --frozen train-standup --output "$HOME/src/axeva-training/runs/standup-reproduction"
```

Use a new output directory for each invocation. The command generates
`standing-target.json` from the XML using bounded least squares, searches
feedback teachers, trains the 49-input actor, selects `selected/model.pt`,
and uses that newly generated checkpoint for cold-start recovery. Every
completed round saves its checkpoint, ONNX and development results.

The recorded defaults in `training/standup/config.py` use rise search seed
702 (768 candidates, two repeats, 12 generations), standing search seed
1822 (256 candidates, two repeats, five generations), six actor rounds of
2500 updates with 160 environments and seed 1542, and four cold-start
rounds of 1800 updates with 128 environments and seed 5107. The previously validated rise generation 2 and standing generation 4 are
checked first. If numerical differences cause a teacher to fail, the generated
alternatives are checked in ascending generation order. Every selected rise
teacher must complete all 12 development cycles, and every standing teacher
must pass all 12 cold zero-command holds. The chosen generation is recorded. Actor selection takes the latest round that passes every development
trial. Cold-start selection additionally requires the initial zero-command
hold and the following complete cycle to pass.

The selected ONNX runs both `commanded_cycle` and `cold_init_cycle` with 32
independent trials. Success writes `run.json` with `status: accepted` and
`final/policy.onnx`. A failed selection or acceptance test exits with an error
and records the failed stage. The output also contains the resolved
`config.json`, stance-fit parameters, source fingerprints, dependency versions,
selection decisions and per-trial evaluation reports. Exact floating-point
weights can depend on the GPU and numerical-library versions; the continuous
cycle acceptance tests establish the reproduced behavior.

For an end-to-end entrypoint check, use a fresh output directory and `--smoke`.
This exercises every stage with a small workload and saves its network under
`smoke-candidate`. `status: smoke_completed` reports execution of the pipeline;
check `accepted` and the evaluation JSON for motion performance. Numerical
training overrides can be supplied using `--config path/to/overrides.json`.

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

For the four-command acceptance test, use `--protocol commanded_cycle`.
It applies `+1, 0, -1, 0` to every environment for 8, 2, 8 and 2 seconds.
Use `--protocol cold_init_cycle` to start with four additional seconds at
`0` in the seated pose. On macOS, add `--device cpu` for either test.

Open the interactive native window on macOS with
`uv run --frozen mjpython scripts/play_standup_onnx.py path/to/policy.onnx --viewer native`.
It opens paused in init. The Up, Left and Down arrows immediately send
stand, hold and sit, respectively, and resume the simulation.

Source and license details: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Hardware/model joint mapping and offline kinematics:
[hardware/README.md](hardware/README.md). Taught hardware poses are maintained only in the firmware repository and do not replace STAND or calibrate model joint angles.

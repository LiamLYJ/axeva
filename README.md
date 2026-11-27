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

To run a MuJoCo policy with an IMU profile exported by `axeva_tool`, set
`AXEVA_IMU_CALIBRATION` to the JSON file before starting `train` or `play`.
The simulation then uses the profile's sensor mounting, gyro bias and scale,
accelerometer matrix and offset. Actor and critic angular-rate and projected-
gravity observations are read through the calibrated simulated IMU path. With
the variable unset, the existing observations remain active.

`scripts/simulate_squat.py` plays a MuJoCo pose trajectory from a 50 mm squat
to the existing stand pose and back. It uses the bounded fixed-foot sagittal IK
path and model joint limits. The trajectory is kinematic playback with MuJoCo
rendering and contact geometry, not a dynamics or balance test and not a trained
policy. Use `--headless` for a command-line geometry check, or adjust
`--squat-depth`, `--transition-seconds`, `--hold-seconds` and `--cycles`.

Source and license details: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Hardware/model joint mapping and offline kinematics:
[hardware/README.md](hardware/README.md). Taught hardware poses are maintained only in the firmware repository and do not replace STAND or calibrate model joint angles.

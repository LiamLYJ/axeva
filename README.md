# Rescuer

One flat-ground velocity tracking task for the assembled MicroDuck-shaped
Rescuer. The MJCF contains 14 actuated joints, two feet and an IMU. Training
uses mjlab, RSL-RL and a BAM M6 model for the Feetech HD-1910 servos.

```bash
uv sync --frozen
uv run --frozen python scripts/check_model.py
uv run --frozen python scripts/view_robot.py  # desktop GUI, static home pose
uv run --frozen list-envs
uv run --frozen train Mjlab-Velocity-Flat-Rescuer --env.scene.num-envs 4096
```

On macOS, `view_robot.py` automatically restarts under the virtual environment's
`mjpython` when opening the viewer.

The first policy controls joint position residuals around the STAND2 pose and
tracks a body twist command `(vx, vy, wz)` on flat ground. Its actor input is
51 values and output is 14 actions. Checkpoints from the previous 8-joint
quadruped task and MicroDuck's 61-input policy are not compatible.

The 1910 M6 values are a public starting point, not measurements of this
robot. The MJCF still uses MicroDuck's XL330-era visual meshes and link mass
properties. Before hardware use, measure mass/inertia and servo response, and
verify every joint zero, sign, limit, firmware gain, voltage and IMU frame.
The standalone `scene.xml` is a geometry preview; its motors require a
controller and will not hold a standing pose by themselves.

`scripts/play.py`, `scripts/leg_lift.py` and `scripts/foot_workspace.py` are
legacy four-leg examples and do not apply to this robot. Use mjlab's `play`
command for a trained Rescuer policy.

Source and license details: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

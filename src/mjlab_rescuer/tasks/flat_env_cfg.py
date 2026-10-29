"""Rescuer flat-ground forward-velocity task.

Step 3 (architecture): the env cfg builds on mjlab's
``make_velocity_env_cfg()`` base template the same way mjlab_microduck and the
bundled go1 cfg do — sensors, observations, rewards, and events come from the
shared template, and only robot-specific wiring is overridden here.

Step 4 (curricula): microduck's proven ramps — action-rate weight tightens
after the gait bootstraps, the standing-env fraction grows once walking is
established, and the CoM randomization range widens gradually.
"""

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_rescuer.robot.rescuer_constants import RESCUER_ROBOT_CFG
from mjlab_rescuer.tasks import mdp as rescuer_mdp

# Curriculum stages are expressed in env steps: iteration * NUM_STEPS_PER_ENV.
NUM_STEPS_PER_ENV = 24

# Fraction of envs forced to turn in place (lin=0, |ang| in [0.4*max, max])
# each resample — independent uniform sampling leaves pure turning ~2% of the
# experience and spin commands stay untrained (step5 eval overshot turn
# commands 3x; same finding as microduck's 2026-07 audit).
TURN_IN_PLACE_FRACTION = 0.15

FOOT_GEOM_NAMES = (
    "front_left_foot",
    "front_right_foot",
    "rear_left_foot",
    "rear_right_foot",
)
FOOT_SITE_NAMES = tuple(f"{name}_site" for name in FOOT_GEOM_NAMES)


def make_rescuer_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the Rescuer flat velocity environment (base template + wiring)."""

    # --- Sensors. Replace the template's terrain ray scan with the microduck
    # set: feet ground contact, self collision, per-foot terrain height scan.
    # The foot sites were added to robot.xml in step 2.
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="geom", pattern=FOOT_GEOM_NAMES, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    foot_height_scan_cfg = TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(
            ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITE_NAMES
        ),
        pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),  # Terrain only.
        debug_vis=False,
    )

    cfg = make_velocity_env_cfg()

    # --- Scene.
    # CRITICAL: the velocity template defaults to the ROUGH terrain generator
    # (ROUGH_TERRAINS_CFG + max_init_terrain_level=5). Until step 4, this env
    # was silently training on random stairs/slopes: env origins sit at the
    # generated heightfield cells (z=-0.39 observed), robots spawned inside
    # slopes and every "fell_over" metric was terrain, not policy. These two
    # lines are the microduck flat override.
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.entities = {"robot": RESCUER_ROBOT_CFG}
    cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg, foot_height_scan_cfg)
    cfg.viewer.body_name = "trunk"
    cfg.viewer.distance = 1.5

    # --- Actions. Action = residual around the home stance
    # (use_default_offset=True reads default_joint_pos from the entity's
    # init_state, i.e. HOME_JOINT_POS). ±0.5 rad covers the swing needed for
    # walking; retune in step 4.
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 0.5

    # --- Observations.
    # The real robot has no velocity estimate: base_lin_vel is privileged
    # (critic only), same as microduck. The terrain_scan sensor is gone, so
    # drop its obs term from both groups.
    del cfg.observations["actor"].terms["base_lin_vel"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]
    cfg.observations["critic"].terms["base_lin_vel"] = ObservationTermCfg(
        func=mdp.base_lin_vel,
        scale=1.0,
    )

    # Actor and critic share the joint_pos/joint_vel term objects from the
    # template — deepcopy before mutating one side (microduck convention).
    for grp in ("actor", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(
                cfg.observations[grp].terms[term]
            )

    # Encoder-bias DR: the startup event randomizes a per-env constant joint
    # encoder offset; feed the biased pos to the actor only (what the real
    # encoders report), critic keeps the true value.
    cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
    cfg.observations["critic"].terms["joint_pos"].params["biased"] = False

    # Tight, hardware-plausible sensor noise (microduck values). The critic
    # group has enable_corruption=False, so it sees clean data.
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(
        n_min=-0.03, n_max=0.03
    )
    cfg.observations["actor"].terms["projected_gravity"].noise = Unoise(
        n_min=-0.01, n_max=0.01
    )
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(
        n_min=-0.001, n_max=0.001
    )
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(
        n_min=-0.25, n_max=0.25
    )

    # --- Commands. Fixed, modest ranges (no widening curriculum yet).
    # heading_command MUST stay off: the template default is True, which puts
    # a heading ANGLE (±pi) in the third command slot. track_angular_velocity
    # compares that slot against the yaw RATE (rad/s) — a garbage signal that
    # polluted the entire yaw channel in the step4a/b runs (error_vel_yaw ~1.2
    # with |cmd| <= 0.5, and the eval harness showed obs commands outside our
    # ranges). With heading off the command vector is the 3D twist [vx, vy, wz].
    # rel_standing_envs starts small and is ramped by the curriculum below
    # (zero-command behavior is the deployment idle state, but too many
    # standing envs early on slows gait discovery).
    command: UniformVelocityCommandCfg = cfg.commands["twist"]
    command.heading_command = False
    command.ranges.heading = None  # Required once heading_command is off.
    command.ranges.lin_vel_x = (-0.3, 0.3)
    command.ranges.lin_vel_y = (-0.2, 0.2)
    command.ranges.ang_vel_z = (-0.5, 0.5)
    command.rel_standing_envs = 0.02
    command.rel_heading_envs = 0.0
    # command.debug_vis = False
    command.viz.z_offset = 0.5

    # Swap in the turn-in-place-capable subclass, then enable the bucket.
    cfg.commands["twist"] = rescuer_mdp.VelocityCommandCommandOnlyCfg(
        **vars(command)
    )
    cfg.commands["twist"].rel_turn_in_place_envs = TURN_IN_PLACE_FRACTION

    # --- Events.
    # Reset pose: near-ground (0..2 cm above default). The air-drop reset
    # (microduck +12..13 cm) is for BAM-actuated robots whose voltage-limited
    # compliance absorbs landings; our rigid XML PD (kp=10) topples on every
    # drop — step4d/e measured 23-25 falls per episode, dominated by
    # reset-falls. Landing-from-air can come back once the real actuator
    # model lands (step 7).
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.02)
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOM_NAMES
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)
    cfg.events["base_com"].params["asset_cfg"].body_names = ("trunk",)
    # CoM offsets start at microduck's curriculum START value; the range is
    # ramped by the com_range curriculum below.
    cfg.events["base_com"].params["ranges"] = {
        0: (-0.003, 0.003),
        1: (-0.003, 0.003),
        2: (-0.003, 0.003),
    }
    # Velocity pushes every 3-6 s, ±0.3 m/s (microduck ranges: bigger than max
    # walk speed every 1-3 s trains a permanently nervous gait).
    cfg.events["push_robot"].interval_range_s = (3.0, 6.0)
    cfg.events["push_robot"].params["velocity_range"] = {
        "x": (-0.3, 0.3),
        "y": (-0.3, 0.3),
    }

    # --- Rewards. Weights/std tuned to the 8-DOF quadruped scale, starting
    # from microduck's recipe and go1's quadruped pose stds.
    # Tracking stds tightened after the step4j eval: with sqrt(0.1)/sqrt(0.5)
    # the policy stopped at 67-80% of the commanded speed and overshot turn
    # commands 2.5x (err 0.75 rad/s still scored 0.32). Tighter Gaussians
    # raise the precision bar for the step5 long run.
    cfg.rewards["track_linear_velocity"].weight = 2.0
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.05)
    cfg.rewards["track_angular_velocity"].weight = 2.0
    cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.25)
    # L2 yaw cost with a live gradient at large errors — the Gaussian alone
    # let step4i converge to a constant ~3.7 rad/s spin (cost ~1.4/step at
    # that error, decisive against the air_time gain; negligible when
    # tracking well).
    cfg.rewards["yaw_tracking_l2"] = RewardTermCfg(
        func=rescuer_mdp.yaw_tracking_l2,
        weight=-0.1,
        params={"command_name": "twist"},
    )

    cfg.rewards["upright"].weight = 1.0
    cfg.rewards["upright"].params["std"] = math.sqrt(0.1)
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk",)

    cfg.rewards["pose"].weight = 1.0
    cfg.rewards["pose"].params["std_standing"] = {
        r".*hip.*": 0.1,
        r".*knee.*": 0.1,
    }
    cfg.rewards["pose"].params["std_walking"] = {
        r".*hip.*": 0.3,
        r".*knee.*": 0.35,
    }
    cfg.rewards["pose"].params["std_running"] = cfg.rewards["pose"].params[
        "std_walking"
    ]

    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk",)
    cfg.rewards["angular_momentum"].weight = -0.02

    # Air-time window [0.1, 0.5] s for the BOOTSTRAP phase. The 1000-iter
    # probe showed feet staying airborne ~0.7 s (slow tentative steps) while
    # microduck (0.125, 0.3) window scored them as zero — so stepping got no
    # gradient and the deterministic policy collapsed to standing still.
    # Reward what the robot can currently produce; tighten toward
    # [0.125, 0.3] once a real trot exists.
    cfg.rewards["air_time"].weight = 3.0
    cfg.rewards["air_time"].params["command_threshold"] = 0.01
    cfg.rewards["air_time"].params["threshold_min"] = 0.1
    cfg.rewards["air_time"].params["threshold_max"] = 0.5

    cfg.rewards["foot_clearance"].params["command_threshold"] = 0.01
    cfg.rewards["foot_clearance"].params["target_height"] = 0.02
    cfg.rewards["foot_swing_height"].params["command_threshold"] = 0.01
    cfg.rewards["foot_swing_height"].params["target_height"] = 0.02
    cfg.rewards["foot_slip"].weight = -0.1
    cfg.rewards["foot_slip"].params["command_threshold"] = 0.01
    for reward_name in ["foot_clearance", "foot_slip"]:
        cfg.rewards[reward_name].params["asset_cfg"].site_names = FOOT_SITE_NAMES
    cfg.rewards.pop("soft_landing", None)

    # Self-collision penalty (legs vs trunk); the legs cannot actually reach
    # far enough to crash into each other, but a positive signal keeps them
    # clear of the trunk box.
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )

    # NaN guards: the critic's sensor-derived obs terms read contact/raycast
    # data that can go non-finite under degenerate contact impulses (stiff
    # actuators + falls). Sanitize them and terminate envs whose physics
    # state went NaN before it cascades into the buffers (step4e crash).
    for _term, _safe in (
        ("foot_contact_forces", rescuer_mdp.foot_contact_forces_safe),
        ("foot_height", rescuer_mdp.foot_height_safe),
        ("foot_air_time", rescuer_mdp.foot_air_time_safe),
    ):
        if _term in cfg.observations["critic"].terms:
            cfg.observations["critic"].terms[_term].func = _safe
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=rescuer_mdp.robot_state_is_nan,
        time_out=False,
        params={"sensor_names": (feet_ground_cfg.name,)},
    )

    # --- Curricula.
    # Flat terrain + fixed command ranges: drop the template's terrain-level
    # and velocity-ramp curricula.
    del cfg.curriculum["terrain_levels"]
    del cfg.curriculum["command_vel"]

    # Action-rate smoothing: gentle while the gait bootstraps, then tighten to
    # -1.0 by iteration 1500. An attempt-tax active during skill discovery
    # makes "do nothing" optimal (microduck lesson) — hence the late ramp.
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=mdp.reward_curriculum,
        params={
            "reward_name": "action_rate_l2",
            "stages": [
                {"step": 0, "weight": -0.1},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.2},
                {"step": 1250 * NUM_STEPS_PER_ENV, "weight": -0.4},
                {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -0.6},
                {"step": 1750 * NUM_STEPS_PER_ENV, "weight": -0.8},
                {"step": 2000 * NUM_STEPS_PER_ENV, "weight": -1.0},
            ],
        },
    )

    # Standing envs: 2% -> 25% by iteration 2000.
    cfg.curriculum["standing_envs"] = CurriculumTermCfg(
        func=rescuer_mdp.standing_envs_curriculum,
        params={
            "command_name": "twist",
            "standing_stages": [
                {"step": 0, "rel_standing_envs": 0.02},
                {"step": 1000 * NUM_STEPS_PER_ENV, "rel_standing_envs": 0.05},
                {"step": 1500 * NUM_STEPS_PER_ENV, "rel_standing_envs": 0.1},
                {"step": 2000 * NUM_STEPS_PER_ENV, "rel_standing_envs": 0.15},
            ],
        },
    )

    # CoM randomization range: ±3 mm -> ±15 mm by iteration 1500 (microduck
    # cap — beyond the foot support polygon balance becomes unlearnable).
    cfg.curriculum["com_range"] = CurriculumTermCfg(
        func=rescuer_mdp.com_range_curriculum,
        params={
            "event_name": "base_com",
            "range_stages": [
                {"step": 0, "range": 0.003},
                {"step": 1000 * NUM_STEPS_PER_ENV, "range": 0.005},
                {"step": 1500 * NUM_STEPS_PER_ENV, "range": 0.01},
                {"step": 2000 * NUM_STEPS_PER_ENV, "range": 0.015},
            ],
        },
    )

    # --- Play mode.
    if play:
        # Effectively infinite episode for interactive play (mirrors mjlab's
        # go1 play cfg).
        cfg.episode_length_s = int(1e9)
        cfg.commands["twist"].rel_turn_in_place_envs = 0.0
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        cfg.curriculum = {}

    return cfg


# PPO settings copied from mjlab_microduck's velocity task (same framework,
# same 50 Hz joint-position action interface, obs normalization ON). Symmetry
# mirror-loss (PpoWithSymmetryCfg) is a microduck extra — a later step can add
# left/right mirror symmetry for the quadruped.
RescuerRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    ),
    wandb_project="mjlab_rescuer",
    experiment_name="velocity",  # Directory under logs/rsl_rl/
    run_name="velocity",  # Appended to the timestamped run dir
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=50_000,
)

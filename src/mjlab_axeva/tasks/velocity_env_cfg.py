"""Flat velocity tracking for the HD-1910 MicroDuck-shaped Axeva."""

import math
import os
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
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

from mjlab_axeva.robot.axeva_cfg import FOOT_GEOM_NAMES
from mjlab_axeva.robot.velocity_robot_cfg import make_velocity_robot_cfg
from mjlab_axeva.robot.imu_calibration import ImuCalibration
from mjlab_axeva.tasks import mdp as axeva_mdp
from mjlab_axeva.tasks.imu import calibrated_base_ang_vel, calibrated_projected_gravity

# Curriculum stages are expressed in env steps: iteration * NUM_STEPS_PER_ENV.
NUM_STEPS_PER_ENV = 24

# Fraction of envs forced to turn in place (lin=0, |ang| in [0.4*max, max])
# each resample so pure turning is represented during training.
TURN_IN_PLACE_FRACTION = 0.15

FOOT_SITE_NAMES = ("left_foot", "right_foot")


def make_axeva_velocity_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the Axeva flat velocity environment (base template + wiring)."""

    # Match the original walking MJCF's two foot collision meshes and sites.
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
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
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
    # The base velocity template uses rough terrain by default.
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.entities = {"robot": make_velocity_robot_cfg()}
    cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg, foot_height_scan_cfg)
    cfg.viewer.body_name = "trunk_base"
    cfg.viewer.distance = 1.5

    # Residual joint position actions around the STAND pose.
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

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

    imu_calibration_path = os.environ.get("AXEVA_IMU_CALIBRATION")
    if imu_calibration_path:
        # Fail before training if the selected profile is malformed. The robot
        # spec uses the same file to orient the simulated IMU site.
        ImuCalibration.load(imu_calibration_path)
        for group in ("actor", "critic"):
            angular_velocity = cfg.observations[group].terms["base_ang_vel"]
            angular_velocity.func = calibrated_base_ang_vel
            angular_velocity.params = {"calibration_path": imu_calibration_path}
            projected_gravity = cfg.observations[group].terms["projected_gravity"]
            projected_gravity.func = calibrated_projected_gravity
            projected_gravity.params = {"calibration_path": imu_calibration_path}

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
    # compares that slot against yaw RATE (rad/s). With heading off the
    # command vector is the 3D twist [vx, vy, wz].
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
    cfg.commands["twist"] = axeva_mdp.VelocityCommandCommandOnlyCfg(
        **vars(command)
    )
    cfg.commands["twist"].rel_turn_in_place_envs = TURN_IN_PLACE_FRACTION

    # --- Events.
    # BAM writes per-world friction and damping; mjlab must expand both fields.
    cfg.events["expand_bam_friction_fields"] = EventTermCfg(
        func=axeva_mdp.expand_bam_friction_fields,
        mode="startup",
    )
    cfg.events["reset_base"].params["pose_range"]["z"] = (0.12, 0.13)
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOM_NAMES
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)
    cfg.events["base_com"].params["asset_cfg"].body_names = ("trunk_base",)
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

    # --- Rewards. Keep the existing tracking objective; wire it to two legs.
    # Keep the previous Axeva tracking tolerances for this first baseline;
    # they have not yet been tuned against the HD-1910 robot.
    cfg.rewards["track_linear_velocity"].weight = 2.0
    cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(0.05)
    cfg.rewards["track_angular_velocity"].weight = 2.0
    cfg.rewards["track_angular_velocity"].params["std"] = math.sqrt(0.25)
    # L2 yaw cost retains a gradient when the Gaussian tracking reward is tiny.
    cfg.rewards["yaw_tracking_l2"] = RewardTermCfg(
        func=axeva_mdp.yaw_tracking_l2,
        weight=-0.1,
        params={"command_name": "twist"},
    )

    cfg.rewards["upright"].weight = 1.0
    cfg.rewards["upright"].params["std"] = math.sqrt(0.1)
    cfg.rewards["upright"].params["asset_cfg"].body_names = ("trunk_base",)

    cfg.rewards["pose"].weight = 1.0
    cfg.rewards["pose"].params["std_standing"] = {
        r".*hip_yaw.*": 0.1,
        r".*hip_roll.*": 0.05,
        r".*hip_pitch.*": 0.15,
        r".*knee.*": 0.15,
        r".*ankle.*": 0.1,
        r".*neck_pitch.*": 0.1,
        r".*head.*": 0.1,
    }
    cfg.rewards["pose"].params["std_walking"] = {
        r".*hip_yaw.*": 0.3,
        r".*hip_roll.*": 0.05,
        r".*hip_pitch.*": 0.4,
        r".*knee.*": 0.4,
        r".*ankle.*": 0.25,
        r".*neck_pitch.*": 0.2,
        r".*head.*": 0.2,
    }
    # The first experiment only commands body velocity, so head joints stay
    # near home instead of becoming uncontrolled counterweights.
    cfg.rewards["pose"].params["std_running"] = cfg.rewards["pose"].params[
        "std_walking"
    ]

    cfg.rewards["body_ang_vel"].weight = -0.05
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("trunk_base",)
    cfg.rewards["angular_momentum"].weight = -0.02

    # MicroDuck walking task's air-time target for alternating footsteps.
    cfg.rewards["air_time"].weight = 3.0
    cfg.rewards["air_time"].params["command_threshold"] = 0.01
    cfg.rewards["air_time"].params["threshold_min"] = 0.125
    cfg.rewards["air_time"].params["threshold_max"] = 0.3

    cfg.rewards["foot_clearance"].params["command_threshold"] = 0.01
    cfg.rewards["foot_clearance"].params["target_height"] = 0.02
    cfg.rewards["foot_swing_height"].params["command_threshold"] = 0.01
    cfg.rewards["foot_swing_height"].params["target_height"] = 0.02
    cfg.rewards["foot_slip"].weight = -0.1
    cfg.rewards["foot_slip"].params["command_threshold"] = 0.01
    for reward_name in ["foot_clearance", "foot_slip"]:
        cfg.rewards[reward_name].params["asset_cfg"].site_names = FOOT_SITE_NAMES
    cfg.rewards.pop("soft_landing", None)

    # Penalize contacts between the two legs and trunk.
    cfg.rewards["self_collisions"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": self_collision_cfg.name},
    )

    # NaN guards: the critic's sensor-derived obs terms read contact/raycast
    # data that can go non-finite under degenerate contact impulses (stiff
    # actuators + falls). Sanitize them and terminate envs whose physics
    # state went NaN before it cascades into the buffers.
    for _term, _safe in (
        ("foot_contact_forces", axeva_mdp.foot_contact_forces_safe),
        ("foot_height", axeva_mdp.foot_height_safe),
        ("foot_air_time", axeva_mdp.foot_air_time_safe),
    ):
        if _term in cfg.observations["critic"].terms:
            cfg.observations["critic"].terms[_term].func = _safe
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=axeva_mdp.robot_state_is_nan,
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
        func=axeva_mdp.standing_envs_curriculum,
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
        func=axeva_mdp.com_range_curriculum,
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


# Preserve Axeva's PPO baseline and checkpoint convention for the first run.
AxevaVelocityRlCfg = RslRlOnPolicyRunnerCfg(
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
    wandb_project="mjlab_axeva",
    experiment_name="velocity",  # Directory under logs/rsl_rl/
    run_name="velocity",  # Appended to the timestamped run dir
    save_interval=250,
    num_steps_per_env=24,
    max_iterations=50_000,
)

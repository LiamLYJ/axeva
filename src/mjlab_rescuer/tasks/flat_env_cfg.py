"""First flat-ground forward-velocity task for Rescuer.

Step 1 (scaffolding): this env cfg is still the hand-rolled minimal version
(no contact sensors, no domain randomization, no pose rewards). The task is
registered in ``tasks/__init__.py`` and trains end-to-end; a later step
migrates it onto mjlab's ``make_velocity_env_cfg()`` base template the way
mjlab_microduck builds its envs.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg, track_linear_velocity
from mjlab.terrains import TerrainEntityCfg

from mjlab_rescuer.robot.rescuer_constants import HOME_JOINT_POS, RESCUER_ROBOT_CFG


def make_rescuer_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the initial forward-tracking baseline with a fixed reset seed."""
    # Shared terms between actor and critic: mjlab's velocity template shares
    # term objects the same way; deepcopy at the point where one group is
    # mutated (the base-template migration does this for joint_pos/joint_vel).
    terms = {
        "base_ang_vel": ObservationTermCfg(func=mdp.base_ang_vel),
        "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
        "command": ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "twist"},
        ),
        "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }

    # mjlab's runner reads exactly the "actor" and "critic" groups
    # (rl/runner.py iterates over those two keys) — the old "policy" name
    # would KeyError at runner init.
    observations = {
        "actor": ObservationGroupCfg(terms=terms),
        # Not privileged yet (same terms as the actor); the base-template
        # migration adds base_lin_vel / foot states here.
        "critic": ObservationGroupCfg(terms=terms),
    }

    cfg = ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": RESCUER_ROBOT_CFG},
            num_envs=1,
        ),
        observations=observations,
        actions={
            "joint_pos": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=tuple(HOME_JOINT_POS),
                scale=0.2,
                use_default_offset=True,
            ),
        },
        commands={
            "twist": UniformVelocityCommandCfg(
                entity_name="robot",
                resampling_time_range=(2.0, 2.0),
                rel_standing_envs=0.2,
                ranges=UniformVelocityCommandCfg.Ranges(
                    lin_vel_x=(0.0, 0.15),
                    lin_vel_y=(0.0, 0.0),
                    ang_vel_z=(0.0, 0.0),
                ),
            ),
        },
        rewards={
            "track_linear_velocity": RewardTermCfg(
                func=track_linear_velocity,
                weight=1.0,
                params={"std": 0.10, "command_name": "twist"},
            ),
        },
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "low_body": TerminationTermCfg(
                func=mdp.root_height_below_minimum,
                params={"minimum_height": 0.05},
            ),
            "bad_orientation": TerminationTermCfg(
                func=mdp.bad_orientation,
                params={"limit_angle": 0.8},
            ),
        },
        sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.002, integrator="implicitfast")),
        decimation=10,
        episode_length_s=2.0,
        seed=0,
    )

    if play:
        # Effectively infinite episode for interactive play (mirrors mjlab's
        # go1 play cfg).
        cfg.episode_length_s = int(1e9)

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

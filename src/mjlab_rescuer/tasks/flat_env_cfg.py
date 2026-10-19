"""First flat-ground forward-velocity task for Rescuer.

Training registration, PPO settings, and hardware validation are still pending.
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
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg, track_linear_velocity
from mjlab.terrains import TerrainEntityCfg

from mjlab_rescuer.robot.rescuer_constants import HOME_JOINT_POS, RESCUER_ROBOT_CFG


def make_rescuer_flat_env_cfg() -> ManagerBasedRlEnvCfg:
    """Create the initial forward-tracking baseline with a fixed reset seed."""
    observations = {
        "policy": ObservationGroupCfg(
            terms={
                "base_ang_vel": ObservationTermCfg(func=mdp.base_ang_vel),
                "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
                "command": ObservationTermCfg(
                    func=mdp.generated_commands,
                    params={"command_name": "twist"},
                ),
                "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
                "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
                "actions": ObservationTermCfg(func=mdp.last_action),
            },
        ),
    }

    return ManagerBasedRlEnvCfg(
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

"""Signed stand/seat commands for Axeva on a flat table."""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg, mdp
from mjlab.managers import ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_axeva.robot.standup_robot_cfg import (
    INIT_JOINT_POS,
    INIT_ROOT_POSE,
    PLATE_EDGE_GEOM,
    STAND_ROOT_HEIGHT,
    TAUGHT_STAND_JOINT_POS,
    make_standup_robot_cfg,
)
from mjlab_axeva.tasks.velocity_env_cfg import (
    AxevaVelocityRlCfg,
    make_axeva_velocity_env_cfg,
)


if TYPE_CHECKING:
    import viser


TASK_ID = "Mjlab-Init-To-Stand-Axeva"
STAND_ROOT_POSE = (0.0, 0.0, STAND_ROOT_HEIGHT - 1e-5, 1.0, 0.0, 0.0, 0.0)


@dataclass(kw_only=True)
class TransitionCommandCfg(CommandTermCfg):
    stand_start_fraction: float = 0.25
    idle_fraction: float = 0.25
    cycle: bool = True
    hold_s: float = 0.6
    phase_timeout_s: float = 6.0
    zero_dwell_s: float = 3.0
    zero_dwell_fraction: float = 0.6

    def build(self, env: ManagerBasedRlEnv) -> "TransitionCommand":
        return TransitionCommand(self, env)


class TransitionCommand(CommandTerm):
    """Switch signed commands while keeping the current simulator state."""

    def __init__(self, cfg: TransitionCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        if not 0.0 <= cfg.stand_start_fraction <= 1.0 or not 0.0 <= cfg.idle_fraction <= 1.0:
            raise ValueError("transition reset fractions must be in [0, 1]")
        if not 0.0 < cfg.hold_s <= cfg.phase_timeout_s:
            raise ValueError("transition hold_s must be positive and at most phase_timeout_s")
        if not 0.0 <= cfg.zero_dwell_fraction <= 1.0 or cfg.zero_dwell_s <= 0.0:
            raise ValueError("transition zero dwell needs a fraction in [0, 1] and positive duration")
        self._val = torch.zeros((env.num_envs, 1), device=env.device)
        self._viewer_command: Callable[[], tuple[int, float]] | None = None
        self.starts_standing = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.robot = env.scene["robot"]
        self.root_poses = self._val.new_tensor([INIT_ROOT_POSE, STAND_ROOT_POSE])
        self.joint_poses = self._val.new_tensor([
            [pose[name] for name in self.robot.joint_names]
            for pose in (INIT_JOINT_POS, TAUGHT_STAND_JOINT_POS)
        ])
        self.phase_elapsed = self._val.new_zeros(env.num_envs)
        self._held_time = torch.zeros_like(self.phase_elapsed)
        self._pending_val = torch.zeros_like(self.phase_elapsed)
        self.zero_target_is_stand = self.starts_standing.clone()
        if cfg.cycle:
            self.metrics = {
                name: torch.zeros_like(self.phase_elapsed)
                for name in ("held_stand_switches", "held_init_switches", "timeout_switches")
            }

    @property
    def command(self) -> torch.Tensor:
        return self._val

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        starts_standing = torch.rand(len(env_ids), device=self.device) < self.cfg.stand_start_fraction
        idle = torch.rand(len(env_ids), device=self.device) < self.cfg.idle_fraction
        self.starts_standing[env_ids] = starts_standing
        self._val[env_ids, 0] = torch.where(idle, 0.0, torch.where(starts_standing, -1.0, 1.0))

    def compute(self, dt: float) -> None:
        super().compute(dt)
        if not self.cfg.cycle or dt <= 0.0:
            return

        self.phase_elapsed += dt
        progress, stand = transition_state(self._env)
        settled = endpoint_is_settled(self._env, progress, stand, self.joint_poses)
        self._held_time.copy_(torch.where(settled, self._held_time + dt, 0.0))
        held = self._held_time >= self.cfg.hold_s
        timed_out = self.phase_elapsed >= self.cfg.phase_timeout_s
        switching = (self._val[:, 0] != 0.0) & (held | timed_out)
        self.metrics["held_stand_switches"] += switching & held & stand
        self.metrics["held_init_switches"] += switching & held & ~stand
        self.metrics["timeout_switches"] += switching & ~held

        resume = (self._pending_val != 0.0) & (self.phase_elapsed >= self.cfg.zero_dwell_s)
        env_ids = (switching | resume).nonzero().flatten()
        if env_ids.numel() == 0:
            return
        reversed_val = -self._val[env_ids, 0]
        next_val = torch.where(resume[env_ids], self._pending_val[env_ids], reversed_val)
        dwell = (switching[env_ids] & held[env_ids]
                 & (torch.rand(len(env_ids), device=self.device) < self.cfg.zero_dwell_fraction))
        self._pending_val[env_ids] = torch.where(dwell, next_val, 0.0)
        self.zero_target_is_stand[env_ids] = stand[env_ids]
        self._val[env_ids, 0] = torch.where(dwell, 0.0, next_val)
        self.phase_elapsed[env_ids] = 0.0
        self._held_time[env_ids] = 0.0

    def _update_metrics(self) -> None:
        pass

    def _update_command(self) -> None:
        self.apply_viewer_command()

    def create_gui(
        self,
        name: str,
        server: viser.ViserServer,
        get_env_idx: Callable[[], int],
        on_change: Callable[[], None] | None = None,
        request_action: Callable[[str, Any], None] | None = None,
    ) -> None:
        with server.gui.add_folder("Init / Stand"):
            control = server.gui.add_dropdown(
                name,
                options=("-1", "0", "1"),
                initial_value="0",
                hint="-1: init. 0: hold at the current endpoint. 1: stand.",
            )
        self._viewer_command = lambda: (get_env_idx(), float(control.value))

    def apply_viewer_command(self) -> None:
        """Read the Viser control on the simulation thread."""
        if self._viewer_command is None:
            return
        env_idx, value = self._viewer_command()
        self._val[env_idx, 0] = value

    def reset(self, env_ids: torch.Tensor) -> dict[str, float]:
        metrics = super().reset(env_ids)
        start = self.starts_standing[env_ids].long()
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :7] = self.root_poses[start]
        root[:, :3] += self._env.scene.env_origins[env_ids]
        root[:, 7:] = 0.0
        self.robot.write_root_state_to_sim(root, env_ids=env_ids)
        joint_pos = self.joint_poses[start]
        self.robot.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos), env_ids=env_ids)
        self.robot.set_joint_position_target(joint_pos, env_ids=env_ids)
        if self.cfg.cycle:
            self._pending_val[env_ids] = torch.where(
                self._val[env_ids, 0] == 0.0, torch.where(start == 1, -1.0, 1.0), 0.0,
            )
            self.zero_target_is_stand[env_ids] = self.starts_standing[env_ids]
            self.phase_elapsed[env_ids] = 0.0
            self._held_time[env_ids] = 0.0
        return metrics


def transition_state(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    height = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    height_range = STAND_ROOT_HEIGHT - INIT_ROOT_POSE[2]
    fraction = ((height - INIT_ROOT_POSE[2]) / height_range).clamp(0, 1)
    command = env.command_manager.get_term("val")
    val = command.command[:, 0]
    hold_stand = command.zero_target_is_stand if command.cfg.cycle else fraction >= 0.5
    stand = (val > 0.0) | ((val == 0.0) & hold_stand)
    return torch.where(stand, fraction, 1 - fraction), stand


def transition_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
    return transition_state(env)[0]


def endpoint_is_settled(
    env: ManagerBasedRlEnv, progress: torch.Tensor, stand: torch.Tensor, poses: torch.Tensor
) -> torch.Tensor:
    data = env.scene["robot"].data
    error = data.joint_pos - poses[stand.long()]
    feet = env.scene["feet_ground_contact"].data.found
    plate = env.scene["standup_plate_ground"].data.found
    assert feet is not None and plate is not None
    plate_touching = (plate > 0).reshape(env.num_envs, -1).any(dim=-1)
    return (
        (progress > 0.85)
        & (-data.projected_gravity_b[:, 2] > math.cos(math.radians(12.0)))
        & (error.abs().amax(dim=-1) < 0.20)
        & ((feet > 0).reshape(env.num_envs, -1).all(dim=-1))
        & (plate_touching != stand)
        & (data.root_link_lin_vel_w.norm(dim=-1) < 0.08)
        & (data.root_link_ang_vel_w.norm(dim=-1) < 0.4)
        & (data.joint_vel.abs().amax(dim=-1) < 0.8)
    )


class TaughtEndpoint(ManagerTermBase):
    """Reward the exact commanded endpoint, or quiet support at that endpoint."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(env)
        self.command = env.command_manager.get_term("val")
        self.robot = env.scene["robot"]
        self._knees = [self.robot.joint_names.index(name) for name in ("left_knee", "right_knee")]
        self._init_knee_sign = self.command.joint_poses[0, self._knees].sign()

    def __call__(self, env: ManagerBasedRlEnv, *, settled: bool = False) -> torch.Tensor:
        progress, stand = transition_state(env)
        if settled:
            return endpoint_is_settled(env, progress, stand, self.command.joint_poses).float()

        data = self.robot.data
        joint_target = self.command.joint_poses[stand.long()]
        # Keep a useful gradient even for joints far from the taught pose.
        joint_error = F.smooth_l1_loss(
            data.joint_pos, joint_target, reduction="none", beta=0.25,
        ).mean(dim=-1)
        height_error = (1.0 - progress).square()
        # Near straight legs the knees can fold in either direction. Penalize
        # flexion opposite the taught init pose during sit and init hold.
        wrong_fold = F.relu(-data.joint_pos[:, self._knees] * self._init_knee_sign - 0.10).sum(-1)
        init_fold_error = torch.where(stand, 0.0, wrong_fold)
        worst_joint_error = (data.joint_pos - joint_target).abs().amax(dim=-1)
        return (1.0 + 3.0 * joint_error + 0.8 * worst_joint_error
                + height_error + init_fold_error).reciprocal()


def make_axeva_standup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_axeva_velocity_env_cfg(play=play)
    cfg.scene.entities["robot"] = make_standup_robot_cfg()
    cfg.scene.sensors = (*cfg.scene.sensors, ContactSensorCfg(
        name="standup_plate_ground",
        primary=ContactMatch(mode="geom", pattern=PLATE_EDGE_GEOM, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    ))

    # The base command manager only samples at reset. Training reversals
    # change val independently of robot, actuator and observation state.
    cfg.commands = {"val": TransitionCommandCfg(
        resampling_time_range=(1e9, 1e9),
        idle_fraction=0.0 if play else 0.25,
        cycle=not play,
    )}
    for obs in cfg.observations.values():
        obs.terms["command"] = ObservationTermCfg(
            func=mdp.generated_commands, params={"command_name": "val"},
        )
        obs.enable_corruption = False

    cfg.events = {"expand_bam_friction_fields": cfg.events["expand_bam_friction_fields"]}
    cfg.curriculum = {}
    cfg.rewards = {
        "taught_endpoint": RewardTermCfg(func=TaughtEndpoint, weight=3.0),
        "steady_endpoint": RewardTermCfg(func=TaughtEndpoint, weight=4.0, params={"settled": True}),
        "fall": RewardTermCfg(func=mdp.is_terminated, weight=-10.0),
        "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
        "body_ang_vel": cfg.rewards["body_ang_vel"],
    }
    cfg.terminations["below_table"] = TerminationTermCfg(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": 0.025},
    )
    cfg.episode_length_s = 24.0
    cfg.viewer.distance = 0.60
    return cfg


AxevaStandupRlCfg = deepcopy(AxevaVelocityRlCfg)
AxevaStandupRlCfg.experiment_name = "init_stand_cycle"
AxevaStandupRlCfg.run_name = "init_stand_cycle"
AxevaStandupRlCfg.actor.distribution_cfg["init_std"] = 0.35
AxevaStandupRlCfg.algorithm.gamma = 0.995

"""Axeva-specific MDP functions.

Start of the axeva twin of mjlab_microduck's ``tasks/mdp.py``: custom
curriculums that mjlab 1.3.0 does not provide natively. mjlab has a generic
``reward_curriculum`` (used directly in the env cfg for weight ramps), but
nothing for command-term fractions or event param ranges — these two are
adapted from mjlab_microduck.
"""

from functools import lru_cache

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import requires_model_fields
from mjlab_axeva.robot.imu_calibration import ImuCalibration


@lru_cache(maxsize=4)
def _load_imu_calibration(path: str) -> ImuCalibration:
    return ImuCalibration.load(path)


def _calibrated_imu_measurements(env: ManagerBasedRlEnv, calibration_path: str):
    calibration = _load_imu_calibration(calibration_path)
    acceleration_sensor = env.scene["robot/imu_accel"].data
    angular_velocity_sensor = env.scene["robot/imu_ang_vel"].data

    # MuJoCo supplies ideal sensor-frame values. Recreate the raw error described
    # by the profile, then use the same correction sequence as board_io.rs.
    raw_acceleration, raw_angular_velocity = calibration.simulate_raw_tensors(
        acceleration_sensor, angular_velocity_sensor)
    return calibration.correct_tensors(raw_acceleration, raw_angular_velocity)


def calibrated_base_ang_vel(
    env: ManagerBasedRlEnv, calibration_path: str
) -> torch.Tensor:
    """Read the MuJoCo IMU channel through the exported calibration profile."""
    return _calibrated_imu_measurements(
        env, calibration_path)["angular_velocity_body_rad_s"]


def calibrated_projected_gravity(
    env: ManagerBasedRlEnv, calibration_path: str
) -> torch.Tensor:
    """Estimate body-frame gravity from calibrated simulated IMU samples."""
    measurements = _calibrated_imu_measurements(env, calibration_path)
    acceleration = measurements["acceleration_body_m_s2"]
    angular_velocity = measurements["angular_velocity_body_rad_s"]
    step = int(env.common_step_counter)
    dt = float(env.step_dt)
    state = getattr(env, "_axeva_imu_gravity_state", None)
    reset = env.episode_length_buf == 0

    if state is None or state["calibration_path"] != calibration_path:
        gravity = -torch.nn.functional.normalize(acceleration, dim=-1)
        state = {"calibration_path": calibration_path, "gravity": gravity,
                 "step": step}
        env._axeva_imu_gravity_state = state
    elif state["step"] != step:
        gravity = state["gravity"]
        rotation = torch.linalg.cross(angular_velocity, gravity, dim=-1)
        predicted = torch.nn.functional.normalize(gravity - dt * rotation, dim=-1)
        accel_norm = torch.linalg.vector_norm(acceleration, dim=-1, keepdim=True)
        gravity_like = (accel_norm >= 8.8) & (accel_norm <= 10.8)
        gain = dt / (0.5 + dt)
        corrected = torch.nn.functional.normalize(
            (1. - gain) * predicted
            - gain * torch.nn.functional.normalize(acceleration, dim=-1), dim=-1)
        gravity = torch.where(gravity_like, corrected, predicted)
        if torch.any(reset):
            initial = -torch.nn.functional.normalize(acceleration, dim=-1)
            gravity = torch.where(reset.unsqueeze(-1), initial, gravity)
        state["gravity"] = gravity
        state["step"] = step
    elif torch.any(reset):
        initial = -torch.nn.functional.normalize(acceleration, dim=-1)
        state["gravity"] = torch.where(reset.unsqueeze(-1), initial, state["gravity"])

    return state["gravity"]


@requires_model_fields("dof_frictionloss", "dof_damping")
def expand_bam_friction_fields(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor
) -> None:
    """Request per-world joint friction fields for the BAM actuator."""
    del env, env_ids


def standing_envs_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str,
    standing_stages: list[dict],
) -> torch.Tensor:
    """Ramp the fraction of environments that get a zero velocity command.

    Zero-command behavior is the deployment idle state, but starting with many
    standing envs slows gait discovery — so start small and ramp once walking
    is established (microduck stages).

    Mutates the LIVE command-term cfg: ``UniformVelocityCommand.resample``
    reads ``cfg.rel_standing_envs`` on every resample, while writes to
    ``env.cfg`` are no-ops (the managers deepcopy their cfg at init).
    """
    del env_ids
    command_term = env.command_manager.get_term(command_name)
    assert command_term is not None, f"Command term '{command_name}' not found"
    cfg = command_term.cfg
    for stage in standing_stages:
        if env.common_step_counter >= stage["step"]:
            cfg.rel_standing_envs = stage["rel_standing_envs"]
    return torch.tensor([cfg.rel_standing_envs])


def com_range_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str,
    range_stages: list[dict],
) -> torch.Tensor:
    """Ramp the per-axis body CoM randomization range (meters).

    Small CoM uncertainty first (so walking can bootstrap), progressively
    larger as the policy matures. Capped at ±15 mm in microduck: beyond the
    foot support polygon the randomized CoM becomes unbalanceable and the
    policy degenerates into a hyper-reactive gait.

    Mutates the live EventManager term cfg (writes to ``env.cfg.events`` are
    silent no-ops — the event manager deepcopies its cfg at init).
    """
    del env_ids
    event_cfg = env.event_manager.get_term_cfg(event_name)
    current_range = range_stages[0]["range"]
    for stage in range_stages:
        if env.common_step_counter >= stage["step"]:
            current_range = stage["range"]
    r = current_range
    # dr.body_com_offset accepts either (lo, hi) applied to all axes or a
    # {axis: (lo, hi)} dict; the tuple form matches microduck's curriculum.
    event_cfg.params["ranges"] = (-r, r)
    return torch.tensor([current_range])


# ---------------------------------------------------------------------------
# NaN guards (ported from mjlab_microduck, which hit the same crash class:
# degenerate contacts under stiff actuation produce inf/NaN impulses that
# reach the critic's sensor-derived obs and kill the run via rsl_rl check_nan
# — our step4e crash was exactly this on the "critic" group).
# ---------------------------------------------------------------------------
from mjlab.entity import Entity as _Entity  # noqa: E402
from mjlab.managers.reward_manager import RewardManager as _RewardManager  # noqa: E402
from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402
from mjlab.tasks.velocity.mdp import observations as _velocity_obs  # noqa: E402


def _finite(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def foot_contact_forces_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """NaN-safe ``foot_contact_forces``."""
    return _finite(_velocity_obs.foot_contact_forces(env, sensor_name))


def foot_height_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """NaN-safe ``foot_height``."""
    return _finite(_velocity_obs.foot_height(env, sensor_name))


def foot_air_time_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """NaN-safe ``foot_air_time``."""
    return _finite(_velocity_obs.foot_air_time(env, sensor_name))


def robot_state_is_nan(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_names: tuple[str, ...] = (),
) -> torch.Tensor:
    """Terminate envs whose physics state or contact forces went non-finite.

    Contact FORCES can blow up a step before qpos/qvel do, and they feed the
    critic-only ``foot_contact_forces`` obs — so the force sensors must be
    checked too (microduck crash 2026-08-21). Termination resets the env
    before the NaN cascades into obs buffers and network weights.
    """
    asset: _Entity = env.scene[asset_cfg.name]
    d = asset.data
    bad = ~torch.isfinite(d.joint_pos).all(dim=1)
    bad |= ~torch.isfinite(d.joint_vel).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_pos_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_quat_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_lin_vel_w).all(dim=1)
    bad |= ~torch.isfinite(d.root_link_ang_vel_w).all(dim=1)
    for name in sensor_names:
        if name not in env.scene.sensors:
            continue
        force = getattr(env.scene.sensors[name].data, "force", None)
        if force is not None:
            bad |= ~torch.isfinite(force).flatten(start_dim=1).all(dim=1)
    return bad


# Sanitize episode reward sums and per-step rewards before they enter the PPO
# buffer (microduck patch 1: mjlab computes rewards BEFORE resetting, so a NaN
# physics state yields NaN rewards on the terminal step).
_orig_reward_compute = _RewardManager.compute


def _nan_safe_reward_compute(self, dt: float) -> torch.Tensor:
    result = _orig_reward_compute(self, dt)
    for key in self._episode_sums:
        torch.nan_to_num_(self._episode_sums[key], nan=0.0)
    return torch.nan_to_num(result, nan=0.0)


_RewardManager.compute = _nan_safe_reward_compute


def yaw_tracking_l2(
    env: ManagerBasedRlEnv,
    command_name: str,
) -> torch.Tensor:
    """L2 yaw-rate tracking cost: (wz - cmd_wz)^2.

    The Gaussian ``track_angular_velocity`` reward has ~zero gradient at large
    errors (exp(-err^2/std^2) -> 0), which let the step4i policy converge to a
    constant ~3.7 rad/s spin ("pirouette walk": air_time pays, yaw costs
    nothing). An L2 cost keeps a live gradient at any error; at small errors
    it is negligible next to the Gaussian reward.
    """
    command = env.command_manager.get_command(command_name)
    omega = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    return torch.square(omega - command[:, 2])


# ---------------------------------------------------------------------------
# Turn-in-place command bucket (ported from mjlab_microduck, 2026-07 audit):
# independent uniform sampling produces "lin~0, |ang| large" in only ~2% of
# experience, so spin commands are effectively untrained. This reserves a
# fraction of envs for pure turning each resample.
# ---------------------------------------------------------------------------
from dataclasses import dataclass as _dataclass  # noqa: E402

from mjlab.tasks.velocity.mdp.velocity_command import (  # noqa: E402
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)


@_dataclass(kw_only=True)
class VelocityCommandCommandOnlyCfg(UniformVelocityCommandCfg):
    """UniformVelocityCommandCfg + the turn-in-place fraction.

    rel_turn_in_place_envs: fraction of envs that get lin=0 and
    |ang| in [0.4*max, max] on each resample. 0 = disabled.
    """

    rel_turn_in_place_envs: float = 0.0

    def build(self, env: ManagerBasedRlEnv) -> "VelocityCommandCommandOnly":
        return VelocityCommandCommandOnly(self, env)


class VelocityCommandCommandOnly(UniformVelocityCommand):
    """UniformVelocityCommand that also forces a turn-in-place bucket."""

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        p = getattr(self.cfg, "rel_turn_in_place_envs", 0.0)
        if p <= 0.0:
            return
        r = torch.empty(len(env_ids), device=self.device)
        turn_ids = env_ids[r.uniform_(0.0, 1.0) < p]
        if len(turn_ids) == 0:
            return
        self.vel_command_b[turn_ids, 0] = 0.0
        self.vel_command_b[turn_ids, 1] = 0.0
        lo, hi = self.cfg.ranges.ang_vel_z
        maxr = max(abs(lo), abs(hi))
        rr = torch.empty(len(turn_ids), device=self.device)
        sign = torch.where(rr.uniform_(0.0, 1.0) < 0.5, -1.0, 1.0)
        mag = torch.empty(len(turn_ids), device=self.device).uniform_(
            0.4 * maxr, maxr
        )
        self.vel_command_b[turn_ids, 2] = sign * mag
        # These envs must actually turn — un-mark them as standing (which
        # would zero the command) and refresh the world-frame reference copy.
        self.is_standing_env[turn_ids] = False
        self.vel_command_w[turn_ids] = self.vel_command_b[turn_ids]

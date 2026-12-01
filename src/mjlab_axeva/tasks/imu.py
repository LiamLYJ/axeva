"""Apply exported IMU calibration to simulated observations."""

from functools import lru_cache

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab_axeva.robot.imu_calibration import ImuCalibration


@lru_cache(maxsize=4)
def _load_imu_calibration(path: str) -> ImuCalibration:
    return ImuCalibration.load(path)


def _calibrated_imu_measurements(env: ManagerBasedRlEnv, calibration_path: str):
    calibration = _load_imu_calibration(calibration_path)
    acceleration_sensor = env.scene["robot/imu_accel"].data
    angular_velocity_sensor = env.scene["robot/imu_ang_vel"].data
    raw_acceleration, raw_angular_velocity = calibration.simulate_raw_tensors(
        acceleration_sensor, angular_velocity_sensor)
    return calibration.correct_tensors(raw_acceleration, raw_angular_velocity)


def calibrated_base_ang_vel(
    env: ManagerBasedRlEnv, calibration_path: str
) -> torch.Tensor:
    """Read angular velocity through the exported sensor calibration."""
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

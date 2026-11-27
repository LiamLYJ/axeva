"""Load and apply the IMU section of axeva_tool robot-calibration JSON."""
from dataclasses import dataclass
import json
import math
from pathlib import Path


Vector = tuple[float, float, float]
Matrix = tuple[Vector, Vector, Vector]
Quaternion = tuple[float, float, float, float]
IDENTITY: Matrix = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))


def _vector(value, size, label):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"{label} must contain {size} numbers")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{label} contains a non-finite number")
    return result


def _matrix(value, label):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must be a 3x3 matrix")
    return tuple(_vector(row, 3, label) for row in value)


def _multiply(matrix: Matrix, vector: Vector) -> Vector:
    return tuple(sum(matrix[row][column] * vector[column] for column in range(3))
                 for row in range(3))


def _rotate(quaternion: Quaternion, vector: Vector) -> Vector:
    w, x, y, z = quaternion
    vector_part = (x, y, z)
    cross = (vector_part[1] * vector[2] - vector_part[2] * vector[1],
             vector_part[2] * vector[0] - vector_part[0] * vector[2],
             vector_part[0] * vector[1] - vector_part[1] * vector[0])
    doubled = tuple(2. * component for component in cross)
    second_cross = (vector_part[1] * doubled[2] - vector_part[2] * doubled[1],
                    vector_part[2] * doubled[0] - vector_part[0] * doubled[2],
                    vector_part[0] * doubled[1] - vector_part[1] * doubled[0])
    return tuple(vector[i] + w * doubled[i] + second_cross[i] for i in range(3))


@dataclass(frozen=True)
class ImuCalibration:
    body_from_sensor_wxyz: Quaternion
    gyro_bias_sensor_rad_s: Vector
    gyro_matrix: Matrix
    accel_matrix: Matrix
    accel_offset: Vector

    @classmethod
    def from_robot_calibration(cls, value):
        if not isinstance(value, dict) or value.get("schema_version") != 1:
            raise ValueError("unsupported robot calibration schema")
        imu = value.get("imu")
        if not isinstance(imu, dict):
            raise ValueError("robot calibration is missing the imu object")
        mount = _vector(imu.get("body_from_sensor_wxyz"), 4, "body_from_sensor_wxyz")
        mount_norm = math.sqrt(sum(component * component for component in mount))
        if abs(mount_norm - 1.) > 1e-3:
            raise ValueError("body_from_sensor_wxyz must be a unit quaternion")
        gyro_matrix = _matrix(imu.get("gyro_matrix", [list(row) for row in IDENTITY]),
                              "gyro_matrix")
        accel_matrix = _matrix(imu.get("accel_matrix", [list(row) for row in IDENTITY]),
                               "accel_matrix")
        gyro_bias = _vector(imu.get("gyro_bias_sensor_rad_s", [0., 0., 0.]),
                            3, "gyro_bias_sensor_rad_s")
        accel_offset = _vector(imu.get("accel_offset", [0., 0., 0.]),
                               3, "accel_offset")
        if math.sqrt(sum(value * value for value in gyro_bias)) > 3.:
            raise ValueError("gyro bias exceeds the accepted calibration range")
        if math.sqrt(sum(value * value for value in accel_offset)) > 3.:
            raise ValueError("accelerometer offset exceeds the accepted calibration range")
        for label, matrix, coupling_limit in (
                ("gyro_matrix", gyro_matrix, .03),
                ("accel_matrix", accel_matrix, 1e-9)):
            if (any(not .8 < matrix[i][i] < 1.2 for i in range(3))
                    or any(abs(matrix[i][j]) > coupling_limit
                           for i in range(3) for j in range(3) if i != j)):
                raise ValueError(f"{label} exceeds the supported scale/coupling range")
        return cls(mount, gyro_bias, gyro_matrix, accel_matrix, accel_offset)

    @classmethod
    def load(cls, path):
        return cls.from_robot_calibration(json.loads(Path(path).read_text(encoding="utf-8")))

    def correct(self, acceleration_sensor_m_s2, angular_velocity_sensor_rad_s):
        acceleration = _vector(list(acceleration_sensor_m_s2), 3,
                                "acceleration_sensor_m_s2")
        angular_velocity = _vector(list(angular_velocity_sensor_rad_s), 3,
                                   "angular_velocity_sensor_rad_s")
        corrected_accel = tuple(value + offset for value, offset in zip(
            _multiply(self.accel_matrix, acceleration), self.accel_offset))
        corrected_gyro = _multiply(
            self.gyro_matrix,
            tuple(value - bias for value, bias in zip(
                angular_velocity, self.gyro_bias_sensor_rad_s)))
        return dict(
            acceleration_body_m_s2=_rotate(self.body_from_sensor_wxyz, corrected_accel),
            angular_velocity_body_rad_s=_rotate(self.body_from_sensor_wxyz, corrected_gyro))

    def simulate_raw_tensors(self, acceleration_sensor, angular_velocity_sensor):
        """Apply the inverse calibration to ideal MuJoCo sensor tensors.

        The MuJoCo plant has ideal measurements. This produces the matching raw
        sensor values so the simulation can exercise the same correction path as
        the board. Inputs and outputs have shape (..., 3).
        """
        import torch

        accel_matrix = acceleration_sensor.new_tensor(self.accel_matrix)
        gyro_matrix = angular_velocity_sensor.new_tensor(self.gyro_matrix)
        accel_offset = acceleration_sensor.new_tensor(self.accel_offset)
        gyro_bias = angular_velocity_sensor.new_tensor(self.gyro_bias_sensor_rad_s)
        raw_acceleration = torch.matmul(
            acceleration_sensor - accel_offset,
            torch.linalg.inv(accel_matrix).transpose(-1, -2))
        raw_gyro = torch.matmul(
            angular_velocity_sensor,
            torch.linalg.inv(gyro_matrix).transpose(-1, -2)) + gyro_bias
        return raw_acceleration, raw_gyro

    def correct_tensors(self, acceleration_sensor, angular_velocity_sensor):
        """Correct batched sensor-frame tensors and rotate them into body axes."""
        import torch

        accel_matrix = acceleration_sensor.new_tensor(self.accel_matrix)
        gyro_matrix = angular_velocity_sensor.new_tensor(self.gyro_matrix)
        accel_offset = acceleration_sensor.new_tensor(self.accel_offset)
        gyro_bias = angular_velocity_sensor.new_tensor(self.gyro_bias_sensor_rad_s)
        corrected_acceleration = torch.matmul(
            acceleration_sensor, accel_matrix.transpose(-1, -2)) + accel_offset
        corrected_gyro = torch.matmul(
            angular_velocity_sensor - gyro_bias, gyro_matrix.transpose(-1, -2))

        quaternion = angular_velocity_sensor.new_tensor(self.body_from_sensor_wxyz)
        vector_part = quaternion[1:].expand_as(corrected_gyro)
        first_cross = torch.linalg.cross(vector_part, corrected_gyro, dim=-1)
        rotated_gyro = (corrected_gyro + quaternion[0] * 2. * first_cross
                        + torch.linalg.cross(vector_part, 2. * first_cross, dim=-1))
        accel_quaternion = acceleration_sensor.new_tensor(self.body_from_sensor_wxyz)
        accel_vector_part = accel_quaternion[1:].expand_as(corrected_acceleration)
        accel_cross = torch.linalg.cross(
            accel_vector_part, corrected_acceleration, dim=-1)
        rotated_acceleration = (
            corrected_acceleration + accel_quaternion[0] * 2. * accel_cross
            + torch.linalg.cross(accel_vector_part, 2. * accel_cross, dim=-1))
        return dict(acceleration_body_m_s2=rotated_acceleration,
                    angular_velocity_body_rad_s=rotated_gyro)

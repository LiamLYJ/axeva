"""Compile the Rescuer walking MJCF and verify the training interface."""

from pathlib import Path

import mujoco


ROBOT_DIR = Path(__file__).resolve().parents[1] / "src/mjlab_rescuer/robot/rescuer"
JOINT_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee",
    "left_ankle", "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee",
    "right_ankle",
)


def main() -> None:
    robot = mujoco.MjModel.from_xml_path(str(ROBOT_DIR / "robot.xml"))
    mujoco.MjModel.from_xml_path(str(ROBOT_DIR / "scene.xml"))
    actual = tuple(robot.joint(i).name for i in range(1, robot.njnt))
    assert actual == JOINT_NAMES, (actual, JOINT_NAMES)
    assert robot.nu == len(JOINT_NAMES) == 14
    for name in ("imu", "left_foot", "right_foot"):
        robot.site(name)
    for name in ("left_foot_collision", "right_foot_collision"):
        robot.geom(name)
    backpack = robot.body("backpack")
    assert abs(float(backpack.mass[0]) - 0.16) < 1e-9
    for name in ("battery_support_print_preview", "battery_backplate_preview",
                 "backpack_box_visual",
                 "backpack_board_envelope"):
        geom = robot.geom(name)
        assert geom.contype[0] == geom.conaffinity[0] == 0
        assert geom.group[0] == 2
    for name in ("imu_ang_vel", "imu_lin_vel", "imu_accel"):
        robot.sensor(name)
    print("Rescuer MJCF OK: 14 joints, 14 motors, 2 feet, IMU, provisional 160 g PCB mount+board")


if __name__ == "__main__":
    main()

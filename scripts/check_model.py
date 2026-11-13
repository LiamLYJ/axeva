"""Compile the Axeva walking MJCF and verify the training interface."""

import json
from pathlib import Path

import mujoco


ROBOT_DIR = Path(__file__).resolve().parents[1] / "src/mjlab_axeva/robot/axeva"
BACKPACK_LAYOUT = Path(__file__).resolve().parents[1] / "cad/fusion/backpack/layout.json"
JOINT_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee",
    "left_ankle", "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee",
    "right_ankle",
)


def main() -> None:
    layout = json.loads(BACKPACK_LAYOUT.read_text())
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
    mass_g = sum(layout[key] for key in (
        "assumed_printed_parts_mass_g", "assumed_board_mass_g", "assumed_uno_mass_g"))
    assert abs(mass_g - layout["total_assembled_mass_g_provisional"]) < 1e-9
    assert abs(float(backpack.mass[0]) - mass_g / 1000) < 1e-9
    assert 0.02 < float(backpack.ipos[2]) < 0.04
    assert mujoco.mj_name2id(
        robot, mujoco.mjtObj.mjOBJ_GEOM, "backpack_upper_bracket_visual") == -1
    assert mujoco.mj_name2id(
        robot, mujoco.mjtObj.mjOBJ_MESH, "backpack_upper_bracket") == -1
    # The Fusion STL uses millimeters; MJCF must scale it to meters.
    for name in ("backpack_box_visual",):
        geom = robot.geom(name)
        mesh = robot.mesh(geom.dataid[0])
        vertices = robot.mesh_vert[
            mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]]
        assert 0.05 < float(max(vertices.max(axis=0) - vertices.min(axis=0))) < 0.2
    board = robot.geom("backpack_board_envelope")
    assert abs(float(board.pos[1]) - layout["board_offset_xy"][1] / 1000) < 1e-9
    assert abs(float(board.pos[2]) - (
        layout["board_support_height"] + layout["board_thickness_reference_only"] / 2
    ) / 1000) < 1e-9
    uno = robot.geom("backpack_unoq_envelope")
    uno_center_y = (2 * layout["uno_pair_mid_y"]
                    - layout["uno_board_center_step_xy"][1]
                    + layout["uno_board_offset_xy"][1]
                    + sum(layout["uno_board_y_range_step"]) / 2)
    assert abs(float(uno.pos[1]) - uno_center_y / 1000) < 1e-9
    assert abs(float(uno.pos[2]) - (
        layout["uno_board_plane_z"] - layout["uno_board_thickness"] / 2
    ) / 1000) < 1e-9
    sign = 1 if layout["board_rotation_deg"] == 0 else -1
    usb_edge_y = (sign * -layout["board_center_pcb_xy"][1]
                  + layout["board_offset_xy"][1])
    for item in layout["usb_accessory_envelopes"]:
        geom = robot.geom(
            "backpack_" + item["name"].lower().replace("-", "_") + "_envelope")
        expected_x = (sign * (item["pcb_xy"][0] - layout["board_center_pcb_xy"][0])
                      + layout["board_offset_xy"][0]) / 1000
        expected_y = (usb_edge_y + sign * item["length"] / 2) / 1000
        expected_z = (layout["board_support_height"]
                      + layout["board_thickness_reference_only"]
                      + item["thickness_reference"] / 2) / 1000
        assert all(abs(float(actual) - expected) < 1e-9 for actual, expected in
                   zip(geom.pos, (expected_x, expected_y, expected_z)))
    for name in ("battery_support_print_preview", "battery_backplate_preview",
                 "backpack_box_visual",
                 "backpack_board_envelope",
                 "backpack_unoq_envelope", "backpack_usb_a_envelope",
                 "backpack_usb_c_envelope"):
        geom = robot.geom(name)
        assert geom.contype[0] == geom.conaffinity[0] == 0
        assert geom.group[0] == 2
    for name in ("imu_ang_vel", "imu_lin_vel", "imu_accel"):
        robot.sensor(name)
    print("Axeva MJCF OK: 14 joints, 14 motors, 2 feet, IMU, one scaled backpack mesh; "
          f"backpack {mass_g:g} g including UnoQ {layout['assumed_uno_mass_g']:g} g")


if __name__ == "__main__":
    main()

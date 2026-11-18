"""Compile the Axeva walking MJCF and verify the training interface."""

import argparse
import json
from pathlib import Path

import mujoco


TASK = "Mjlab-Velocity-Flat-Axeva"
JOINT_NAMES = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee",
    "left_ankle", "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee",
    "right_ankle",
)


def check_training_scenes(robot: mujoco.MjModel) -> None:
    """Compile both registered task scenes without initializing Warp or an RL env."""
    import numpy as np
    from mjlab.scene import Scene
    from mjlab.tasks.registry import load_env_cfg

    for play in (False, True):
        cfg = load_env_cfg(TASK, play=play)
        cfg.scene.num_envs = 1
        scene = Scene(cfg.scene, device="cpu").compile()
        mode = "play" if play else "train"

        assert scene.njnt == robot.njnt, (mode, scene.njnt, robot.njnt)
        assert scene.nu == robot.nu, (mode, scene.nu, robot.nu)
        for joint_id in range(robot.njnt):
            name = robot.joint(joint_id).name
            assert scene.joint(joint_id).name == f"robot/{name}", (mode, name)
        for actuator_id in range(robot.nu):
            name = robot.actuator(actuator_id).name
            assert scene.actuator(actuator_id).name == f"robot/{name}", (mode, name)
        backpack = robot.body("backpack")
        scene_backpack = scene.body("robot/backpack")
        for field in ("mass", "ipos", "iquat", "inertia", "pos", "quat"):
            np.testing.assert_allclose(
                getattr(scene_backpack, field), getattr(backpack, field),
                rtol=0, atol=1e-12, err_msg=f"{mode}: backpack {field}",
            )

        robot_geom = robot.geom("backpack_box_visual")
        scene_geom = scene.geom("robot/backpack_box_visual")
        robot_mesh = robot.mesh(robot_geom.dataid[0])
        scene_mesh = scene.mesh(scene_geom.dataid[0])
        robot_vertices = robot.mesh_vert[
            robot_mesh.vertadr[0]:robot_mesh.vertadr[0] + robot_mesh.vertnum[0]
        ]
        scene_vertices = scene.mesh_vert[
            scene_mesh.vertadr[0]:scene_mesh.vertadr[0] + scene_mesh.vertnum[0]
        ]
        np.testing.assert_array_equal(scene_vertices, robot_vertices,
                                      err_msg=f"{mode}: backpack mesh vertices")
        print(f"Axeva {mode} scene OK: backpack inertia and "
              f"{len(scene_vertices)} mesh vertices match standalone MJCF")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-scene", action="store_true",
                        help="Also compile and check registered train/play scenes on CPU")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    robot_dir = repo_root / "src/mjlab_axeva/robot/axeva"
    backpack_dir = repo_root / "cad/fusion/backpack"
    layout = json.loads((backpack_dir / "layout.json").read_text())
    assert (backpack_dir / "Axeva_Backpack_Box.stl").read_bytes() == (
        robot_dir / "assets/backpack_box.stl").read_bytes(), "CAD/runtime backpack STL differ"
    robot = mujoco.MjModel.from_xml_path(str(robot_dir / "robot.xml"))
    mujoco.MjModel.from_xml_path(str(robot_dir / "scene.xml"))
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
    if args.training_scene:
        check_training_scenes(robot)


if __name__ == "__main__":
    main()

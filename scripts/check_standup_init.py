"""Validate the free stand-up reset under gravity in native CPU MuJoCo."""

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
from bam.model import load_model
from bam.mujoco import MujocoController

from mjlab_axeva.analysis.taught_poses import (
    DEFAULT_ENCODER_ARCHIVE, load_taught_pose, workbench_calibration,
)
from mjlab_axeva.robot.axeva_cfg import FOOT_GEOM_NAMES
from mjlab_axeva.robot.imu_calibration import ImuCalibration
from mjlab_axeva.robot.standup_robot_cfg import (
    INIT_JOINT_POS,
    INIT_ROOT_POSE,
    PLATE_EDGE_GEOM,
    TAUGHT_STAND_JOINT_POS,
)
from mjlab_axeva.tasks.standup_env_cfg import TASK_ID


def check_source(calibration_dir: Path, encoder_archive: Path = DEFAULT_ENCODER_ARCHIVE) -> None:
    xml = Path(__file__).resolve().parents[1] / "src/mjlab_axeva/robot/axeva/robot.xml"
    original = mujoco.MjModel.from_xml_path(str(xml))
    profile = json.loads(xml.with_name("robot-calibration.json").read_text())
    firmware = json.loads((calibration_dir / "robot-calibration.json").read_text())
    archive = json.loads(encoder_archive.read_bytes())
    calibration = workbench_calibration(archive, firmware)
    for key in ("schema_version", "status"):
        assert profile[key] == firmware[key], key
    expected_imu = ImuCalibration.from_robot_calibration(firmware)
    assert ImuCalibration.from_robot_calibration(profile) == expected_imu, "imu"
    for joint, source, board in zip(profile["joints"], calibration["joints"], firmware["joints"], strict=True):
        for key in ("id", "name"):
            assert joint[key] == source[key] == board[key], (joint["name"], key)
        for key in ("zero_count", "sign"):
            assert board[key] == source[key], (joint["name"], key)

        expected = source["simulation_range_rad"]
        np.testing.assert_allclose(board["simulation_range_rad"], expected, atol=1e-14, rtol=0,
                                   err_msg=joint["name"])
        np.testing.assert_allclose(joint["safe_range_rad"], expected, atol=1e-14, rtol=0)
        np.testing.assert_allclose(original.joint(joint["name"]).range, expected, atol=1e-14, rtol=0)

    archived_joints = {joint["id"]: joint for joint in archive["joints"]}
    for board in firmware["joints"]:
        readings = board.get("workbench", {})
        if "single_turn_counts" in readings:
            source = archived_joints[board["id"]]
            for slot, key in (("A", "zero_count"), ("B", "b_count"), ("C", "c_count")):
                count = readings[f"{slot.lower()}_count"]
                assert count == source[key], (board["name"], slot)
                phase = count % archive["counts_per_turn"]
                assert readings["single_turn_counts"][slot] == phase, (board["name"], slot)
    for slot, pose in archive.get("poses", {}).items():
        if "single_turn_counts" in pose:
            expected = [count % archive["counts_per_turn"] for count in pose["counts"]]
            assert pose["single_turn_counts"] == expected, f"{slot}: single-turn counts"

    conflicts = []
    for name, target in (("init", INIT_JOINT_POS), ("stand", TAUGHT_STAND_JOINT_POS)):
        pose = load_taught_pose(original, calibration_dir, name, encoder_archive)
        for joint, angle in target.items():
            np.testing.assert_allclose(pose.qpos[original.joint(joint).qposadr[0]], angle, atol=1e-14)
        if pose.outside_mjcf_limits:
            conflicts.append(f"{name} outside simulation limits: {', '.join(pose.outside_mjcf_limits)}")
        if pose.outside_board_ranges:
            conflicts.append(f"{name} outside board limits: {', '.join(pose.outside_board_ranges)}")
    if conflicts:
        raise ValueError(" / ".join(conflicts))


def check_rest(torque_on: bool) -> None:
    cfg = load_env_cfg(TASK_ID)
    cfg.scene.num_envs = 1
    model = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(model)
    data = mujoco.MjData(model)
    act_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
    bam = load_model(act_cfg.json_path)
    bam.actuator.kp = act_cfg.kp_fw
    bam.actuator.vin = sum(act_cfg.vin_range) / 2
    controller = MujocoController(
        bam, [model.actuator(i).name for i in range(model.nu)], model, data,
    )

    root = int(model.joint("robot/trunk_base_freejoint").qposadr[0])
    init = model.qpos0.copy()
    init[root:root + 7] = INIT_ROOT_POSE
    for joint, angle in INIT_JOINT_POS.items():
        init[model.joint(f"robot/{joint}").qposadr[0]] = angle
    data.qpos[:] = init
    controller.reset(init)
    bam.actuator.q_target_smooth = controller.q_target.copy()
    mujoco.mj_forward(model, data)
    support_names = (*FOOT_GEOM_NAMES, PLATE_EDGE_GEOM)
    support_index = {model.geom(f"robot/{name}").id: i for i, name in enumerate(support_names)}
    support = set(support_index)
    planes = set(np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE))

    def touching() -> set[int]:
        return {
            a if b in planes else b
            for a, b in zip(data.contact.geom1, data.contact.geom2)
            if a in planes or b in planes
        }

    assert support <= touching(), "The reset needs the plate edge and both soles on the table"
    dt = model.opt.timestep
    max_drift = max_angle = max_joint_error = 0.0
    contact_steps = 0
    normal_load = np.zeros(len(support_names))
    force = np.empty(6)
    for step in range(round(5.0 / dt)):
        controller.update()
        if not torque_on:
            data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)
        pos = data.qpos[root:root + 3]
        quat = data.qpos[root + 3:root + 7]
        # The soles and plate can re-contact after an unpowered robot tips over.
        trunk_up_z = 1.0 - 2.0 * (quat[1] ** 2 + quat[2] ** 2)
        assert pos[2] > 0.0 and trunk_up_z > 0.0, f"Lost upright init at {data.time:.3f} s"
        max_drift = max(max_drift, np.linalg.norm(pos - init[root:root + 3]))
        cosine = abs(float(quat @ init[root + 3:root + 7]))
        max_angle = max(max_angle, 2 * math.acos(min(cosine, 1.0)))
        max_joint_error = max(max_joint_error, np.max(np.abs(
            data.qpos[controller.qpos_indexes] - controller.q_target,
        )))
        if step >= round(4.0 / dt):
            contact_steps += support <= touching()
            for contact_id, (a, b) in enumerate(zip(data.contact.geom1, data.contact.geom2)):
                if a not in planes and b not in planes:
                    continue
                other = int(b if a in planes else a)
                if other in support:
                    mujoco.mj_contactForce(model, data, contact_id, force)
                    normal_load[support_index[other]] += force[0]

    print(
        f"INIT 5 s torque {'on' if torque_on else 'off'}: "
        f"max base drift={1000 * max_drift:.2f} mm, "
        f"max base rotation={math.degrees(max_angle):.2f} deg, "
        f"max joint drift={math.degrees(max_joint_error):.2f} deg, "
        f"all three supports in final second={contact_steps}/{round(1.0 / dt)}, "
        f"final speed norm={np.linalg.norm(data.qvel):.4f}",
    )
    means = normal_load / round(1.0 / dt)
    print("Mean table normal load in final second (N): " +
          ", ".join(f"{name}={value:.3f}" for name, value in zip(support_names, means, strict=True)))
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    assert contact_steps >= round(0.95 / dt), "Lost three-point support"
    assert (means > 0).all(), "Each support must carry table load"
    if torque_on:
        assert max_drift < 0.003 and max_angle < math.radians(3)
        assert max_joint_error < math.radians(5) and np.linalg.norm(data.qvel) < 0.02


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--encoder-archive", type=Path, default=DEFAULT_ENCODER_ARCHIVE)
    args = parser.parse_args()
    if args.calibration_dir is not None:
        check_source(args.calibration_dir, args.encoder_archive)
    check_rest(torque_on=True)
    check_rest(torque_on=False)

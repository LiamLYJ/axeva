"""Validate the free stand-up reset under gravity in native CPU MuJoCo."""

import argparse
import hashlib
import math
from pathlib import Path

import mujoco
import numpy as np
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg
from bam.model import load_model
from bam.mujoco import MujocoController

from mjlab_axeva.analysis.taught_poses import load_taught_pose
from mjlab_axeva.robot.axeva_cfg import FOOT_GEOM_NAMES
from mjlab_axeva.robot.standup_robot_cfg import (
    INIT_JOINT_POS,
    INIT_ROOT_POSE,
    PLATE_EDGE_GEOM,
    TAUGHT_POSE_SHA256,
    TAUGHT_STAND_JOINT_POS,
)
from mjlab_axeva.tasks.standup_env_cfg import TASK_ID


def check_source(calibration_dir: Path) -> None:
    xml = Path(__file__).resolve().parents[1] / "src/mjlab_axeva/robot/axeva/robot.xml"
    original = mujoco.MjModel.from_xml_path(str(xml))
    for name, digest in TAUGHT_POSE_SHA256.items():
        assert hashlib.sha256((calibration_dir / name).read_bytes()).hexdigest() == digest, name
    for name, target in (("init", INIT_JOINT_POS), ("stand", TAUGHT_STAND_JOINT_POS)):
        pose = load_taught_pose(original, calibration_dir, name)
        assert not pose.outside_mjcf_limits
        for joint, angle in target.items():
            np.testing.assert_allclose(pose.qpos[original.joint(joint).qposadr[0]], angle, atol=1e-14)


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
    support = {model.geom(f"robot/{name}").id for name in (*FOOT_GEOM_NAMES, PLATE_EDGE_GEOM)}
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
    for step in range(round(5.0 / dt)):
        controller.update()
        if not torque_on:
            data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)
        pos = data.qpos[root:root + 3]
        quat = data.qpos[root + 3:root + 7]
        max_drift = max(max_drift, np.linalg.norm(pos - init[root:root + 3]))
        cosine = abs(float(quat @ init[root + 3:root + 7]))
        max_angle = max(max_angle, 2 * math.acos(min(cosine, 1.0)))
        max_joint_error = max(max_joint_error, np.max(np.abs(
            data.qpos[controller.qpos_indexes] - controller.q_target,
        )))
        if step >= round(4.0 / dt) and support <= touching():
            contact_steps += 1

    print(
        f"INIT 5 s torque {'on' if torque_on else 'off'}: "
        f"max base drift={1000 * max_drift:.2f} mm, "
        f"max base rotation={math.degrees(max_angle):.2f} deg, "
        f"max joint drift={math.degrees(max_joint_error):.2f} deg, "
        f"all three supports in final second={contact_steps}/{round(1.0 / dt)}, "
        f"final speed norm={np.linalg.norm(data.qvel):.4f}",
    )
    assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    assert contact_steps >= round(0.95 / dt), "Lost three-point support"
    if torque_on:
        assert max_drift < 0.003 and max_angle < math.radians(3)
        assert max_joint_error < math.radians(5) and np.linalg.norm(data.qvel) < 0.02


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-dir", type=Path)
    args = parser.parse_args()
    if args.calibration_dir is not None:
        check_source(args.calibration_dir)
    check_rest(torque_on=True)
    check_rest(torque_on=False)

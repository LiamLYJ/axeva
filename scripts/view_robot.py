"""Inspect Axeva's MJCF in its home or firmware-taught pose without stepping physics."""

import argparse
import os
import re
import sys
import time
from pathlib import Path

import mujoco

from mjlab_axeva.analysis.taught_poses import DEFAULT_ENCODER_ARCHIVE, load_taught_pose


TASK = "Mjlab-Velocity-Flat-Axeva"
SCENE = (
    Path(__file__).resolve().parents[1]
    / "src/mjlab_axeva/robot/axeva/scene.xml"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only", action="store_true", help="Verify the pose without opening a window"
    )
    parser.add_argument("--pose", choices=("home", "init", "stand"), default="home")
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "axeva_fw/calibration",
        help="Directory containing the firmware init, stand and robot calibration JSON files",
    )
    parser.add_argument("--encoder-archive", type=Path, default=DEFAULT_ENCODER_ARCHIVE)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    if args.pose == "home":
        from mjlab.tasks.registry import load_env_cfg

        home = load_env_cfg(TASK).scene.entities["robot"].init_state.joint_pos
        assert home is not None
        for joint_id in range(1, model.njnt):  # Joint 0 is the floating base.
            name = model.joint(joint_id).name
            values = [
                value for pattern, value in home.items() if re.fullmatch(pattern, name)
            ]
            if len(values) != 1:
                raise ValueError(f"Expected one home angle for {name}, got {values}")
            data.qpos[model.jnt_qposadr[joint_id]] = values[0]
    else:
        taught = load_taught_pose(model, args.calibration_dir, args.pose, args.encoder_archive)
        data.qpos[:] = taught.qpos
        from mjlab_axeva.robot.standup_robot_cfg import INIT_ROOT_POSE, STAND_ROOT_POSE
        data.qpos[:7] = INIT_ROOT_POSE if args.pose == "init" else STAND_ROOT_POSE
        print(f"Workbench encoder frame: {args.encoder_archive.resolve()}")
        print(f"Firmware calibration source: {args.calibration_dir.resolve()}")
        print("Outside MJCF limits: " + (", ".join(taught.outside_mjcf_limits) or "none"))
        print("Outside calibrated board ranges: " + (", ".join(taught.outside_board_ranges) or "none"))
    mujoco.mj_forward(model, data)
    print(
        f"Axeva {args.pose} pose: {model.nu} motors; root z={data.qpos[2]:.3f} m; "
        f"foot sites z=({data.site('left_foot').xpos[2]:.3f}, "
        f"{data.site('right_foot').xpos[2]:.3f}) m"
    )
    if args.check_only:
        return

    if sys.platform == "darwin" and not os.environ.get("MJPYTHON_BIN"):
        launcher = Path(sys.executable).with_name("mjpython")
        if not launcher.is_file():
            raise RuntimeError(f"MuJoCo's macOS viewer requires {launcher}")
        os.execv(
            str(launcher), [str(launcher), str(Path(__file__).resolve()), *sys.argv[1:]]
        )

    from mujoco import viewer as mj_viewer

    with mj_viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()

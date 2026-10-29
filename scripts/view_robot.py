"""Inspect Rescuer's MJCF in its configured home pose without stepping physics."""

import argparse
import os
import re
import sys
import time
from pathlib import Path

import mujoco
from mjlab.tasks.registry import load_env_cfg


TASK = "Mjlab-Velocity-Flat-Rescuer"
SCENE = (
    Path(__file__).resolve().parents[1]
    / "src/mjlab_rescuer/robot/rescuer/scene.xml"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only", action="store_true", help="Verify the pose without opening a window"
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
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
    mujoco.mj_forward(model, data)
    print(
        f"Rescuer home pose: {model.nu} motors; root z={data.qpos[2]:.3f} m; "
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

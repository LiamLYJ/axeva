"""Inspect front-left foot clearance at selected knee angles in the home pose."""

from pathlib import Path

import mujoco


SCENE = Path(__file__).resolve().parents[1] / "src/mjlab_rescuer/robot/rescuer/scene.xml"
KNEE_ANGLES = (0.3, 0.5, 0.7, 0.9)


def main() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)

    home_id = model.key("home").id
    knee_id = model.joint("front_left_knee").id
    knee_qpos_adr = model.jnt_qposadr[knee_id]
    foot_id = model.geom("front_left_foot").id
    foot_radius = model.geom_size[foot_id, 0]

    for angle in KNEE_ANGLES:
        mujoco.mj_resetDataKeyframe(model, data, home_id)
        data.qpos[knee_qpos_adr] = angle
        mujoco.mj_forward(model, data)

        foot_x, foot_y, foot_z = data.geom_xpos[foot_id]
        clearance = foot_z - foot_radius
        print(
            f"膝角: {angle:.1f} rad | "
            f"足端中心: ({foot_x:.4f}, {foot_y:.4f}, {foot_z:.4f}) m | "
            f"足底离地: {clearance:.4f} m"
        )


if __name__ == "__main__":
    main()

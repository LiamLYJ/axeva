"""Step 2 verification: robot.xml must expose everything the mjlab velocity
template references — IMU builtin sensors, per-foot sites, and the home
keyframe. Plain MuJoCo, no mjlab needed.
"""

from pathlib import Path

import mujoco

_ROOT = Path(__file__).resolve().parents[1]
ROBOT = _ROOT / "src/mjlab_rescuer/robot/rescuer/robot.xml"
SCENE = _ROOT / "src/mjlab_rescuer/robot/rescuer/scene.xml"

EXPECTED_SENSORS = ("imu_ang_vel", "imu_lin_vel", "imu_lin_acc", "root_angmom")
EXPECTED_SITES = ("imu",) + tuple(
    f"{leg}_foot_site" for leg in ("front_left", "front_right", "rear_left", "rear_right")
)


def main() -> None:
    robot = mujoco.MjModel.from_xml_path(str(ROBOT))
    scene = mujoco.MjModel.from_xml_path(str(SCENE))  # must compile with the include

    print(f"joints: {robot.njnt} (1 free + 8 actuated)")
    print(f"actuators: {robot.nu}")
    print("joint order:", [robot.joint(i).name for i in range(1, robot.njnt)])

    for name in EXPECTED_SENSORS:
        robot.sensor(name)
    for name in EXPECTED_SITES:
        robot.site(name)
    # Keyframe lives in scene.xml on purpose: mjlab synthesizes its own
    # "init_state" keyframe from EntityCfg.init_state, and a keyframe in
    # robot.xml would shadow it (first keyframe wins in the scene merge).
    scene.key("home")

    print("sensors:", EXPECTED_SENSORS)
    print("sites:", EXPECTED_SITES)
    print(f"keyframe home: OK (scene qpos0 z = {scene.qpos0[2]:.3f})")

    assert robot.njnt == 9 and robot.nu == 8
    assert scene.qpos0[2] == 0.095  # keyframe defines qpos0
    print("OK")


if __name__ == "__main__":
    main()

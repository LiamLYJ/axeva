import mujoco

m = mujoco.MjModel.from_xml_path("src/mjlab_rescuer/robot/rescuer/scene.xml")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)

import math

half_angle = math.radians(5) / 2
d.qpos[2] += 0.01  # 抬高 1 cm
d.qpos[3:7] = [math.cos(half_angle), math.sin(half_angle), 0, 0]  # 横滚 5°

for _ in range(10000):  # 20 秒，timestep=0.002
    mujoco.mj_step(m, d)

print("机身高度:", d.qpos[2])
print("机身竖直方向:", d.body("trunk").xmat.reshape(3, 3)[2, 2])
print("接触点数量:", d.ncon)
print("最终关节角:", d.qpos[7:])
print("mass: ", m.body_mass)
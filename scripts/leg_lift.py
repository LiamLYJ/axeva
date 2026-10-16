import math
from pathlib import Path

import mujoco

scene = Path(__file__).resolve().parents[1] / "src/mjlab_rescuer/robot/rescuer/scene.xml"
model = mujoco.MjModel.from_xml_path(str(scene))

home_id = model.key("home").id
motor_id = model.actuator("front_left_knee_motor").id
hip_motor_ids = tuple(
    model.actuator(name).id
    for name in (
        "front_left_hip_motor",
        "front_right_hip_motor",
        "rear_left_hip_motor",
        "rear_right_hip_motor",
    )
)
knee_id = model.joint("front_left_knee").id
knee_qpos_adr = model.jnt_qposadr[knee_id]
lift_foot_id = model.geom("front_left_foot").id
floor_id = model.geom("floor").id
foot_radius = model.geom_size[lift_foot_id, 0]
trunk_id = model.body("trunk").id
support_foot_names = ("front_right_foot", "rear_left_foot", "rear_right_foot")
support_foot_ids = tuple(
    model.geom(name).id for name in support_foot_names
)
foot_ids = (lift_foot_id, *support_foot_ids)


def cross_xy(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def support_edge_margin(data: mujoco.MjData) -> float:
    """Signed COM distance to the FR--RL edge, positive toward the RR foot."""
    front_right, rear_left, rear_right = (
        data.geom_xpos[geom_id, :2] for geom_id in support_foot_ids
    )
    com_xy = data.subtree_com[trunk_id, :2]
    edge = rear_left - front_right
    edge_length = math.hypot(edge[0], edge[1])
    support_side = cross_xy(edge, rear_right - front_right)
    if edge_length == 0 or abs(support_side) < 1e-12:
        raise ValueError("Three support feet cannot define a valid triangle")
    sign = 1.0 if support_side > 0 else -1.0
    return sign * cross_xy(edge, com_xy - front_right) / edge_length


for target in (0.7, 0.9):
    for hip_offset in (0.0, -0.10):
        # 每组使用独立状态；无预移重组也等待相同的 0.5 秒
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, home_id)
        for _ in range(500):
            mujoco.mj_step(model, data)

        mujoco.mj_forward(model, data)
        initial_margin = support_edge_margin(data)
        if abs(initial_margin) < 1e-12:
            initial_margin = 0.0

        # 当前模型中，统一减小髋关节目标角会让机身相对支撑脚向后移动。
        for hip_motor_id in hip_motor_ids:
            data.ctrl[hip_motor_id] += hip_offset
        for _ in range(250):
            mujoco.mj_step(model, data)

        mujoco.mj_forward(model, data)
        prelift_margin = support_edge_margin(data)
        if abs(prelift_margin) < 1e-12:
            prelift_margin = 0.0
        prelift_upright = data.body("trunk").xmat.reshape(3, 3)[2, 2]
        print(
            f"膝目标 {target:.1f} rad | 髋偏置 {hip_offset:+.2f} rad | "
            f"初始FR-RL边界距离 {initial_margin * 1000:.2f} mm | "
            f"抬腿前FR-RL边界距离 {prelift_margin * 1000:.2f} mm | "
            f"抬腿前竖直方向 {prelift_upright:.4f}"
        )

        data.ctrl[motor_id] = target
        max_clearance = float("-inf")
        min_upright = float("inf")
        min_margin = float("inf")
        contact_counts = {foot_id: 0 for foot_id in foot_ids}
        three_foot_contact_steps = 0
        current_contact_run = 0
        longest_contact_run = 0
        lift_steps = 250

        for _ in range(lift_steps):
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)  # 更新新姿态的足端和质心，不前进时间

            clearance = data.geom_xpos[lift_foot_id, 2] - foot_radius
            upright = data.body("trunk").xmat.reshape(3, 3)[2, 2]
            margin = support_edge_margin(data)

            max_clearance = max(max_clearance, clearance)
            min_upright = min(min_upright, upright)
            min_margin = min(min_margin, margin)

            grounded = set()
            for contact in data.contact:
                if contact.geom1 == floor_id:
                    grounded.add(contact.geom2)
                elif contact.geom2 == floor_id:
                    grounded.add(contact.geom1)
            for foot_id in foot_ids:
                contact_counts[foot_id] += foot_id in grounded

            # 接触对只说明脚碰到地面，不代表该脚一定在承重。
            three_foot_contact = (
                lift_foot_id not in grounded
                and all(foot_id in grounded for foot_id in support_foot_ids)
            )
            three_foot_contact_steps += three_foot_contact
            current_contact_run = current_contact_run + 1 if three_foot_contact else 0
            longest_contact_run = max(longest_contact_run, current_contact_run)

        actual_knee = data.qpos[knee_qpos_adr]
        print(
            f"实际膝角 {actual_knee:.4f} rad | "
            f"最大离地 {max_clearance * 1000:.2f} mm | "
            f"最终离地 {clearance * 1000:.2f} mm | "
            f"最小竖直方向 {min_upright:.4f} | "
            f"最小FR-RL边界距离 {min_margin * 1000:.2f} mm | "
            f"最终FR-RL边界距离 {margin * 1000:.2f} mm"
        )
        contacts = "/".join(str(contact_counts[foot_id]) for foot_id in foot_ids)
        print(
            f"足-地接触采样 FL/FR/RL/RR {contacts} | "
            f"FL离地且其余三脚触地 {three_foot_contact_steps}/{lift_steps} 步 | "
            f"最长连续 {longest_contact_run * model.opt.timestep * 1000:.0f} ms"
        )

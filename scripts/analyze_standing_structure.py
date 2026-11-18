"""Audit actual MJCF geometry and demonstrate fixed-feet IK offline.

The demo reference is a model configuration, never the robot's saved taught pose.
Outputs contain radians and geometry only; they cannot command servo registers.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import re

import mujoco
import numpy as np

from mjlab_axeva.standing_kinematics import fixed_feet_height_path

ROOT = Path(__file__).resolve().parents[1]


def model_reference(model: mujoco.MjModel) -> np.ndarray:
    # Read the literal configuration without importing GPU/training modules.
    tree = ast.parse((ROOT / "src/mjlab_axeva/robot/axeva_constants.py").read_text())
    home = next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "HOME_JOINT_POS"
                    for t in node.targets))
    data = mujoco.MjData(model)
    for j in range(1, model.njnt):
        name = model.joint(j).name
        values = [v for pattern, v in home.items() if re.fullmatch(pattern, name)]
        if len(values) != 1:
            raise ValueError(f"ambiguous model reference for {name}")
        # A planar numerical fixture: the deployed/training HOME is unchanged.
        data.qpos[model.jnt_qposadr[j]] = 0 if "hip_roll" in name else values[0]
    return data.qpos.copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "tmp/structure")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(ROOT / "src/mjlab_axeva/robot/axeva/robot.xml"))
    q = model_reference(model)
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    lengths = {}
    for side in ("left", "right"):
        js = [model.joint(f"{side}_{j}").id for j in ("hip_pitch", "knee", "ankle")]
        vectors = np.diff(data.xanchor[js], axis=0)
        axis = data.xaxis[js[0]]
        planar = vectors - np.outer(vectors @ axis, axis)
        lengths[side] = dict(
            projected_link_lengths_m=np.linalg.norm(planar, axis=1).tolist(),
            joint_origin_distances_m=np.linalg.norm(vectors, axis=1).tolist(),
            world_axes=data.xaxis[js].tolist())
    path = fixed_feet_height_path(model, q, np.linspace(-0.015, 0, 31))
    report = dict(model_only=True, hardware_target_replaced=False,
                  warning="Uncalibrated raw encoder mapping; model masses are provisional. No hardware commands.",
                  model_mass_kg=float(model.body_mass.sum()), geometry=lengths, path=path,
                  max_foot_error_m=max(p["feet_position_error_m"] for p in path),
                  max_foot_rotation_error_rad=max(p["feet_rotation_error_rad"] for p in path))
    (args.output / "standing-structure.json").write_text(json.dumps(report, indent=2))
    # Cache and all generated outputs stay in the repository, not /tmp.
    cache = args.output / "mpl-cache"
    cache.mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for index, color, label in ((0, "#64748b", "Lower model pose"), (-1, "#0f766e", "Trunk +15 mm")):
        data.qpos[:] = path[index]["qpos"]
        mujoco.mj_forward(model, data)
        joints = [model.joint("left_" + name).id for name in ("hip_pitch", "knee", "ankle")]
        points = data.xanchor[joints][:, [0, 2]] * 1000
        axes[0].plot(points[:, 0], points[:, 1], "o-", color=color, linewidth=3, label=label)
        for (x, z), name in zip(points, ("Hip / 12", "Knee / 13", "Ankle / 14")):
            axes[0].annotate(name, (x, z), xytext=(7, 4), textcoords="offset points", fontsize=9, color=color)
    foot = data.site_xpos[model.site("left_foot").id]
    axes[0].plot(foot[0]*1000, foot[2]*1000, "ks", label="Fixed foot reference")
    axes[0].set(xlabel="Model forward X (mm)", ylabel="World Z (mm)", title="Side view: coordinated leg extension")
    axes[0].axis("equal"); axes[0].grid(alpha=.2); axes[0].legend(loc="upper left", fontsize=8)
    x = [(p["relative_trunk_height_m"] + .015)*1000 for p in path]
    for name, label in (("left_hip_pitch", "Hip / 12"), ("left_knee", "Knee / 13"), ("left_ankle", "Ankle / 14")):
        y = [np.degrees(p["joint_angles_rad"][name] - path[0]["joint_angles_rad"][name]) for p in path]
        axes[1].plot(x, y, label=label, linewidth=2)
    axes[1].set(xlabel="Trunk rise from demo start (mm)", ylabel="Model joint change (deg)", title="Left leg changes; right leg is mirrored")
    axes[1].grid(alpha=.2); axes[1].legend()
    fig.suptitle("MODEL-ONLY GEOMETRY AUDIT — not calibrated servo targets", fontsize=13)
    fig.savefig(args.output / "standing-structure.png", dpi=150)
    plt.close(fig)
    print(json.dumps({k: v for k, v in report.items() if k != "path"}))


if __name__ == "__main__":
    main()

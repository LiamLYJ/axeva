"""Generate the bounded standing bias used by the feedback demonstrations.

A deterministic least-squares fit starts at the taught stand joint angles.
It levels the soles, equalizes their bottom heights and centers the body's
projected center of mass between them. Small joint and trunk rotations are
penalized. Distances are meters and all fitted rotations are radians.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class StanceFitCfg:
    """Numerical recipe used for the 2026-12-04 standing demonstration bias."""

    max_joint_offset_rad: float = 0.12
    max_root_roll_rad: float = 0.12
    max_root_pitch_rad: float = 0.18
    sole_normal_weight: float = 4.0
    sole_height_weight: float = 90.0
    center_of_mass_weight: float = 30.0
    root_rotation_weight: float = 0.14
    joint_offset_weight: float = 0.07
    downward_facet_z: float = -0.68
    sole_layer_m: float = 0.0003
    contact_penetration_m: float = 0.00001
    solver_tolerance: float = 1e-13


def generate_stance(output: Path, cfg: StanceFitCfg | None = None) -> dict:
    """Fit and save a standing pose from the packaged XML and taught poses.

    No random initialization or prior run is used. The saved joint angles
    supply the teacher's feedforward standing bias. Closed-loop simulation
    remains responsible for validating the generated target dynamically.
    """
    cfg = cfg or StanceFitCfg()
    positive = (
        cfg.max_joint_offset_rad, cfg.max_root_roll_rad, cfg.max_root_pitch_rad,
        cfg.sole_normal_weight, cfg.sole_height_weight, cfg.center_of_mass_weight,
        cfg.root_rotation_weight, cfg.joint_offset_weight, cfg.sole_layer_m,
        cfg.solver_tolerance,
    )
    if not all(np.isfinite(value) and value > 0.0 for value in positive):
        raise ValueError("Stance bounds, weights, layer width and tolerance must be positive and finite")
    if not -1.0 < cfg.downward_facet_z < 0.0:
        raise ValueError("downward_facet_z must lie strictly between -1 and 0")
    if not np.isfinite(cfg.contact_penetration_m) or cfg.contact_penetration_m < 0.0:
        raise ValueError("contact_penetration_m must be nonnegative and finite")

    asset_dir = Path(__file__).resolve().parents[2] / "robot" / "axeva"
    reference = json.loads((asset_dir / "standup_reference.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(asset_dir / "robot.xml"))
    data = mujoco.MjData(model)
    taught_stand = reference["joint_pos_rad"]["stand"]
    leg_names = [name for name in taught_stand if any(axis in name for axis in ("hip", "knee", "ankle"))]
    joint_addresses = {name: int(model.joint(name).qposadr[0]) for name in taught_stand}
    root_address = int(model.joint("trunk_base_freejoint").qposadr[0])
    for name, angle in taught_stand.items():
        data.qpos[joint_addresses[name]] = angle
    data.qpos[root_address:root_address + 7] = reference["stand_root_pose_wxyz"]
    mujoco.mj_forward(model, data)

    soles = []
    for side in ("left", "right"):
        geom = model.geom(f"{side}_foot_collision")
        mesh = model.mesh(int(geom.dataid[0]))
        start = int(mesh.vertadr[0])
        vertices = np.array(model.mesh_vert[start:start + int(mesh.vertnum[0])], dtype=float)
        hull = ConvexHull(vertices)
        normals = hull.equations[:, :3]
        rotation = data.geom_xmat[geom.id].reshape(3, 3)
        downward = (normals @ rotation.T)[:, 2] < cfg.downward_facet_z
        if not downward.any():
            raise ValueError(f"No downward-facing sole facet found for {side}")
        triangle = vertices[hull.simplices]
        area = np.linalg.norm(np.cross(triangle[:, 1] - triangle[:, 0],
                                       triangle[:, 2] - triangle[:, 0]), axis=1) / 2.0
        upward_normal = -normals[np.argmax(area * downward)]
        projected = vertices @ upward_normal
        bottom = vertices[projected < projected.min() + cfg.sole_layer_m]
        soles.append((geom.id, vertices, upward_normal, bottom.mean(axis=0)))

    def kinematics(parameters: np.ndarray) -> tuple:
        joint_angles = dict(taught_stand)
        for name, offset in zip(leg_names, parameters[2:], strict=True):
            joint_angles[name] += float(offset)
        for name, angle in joint_angles.items():
            data.qpos[joint_addresses[name]] = angle
        quaternion = Rotation.from_euler("xyz", [*parameters[:2], 0.0]).as_quat(scalar_first=True)
        data.qpos[root_address:root_address + 7] = [0.0, 0.0, 0.0, *quaternion]
        mujoco.mj_forward(model, data)
        normals, centers, bottom_heights = [], [], []
        for geom_id, vertices, normal, center in soles:
            rotation = data.geom_xmat[geom_id].reshape(3, 3)
            position = data.geom_xpos[geom_id]
            normals.append(rotation @ normal)
            centers.append(rotation @ center + position)
            bottom_heights.append((vertices @ rotation.T + position)[:, 2].min())
        center_of_mass = data.subtree_com[model.body("trunk_base").id].copy()
        return (joint_angles, np.asarray(normals), np.asarray(centers),
                np.asarray(bottom_heights), center_of_mass)

    def residual(parameters: np.ndarray) -> np.ndarray:
        _, normals, centers, heights, center_of_mass = kinematics(parameters)
        return np.r_[
            normals[:, :2].ravel() * cfg.sole_normal_weight,
            (heights[0] - heights[1]) * cfg.sole_height_weight,
            (center_of_mass[:2] - centers[:, :2].mean(axis=0)) * cfg.center_of_mass_weight,
            parameters[:2] * cfg.root_rotation_weight,
            parameters[2:] * cfg.joint_offset_weight,
        ]

    bounds = np.array([cfg.max_root_roll_rad, cfg.max_root_pitch_rad,
                       *([cfg.max_joint_offset_rad] * len(leg_names))])
    fit = least_squares(residual, np.zeros(len(bounds)), bounds=(-bounds, bounds),
                        ftol=cfg.solver_tolerance, gtol=cfg.solver_tolerance,
                        xtol=cfg.solver_tolerance)
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError(f"Standing pose fit failed: {fit.message}")
    joint_angles, normals, centers, heights, center_of_mass = kinematics(fit.x)
    for name, angle in joint_angles.items():
        joint = model.joint(name)
        if joint.limited[0] and not joint.range[0] <= angle <= joint.range[1]:
            raise ValueError(f"Generated standing angle exceeds the model range for {name}")

    result = deepcopy(reference)
    result["joint_pos_rad"]["stand"] = joint_angles
    result["stand_root_pose_wxyz"] = [
        0.0, 0.0, float(-heights.min() - cfg.contact_penetration_m),
        *data.qpos[root_address + 3:root_address + 7].tolist(),
    ]
    result["standing_fit"] = {
        "parameters": asdict(cfg),
        "joint_offset_rad": {name: float(joint_angles[name] - angle)
                             for name, angle in taught_stand.items()},
        "root_roll_pitch_rad": fit.x[:2].tolist(),
        "solver_cost": float(fit.cost),
        "solver_evaluations": int(fit.nfev),
        "sole_up_normals": normals.tolist(),
        "sole_height_difference_m": float(heights[0] - heights[1]),
        "center_of_mass_offset_xy_m": (center_of_mass[:2] - centers[:, :2].mean(axis=0)).tolist(),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result

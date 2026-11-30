"""Offline sagittal kinematics audit. No encoder conversion or hardware access.

Keep both model feet fixed while changing trunk height. Only the six sagittal
joints vary; yaw/roll and trunk orientation remain fixed. This baseline requires
level feet and is not a dynamics, balance, or real-robot calibration solution.
"""
from __future__ import annotations

from collections.abc import Sequence
import re

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from mjlab_axeva.robot.axeva_constants import HOME_JOINT_POS

# The solver's entire variable space: only these six sagittal joints may move.
# Yaw, roll, neck/head and the trunk stay frozen, which is what keeps this a
# standing (feet-planted) kinematics and not a gait or whole-body IK.
SAGITTAL_JOINTS = tuple(
    f"{side}_{joint}"
    for side in ("left", "right")
    for joint in ("hip_pitch", "knee", "ankle")
)


def model_reference(model: mujoco.MjModel) -> np.ndarray:
    """Reference qpos from HOME_JOINT_POS, planar fixture with hip_roll zeroed.

    The deployed/training HOME is unchanged; only hip_roll is forced to 0 so
    the pose is exactly planar and left/right sagittal joints mirror each
    other. Every model joint must match exactly one HOME pattern.
    """
    data = mujoco.MjData(model)
    for j in range(1, model.njnt):
        name = model.joint(j).name
        values = [v for pattern, v in HOME_JOINT_POS.items() if re.fullmatch(pattern, name)]
        if len(values) != 1:
            raise ValueError(f"ambiguous model reference for {name}")
        # A planar numerical fixture: the deployed/training HOME is unchanged.
        data.qpos[model.jnt_qposadr[j]] = 0 if "hip_roll" in name else values[0]
    return data.qpos.copy()


def fixed_feet_height_path(
    model: mujoco.MjModel, reference_qpos: np.ndarray,
    relative_heights_m: Sequence[float],
) -> list[dict]:
    """Return model radians for a bounded-joint, fixed-feet geometric path.

    Inputs: full model qpos (including the free trunk) and relative trunk heights.
    Objective: feet position/orientation residual, using 0.05 m/rad to scale
    rotation. Model joint limits are hard bounds. Residuals are independently
    checked to 10 micrometers and 0.0001 rad, never treated as balance evidence.
    Cost is O(points * solver evaluations * model forward-kinematics cost).
    """
    q = np.asarray(reference_qpos, dtype=float)
    heights = np.asarray(relative_heights_m, dtype=float)
    if q.shape != (model.nq,) or not np.all(np.isfinite(q)):
        raise ValueError("reference_qpos must be a finite full model configuration")
    if heights.ndim != 1 or not heights.size or not np.all(np.isfinite(heights)):
        raise ValueError("heights must be a nonempty finite one-dimensional sequence")
    root_joint = model.joint("trunk_base_freejoint")
    if root_joint.type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("expected a free trunk joint")
    root_adr = int(root_joint.qposadr[0])
    if not np.isclose(np.linalg.norm(q[root_adr + 3:root_adr + 7]), 1.0):
        raise ValueError("trunk quaternion must already be normalized")
    joints = [model.joint(name).id for name in SAGITTAL_JOINTS]
    indices = model.jnt_qposadr[joints]
    # Hard bounds: every solution must stay inside the model's joint limits.
    bounds = (model.jnt_range[joints, 0], model.jnt_range[joints, 1])
    if np.any(q[indices] < bounds[0]) or np.any(q[indices] > bounds[1]):
        raise ValueError("reference sagittal joints exceed model bounds")
    d = mujoco.MjData(model)
    d.qpos[:] = q
    mujoco.mj_forward(model, d)
    # Capture the reference feet pose: the fixed targets the solver must hold
    # throughout the whole path.
    feet = [model.site(f"{side}_foot").id for side in ("left", "right")]
    positions = d.site_xpos[feet].copy()
    rotations = d.site_xmat[feet].reshape(2, 3, 3).copy()
    # Standing precondition: both feet flat on level ground, otherwise refuse.
    if not np.allclose(rotations[:, :, 2], [0, 0, 1], atol=1e-6):
        raise ValueError("this sagittal audit requires level model feet")
    trunk = model.body("trunk_base").id
    # Warm start from the reference sagittal angles, then chain each height
    # from the previous solution.
    previous = q[indices].copy()
    results = []
    for height in heights:
        d.qpos[:] = q
        # Trunk height is the input, not an unknown: only root z moves, so the
        # trunk can neither translate horizontally nor turn. The legs are then
        # solved to keep the feet on the captured reference pose.
        d.qpos[root_adr + 2] += height

        def errors(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            d.qpos[indices] = x
            mujoco.mj_forward(model, d)
            translation = d.site_xpos[feet] - positions
            rotation = np.stack([
                Rotation.from_matrix(d.site_xmat[f].reshape(3, 3) @ r.T).as_rotvec()
                for f, r in zip(feet, rotations)
            ])
            return translation, rotation

        # Objective: drive both feet back to the captured pose. Feet are
        # penalized to zero, so a stepping/walking solution is unreachable;
        # anything that cannot hold the feet raises instead of faking success.
        def residual(x: np.ndarray) -> np.ndarray:
            translation, rotation = errors(x)
            return np.concatenate((translation.ravel(), 0.05 * rotation.ravel()))

        solve = least_squares(residual, previous, bounds=bounds, max_nfev=150,
                              xtol=1e-12, ftol=1e-12, gtol=1e-12)
        translation, rotation = errors(solve.x)
        pos_error = float(np.linalg.norm(translation, axis=1).max())
        rot_error = float(np.linalg.norm(rotation, axis=1).max())
        if not solve.success or pos_error > 1e-5 or rot_error > 1e-4:
            raise ValueError(f"infeasible height {height:g} m: feet error "
                             f"{pos_error:g} m, {rot_error:g} rad")
        previous = solve.x.copy()
        results.append({
            "relative_trunk_height_m": float(height),
            "joint_angles_rad": dict(zip(SAGITTAL_JOINTS, map(float, solve.x))),
            "qpos": d.qpos.copy().tolist(),
            "feet_position_error_m": pos_error,
            "feet_rotation_error_rad": rot_error,
            "model_com_world_m": d.subtree_com[trunk].copy().tolist(),
            "model_only": True,
        })
    return results

"""Import firmware-taught joint poses for static MuJoCo inspection."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import mujoco
import numpy as np


COUNTS_PER_TURN = 4096
DEFAULT_ENCODER_ARCHIVE = (Path(__file__).resolve().parents[4] / "axeva_tool" / "calibration"
                           / "ax650n-qmi8658a" / "axeva-encoder-ranges.json")


@dataclass(frozen=True)
class TaughtPose:
    qpos: np.ndarray
    outside_mjcf_limits: tuple[str, ...]
    outside_board_ranges: tuple[str, ...]


def _joints_by_id(document: dict) -> dict[int, dict]:
    rows = document["joints"]
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows) or any(type(sid) is not int for sid in indexed):
        raise ValueError("Servo IDs must be unique integers")
    return indexed


def workbench_calibration(archive: dict, firmware: dict) -> dict:
    """Express measured hinge travel and board command bounds in the same A frame."""
    if (archive.get("schema") != "axeva_tool.three_pose_encoder_ranges"
            or archive.get("reference") != "operator_zero_at_A"
            or archive.get("counts_per_turn") != COUNTS_PER_TURN
            or archive.get("all_ranges_ready") is not True):
        raise ValueError("Expected a complete second-A workbench calibration")
    source = _joints_by_id(firmware)
    measured = _joints_by_id(archive)
    if source.keys() != measured.keys():
        raise ValueError("Workbench and firmware servo IDs differ")
    result = []
    scale = math.tau / COUNTS_PER_TURN
    for sid, row in measured.items():
        old = source[sid]
        if (row["joint"] != old["name"] or row["offset_bytes"] != old["offset_bytes"]
                or row["status"] != "ok" or row["sign"] not in (-1, 1)):
            raise ValueError(f"ID {sid}: joint identity or encoder frame differs")
        # Signed workbench feedback can cross a full turn during the same capture.
        measured_range = sorted(row["sign"] * (row[key] - row["zero_count"]) * scale
                                for key in ("b_count", "c_count"))
        if not measured_range[0] < 0 < measured_range[1]:
            raise ValueError(f"ID {sid}: measured B and C must be on opposite sides of A")
        # Board commands have separate single-turn operating bounds.
        counts = [round(old["zero_count"] + old["sign"] * angle / scale)
                  for angle in old["safe_range_rad"]]
        limits = sorted(row["sign"] * (count - row["zero_count"]) * scale for count in counts)
        # The board interval includes the operator margins for the full init/stand replay.
        # A hinge in simulation must also admit both measured workbench endpoints.
        sim_range = [min(measured_range[0], limits[0]), max(measured_range[1], limits[1])]
        result.append(dict(id=sid, name=row["joint"], zero_count=row["zero_count"],
                           sign=row["sign"], offset_bytes=row["offset_bytes"],
                           measured_range_rad=measured_range, safe_range_rad=limits,
                           simulation_range_rad=sim_range))

    by_name = {joint["name"]: joint for joint in result}
    for axis in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle"):
        left = by_name.get(f"left_{axis}")
        right = by_name.get(f"right_{axis}")
        if left is None or right is None:
            continue
        left_lo, left_hi = left["simulation_range_rad"]
        right_lo, right_hi = right["simulation_range_rad"]
        for joint in (left, right):
            joint["simulation_range_rad"] = [min(left_lo, right_lo), max(left_hi, right_hi)]

    return dict(schema_version=1, status="calibrated", reference="operator_zero_at_A", joints=result)


def decode_taught_pose(model: mujoco.MjModel, pose: dict, calibration: dict) -> TaughtPose:
    """Map firmware counts to qpos by joint name, retaining the MJCF root pose.

    Workbench zeros and taught counts are on a continuous signed branch.
    Legacy firmware profiles use the nearest signed turn difference.
    Offset bytes identify the encoder frame and are checked before conversion.
    Limit violations are returned so the original pose can be previewed exactly.
    """
    if pose.get("schema_version") != 1 or pose.get("units") != "encoder_counts":
        raise ValueError("Expected a version-1 encoder-count pose")
    if calibration.get("schema_version") != 1 or calibration.get("status") != "calibrated":
        raise ValueError("Expected version-1 robot calibration")

    samples = _joints_by_id(pose)
    joints = _joints_by_id(calibration)
    if samples.keys() != joints.keys():
        raise ValueError("Taught pose and calibration servo IDs differ")

    target_ids = model.actuator_trnid[:, 0]
    if not np.all(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT):
        raise ValueError("Expected joint actuators in the standalone model")
    model_names = {model.joint(int(joint_id)).name for joint_id in target_ids}
    names = [joint["name"] for joint in joints.values()]
    if len(names) != model.nu or len(set(names)) != len(names) or set(names) != model_names:
        raise ValueError("Calibrated joint names must match the MJCF actuator joints")

    qpos = model.qpos0.copy()
    outside_mjcf = []
    outside_board = []
    continuous = calibration.get("reference") == "operator_zero_at_A"
    half_turn = COUNTS_PER_TURN // 2
    for sid, joint in joints.items():
        name = joint["name"]
        sample = samples[sid]
        offsets = sample["offset_bytes"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(value) is not int or not 0 <= value <= 255 for value in offsets)
            or offsets != joint["offset_bytes"]
        ):
            raise ValueError(f"{name} (ID {sid}): encoder offset bytes differ or are invalid")

        count, zero, sign = sample["position_raw"], joint["zero_count"], joint["sign"]
        if (
            any(type(value) is not int for value in (count, zero))
            or (not continuous and not all(0 <= value < COUNTS_PER_TURN for value in (count, zero)))
            or type(sign) is not int
            or sign not in (-1, 1)
        ):
            raise ValueError(f"{name} (ID {sid}): invalid encoder count, zero, or sign")
        delta = count - zero
        if not continuous:
            delta = (delta + half_turn) % COUNTS_PER_TURN - half_turn
        angle = sign * delta * math.tau / COUNTS_PER_TURN
        model_joint = model.joint(name)
        if model_joint.type[0] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"{name}: expected an MJCF hinge joint")
        qpos[model_joint.qposadr[0]] = angle

        if model_joint.limited[0] and not model_joint.range[0] <= angle <= model_joint.range[1]:
            outside_mjcf.append(name)
        lo, hi = joint["safe_range_rad"]
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"{name} (ID {sid}): invalid calibrated board range")
        if not lo <= angle <= hi:
            outside_board.append(name)

    return TaughtPose(qpos, tuple(outside_mjcf), tuple(outside_board))


def load_taught_pose(
    model: mujoco.MjModel, calibration_dir: Path, name: str,
    encoder_archive: Path = DEFAULT_ENCODER_ARCHIVE,
) -> TaughtPose:
    """Decode original taught counts with the workbench zero and signed direction."""
    if name not in ("init", "stand"):
        raise ValueError(f"Unknown taught pose {name!r}")
    pose = json.loads((calibration_dir / f"{name}.json").read_text())
    if pose.get("name") != name:
        raise ValueError(f"Taught pose name does not match {name}.json")
    calibration = json.loads((calibration_dir / "robot-calibration.json").read_text())
    archive = json.loads(encoder_archive.read_text())
    return decode_taught_pose(model, pose, workbench_calibration(archive, calibration))

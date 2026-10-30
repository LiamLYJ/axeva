"""Extract printed parts and place identifiable ones using the MJCF as a guide.

The print meshes are centered and oriented for printing. Rigid registration
estimates each print-part frame relative to its older simulation mesh. Large
fit errors mark approximate placements; they are not manufacturing datums.
"""

from __future__ import annotations

import itertools
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
PRINT_PACKAGE = ROOT / "cad/reference/print_parts/fusion_compatible.3mf"
PRINT_PARTS = ROOT / "cad/reference/print_parts/individual"
ASSETS = ROOT / "src/mjlab_rescuer/robot/rescuer/assets"
ROBOT_XML = ROOT / "src/mjlab_rescuer/robot/rescuer/robot.xml"
MANIFEST = ROOT / "cad/fusion/assembly_manifest.json"
NS = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}

# IDs refer to mesh objects in the supplied 3MF, not to the print-bed items.
# Part 05 is the printed battery-box backplate (identified from the real kit).
PRINT_TO_MESH = {
    2: "bearing_roll", 3: "neck", 4: "power_support",
    5: "power_support",
    6: "left_shell", 7: "right_shell", 8: "neck_pitch",
    9: "motor_support", 10: "yaw_roll_motion",
    11: "upper_leg_left", 12: "upper_leg_right", 13: "bearing_roll",
    14: "trunk_base", 15: "top_head_shell", 16: "face_part",
    17: "leg", 18: "upper_leg_rigidity_plate",
    19: "upper_leg_rigidity_plate", 20: "foot_right",
    21: "foot_left", 22: "bottom_head_shell", 23: "yaw2roll",
    24: "yaw2roll", 25: "jaw", 26: "noenoeil", 27: "hip_l",
    28: "sole_left", 29: "sole_right", 30: "jaw_soft",
    31: "soft_mouth_top",
}


def print_meshes() -> tuple[dict[int, trimesh.Trimesh], Counter[int]]:
    with zipfile.ZipFile(PRINT_PACKAGE) as archive:
        root = ET.fromstring(archive.read("3D/3dmodel.model"))
    objects = {int(obj.attrib["id"]): obj
               for obj in root.findall("./m:resources/m:object", NS)}
    result: dict[int, trimesh.Trimesh] = {}
    for obj in objects.values():
        vertices = obj.findall("./m:mesh/m:vertices/m:vertex", NS)
        if not vertices:
            continue
        triangles = obj.findall("./m:mesh/m:triangles/m:triangle", NS)
        v = np.array([[float(point.attrib[k]) for k in "xyz"] for point in vertices])
        f = np.array([[int(face.attrib[k]) for k in ("v1", "v2", "v3")]
                      for face in triangles])
        result[int(obj.attrib["id"])] = trimesh.Trimesh(
            vertices=v, faces=f, process=False
        )
    counts: Counter[int] = Counter()
    for item in root.findall("./m:build/m:item", NS):
        wrapper = objects[int(item.attrib["objectid"])]
        for component in wrapper.findall("./m:components/m:component", NS):
            counts[int(component.attrib["objectid"])] += 1
    return result, counts


def cube_rotations():
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            matrix = np.eye(3)[list(perm)] * np.array(signs)[:, None]
            if round(np.linalg.det(matrix)) == 1:
                yield matrix


def rigid_fit(source: np.ndarray, target: np.ndarray):
    source_center, target_center = source.mean(axis=0), target.mean(axis=0)
    u, _, vt = np.linalg.svd((source - source_center).T @
                            (target - target_center))
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(vt.T @ u.T)
    rotation = vt.T @ correction @ u.T
    return rotation, target_center - source_center @ rotation.T


def registration(print_mesh: trimesh.Trimesh, source_mesh: trimesh.Trimesh):
    source_mesh = source_mesh.copy()
    source_mesh.apply_scale(1000)  # MJCF meters -> print-package millimeters.
    p = trimesh.sample.sample_surface(print_mesh, 1200, seed=0)[0]
    q = trimesh.sample.sample_surface(source_mesh, 1200, seed=1)[0]
    pc, qc = p.mean(axis=0), q.mean(axis=0)
    qtree = cKDTree(q)
    starts = []
    for rotation in cube_rotations():
        candidate = (p - pc) @ rotation.T + qc
        distance = qtree.query(candidate)[0]
        starts.append((float(np.median(distance)), rotation))
    starts.sort(key=lambda item: item[0])

    fits = []
    for _, rotation in starts[:8]:
        rotation = rotation.copy()
        translation = qc - pc @ rotation.T
        for _ in range(30):
            moved = p @ rotation.T + translation
            distance, indices = qtree.query(moved)
            keep = distance <= np.quantile(distance, 0.8)
            delta_r, delta_t = rigid_fit(moved[keep], q[indices[keep]])
            rotation = delta_r @ rotation
            translation = delta_r @ translation + delta_t
        moved = p @ rotation.T + translation
        forward = qtree.query(moved)[0]
        backward = cKDTree(moved).query(q)[0]
        fit_mm = float(np.median(forward) + np.median(backward))
        fits.append((fit_mm, rotation, translation))
    return min(fits, key=lambda item: item[0])


def pose(element: ET.Element) -> np.ndarray:
    transform = np.eye(4)
    xyz = np.fromstring(element.attrib.get("pos", "0 0 0"), sep=" ")
    wxyz = np.fromstring(element.attrib.get("quat", "1 0 0 0"), sep=" ")
    transform[:3, :3] = Rotation.from_quat(wxyz[[1, 2, 3, 0]]).as_matrix()
    transform[:3, 3] = xyz * 1000
    return transform


def visual_geoms():
    xml = ET.parse(ROBOT_XML).getroot()
    root_body = xml.find("./worldbody/body")
    if root_body is None:
        raise ValueError("MJCF has no root body")

    def visit(body: ET.Element, parent: np.ndarray, root: bool = False):
        # The root body has a 120 mm simulation spawn height, not an assembly
        # offset. Start the mechanical assembly at its local origin.
        body_pose = parent if root else parent @ pose(body)
        for geom in body.findall("./geom"):
            if geom.attrib.get("class") == "visual" and "mesh" in geom.attrib:
                yield body.attrib["name"], geom.attrib["mesh"], body_pose @ pose(geom)
        for child in body.findall("./body"):
            yield from visit(child, body_pose)

    yield from visit(root_body, np.eye(4), root=True)


def main() -> None:
    PRINT_PARTS.mkdir(parents=True, exist_ok=True)
    meshes, print_counts = print_meshes()
    if set(meshes) != set(range(1, 32)):
        raise ValueError(f"Unexpected print mesh IDs: {sorted(meshes)}")
    if set(print_counts) != set(meshes):
        raise ValueError(f"Build items do not cover all print meshes: {print_counts}")
    for number, mesh in meshes.items():
        mesh.export(PRINT_PARTS / f"part_{number:02d}.stl")

    by_name: dict[str, list[int]] = defaultdict(list)
    for number, name in PRINT_TO_MESH.items():
        if number != 5:  # Additional backplate beside the power support.
            by_name[name].append(number)
    fits = {}
    for number, name in PRINT_TO_MESH.items():
        source = trimesh.load(ASSETS / f"{name}.stl", force="mesh", process=False)
        error, rotation, translation = registration(meshes[number], source)
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = translation
        fits[number] = (error, transform)

    used: dict[str, int] = defaultdict(int)
    instances = []
    reference = []
    torso_reference = {"trunk_base", "power_support", "np_f970",
                       "left_shell", "right_shell", "banana_pcb_locker"}
    printed_battery_visuals = {
        "battery_support_print": (4, "power_support"),
        "battery_backplate": (5, "battery_backplate"),
    }
    for body, name, assembly_pose in visual_geoms():
        if body == "trunk_base" and name in printed_battery_visuals:
            # These visual geoms use the actual printed meshes. Preserve their
            # verified assembly poses instead of registering the older proxy.
            number, mesh_match = printed_battery_visuals[name]
            instances.append({
                "part_id": number, "mesh_match": mesh_match,
                "body": body, "fit_mm": None,
                "initial_fit_mm": round(fits[number][0], 3),
                "placement_basis": (
                    "Nearer the body than part 04; occupied 2 mm holes are not reused"
                    if number == 5 else
                    "Large-bore face points toward the physical rear, matching "
                    "the assembled printed part in the user's photo"
                ),
                "transform": assembly_pose.tolist(),
            })
        if name == "seeed_bearing__configuration_default" and body in {
                "ankle_left", "ankle_right"}:
            # The supplied 3MF has two copies of this Ø11 mm cap. Its Ø10 mm
            # shaft fits the bearing bore; +local Y points into each foot.
            transform = np.eye(4)
            x_axis = assembly_pose[:3, 0]
            bearing_axis = assembly_pose[:3, 2]
            inward = bearing_axis if body == "ankle_left" else -bearing_axis
            transform[:3, :3] = np.column_stack(
                (x_axis, inward, np.cross(x_axis, inward)))
            transform[:3, 3] = (assembly_pose @ [0, 0, 1.5, 1])[:3]
            instances.append({
                "part_id": 1, "mesh_match": "ankle_bearing_button",
                "body": body, "fit_mm": None,
                "transform": transform.tolist(),
            })
        if name in by_name:
            numbers = by_name[name]
            number = numbers[min(used[name], len(numbers) - 1)]
            used[name] += 1
            error, source_pose = fits[number]
            transform = assembly_pose @ source_pose
            instances.append({
                "part_id": number, "mesh_match": name, "body": body,
                "fit_mm": round(error, 3),
                "transform": transform.tolist(),
            })
        if name in torso_reference:
            reference.append({
                "mesh": name, "body": body,
                "transform": assembly_pose.tolist(),
            })

    placed = {item["part_id"] for item in instances}
    for offset, number in enumerate(sorted(set(meshes) - placed)):
        # Park unidentified parts outside the robot assembly for inspection.
        transform = np.eye(4)
        transform[:3, 3] = [200 + 80 * offset, 0, 0]
        instances.append({
            "part_id": number, "mesh_match": None, "body": "unplaced",
            "fit_mm": None, "transform": transform.tolist(),
        })

    assembly_counts = Counter(item["part_id"] for item in instances)
    if assembly_counts != print_counts:
        raise ValueError(
            f"Assembly/print quantity mismatch: {assembly_counts - print_counts}; "
            f"missing {print_counts - assembly_counts}"
        )

    manifest = {
        "source_3mf": str(PRINT_PACKAGE.relative_to(ROOT)),
        "source_xml": str(ROBOT_XML.relative_to(ROOT)),
        "units": "mm",
        "print_counts": dict(sorted(print_counts.items())),
        "note": ("Parts 04 and 05 follow their printed-mesh MJCF visual poses. "
                 "Part 05 is nearer the body; part 04's large-bore face points "
                 "rearward. Verify PCB mount and screw fit on the printed parts."),
        "instances": instances,
        "torso_reference": reference,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Extracted {len(meshes)} unique printed parts")
    print(f"Placed {len(instances) - len(set(meshes) - placed)} instances")
    print(f"Unplaced IDs: {sorted(set(meshes) - placed)}")
    for number, (error, _) in sorted(fits.items()):
        print(f"part {number:02d} -> {PRINT_TO_MESH[number]:28} fit {error:5.2f} mm")


if __name__ == "__main__":
    main()

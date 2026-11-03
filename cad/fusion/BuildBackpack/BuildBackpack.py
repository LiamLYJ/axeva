"""Build an open PCB mount on part 04's rear-facing larger bores.

The PCB mounting pattern comes from the AX650N DEMO Allegro board. The robot
mounting pattern comes from the separate four-hole group on part 04 local -Y.
The occupied 2 mm holes that join parts 04 and 05 are not reused. The pose
guard prevents exporting a mount if the printed part is flipped in Fusion.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path

import adsk.core
import adsk.fusion


REPO = Path(__file__).resolve().parents[3]
LAYOUT = REPO / "cad/fusion/backpack/layout.json"
MANIFEST = REPO / "cad/fusion/assembly_manifest.json"
OUTPUT = REPO / "cad/fusion/backpack/Rescuer_Backpack_Box.stl"
SIM_OUTPUT = REPO / "src/mjlab_rescuer/robot/rescuer/assets/backpack_box.stl"
ARCHIVE = REPO / "cad/fusion/Rescuer_Printed_Assembly.f3d"
OLD_BOX_NAME = "Backpack box - 120x140 board - M2x6"
INTERIM_MOUNT_NAME = "Open PCB mount - AX650N DEMO - M2x6"
MOUNT_NAME = "Open PCB mount - AX650N DEMO - M3x6"
BOARD_NAME = "AX650N DEMO PCB envelope - 100x136x1.6 reference"


def mm(value: float) -> float:
    """Fusion geometry uses centimeters internally."""
    return value / 10.0


def point(x: float, y: float) -> adsk.core.Point3D:
    return adsk.core.Point3D.create(mm(x), mm(y), 0)


def matrix_product(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
            for i in range(4)]


def mount_pose(part_transform: list[list[float]],
               layout: dict) -> list[list[float]]:
    x, y, z = layout["mount_origin_part04_xyz"]
    if abs(y - layout["part04_mount_face_y"]) > 1e-6:
        raise ValueError("Mount plate must start at part 04's rear bosses")
    # Local X = -part 04 X, Y = -part 04 Z, Z = -part 04 Y.
    relative = [
        [-1, 0, 0, x],
        [0, 0, -1, y],
        [0, -1, 0, z],
        [0, 0, 0, 1],
    ]
    pose = matrix_product(part_transform, relative)
    if pose[0][2] > -0.5:
        raise ValueError(
            "Part 04 large bores face the body; this PCB mount cannot attach "
            "behind it. Redesign the rear interface before exporting."
        )
    return pose


def live_part04_transform(root: adsk.fusion.Component,
                          expected: list[list[float]]) -> list[list[float]]:
    """Read the saved printed part in the root assembly context, in mm."""
    assembled = next((occ for occ in root.occurrences
                      if occ.component.name == "Printed parts - approximate assembly"),
                     None)
    if assembled is None:
        raise RuntimeError("Printed-parts assembly is missing")
    matches = [occ for occ in assembled.component.occurrences
               if occ.component.name.startswith("part_04_")]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one printed part 04, found {len(matches)}")
    proxy = matches[0].createForAssemblyContext(assembled)
    if proxy is None:
        raise RuntimeError("Could not resolve part 04 in the root assembly")
    live = [[proxy.transform2.getCell(row, col) for col in range(4)]
            for row in range(4)]
    for row in range(3):
        live[row][3] *= 10.0  # Fusion cm -> manifest mm.
    error = max(abs(live[row][col] - expected[row][col])
                for row in range(3) for col in range(4))
    if error > 1e-4:
        raise RuntimeError(
            "Fusion part 04 differs from assembly_manifest.json; run "
            "ImportRescuer on the saved cloud assembly before BuildBackpack "
            f"(largest transform difference: {error:.4g})."
        )
    return live


def fusion_matrix(pose: list[list[float]]) -> adsk.core.Matrix3D:
    matrix = adsk.core.Matrix3D.create()
    for row in range(3):
        for col in range(3):
            matrix.setCell(row, col, pose[row][col])
        matrix.setCell(row, 3, mm(pose[row][3]))
    return matrix


def rectangle(sketch: adsk.fusion.Sketch, width: float, height: float) -> None:
    sketch.sketchCurves.sketchLines.addTwoPointRectangle(
        point(-width / 2, -height / 2), point(width / 2, height / 2))


def extrude(component: adsk.fusion.Component, profile,
            depth: float, operation: int) -> adsk.fusion.ExtrudeFeature:
    result = component.features.extrudeFeatures.addSimple(
        profile, adsk.core.ValueInput.createByReal(mm(depth)), operation)
    if not result:
        raise RuntimeError("Fusion extrusion failed")
    return result


def board_rotation_sign(layout: dict) -> int:
    angle = layout["board_rotation_deg"]
    if angle not in (0, 180):
        raise ValueError(f"Unsupported PCB rotation: {angle} degrees")
    return -1 if angle == 180 else 1


def board_hole_xy(layout: dict, hole: dict) -> tuple[float, float]:
    sign = board_rotation_sign(layout)
    return tuple(sign * (hole["pcb_xy"][axis]
                         - layout["board_center_pcb_xy"][axis])
                 + layout["board_offset_xy"][axis] for axis in (0, 1))


def selected_board_holes(layout: dict) -> list[dict]:
    holes = [hole for hole in layout["board_mount_holes"] if hole["mount"]]
    if len(holes) != 4:
        raise ValueError(f"Expected four selected PCB mounting holes, got {len(holes)}")
    return holes


def offset_plane(component: adsk.fusion.Component, height: float):
    planes = component.constructionPlanes
    plane_input = planes.createInput()
    plane_input.setByOffset(component.xYConstructionPlane,
                            adsk.core.ValueInput.createByReal(mm(height)))
    return planes.add(plane_input)


def create_mount_plate(component: adsk.fusion.Component,
                       layout: dict) -> adsk.fusion.BRepBody:
    board_holes = selected_board_holes(layout)
    base_sketch = component.sketches.add(component.xYConstructionPlane)
    base_sketch.name = "Open center plate; board edges stay unobstructed"
    rectangle(base_sketch, layout["mount_plate_width"],
              layout["mount_plate_height"])
    extrude(component, base_sketch.profiles.item(0),
            layout["mount_plate_thickness"],
            adsk.fusion.FeatureOperations.NewBodyFeatureOperation)

    supports = component.sketches.add(component.xYConstructionPlane)
    supports.name = "Four posts at PCB M3-M6 mounting holes"
    for hole in board_holes:
        x, y = board_hole_xy(layout, hole)
        if (abs(x) + hole["post_radius"] > layout["mount_plate_width"] / 2
                or abs(y) + hole["post_radius"] > layout["mount_plate_height"] / 2):
            raise ValueError(f"PCB support {hole['name']} exceeds the plate outline")
        supports.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, y), mm(hole["post_radius"]))
    pad_profiles = adsk.core.ObjectCollection.create()
    for i in range(supports.profiles.count):
        pad_profiles.add(supports.profiles.item(i))
    extrude(component, pad_profiles, layout["board_support_height"],
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    pilots = component.sketches.add(
        offset_plane(component, layout["mount_plate_thickness"]))
    pilots.name = "2.8 mm blind pilot holes for M3x6 screws into PLA"
    for hole in board_holes:
        x, y = board_hole_xy(layout, hole)
        pilots.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, y), mm(hole["pilot_diameter"] / 2))
    pilot_profiles = adsk.core.ObjectCollection.create()
    for i in range(pilots.profiles.count):
        pilot_profiles.add(pilots.profiles.item(i))
    extrude(component, pilot_profiles,
            layout["board_support_height"] - layout["mount_plate_thickness"],
            adsk.fusion.FeatureOperations.CutFeatureOperation)

    holes = component.sketches.add(component.xYConstructionPlane)
    holes.name = "M3 clearance bores at the unoccupied part 04 rear bosses"
    mount_origin_z = layout["mount_origin_part04_xyz"][2]
    for part_x, part_z in layout["part04_mount_holes_xz"]:
        holes.sketchCurves.sketchCircles.addByCenterRadius(
            point(-part_x, mount_origin_z - part_z),
            mm(layout["mount_clearance_diameter"] / 2))
    hole_profiles = adsk.core.ObjectCollection.create()
    for i in range(holes.profiles.count):
        hole_profiles.add(holes.profiles.item(i))
    extrude(component, hole_profiles, layout["mount_plate_thickness"],
            adsk.fusion.FeatureOperations.CutFeatureOperation)

    if component.bRepBodies.count != 1:
        raise RuntimeError(f"Expected one printable mount, got {component.bRepBodies.count}")
    body = component.bRepBodies.item(0)
    body.name = "Open PCB mounting plate - print this body"
    return body


def create_board_reference(component: adsk.fusion.Component, layout: dict) -> None:
    offset = adsk.core.Matrix3D.create()
    sign = board_rotation_sign(layout)
    offset.setCell(0, 0, sign)
    offset.setCell(1, 1, sign)
    offset.setCell(2, 3, mm(layout["board_support_height"]))
    offset.setCell(0, 3, mm(layout["board_offset_xy"][0]))
    offset.setCell(1, 3, mm(layout["board_offset_xy"][1]))
    occurrence = component.occurrences.addNewComponent(offset)
    occurrence.component.name = BOARD_NAME
    sketch = occurrence.component.sketches.add(occurrence.component.xYConstructionPlane)
    sketch.name = "PCB outline from AX650N DEMO board; connectors not modeled"
    rectangle(sketch, layout["board_width"], layout["board_height"])
    extrude(occurrence.component, sketch.profiles.item(0),
            layout["board_thickness_reference_only"],
            adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    drill = occurrence.component.sketches.add(
        occurrence.component.xYConstructionPlane)
    drill.name = "Six 4 mm PCB mounting holes; M3-M6 used by this plate"
    for hole in layout["board_mount_holes"]:
        x = hole["pcb_xy"][0] - layout["board_center_pcb_xy"][0]
        y = hole["pcb_xy"][1] - layout["board_center_pcb_xy"][1]
        drill.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, y), mm(hole["pcb_hole_diameter"] / 2))
    drill_profiles = adsk.core.ObjectCollection.create()
    for i in range(drill.profiles.count):
        drill_profiles.add(drill.profiles.item(i))
    extrude(occurrence.component, drill_profiles,
            layout["board_thickness_reference_only"],
            adsk.fusion.FeatureOperations.CutFeatureOperation)
    occurrence.component.bRepBodies.item(0).name = "Board envelope - reference only"


def run(context) -> None:
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        doc = app.activeDocument
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not doc or not design or "Rescuer_Printed_Assembly" not in doc.name:
            raise RuntimeError("Open Rescuer_Printed_Assembly before running BuildBackpack")
        root = design.rootComponent
        if not any(occ.component.name == "Printed parts - approximate assembly"
                   for occ in root.occurrences):
            raise RuntimeError("Active document is not the printed-parts assembly")
        layout = json.loads(LAYOUT.read_text())
        manifest = json.loads(MANIFEST.read_text())
        part = next(item for item in manifest["instances"]
                    if item["part_id"] == layout["battery_part_id"])
        if part["body"] != "trunk_base":
            raise ValueError("Printed battery part must be attached to trunk_base")
        pose = mount_pose(live_part04_transform(root, part["transform"]), layout)
        for old in list(root.occurrences):
            if old.component.name in (OLD_BOX_NAME, INTERIM_MOUNT_NAME,
                                      MOUNT_NAME):
                if not old.deleteMe():
                    raise RuntimeError("Could not replace the previous backpack geometry")
        mount_occ = root.occurrences.addNewComponent(fusion_matrix(pose))
        if not mount_occ:
            raise RuntimeError("Could not create PCB mounting component")
        mount_occ.component.name = MOUNT_NAME
        body = create_mount_plate(mount_occ.component, layout)
        create_board_reference(mount_occ.component, layout)

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        manager = design.exportManager
        for output in (OUTPUT, SIM_OUTPUT):
            options = manager.createSTLExportOptions(body, str(output))
            options.sendToPrintUtility = False
            options.isBinaryFormat = True
            options.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
            if not manager.execute(options):
                raise RuntimeError(f"Could not export {output}")
        if not doc.save("Replace tray with AX650N DEMO PCB mounting plate"):
            raise RuntimeError("Could not save the Fusion cloud design")
        archive = manager.createFusionArchiveExportOptions(str(ARCHIVE))
        if not manager.execute(archive):
            raise RuntimeError(f"Could not export {ARCHIVE}")
        app.activeViewport.fit()
        ui.messageBox(
            "Open PCB mount aligned to part 04's separate large rear bores.\n"
            "Fusion cloud design and local F3D saved; print and MJCF STLs exported.\n"
            "Check printed PCB pilots and M3x6 screw grip before loading the board."
        )
    except Exception:
        if ui:
            ui.messageBox("BuildBackpack failed:\n" + traceback.format_exc())
        else:
            raise

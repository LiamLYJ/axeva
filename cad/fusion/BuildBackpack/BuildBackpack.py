"""Add an editable backpack tray to the Rescuer Fusion assembly.

The tray is positioned from the four holes measured in printed part 05. Its
local +Z points away from the robot; the front face is flush with the printed
backplate mounting ears. The assembled placement remains provisional because
part-05 orientation was estimated from the old MJCF mesh.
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
ARCHIVE = REPO / "cad/fusion/Rescuer_Printed_Assembly.f3d"
BOX_NAME = "Backpack box - 120x140 board - M2x6"
BOARD_NAME = "Board envelope - 120x140x1.6 reference"


def mm(value: float) -> float:
    """Fusion geometry uses centimeters internally."""
    return value / 10.0


def point(x: float, y: float) -> adsk.core.Point3D:
    return adsk.core.Point3D.create(mm(x), mm(y), 0)


def matrix_product(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
            for i in range(4)]


def box_pose(manifest: dict, layout: dict) -> list[list[float]]:
    part = next(item for item in manifest["instances"] if item["part_id"] == 5)
    if part["body"] != "trunk_base":
        raise ValueError("Part 05 must be attached to trunk_base")
    # Local X = -part X, Y = -part Z, Z = -part Y. This is a proper rotation,
    # and positive tray depth extends behind the battery-box backplate.
    relative = [
        [-1, 0, 0, 0],
        [0, 0, -1, layout["part05_mount_face_y"]],
        [0, -1, 0, layout["part05_box_center_z"]],
        [0, 0, 0, 1],
    ]
    return matrix_product(part["transform"], relative)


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


def create_box(component: adsk.fusion.Component, layout: dict) -> adsk.fusion.BRepBody:
    board_w = layout["board_width"]
    board_h = layout["board_height"]
    inner_w = board_w + 2 * layout["clearance_per_side"]
    inner_h = board_h + 2 * layout["clearance_per_side"]
    outer_w = inner_w + 2 * layout["wall"]
    outer_h = inner_h + 2 * layout["wall"]

    base_sketch = component.sketches.add(component.xYConstructionPlane)
    base_sketch.name = "Outer tray footprint"
    rectangle(base_sketch, outer_w, outer_h)
    extrude(component, base_sketch.profiles.item(0), layout["base"],
            adsk.fusion.FeatureOperations.NewBodyFeatureOperation)

    wall_sketch = component.sketches.add(component.xYConstructionPlane)
    wall_sketch.name = "Three millimeter walls"
    rectangle(wall_sketch, outer_w, outer_h)
    rectangle(wall_sketch, inner_w, inner_h)
    wall_profile = next((wall_sketch.profiles.item(i)
                         for i in range(wall_sketch.profiles.count)
                         if wall_sketch.profiles.item(i).profileLoops.count == 2), None)
    if wall_profile is None:
        raise RuntimeError("Could not identify the wall ring profile")
    extrude(component, wall_profile, layout["depth"],
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    supports = component.sketches.add(component.xYConstructionPlane)
    supports.name = "Four board support pads"
    for x in (-board_w / 2 + 6, board_w / 2 - 6):
        for y in (-board_h / 2 + 6, board_h / 2 - 6):
            supports.sketchCurves.sketchCircles.addByCenterRadius(
                point(x, y), mm(layout["board_support_radius"]))
    pad_profiles = adsk.core.ObjectCollection.create()
    for i in range(supports.profiles.count):
        pad_profiles.add(supports.profiles.item(i))
    extrude(component, pad_profiles, layout["board_support_height"],
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    holes = component.sketches.add(component.xYConstructionPlane)
    holes.name = "M2 clearance holes on part 05 pitch"
    for part_x in layout["part05_hole_x"]:
        for part_z in layout["part05_hole_z"]:
            holes.sketchCurves.sketchCircles.addByCenterRadius(
                point(-part_x, -part_z + layout["part05_box_center_z"]),
                mm(layout["mount_clearance_diameter"] / 2))
    hole_profiles = adsk.core.ObjectCollection.create()
    for i in range(holes.profiles.count):
        hole_profiles.add(holes.profiles.item(i))
    extrude(component, hole_profiles, layout["base"],
            adsk.fusion.FeatureOperations.CutFeatureOperation)

    if component.bRepBodies.count != 1:
        raise RuntimeError(f"Expected one printable tray body, got {component.bRepBodies.count}")
    body = component.bRepBodies.item(0)
    body.name = "Backpack box - print this body"
    return body


def create_board_reference(component: adsk.fusion.Component, layout: dict) -> None:
    offset = adsk.core.Matrix3D.create()
    offset.setCell(2, 3, mm(layout["board_support_height"]))
    occurrence = component.occurrences.addNewComponent(offset)
    occurrence.component.name = BOARD_NAME
    sketch = occurrence.component.sketches.add(occurrence.component.xYConstructionPlane)
    sketch.name = "Nominal board outline; holes and connectors unknown"
    rectangle(sketch, layout["board_width"], layout["board_height"])
    extrude(occurrence.component, sketch.profiles.item(0),
            layout["board_thickness_reference_only"],
            adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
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
        pose = box_pose(manifest, layout)
        box_occ = next((occ for occ in root.occurrences
                        if occ.component.name == BOX_NAME), None)
        updated = False
        if box_occ is None:
            box_occ = root.occurrences.addNewComponent(fusion_matrix(pose))
            if not box_occ:
                raise RuntimeError("Could not create backpack component")
            box_occ.component.name = BOX_NAME
            body = create_box(box_occ.component, layout)
            create_board_reference(box_occ.component, layout)
            updated = True
        else:
            body = box_occ.component.bRepBodies.item(0)
            if not body:
                raise RuntimeError("Existing backpack component is incomplete")
            box_occ.transform2 = fusion_matrix(pose)
            updated = True

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        manager = design.exportManager
        options = manager.createSTLExportOptions(body, str(OUTPUT))
        options.sendToPrintUtility = False
        options.isBinaryFormat = True
        options.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
        if not manager.execute(options):
            raise RuntimeError(f"Could not export {OUTPUT}")
        if updated and not doc.save("Move backpack behind battery backplate"):
            raise RuntimeError("Could not save the Fusion cloud design")
        archive = manager.createFusionArchiveExportOptions(str(ARCHIVE))
        if not manager.execute(archive):
            raise RuntimeError(f"Could not export {ARCHIVE}")
        app.activeViewport.fit()
        ui.messageBox(
            "Backpack box aligned in Rescuer_Printed_Assembly.\n"
            "Fusion cloud design and local F3D saved; box STL exported.\n"
            "Board envelope is a reference; mounting pose requires a real fit check."
        )
    except Exception:
        if ui:
            ui.messageBox("BuildBackpack failed:\n" + traceback.format_exc())
        else:
            raise

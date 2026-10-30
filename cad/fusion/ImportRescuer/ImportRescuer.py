"""Build the printed-parts reference assembly inside Autodesk Fusion.

Run ``cad/tools/prepare_assembly.py`` first. All print meshes are imported
individually; 3MF print-bed positions are never used as assembly positions.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path

import adsk.core
import adsk.fusion


REPO = Path(__file__).resolve().parents[3]
MANIFEST = REPO / "cad/fusion/assembly_manifest.json"
PRINT_PARTS = REPO / "cad/reference/print_parts/individual"
SIM_ASSETS = REPO / "src/mjlab_rescuer/robot/rescuer/assets"


def fusion_transform(values: list[list[float]]) -> adsk.core.Matrix3D:
    matrix = adsk.core.Matrix3D.create()
    for row in range(3):
        for col in range(3):
            matrix.setCell(row, col, values[row][col])
        # Fusion's internal length unit is cm; the manifest uses mm.
        matrix.setCell(row, 3, values[row][3] / 10.0)
    return matrix


def assert_transform(actual: adsk.core.Matrix3D,
                     expected: adsk.core.Matrix3D,
                     part_number: int) -> None:
    for row in range(3):
        for col in range(4):
            if abs(actual.getCell(row, col) - expected.getCell(row, col)) > 1e-6:
                raise RuntimeError(f"Fusion did not place part {part_number:02d} as requested")


def group(root: adsk.fusion.Component, name: str) -> adsk.fusion.Occurrence:
    occurrence = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    if not occurrence:
        raise RuntimeError(f"Cannot create {name} component")
    occurrence.component.name = name
    return occurrence


def named_occurrence(parent: adsk.fusion.Component, name: str):
    return next((occ for occ in parent.occurrences
                 if occ.component.name == name), None)


def add_mesh(parent: adsk.fusion.Component, name: str, path: Path,
             transform: list[list[float]], units: int) -> adsk.fusion.Occurrence:
    if not path.is_file():
        raise FileNotFoundError(path)
    occurrence = parent.occurrences.addNewComponent(fusion_transform(transform))
    if not occurrence:
        raise RuntimeError(f"Cannot create {name} occurrence")
    component = occurrence.component
    component.name = name
    bodies = component.meshBodies.add(str(path), units)
    if not bodies or bodies.count == 0:
        raise RuntimeError(f"Cannot import {path}")
    bodies.item(0).name = name
    return occurrence


def run(context) -> None:
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        data = json.loads(MANIFEST.read_text())
        doc = app.activeDocument
        design = adsk.fusion.Design.cast(app.activeProduct)
        root = design.rootComponent if design else None
        complete = root and {occ.component.name for occ in root.occurrences} >= {
            "Printed parts - approximate assembly",
            "Printed parts - identify manually",
            "Original MJCF torso reference - hidden",
        }
        updated = False
        if not complete:
            doc = app.documents.add(adsk.core.DocumentTypes.FusionDesignDocumentType)
            if not doc:
                raise RuntimeError("Cannot create a Fusion design")
            doc.name = "Rescuer_Printed_Assembly"
            design = adsk.fusion.Design.cast(app.activeProduct)
            root = design.rootComponent

            assembled = group(root, "Printed parts - approximate assembly")
            unplaced = group(root, "Printed parts - identify manually")
            for item in data["instances"]:
                number = item["part_id"]
                mesh_name = item["mesh_match"] or "unknown"
                name = f"part_{number:02d}_{mesh_name}_{item['body']}"
                target = unplaced if item["body"] == "unplaced" else assembled
                add_mesh(target.component, name,
                         PRINT_PARTS / f"part_{number:02d}.stl",
                         item["transform"], adsk.fusion.MeshUnits.MillimeterMeshUnit)

            reference = group(root, "Original MJCF torso reference - hidden")
            for item in data["torso_reference"]:
                name = f"MJCF_{item['mesh']}"
                add_mesh(reference.component, name,
                         SIM_ASSETS / f"{item['mesh']}.stl",
                         item["transform"], adsk.fusion.MeshUnits.MeterMeshUnit)
            reference.isLightBulbOn = False
            updated = True
        else:
            assembled = named_occurrence(root, "Printed parts - approximate assembly")
            unplaced = named_occurrence(root, "Printed parts - identify manually")
            for old_name in ("part_01_unknown_unplaced",
                             "part_05_unknown_unplaced"):
                old_part = named_occurrence(unplaced.component, old_name)
                if old_part:
                    old_part.deleteMe()
                    updated = True
            for item in data["instances"]:
                number = item["part_id"]
                mesh_name = item["mesh_match"] or "unknown"
                name = f"part_{number:02d}_{mesh_name}_{item['body']}"
                target = unplaced if item["body"] == "unplaced" else assembled
                existing = named_occurrence(target.component, name)
                if existing is None:
                    add_mesh(target.component, name,
                             PRINT_PARTS / f"part_{number:02d}.stl",
                             item["transform"],
                             adsk.fusion.MeshUnits.MillimeterMeshUnit)
                    updated = True
                elif number in (4, 5):
                    # Root-context transform overrides can read back correctly
                    # yet disappear when the cloud design is reopened. Replace
                    # these mesh-only occurrences so their local transforms
                    # carry the intended pose in the saved assembly.
                    target_pose = fusion_transform(item["transform"])
                    proxy = existing.createForAssemblyContext(assembled)
                    if proxy is None:
                        raise RuntimeError(f"Could not resolve part {number:02d} in root assembly")
                    try:
                        assert_transform(existing.transform2, target_pose, number)
                        assert_transform(proxy.transform2, target_pose, number)
                    except RuntimeError:
                        if (existing.component.meshBodies.count != 1
                                or existing.component.bRepBodies.count != 0
                                or existing.component.occurrences.count != 0):
                            raise RuntimeError(
                                f"Part {number:02d} contains edits; refusing to replace it")
                        replacement = add_mesh(
                            target.component, name + "_replacement",
                            PRINT_PARTS / f"part_{number:02d}.stl",
                            item["transform"],
                            adsk.fusion.MeshUnits.MillimeterMeshUnit,
                        )
                        assert_transform(replacement.transform2, target_pose, number)
                        new_proxy = replacement.createForAssemblyContext(assembled)
                        if new_proxy is None:
                            raise RuntimeError(f"Could not resolve replacement part {number:02d}")
                        assert_transform(new_proxy.transform2, target_pose, number)
                        if not existing.deleteMe():
                            raise RuntimeError(f"Could not remove old part {number:02d}")
                        replacement.component.name = name
                        replacement.component.meshBodies.item(0).name = name
                        updated = True

        projects = app.data.dataProjects
        matches = [projects.item(i) for i in range(projects.count)
                   if projects.item(i).name == "Rescuer_Backpack"]
        if len(matches) != 1:
            raise RuntimeError("Expected one Fusion project named Rescuer_Backpack")
        if not doc.isSaved and not doc.saveAs(
                "Rescuer_Printed_Assembly", matches[0].rootFolder,
                "Assembly reference from the user's printed parts", ""):
            raise RuntimeError("Could not save Fusion assembly to Rescuer_Backpack")
        if doc.isSaved and updated and complete and not doc.save(
                "Align printed parts 04 and 05 with their physical assembly"):
            raise RuntimeError("Could not save updated Fusion assembly")
        archive = REPO / "cad/fusion/Rescuer_Printed_Assembly.f3d"
        options = design.exportManager.createFusionArchiveExportOptions(str(archive))
        if not design.exportManager.execute(options):
            raise RuntimeError(f"Could not export {archive}")
        app.activeViewport.fit()
        ui.messageBox(
            f"Imported {len(data['instances'])} print-mesh occurrences and "
            f"{len(data['torso_reference'])} hidden MJCF torso references.\n"
            "Saved to Rescuer_Backpack and exported cad/fusion/"
            "Rescuer_Printed_Assembly.f3d. Placements are visual estimates."
        )
    except Exception:
        if ui:
            ui.messageBox("Rescuer import failed:\n" + traceback.format_exc())
        else:
            raise

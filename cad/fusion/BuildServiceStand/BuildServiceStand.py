"""Print-only service stand; never changes the MJCF or simulation assets."""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import adsk.core
import adsk.fusion

REPO = Path(__file__).resolve().parents[3]
OUTPUT_DIR = REPO / "cad/fusion/service_stand"
INSPECTION_DIR = REPO / "tmp/service_stand"
NAME_PREFIX = "Axeva Battery Service Stand - "
FLOOR_CLEARANCE = 50.0  # Previous 20 mm clearance + requested 30 mm lift.
NAME = f"{NAME_PREFIX}feet +{FLOOR_CLEARANCE:g} mm - print only"


def xyz(p) -> list[float]:
    return [10 * p.x, 10 * p.y, 10 * p.z]


def bounds(box) -> list[list[float]]:
    return [xyz(box.minPoint), xyz(box.maxPoint)]


def inspect_assembly(app, design) -> dict:
    doc = app.activeDocument
    result = {"document": doc.name, "is_saved": doc.isSaved,
              "units": "mm", "occurrences": []}
    for occ in design.rootComponent.allOccurrences:
        matrix = [[occ.transform2.getCell(i, j) * (10 if j == 3 and i < 3 else 1)
                   for j in range(4)] for i in range(4)]
        record = {"path": occ.fullPathName, "name": occ.component.name,
                  "visible": occ.isVisible, "transform": matrix,
                  "bounds": bounds(occ.boundingBox), "meshes": [], "solids": []}
        for body in occ.component.meshBodies:
            nodes = body.displayMesh.nodeCoordinatesAsDouble
            points = []
            for i in range(0, len(nodes), 3):
                p = [nodes[i + k] * 10 for k in range(3)]
                points.append([sum(matrix[r][k] * p[k] for k in range(3))
                               + matrix[r][3] for r in range(3)])
            body_record = {"name": body.name, "node_count": len(points),
                           "world_bounds": [[min(p[k] for p in points) for k in range(3)],
                                            [max(p[k] for p in points) for k in range(3)]]}
            # Keep contact/sole data for independent geometric validation.
            if any(key in occ.component.name for key in
                   ("part_04", "part_05", "sole_", "np_f970")):
                body_record["world_vertices"] = points
            record["meshes"].append(body_record)
        for body in occ.bRepBodies:
            record["solids"].append({"name": body.name,
                                     "world_bounds": bounds(body.boundingBox)})
        result["occurrences"].append(record)
    return result


def add_box(component, name, lo, hi, origin, cut=False):
    """Add one named, dimensioned feature; input bounds use assembly mm."""
    lo = [(lo[i] - origin[i]) / 10 for i in range(3)]
    hi = [(hi[i] - origin[i]) / 10 for i in range(3)]
    planes = component.constructionPlanes
    inp = planes.createInput()
    inp.setByOffset(component.xYConstructionPlane,
                    adsk.core.ValueInput.createByReal(lo[2]))
    plane = planes.add(inp)
    plane.name = name + " start"
    sketch = component.sketches.add(plane)
    sketch.name = name + " footprint"
    sketch.sketchCurves.sketchLines.addTwoPointRectangle(
        adsk.core.Point3D.create(lo[0], lo[1], 0),
        adsk.core.Point3D.create(hi[0], hi[1], 0))
    operation = (adsk.fusion.FeatureOperations.CutFeatureOperation if cut else
                 adsk.fusion.FeatureOperations.JoinFeatureOperation if
                 component.bRepBodies.count else
                 adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    extrudes = component.features.extrudeFeatures
    feature_input = extrudes.createInput(sketch.profiles.item(0), operation)
    extent = adsk.fusion.DistanceExtentDefinition.create(
        adsk.core.ValueInput.createByReal(hi[2] - lo[2]))
    feature_input.setOneSideExtent(
        extent, adsk.fusion.ExtentDirections.PositiveExtentDirection)
    if cut:
        feature_input.participantBodies = list(component.bRepBodies)
    result = extrudes.add(feature_input)
    result.name = name
    sketch.isVisible = False
    plane.isLightBulbOn = False
    return result


def add_gusset(component, origin):
    """A central 10 mm web carries the arm load into the rear column."""
    vertices = [(-94, origin[2] + 6), (-94, -60), (-40, -60)]
    sketch = component.sketches.add(component.xZConstructionPlane)
    sketch.name = "Central triangular brace - side profile"
    points = [sketch.modelToSketchSpace(adsk.core.Point3D.create(
        (x - origin[0]) / 10, 0, (z - origin[2]) / 10)) for x, z in vertices]
    for i in range(3):
        sketch.sketchCurves.sketchLines.addByTwoPoints(points[i], points[(i + 1) % 3])
    extrudes = component.features.extrudeFeatures
    inp = extrudes.createInput(sketch.profiles.item(0),
                               adsk.fusion.FeatureOperations.JoinFeatureOperation)
    inp.setSymmetricExtent(adsk.core.ValueInput.createByReal(1.0), True)
    feature = extrudes.add(inp)
    feature.name = "Central triangular brace - 10 mm thick"
    sketch.isVisible = False
    return {"xz_vertices": vertices, "y_range": [-5, 5]}


def create_stand(root, measurements):
    soles = [b for o in measurements["occurrences"] for b in o["meshes"]
             if "sole_left" in o["name"] or "sole_right" in o["name"]]
    battery = [b for o in measurements["occurrences"] for b in o["meshes"]
               if o["name"] == "MJCF_np_f970"]
    if len(soles) != 2 or len(battery) != 1:
        raise ValueError("Expected both printed soles and one battery reference")
    # Guard the reference pose: this cradle is fitted to the present assembly.
    expected_battery_min = [-46.832936, -19.308150, -39.379731]
    if max(abs(a - b) for a, b in zip(
            battery[0]["world_bounds"][0], expected_battery_min)) > 0.1:
        raise ValueError("Battery reference moved; remeasure before rebuilding")
    sole_min_z = min(b["world_bounds"][0][2] for b in soles)
    if abs(sole_min_z + 105.211073) > 0.1:
        raise ValueError("Leg pose changed; recheck the stand clearance")
    floor = sole_min_z - FLOOR_CLEARANCE
    origin = [-42.5, 0.0, floor]
    transform = adsk.core.Matrix3D.create()
    transform.translation = adsk.core.Vector3D.create(*(v / 10 for v in origin))
    occurrence = root.occurrences.addNewComponent(transform)
    component = occurrence.component
    component.name = NAME + " (building)"
    # Rear base and side runners leave the sole projection open to the table.
    # The arm replaces a central column so the space between the legs stays open.
    boxes = [
        ("Rear base - 6 mm", [-125, -86, floor], [-65, 86, floor + 6]),
        ("Left floor runner", [-65, 72, floor], [40, 86, floor + 6]),
        ("Right floor runner", [-65, -86, floor], [40, -72, floor + 6]),
        ("Front base tie - closed frame", [32, -72, floor], [40, 72, floor + 6]),
        ("Rear column - 16 x 32 mm", [-110, -16, floor + 6], [-94, 16, -50]),
        ("Cantilever arm - 11.5 mm", [-105, -14, -60], [-11, 14, -48.5]),
        ("Battery bearing pad", [-41, -14, -48.5], [-30, 14, -39.32]),
        ("Front pitch stop", [-14, -14, -48.5], [-11, 14, -25.5]),
        ("Rear pitch stop - plate clearance", [-51, -14, -48.5], [-47.8, 14, -25.5]),
    ]
    for name, lo, hi in boxes:
        add_box(component, name, lo, hi, origin)
    gusset = add_gusset(component, origin)
    # An accessible cross-hole accepts a small tie-down cord/strap. It does not
    # create a clamp preload on the battery. Final routing is chosen on hardware.
    cuts = [
        ("Tie-down hole - 6 x 3 mm", [-39, -15, -46.5], [-33, 15, -43.5]),
    ]
    for name, lo, hi in cuts:
        add_box(component, name, lo, hi, origin, cut=True)
    if component.bRepBodies.count != 1 or not component.bRepBodies.item(0).isSolid:
        raise RuntimeError("Stand must be a single connected solid")
    body = component.bRepBodies.item(0)
    body.name = "Axeva Battery Service Stand - print this single body"
    info = {"units": "mm", "assembly_origin": origin,
            "floor_z": floor, "nominal_sole_clearance_mm": FLOOR_CLEARANCE,
            "sole_clearances": [b["world_bounds"][0][2] - floor for b in soles],
            "bearing_surface_z": -39.32,
            "bearing_height_from_floor": -39.32 - floor,
            "cradle_floor_z": -48.5, "base_thickness": 6,
            "outer_size": [165, 172, -25.5 - floor],
            "body_count": component.bRepBodies.count,
            "solid_volume_mm3": body.volume * 1000,
            "boxes": [{"name": n, "min": lo, "max": hi} for n, lo, hi in boxes],
            "gusset": gusset,
            "cuts": [{"name": n, "min": lo, "max": hi} for n, lo, hi in cuts],
            "scope": "CAD and print only; not part of the training robot",
            "fit_status": "Nominal CAD fit only; physical trial fit required"}
    return occurrence, body, info


def export_stand(design, occurrence, body):
    manager = design.exportManager
    options = manager.createSTLExportOptions(
        body, str(OUTPUT_DIR / "Axeva_Battery_Service_Stand.stl"))
    options.sendToPrintUtility = False
    options.isBinaryFormat = True
    options.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
    if not manager.execute(options):
        raise RuntimeError("Stand STL export failed")
    for filename, geometry in (
        ("Axeva_Battery_Service_Stand.f3d", occurrence.component),
        ("Axeva_Assembly_With_Service_Stand.f3d", design.rootComponent),
    ):
        options = manager.createFusionArchiveExportOptions(
            str(OUTPUT_DIR / filename), geometry)
        if not manager.execute(options):
            raise RuntimeError("Archive export failed: " + filename)


def run(context) -> None:
    ui = None
    occurrence = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design or "Axeva_Printed_Assembly" not in app.activeDocument.name:
            raise RuntimeError("Open the intended Axeva_Printed_Assembly first")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        INSPECTION_DIR.mkdir(parents=True, exist_ok=True)
        data = inspect_assembly(app, design)
        original_paths = {o["path"]: o["transform"] for o in data["occurrences"]
                          if NAME_PREFIX not in o["path"]}
        (INSPECTION_DIR / "inspection.json").write_text(json.dumps(data, indent=2))
        root = design.rootComponent
        occurrence, body, info = create_stand(root, data)
        for old in list(root.occurrences):
            if old != occurrence and old.component.name.startswith(NAME_PREFIX):
                old.deleteMe()
        occurrence.component.name = NAME
        current = inspect_assembly(app, design)
        for item in current["occurrences"]:
            if item["path"] in original_paths and item["transform"] != original_paths[item["path"]]:
                raise RuntimeError("An existing robot occurrence moved unexpectedly")
        camera = app.activeViewport.camera
        camera.cameraType = adsk.core.CameraTypes.OrthographicCameraType
        camera.eye = adsk.core.Point3D.create(-35, -55, 25)
        camera.target = adsk.core.Point3D.create(-4, 0, 0)
        camera.upVector = adsk.core.Vector3D.create(0, 0, 1)
        camera.isSmoothTransition = False
        camera.isFitView = True
        app.activeViewport.camera = camera
        app.activeViewport.visualStyle = adsk.core.VisualStyles.ShadedWithVisibleEdgesOnlyVisualStyle
        export_stand(design, occurrence, body)
        (OUTPUT_DIR / "dimensions.json").write_text(json.dumps(info, indent=2))
        # Save into the existing Fusion document as well as explicit local archives.
        if not app.activeDocument.save("Raise battery service stand by 30 mm; retain cradle fit and extend central brace"):
            raise RuntimeError("Stand exports exist, but Fusion document save failed")
        archive = design.exportManager.createFusionArchiveExportOptions(
            str(REPO / "cad/fusion/Axeva_Printed_Assembly.f3d"))
        if not design.exportManager.execute(archive):
            raise RuntimeError("Main assembly archive export failed")
        app.activeViewport.fit()
        app.activeViewport.saveAsImageFile(
            str(OUTPUT_DIR / "assembly_preview.png"), 1600, 1200)
        ui.messageBox("Battery service stand raised 30 mm, saved and exported.\n"
                      "10 mm central triangular brace and closed floor frame.\n"
                      f"Current-pose sole clearance: {min(info['sole_clearances']):.1f} / "
                      f"{max(info['sole_clearances']):.1f} mm.\n"
                      "One STL: Axeva_Battery_Service_Stand.stl\n"
                      "Print base-down with supports beneath the cantilever.\n"
                      "Robot transforms and simulation files were not changed.")
    except Exception:
        if ui:
            ui.messageBox("BuildServiceStand failed:\n" + traceback.format_exc())
        else:
            raise

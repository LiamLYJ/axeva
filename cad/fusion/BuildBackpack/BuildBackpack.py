"""Build an open AX650N and ArduinoUnoQ mount behind part 04.

The PCB mounting pattern comes from the AX650N DEMO Allegro board. The robot
mounting pattern comes from the separate four-hole group on part 04 local -Y.
The occupied 2 mm holes that join parts 04 and 05 are not reused. The UnoQ
hole pattern comes from its V1.1 plated-drill file. The pose guard prevents
exporting a mount if the printed part is flipped in Fusion.
"""

from __future__ import annotations

import json
import math
import struct
import traceback
from pathlib import Path

import adsk.core
import adsk.fusion


REPO = Path(__file__).resolve().parents[3]
LAYOUT = REPO / "cad/fusion/backpack/layout.json"
MANIFEST = REPO / "cad/fusion/assembly_manifest.json"
OUTPUT = REPO / "cad/fusion/backpack/Axeva_Backpack_Box.stl"
SIM_OUTPUT = REPO / "src/mjlab_axeva/robot/axeva/assets/backpack_box.stl"
UPPER_OUTPUT = REPO / "cad/fusion/backpack/Axeva_Upper_Bracket.stl"
SIM_UPPER_OUTPUT = REPO / "src/mjlab_axeva/robot/axeva/assets/backpack_upper_bracket.stl"
ARCHIVE = REPO / "cad/fusion/Axeva_Printed_Assembly.f3d"
VALIDATION = REPO / "cad/fusion/backpack/validation.json"
OLD_BOX_NAME = "Backpack box - 120x140 board - M2x6"
INTERIM_MOUNT_NAME = "Open PCB mount - AX650N DEMO - M2x6"
MOUNT_NAME = "Open PCB mount - AX650N DEMO - M3x6"
DUAL_MOUNT_NAME = "Open PCB mount - AX650N + ArduinoUnoQ - M3x6"
BOARD_NAME = "AX650N DEMO PCB envelope - 100x136x1.6 reference"
UNO_NAME = "ArduinoUnoQ V1.1 PCB and mounting holes - reference"
USB_REFERENCE_NAME = "USB accessories - 60x20 envelopes (not printed)"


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
            "ImportAxeva on the saved cloud assembly before BuildBackpack "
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


def rectangle(sketch: adsk.fusion.Sketch, width: float, height: float,
              center_y: float = 0.0) -> None:
    sketch.sketchCurves.sketchLines.addTwoPointRectangle(
        point(-width / 2, center_y - height / 2),
        point(width / 2, center_y + height / 2))


def rect_bounds(sketch: adsk.fusion.Sketch, x_bounds: list[float],
                y_bounds: list[float]) -> None:
    sketch.sketchCurves.sketchLines.addTwoPointRectangle(
        point(x_bounds[0], y_bounds[0]), point(x_bounds[1], y_bounds[1]))


def extrude(component: adsk.fusion.Component, profile,
            depth: float, operation: int) -> adsk.fusion.ExtrudeFeature:
    features = component.features.extrudeFeatures
    if operation == adsk.fusion.FeatureOperations.CutFeatureOperation:
        feature_input = features.createInput(profile, operation)
        extent = adsk.fusion.DistanceExtentDefinition.create(
            adsk.core.ValueInput.createByReal(mm(depth)))
        feature_input.setOneSideExtent(
            extent, adsk.fusion.ExtentDirections.PositiveExtentDirection)
        # Fusion otherwise cuts intersecting bodies in adjacent components too.
        feature_input.participantBodies = list(component.bRepBodies)
        result = features.add(feature_input)
    else:
        result = features.addSimple(
            profile, adsk.core.ValueInput.createByReal(mm(depth)), operation)
    if not result:
        raise RuntimeError("Fusion extrusion failed")
    return result


def all_profiles(sketch: adsk.fusion.Sketch) -> adsk.core.ObjectCollection:
    profiles = adsk.core.ObjectCollection.create()
    for i in range(sketch.profiles.count):
        profiles.add(sketch.profiles.item(i))
    return profiles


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


def board_point_xy(layout: dict, pcb_xy: list[float]) -> tuple[float, float]:
    return board_hole_xy(layout, {"pcb_xy": pcb_xy})


def selected_board_holes(layout: dict) -> list[dict]:
    holes = [hole for hole in layout["board_mount_holes"] if hole["mount"]]
    if {hole["name"] for hole in holes} != {"M3", "M4"}:
        raise ValueError("Only AX650N M3 and M4 use printed tall posts")
    return holes


def uno_hole_xy(layout: dict, hole: list[float]) -> tuple[float, float]:
    if layout["uno_rotation_deg"] != 180:
        raise ValueError("Only the checked 180-degree UnoQ placement is supported")
    center = layout["uno_board_center_step_xy"]
    offset = layout["uno_board_offset_xy"]
    # Reverse the UnoQ board face: the two holes on one side exchange places,
    # while the lone hole moves from below the board center to above it.
    return (center[0] + offset[0] - hole[0],
            2 * layout["uno_pair_mid_y"] - center[1] + offset[1] + hole[1])


def lower_plate_x_ranges(layout: dict) -> list[tuple[float, float]]:
    """The two edge strips move rearward; the middle stays on the battery plane."""
    half = layout["mount_plate_width"] / 2
    width = layout["lower_plate_side_width"]
    return [(-half, -half + width), (half - width, half)]


def check_layout(layout: dict) -> None:
    """Reject unsupported print bounds and overlapping mounting features."""
    plate_bottom = layout["mount_plate_center_y"] - layout["mount_plate_height"] / 2
    plate_top = layout["mount_plate_center_y"] + layout["mount_plate_height"] / 2
    step_y = plate_bottom + layout["lower_plate_height"]
    if not 0 < layout["lower_plate_height"] < layout["mount_plate_height"]:
        raise ValueError("Lower step height must lie inside the plate outline")
    if not 0 < layout["lower_plate_rear_offset"] < (
            layout["board_support_height"] - layout["mount_plate_thickness"]):
        raise ValueError("Lower plate must stay in front of the AX650N PCB")
    if not 8 <= layout["lower_plate_side_width"] < layout["mount_plate_width"] / 2:
        raise ValueError("Rear-offset edge strips must leave a central fixed plate")
    if layout["lower_plate_web_height"] < layout["mount_plate_thickness"]:
        raise ValueError("Step webs must be at least as thick as the plate")
    if layout["step_screw_access_radius"] - layout["mount_clearance_diameter"] / 2 < 3:
        raise ValueError("Battery screw access must leave a 3 mm radial margin")
    for index, (x0, x1) in enumerate(lower_plate_x_ranges(layout)):
        if not -layout["mount_plate_width"] / 2 <= x0 < x1 <= layout["mount_plate_width"] / 2:
            raise ValueError("Step web is outside the plate width")
        if x1 - x0 < 8:
            raise ValueError("Step webs need at least 8 mm of lateral width")
        if index and x0 <= lower_plate_x_ranges(layout)[index - 1][1]:
            raise ValueError("Step web ranges must be separate and ordered")
        for part_x, part_z in layout["part04_mount_holes_xz"]:
            hx, hy = -part_x, layout["mount_origin_part04_xyz"][2] - part_z
            dx = max(x0 - hx, 0, hx - x1)
            dy = max(step_y - hy, 0, hy - step_y - layout["lower_plate_web_height"])
            if dx * dx + dy * dy < layout["step_screw_access_radius"] ** 2:
                raise ValueError("Step web obstructs a battery screw access area")
    if layout["mount_plate_height"] > layout["max_print_height_mm"]:
        raise ValueError("Mount plate exceeds the 100 mm print-height limit")
    if layout["board_support_pilot_depth"] >= layout["board_support_height"]:
        raise ValueError("AX650N pilot must be blind")
    uno_seat_z = layout["uno_board_plane_z"] - layout["uno_board_thickness"]
    if not 0 < layout["uno_capacitor_relief_depth"] < (
            uno_seat_z - layout["mount_plate_thickness"]):
        raise ValueError("UnoQ capacitor relief must leave the support root intact")
    if not (layout["mount_plate_thickness"] + layout["uno_pilot_depth"]
            < uno_seat_z < layout["board_support_height"]):
        raise ValueError("UnoQ support does not fit between the plate and AX650N")
    # The large UnoQ STEP contains local component coordinates, so its raw
    # Z maximum is not a reliable assembled clearance. Check the two PCB
    # planes here; physical PCBA clearance is a separate trial-fit check.
    if layout["board_support_height"] <= layout["uno_board_plane_z"]:
        raise ValueError("AX650N board must stay behind the UnoQ PCB plane")
    posts = [(hole["name"], *board_hole_xy(layout, hole), hole["post_radius"])
             for hole in selected_board_holes(layout)]
    posts += [(f"UnoQ-{index + 1}", *uno_hole_xy(layout, hole),
               layout["uno_post_radius"])
              for index, hole in enumerate(layout["uno_mount_holes_step_xy"])]
    if len(layout["uno_mount_holes_step_xy"]) != 3:
        raise ValueError("Expected the three UnoQ V1.1 mounting holes")
    accessories = layout["usb_accessory_envelopes"]
    if {(item["name"], item["footprint"]) for item in accessories} != {
            ("USB-A", "J16"), ("USB-C", "J17")}:
        raise ValueError("Expected AX650N USB-A J16 and USB-C J17 references")
    for item in accessories:
        x, y = board_point_xy(layout, item["pcb_xy"])
        board_edge_y = board_point_xy(layout, [50.0, 0.0])[1]
        inboard_distance = -board_rotation_sign(layout) * (y - board_edge_y)
        if (item["length"] <= 0 or item["width"] <= 0
                or item["thickness_reference"] <= 0
                or abs(x) + item["width"] / 2 > layout["board_width"] / 2
                or not 0 <= inboard_distance <= 20):
            raise ValueError(f"{item['name']} envelope is not at the PCB USB edge")
    for name, x, y, radius in posts:
        if y - radius < step_y + layout["lower_plate_web_height"]:
            raise ValueError(f"{name} overlaps the lower plate step")
        if abs(x) + radius > layout["mount_plate_width"] / 2 or not (
                plate_bottom + radius <= y <= plate_top - radius):
            raise ValueError(f"{name} support exceeds the plate outline")
    for i, (name, x, y, radius) in enumerate(posts):
        for other, ox, oy, other_radius in posts[i + 1:]:
            if (x - ox)**2 + (y - oy)**2 < (radius + other_radius)**2:
                raise ValueError(f"{name} and {other} supports overlap")
    origin_z = layout["mount_origin_part04_xyz"][2]
    for part_x, part_z in layout["part04_mount_holes_xz"]:
        hx, hy = -part_x, origin_z - part_z
        for name, x, y, radius in posts:
            if ((x - hx)**2 + (y - hy)**2 <
                    (radius + layout["mount_clearance_diameter"] / 2)**2):
                raise ValueError(f"{name} support overlaps a part 04 screw hole")

    through_holes = [hole for hole in layout["board_mount_holes"]
                     if hole.get("plate_through", False)]
    if {hole["name"] for hole in through_holes} != {"M1", "M2"}:
        raise ValueError("Metal standoffs require projected M1 and M2 holes")
    for hole in through_holes:
        x, y = board_hole_xy(layout, hole)
        radius = hole["pcb_hole_diameter"] / 2
        if not any(x0 + radius + 2 <= x <= x1 - radius - 2
                   for x0, x1 in lower_plate_x_ranges(layout)):
            raise ValueError(f"{hole['name']} must lie inside a rear-offset side strip")
        if y + radius + 2 > step_y:
            raise ValueError(f"{hole['name']} needs 2 mm wall below the step")
        if (abs(x) + radius + 2 > layout["mount_plate_width"] / 2
                or not plate_bottom + radius + 2 <= y <= plate_top - radius - 2):
            raise ValueError(f"{hole['name']} through-hole lacks a 2 mm edge wall")
        for name, px, py, pr in posts:
            if (x - px)**2 + (y - py)**2 < (radius + pr)**2:
                raise ValueError(f"{hole['name']} through-hole overlaps {name}")
        for part_x, part_z in layout["part04_mount_holes_xz"]:
            hx, hy = -part_x, origin_z - part_z
            if (x - hx)**2 + (y - hy)**2 < (
                    radius + layout["mount_clearance_diameter"] / 2)**2:
                raise ValueError(f"{hole['name']} overlaps a part 04 screw hole")


def offset_plane(component: adsk.fusion.Component, height: float):
    planes = component.constructionPlanes
    plane_input = planes.createInput()
    plane_input.setByOffset(component.xYConstructionPlane,
                            adsk.core.ValueInput.createByReal(mm(height)))
    return planes.add(plane_input)


def create_mount_plate(component: adsk.fusion.Component,
                       layout: dict) -> adsk.fusion.BRepBody:
    board_holes = selected_board_holes(layout)
    half_width = layout["mount_plate_width"] / 2
    plate_bottom = layout["mount_plate_center_y"] - layout["mount_plate_height"] / 2
    plate_top = layout["mount_plate_center_y"] + layout["mount_plate_height"] / 2
    step_y = plate_bottom + layout["lower_plate_height"]
    rear_offset = layout["lower_plate_rear_offset"]
    thickness = layout["mount_plate_thickness"]
    base_sketch = component.sketches.add(component.xYConstructionPlane)
    base_sketch.name = f"Upper mounting plate above the {layout['lower_plate_height']:g} mm leg-clearance step"
    rect_bounds(base_sketch, [-half_width, half_width], [step_y, plate_top])
    extrude(component, base_sketch.profiles.item(0), thickness,
            adsk.fusion.FeatureOperations.NewBodyFeatureOperation)

    # Restore the central lower portion to the original battery mounting plane.
    # It also preserves the original screw seats without a rearward central wall.
    inner_x = half_width - layout["lower_plate_side_width"]
    middle = component.sketches.add(component.xYConstructionPlane)
    middle.name = "Central 52 mm stays on the original mounting plane"
    rect_bounds(middle, [-inner_x, inner_x], [plate_bottom, step_y])
    extrude(component, middle.profiles.item(0), thickness,
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    webs = component.sketches.add(component.xYConstructionPlane)
    webs.name = "Two continuous 25 mm side steps; center stays clear"
    for x_bounds in lower_plate_x_ranges(layout):
        rect_bounds(webs, x_bounds, [step_y, step_y + layout["lower_plate_web_height"]])
    extrude(component, all_profiles(webs), rear_offset + thickness,
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    lower = component.sketches.add(offset_plane(component, rear_offset))
    lower.name = f"Left and right 25 x {layout['lower_plate_height']:g} mm strips shifted 16 mm rearward"
    for x_bounds in lower_plate_x_ranges(layout):
        rect_bounds(lower, x_bounds, [plate_bottom, step_y])
    extrude(component, all_profiles(lower), thickness,
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    supports = component.sketches.add(component.xYConstructionPlane)
    supports.name = "Two reinforced AX650N M3-M4 posts"
    plate_bottom = layout["mount_plate_center_y"] - layout["mount_plate_height"] / 2
    plate_top = layout["mount_plate_center_y"] + layout["mount_plate_height"] / 2
    for hole in board_holes:
        x, y = board_hole_xy(layout, hole)
        if (abs(x) + hole["post_radius"] > layout["mount_plate_width"] / 2
                or y - hole["post_radius"] < plate_bottom
                or y + hole["post_radius"] > plate_top):
            raise ValueError(f"PCB support {hole['name']} exceeds the plate outline")
        supports.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, y), mm(hole["post_radius"]))
    pad_profiles = adsk.core.ObjectCollection.create()
    for i in range(supports.profiles.count):
        pad_profiles.add(supports.profiles.item(i))
    extrude(component, pad_profiles, layout["board_support_height"],
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    uno_seat_z = layout["uno_board_plane_z"] - layout["uno_board_thickness"]
    uno_posts = component.sketches.add(
        offset_plane(component, layout["mount_plate_thickness"]))
    uno_posts.name = "Three UnoQ V1.1 PCB supports"
    for hole in layout["uno_mount_holes_step_xy"]:
        x, y = uno_hole_xy(layout, hole)
        uno_posts.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, y), mm(layout["uno_post_radius"]))
    uno_profiles = adsk.core.ObjectCollection.create()
    for i in range(uno_posts.profiles.count):
        uno_profiles.add(uno_posts.profiles.item(i))
    extrude(component, uno_profiles,
            uno_seat_z - layout["mount_plate_thickness"],
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    pilots = component.sketches.add(
        offset_plane(component, layout["board_support_height"]
                     - layout["board_support_pilot_depth"]))
    pilots.name = "5 mm blind pilots at AX650N support tips"
    for hole in board_holes:
        x, y = board_hole_xy(layout, hole)
        pilots.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, y), mm(hole["pilot_diameter"] / 2))
    pilot_profiles = adsk.core.ObjectCollection.create()
    for i in range(pilots.profiles.count):
        pilot_profiles.add(pilots.profiles.item(i))
    extrude(component, pilot_profiles,
            layout["board_support_pilot_depth"],
            adsk.fusion.FeatureOperations.CutFeatureOperation)

    uno_pilots = component.sketches.add(
        offset_plane(component, uno_seat_z - layout["uno_pilot_depth"]))
    uno_pilots.name = "5 mm blind pilots at UnoQ support tips"
    for hole in layout["uno_mount_holes_step_xy"]:
        x, y = uno_hole_xy(layout, hole)
        uno_pilots.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, y), mm(layout["uno_pilot_diameter"] / 2))
    uno_pilot_profiles = adsk.core.ObjectCollection.create()
    for i in range(uno_pilots.profiles.count):
        uno_pilot_profiles.add(uno_pilots.profiles.item(i))
    extrude(component, uno_pilot_profiles, layout["uno_pilot_depth"],
            adsk.fusion.FeatureOperations.CutFeatureOperation)

    # IMG_7511 front view: the lone upper-right post needs a lower-left
    # quarter cut for the capacitor. This deliberately opens 90 deg of its
    # pilot wall; retain the other quadrants and the full post below the cut.
    x, y = uno_hole_xy(layout, layout["uno_mount_holes_step_xy"][2])
    radius = layout["uno_post_radius"]
    relief_depth = layout["uno_capacitor_relief_depth"]
    relief = component.sketches.add(offset_plane(
        component, uno_seat_z - relief_depth))
    relief.name = "UnoQ upper-right post - lower-left quarter capacitor relief"
    rect_bounds(relief, [x - radius - 0.1, x], [y - radius - 0.1, y])
    extrude(component, relief.profiles.item(0), relief_depth,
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

    projected = component.sketches.add(
        offset_plane(component, layout["lower_plate_rear_offset"]))
    projected.name = "AX650N M1-M2 through holes on the 16 mm rear-offset plate"
    for hole in layout["board_mount_holes"]:
        if hole.get("plate_through", False):
            x, y = board_hole_xy(layout, hole)
            projected.sketchCurves.sketchCircles.addByCenterRadius(
                point(x, y), mm(hole["pcb_hole_diameter"] / 2))
    extrude(component, all_profiles(projected), layout["mount_plate_thickness"],
            adsk.fusion.FeatureOperations.CutFeatureOperation)

    if component.bRepBodies.count != 1:
        raise RuntimeError(f"Expected one printable mount, got {component.bRepBodies.count}")
    body = component.bRepBodies.item(0)
    if not body.isSolid:
        raise RuntimeError("Mounting plate must be a closed solid before export")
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
    drill.name = "Six 4 mm PCB holes; M1-M2 metal standoffs, M3-M4 printed posts"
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


def create_usb_accessory_references(component: adsk.fusion.Component,
                                    layout: dict) -> None:
    """Show removable devices beyond the USB edge without changing print STL."""
    group = component.occurrences.addNewComponent(adsk.core.Matrix3D.create())
    group.component.name = USB_REFERENCE_NAME
    edge_y = board_point_xy(layout, [50.0, 0.0])[1]
    outward = board_rotation_sign(layout)
    z = layout["board_support_height"] + layout["board_thickness_reference_only"]
    for item in layout["usb_accessory_envelopes"]:
        x, _ = board_point_xy(layout, item["pcb_xy"])
        transform = adsk.core.Matrix3D.create()
        transform.setCell(0, 3, mm(x))
        transform.setCell(1, 3, mm(edge_y))
        transform.setCell(2, 3, mm(z))
        occurrence = group.component.occurrences.addNewComponent(transform)
        occurrence.component.name = (
            f"{item['name']} {item['footprint']} - "
            f"{item['length']:g}x{item['width']:g} mm accessory envelope")
        sketch = occurrence.component.sketches.add(
            occurrence.component.xYConstructionPlane)
        sketch.name = "External insertion envelope; connector geometry omitted"
        sketch.sketchCurves.sketchLines.addTwoPointRectangle(
            point(-item["width"] / 2, 0),
            point(item["width"] / 2, outward * item["length"]))
        extrude(occurrence.component, sketch.profiles.item(0),
                item["thickness_reference"],
                adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
        occurrence.component.bRepBodies.item(0).name = (
            "Reference only - do not print")


def create_uno_reference(component: adsk.fusion.Component, layout: dict) -> None:
    matrix = adsk.core.Matrix3D.create()
    matrix.setCell(0, 0, -1)
    matrix.setCell(1, 1, 1)
    matrix.setCell(2, 2, -1)
    for axis, value in enumerate((
            layout["uno_board_center_step_xy"][0] + layout["uno_board_offset_xy"][0],
            2 * layout["uno_pair_mid_y"] - layout["uno_board_center_step_xy"][1]
            + layout["uno_board_offset_xy"][1],
            layout["uno_board_plane_z"] - layout["uno_board_thickness"])):
        matrix.setCell(axis, 3, mm(value))
    occurrence = component.occurrences.addNewComponent(matrix)
    occurrence.component.name = UNO_NAME
    if layout["uno_step_import"]:
        step_path = (REPO / layout["uno_step_source"]).resolve()
        if not step_path.is_file():
            raise FileNotFoundError(f"UnoQ V1.1 STEP not found: {step_path}")
        importer = adsk.core.Application.get().importManager
        options = importer.createSTEPImportOptions(str(step_path))
        options.isViewFit = False
        if not importer.importToTarget(options, occurrence.component):
            raise RuntimeError(f"Could not import UnoQ STEP: {step_path}")
        return

    # The source STEP is large enough to block Fusion on this machine. Keep
    # the measured PCB outline and drill pattern as a light assembly reference.
    pcb = occurrence.component
    bottom = -layout["uno_board_thickness"]
    board_sketch = pcb.sketches.add(offset_plane(pcb, bottom))
    board_sketch.name = "UnoQ V1.1 PCB outline from STEP"
    x0, x1 = layout["uno_board_x_range_step"]
    y0, y1 = layout["uno_board_y_range_step"]
    board_sketch.sketchCurves.sketchLines.addTwoPointRectangle(
        point(x0, y0), point(x1, y1))
    extrude(pcb, board_sketch.profiles.item(0),
            layout["uno_board_thickness"],
            adsk.fusion.FeatureOperations.NewBodyFeatureOperation)
    drill = pcb.sketches.add(offset_plane(pcb, bottom))
    drill.name = "Three UnoQ V1.1 mounting holes - 3.0 mm plated drill"
    for x, y in layout["uno_mount_holes_step_xy"]:
        drill.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, y), mm(1.5))
    profiles = adsk.core.ObjectCollection.create()
    for i in range(drill.profiles.count):
        profiles.add(drill.profiles.item(i))
    extrude(pcb, profiles, layout["uno_board_thickness"],
            adsk.fusion.FeatureOperations.CutFeatureOperation)
    pcb.bRepBodies.item(0).name = "UnoQ V1.1 board outline - reference only"


def export_print_mesh(body: adsk.fusion.BRepBody, manager,
                      outputs: tuple[Path, ...]) -> str:
    """Export local millimeter geometry; fall back to Fusion's own tessellator."""
    output = outputs[0]
    options = manager.createSTLExportOptions(body, str(output))
    options.sendToPrintUtility = False
    options.isBinaryFormat = True
    options.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
    method = "Fusion STL exporter"
    try:
        if not manager.execute(options):
            raise RuntimeError(f"Could not export {output}")
    except RuntimeError as error:
        if "InternalValidationError" not in str(error):
            raise
        # Some Fusion releases reject a valid native body in the STL exporter.
        # The supported mesh calculator still tessellates that same CAD solid.
        calculator = body.meshManager.createMeshCalculator()
        calculator.setQuality(adsk.fusion.TriangleMeshQualityOptions.HighQualityTriangleMesh)
        calculator.surfaceTolerance = mm(0.01)
        mesh = calculator.calculate()
        if not mesh or mesh.triangleCount <= 0:
            raise RuntimeError("Fusion could not tessellate the mounting plate") from error
        coords = mesh.nodeCoordinatesAsDouble
        indices = mesh.nodeIndices
        data = bytearray(b"Axeva mounting plate; millimeters; Fusion tessellation".ljust(80, b" "))
        data.extend(struct.pack("<I", mesh.triangleCount))
        for index in range(0, len(indices), 3):
            vertices = [[coords[3 * node + axis] * 10 for axis in range(3)]
                        for node in indices[index:index + 3]]
            u = [vertices[1][axis] - vertices[0][axis] for axis in range(3)]
            v = [vertices[2][axis] - vertices[0][axis] for axis in range(3)]
            normal = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
            length = math.sqrt(sum(value * value for value in normal))
            if length <= 1e-12:
                raise RuntimeError("Fusion tessellation contains a degenerate triangle")
            normal = [value / length for value in normal]
            data.extend(struct.pack("<12fH", *normal, *vertices[0], *vertices[1], *vertices[2], 0))
        output.write_bytes(data)
        method = "Fusion mesh calculator; 0.01 mm surface tolerance"
    data = output.read_bytes()
    for copy in outputs[1:]:
        copy.write_bytes(data)
    return method


def run(context) -> None:
    ui = None
    mount_occ = None
    replaced_previous = False
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        doc = app.activeDocument
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not doc or not design or "Axeva_Printed_Assembly" not in doc.name:
            raise RuntimeError("Open Axeva_Printed_Assembly before running BuildBackpack")
        root = design.rootComponent
        if not any(occ.component.name == "Printed parts - approximate assembly"
                   for occ in root.occurrences):
            raise RuntimeError("Active document is not the printed-parts assembly")
        layout = json.loads(LAYOUT.read_text())
        check_layout(layout)
        if layout["uno_step_import"]:
            uno_step = (REPO / layout["uno_step_source"]).resolve()
            if not uno_step.is_file():
                raise FileNotFoundError(f"UnoQ V1.1 STEP not found: {uno_step}")
        manifest = json.loads(MANIFEST.read_text())
        part = next(item for item in manifest["instances"]
                    if item["part_id"] == layout["battery_part_id"])
        if part["body"] != "trunk_base":
            raise ValueError("Printed battery part must be attached to trunk_base")
        pose = mount_pose(live_part04_transform(root, part["transform"]), layout)
        mount_occ = root.occurrences.addNewComponent(fusion_matrix(pose))
        if not mount_occ:
            raise RuntimeError("Could not create PCB mounting component")
        mount_occ.component.name = DUAL_MOUNT_NAME + " (building)"
        body = create_mount_plate(mount_occ.component, layout)
        mount_volume = body.volume
        create_board_reference(mount_occ.component, layout)
        create_usb_accessory_references(mount_occ.component, layout)
        create_uno_reference(mount_occ.component, layout)
        if (mount_occ.component.bRepBodies.count != 1
                or abs(body.volume - mount_volume) > 1e-8):
            raise RuntimeError("Child component features changed the mounting plate")

        bounds = body.boundingBox
        cylinders = []
        for face in body.faces:
            cylinder = adsk.core.Cylinder.cast(face.geometry)
            if cylinder:
                cylinders.append({
                    "radius_mm": cylinder.radius * 10,
                    "origin_mm": [v * 10 for v in cylinder.origin.asArray()],
                    "axis": list(cylinder.axis.asArray()),
                    "bounds_mm": [[v * 10 for v in face.boundingBox.minPoint.asArray()],
                                  [v * 10 for v in face.boundingBox.maxPoint.asArray()]],
                })
        validation = {
            "document": doc.name,
            "body_count": mount_occ.component.bRepBodies.count,
            "is_solid": body.isSolid,
            "volume_mm3": body.volume * 1000,
            "bounds_mm": [[v * 10 for v in bounds.minPoint.asArray()],
                          [v * 10 for v in bounds.maxPoint.asArray()]],
            "mount_transform_mm": pose,
            "lower_plate_height_mm": layout["lower_plate_height"],
            "lower_plate_rear_offset_mm": layout["lower_plate_rear_offset"],
            "lower_plate_side_width_mm": layout["lower_plate_side_width"],
            "rear_offset_x_ranges_mm": lower_plate_x_ranges(layout),
            "central_fixed_width_mm": layout["mount_plate_width"] - 2 * layout["lower_plate_side_width"],
            "cylindrical_faces": cylinders,
        }

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        manager = design.exportManager
        body = mount_occ.component.bRepBodies.item(0)
        validation["stl_export_method"] = export_print_mesh(
            body, manager, (OUTPUT, SIM_OUTPUT))
        for old in list(root.occurrences):
            if old != mount_occ and old.component.name in (
                    OLD_BOX_NAME, INTERIM_MOUNT_NAME, MOUNT_NAME,
                    DUAL_MOUNT_NAME):
                if not old.deleteMe():
                    raise RuntimeError("Could not replace the previous backpack geometry")
        mount_occ.component.name = DUAL_MOUNT_NAME
        replaced_previous = True

        if not doc.save(
                f"Raise the two rear-offset side regions to {layout['lower_plate_height']:g} mm from the bottom"):
            raise RuntimeError("Could not save the Fusion cloud design")
        archive = manager.createFusionArchiveExportOptions(str(ARCHIVE))
        if not manager.execute(archive):
            raise RuntimeError(f"Could not export {ARCHIVE}")
        # Remove obsolete generated parts only after the replacement is saved.
        for obsolete in (UPPER_OUTPUT, SIM_UPPER_OUTPUT):
            obsolete.unlink(missing_ok=True)
        VALIDATION.write_text(json.dumps(validation, indent=2) + "\n")
        app.activeViewport.fit()
        ui.messageBox(
            f"AX650N support height: {layout['board_support_height']:g} mm.\n"
            f"UnoQ single-hole post: lower-left quarter relief "
            f"{layout['uno_capacitor_relief_depth']:g} mm deep.\n"
            "The relief opens one quarter of the M3 pilot wall.\n"
            f"Bottom {layout['lower_plate_height']:g} mm: left/right 25 mm strips move rearward 16 mm.\n"
            "Central 52 mm stays at its original mounting plane.\n"
            "M1-M2: 4 mm through holes; new seat Z=19 mm, PCB Z=47 mm.\n"
            "One print STL, MJCF mesh, Fusion cloud design and F3D saved."
        )
    except Exception:
        if mount_occ is not None and not replaced_previous:
            try:
                mount_occ.deleteMe()
            except Exception:
                pass
        if ui:
            ui.messageBox("BuildBackpack failed:\n" + traceback.format_exc())
        else:
            raise

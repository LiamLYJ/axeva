"""Build an open AX650N and ArduinoUnoQ mount behind part 04.

The PCB mounting pattern comes from the AX650N DEMO Allegro board. The robot
mounting pattern comes from the separate four-hole group on part 04 local -Y.
The occupied 2 mm holes that join parts 04 and 05 are not reused. The UnoQ
hole pattern comes from its V1.1 plated-drill file. The pose guard prevents
exporting a mount if the printed part is flipped in Fusion.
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
OUTPUT = REPO / "cad/fusion/backpack/Axeva_Backpack_Box.stl"
SIM_OUTPUT = REPO / "src/mjlab_axeva/robot/axeva/assets/backpack_box.stl"
UPPER_OUTPUT = REPO / "cad/fusion/backpack/Axeva_Upper_Bracket.stl"
SIM_UPPER_OUTPUT = REPO / "src/mjlab_axeva/robot/axeva/assets/backpack_upper_bracket.stl"
ARCHIVE = REPO / "cad/fusion/Axeva_Printed_Assembly.f3d"
OLD_BOX_NAME = "Backpack box - 120x140 board - M2x6"
INTERIM_MOUNT_NAME = "Open PCB mount - AX650N DEMO - M2x6"
MOUNT_NAME = "Open PCB mount - AX650N DEMO - M3x6"
DUAL_MOUNT_NAME = "Open PCB mount - AX650N + ArduinoUnoQ - M3x6"
BOARD_NAME = "AX650N DEMO PCB envelope - 100x136x1.6 reference"
UNO_NAME = "ArduinoUnoQ V1.1 PCB and mounting holes - reference"
USB_REFERENCE_NAME = "USB accessories - 60x20 envelopes (not printed)"
UPPER_NAME = "AX650N M5-M6 upper support - print separately"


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
        raise ValueError("Only AX650N M3 and M4 may fasten to this plate")
    return holes


def upper_board_holes(layout: dict) -> list[dict]:
    holes = [hole for hole in layout["board_mount_holes"]
             if hole["name"] in ("M5", "M6")]
    if {hole["name"] for hole in holes} != {"M5", "M6"}:
        raise ValueError("Upper bracket requires AX650N M5 and M6")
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


def circle_overlaps_rect(x: float, y: float, radius: float,
                         x_range: list[float], y_range: list[float]) -> bool:
    nearest_x = min(max(x, x_range[0]), x_range[1])
    nearest_y = min(max(y, y_range[0]), y_range[1])
    return (x - nearest_x)**2 + (y - nearest_y)**2 < radius**2


def upper_foot_clearances(layout: dict) -> list[tuple[float, float, float]]:
    """Open the extended printing foot around posts and part 04 fasteners."""
    gap = layout["upper_bracket_foot_post_clearance"]
    circles = [(*board_hole_xy(layout, hole), hole["post_radius"] + gap)
               for hole in selected_board_holes(layout)]
    circles += [(*uno_hole_xy(layout, hole), layout["uno_post_radius"] + gap)
                for hole in layout["uno_mount_holes_step_xy"]]
    for x, z in layout["part04_mount_holes_xz"]:
        y = layout["mount_origin_part04_xyz"][2] - z
        diameter = (layout["upper_bracket_lower_mount_access_diameter"]
                    if y < 0 else layout["upper_bracket_mount_access_diameter"])
        circles.append((-x, y, diameter / 2))
    return [(x, y, radius) for x, y, radius in circles
            if circle_overlaps_rect(x, y, radius,
                                    layout["upper_bracket_stalk_x"],
                                    layout["upper_bracket_stalk_y"])]


def check_layout(layout: dict) -> None:
    """Reject unsupported print bounds and overlapping mounting features."""
    plate_bottom = layout["mount_plate_center_y"] - layout["mount_plate_height"] / 2
    plate_top = layout["mount_plate_center_y"] + layout["mount_plate_height"] / 2
    if layout["mount_plate_height"] > layout["max_print_height_mm"]:
        raise ValueError("Mount plate exceeds the 100 mm print-height limit")
    if (layout["upper_bracket_side_rail_y"][1]
            - layout["upper_bracket_stalk_y"][0]
            > layout["max_upper_print_height_mm"]):
        raise ValueError("Separate upper bracket exceeds the print-height limit")
    if layout["upper_bracket_foot_post_clearance"] < 1.0:
        raise ValueError("Extended foot needs at least 1 mm radial post clearance")
    if (layout["upper_bracket_stalk_y"][0] < plate_bottom
            or layout["upper_bracket_stalk_y"][1] > plate_top):
        raise ValueError("Extended foot exceeds the mounting plate vertical bounds")
    if (layout["upper_bracket_plate_z"][0]
            != layout["upper_bracket_anchor_boss_top_z"]):
        raise ValueError("Upper bracket must seat on its plate bosses")
    if not (layout["mount_plate_thickness"]
            < layout["upper_bracket_plate_z"][0]
            < layout["upper_bracket_plate_z"][1]
            < layout["board_support_height"]):
        raise ValueError("Upper bracket plate does not fit below AX650N")
    low_z = layout["upper_bracket_plate_z"]
    recess_depth = layout["upper_bracket_foot_recess_depth"]
    recess_y = layout["upper_bracket_foot_recess_y"]
    if not 0 < recess_depth <= low_z[1] - low_z[0] - 1.0:
        raise ValueError("Capacitor recess must leave at least a 1 mm floor")
    if not (layout["upper_bracket_stalk_y"][0] <= recess_y[0]
            < layout["upper_bracket_riser_y"][0] < recess_y[1]
            < layout["upper_bracket_anchor_y"] - 3.5):
        raise ValueError("Capacitor recess does not fit clear of the screw seats")
    if (layout["upper_bracket_foot_toe_width"] > layout["mount_plate_width"]
            or layout["upper_bracket_foot_toe_y"][0] < plate_bottom
            or layout["upper_bracket_foot_toe_y"][1] > recess_y[0]):
        raise ValueError("Wider print toes must remain below the capacitor recess")
    rear_z = layout["upper_bracket_rear_plate_z"]
    if not (low_z[1] < rear_z[0] < rear_z[1]
            < layout["board_support_height"]
            - layout["upper_bracket_pilot_depth"]):
        raise ValueError("Rear bridge must clear the PCB and blind pilots")
    cross_z = layout["upper_bracket_crossbar_z"]
    if not (rear_z[1] < cross_z[0] < cross_z[1]
            < layout["board_support_height"]):
        raise ValueError("Center crossbar must sit behind the lower bridge")
    if (layout["upper_bracket_rear_stalk_y"][0]
            >= layout["upper_bracket_stalk_y"][1]
            or layout["upper_bracket_riser_y"][0]
            >= layout["upper_bracket_stalk_y"][1]
            or layout["upper_bracket_riser_y"][1]
            <= layout["upper_bracket_rear_stalk_y"][0]):
        raise ValueError("Bridge risers must join both stalk levels")
    if (rear_z[1] + layout["upper_bracket_side_rib_height"]
            >= layout["board_support_height"]):
        raise ValueError("Side-rail ribs touch the PCB underside")
    if not (layout["upper_bracket_center_step_y"][0]
            < layout["upper_bracket_crossbar_y"][0]
            < layout["upper_bracket_center_step_y"][1]
            <= layout["upper_bracket_rear_stalk_y"][1]
            and layout["upper_bracket_side_rail_y"][0]
            < layout["upper_bracket_crossbar_y"][1]):
        raise ValueError("Stepped crossbar must join the stalk and side rails")
    if layout["board_support_pilot_depth"] >= layout["board_support_height"]:
        raise ValueError("AX650N pilot must be blind")
    uno_seat_z = layout["uno_board_plane_z"] - layout["uno_board_thickness"]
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
        if abs(x) + radius > layout["mount_plate_width"] / 2 or not (
                plate_bottom + radius <= y <= plate_top - radius):
            raise ValueError(f"{name} support exceeds the plate outline")
    for x in layout["upper_bracket_anchor_x"]:
        y = layout["upper_bracket_anchor_y"]
        radius = layout["upper_bracket_anchor_boss_radius"]
        if (abs(x) + radius > layout["mount_plate_width"] / 2
                or not plate_bottom + radius <= y <= plate_top - radius):
            raise ValueError("Upper bracket anchor exceeds the plate outline")
        for name, px, py, pr in posts:
            if (x - px)**2 + (y - py)**2 < (radius + pr + 0.5)**2:
                raise ValueError(f"Upper bracket anchor overlaps {name}")
    for i, (name, x, y, radius) in enumerate(posts):
        for other, ox, oy, other_radius in posts[i + 1:]:
            if (x - ox)**2 + (y - oy)**2 < (radius + other_radius)**2:
                raise ValueError(f"{name} and {other} supports overlap")
    for name, x, y, radius in posts:
        if not name.startswith("UnoQ-"):
            continue
        # The foot gets clearance cuts; risers must still avoid the posts.
        for riser_x in layout["upper_bracket_riser_x"]:
            if circle_overlaps_rect(x, y, radius, riser_x,
                                    layout["upper_bracket_riser_y"]):
                raise ValueError(f"Upper bracket riser overlaps {name}")
    for x in layout["upper_bracket_anchor_x"]:
        for cx, cy, radius in upper_foot_clearances(layout):
            if ((x - cx)**2 + (layout["upper_bracket_anchor_y"] - cy)**2
                    < (radius + 3.5)**2):
                raise ValueError("Foot clearance removes an anchor screw seat")
        for riser_x in layout["upper_bracket_riser_x"]:
            if circle_overlaps_rect(x, layout["upper_bracket_anchor_y"],
                                    layout["upper_bracket_driver_access_diameter"] / 2,
                                    riser_x, layout["upper_bracket_riser_y"]):
                raise ValueError("Upper bracket riser blocks screwdriver access")
    origin_z = layout["mount_origin_part04_xyz"][2]
    for part_x, part_z in layout["part04_mount_holes_xz"]:
        hx, hy = -part_x, origin_z - part_z
        for name, x, y, radius in posts:
            if ((x - hx)**2 + (y - hy)**2 <
                    (radius + layout["mount_clearance_diameter"] / 2)**2):
                raise ValueError(f"{name} support overlaps a part 04 screw hole")
    for hole in upper_board_holes(layout):
        x, y = board_hole_xy(layout, hole)
        radius = layout["upper_bracket_post_radius"]
        rail = next((x_range for x_range in layout["upper_bracket_side_rail_x"]
                     if x_range[0] + radius <= x <= x_range[1] - radius), None)
        if rail is None or not (layout["upper_bracket_side_rail_y"][0] + radius
                               <= y <= layout["upper_bracket_side_rail_y"][1] - radius):
            raise ValueError(f"Upper bracket {hole['name']} post misses side rail")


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
              layout["mount_plate_height"], layout["mount_plate_center_y"])
    extrude(component, base_sketch.profiles.item(0),
            layout["mount_plate_thickness"],
            adsk.fusion.FeatureOperations.NewBodyFeatureOperation)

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

    anchors = component.sketches.add(
        offset_plane(component, layout["mount_plate_thickness"]))
    anchors.name = "Two bosses for the separate M5-M6 upper bracket"
    for x in layout["upper_bracket_anchor_x"]:
        anchors.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, layout["upper_bracket_anchor_y"]),
            mm(layout["upper_bracket_anchor_boss_radius"]))
    extrude(component, all_profiles(anchors),
            layout["upper_bracket_anchor_boss_top_z"]
            - layout["mount_plate_thickness"],
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    anchor_pilots = component.sketches.add(
        offset_plane(component, layout["mount_plate_thickness"]))
    anchor_pilots.name = "Blind M3x6 pilots in upper-bracket anchor bosses"
    for x in layout["upper_bracket_anchor_x"]:
        anchor_pilots.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, layout["upper_bracket_anchor_y"]),
            mm(layout["upper_bracket_anchor_pilot_diameter"] / 2))
    extrude(component, all_profiles(anchor_pilots),
            layout["upper_bracket_anchor_boss_top_z"]
            - layout["mount_plate_thickness"],
            adsk.fusion.FeatureOperations.CutFeatureOperation)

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


def create_upper_bracket(component: adsk.fusion.Component,
                         layout: dict) -> adsk.fusion.BRepBody:
    """Build a stepped fork with the head's upper center path left open."""
    base_z, top_z = layout["upper_bracket_plate_z"]
    stalk = component.sketches.add(offset_plane(component, base_z))
    stalk.name = "Extended flat printing foot with the two plate anchors"
    rect_bounds(stalk, layout["upper_bracket_stalk_x"],
                layout["upper_bracket_stalk_y"])
    extrude(component, stalk.profiles.item(0), top_z - base_z,
            adsk.fusion.FeatureOperations.NewBodyFeatureOperation)

    # Widen only the low end below the UnoQ board to balance the thinner panel.
    toes = component.sketches.add(offset_plane(component, base_z))
    toes.name = "Wider bottom toes below the UnoQ PCB"
    half_toe = layout["upper_bracket_foot_toe_width"] / 2
    left, right = layout["upper_bracket_stalk_x"]
    for x_range in ([-half_toe, left + 0.5], [right - 0.5, half_toe]):
        rect_bounds(toes, x_range, layout["upper_bracket_foot_toe_y"])
    extrude(component, all_profiles(toes), top_z - base_z,
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    # Cut only the 2 mm foot, leaving screw engagement and upper webs intact.
    for x, y, radius in upper_foot_clearances(layout):
        relief = component.sketches.add(offset_plane(component, base_z))
        relief.name = "Foot clearance around post or part 04 screw"
        relief.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, y), mm(radius))
        extrude(component, relief.profiles.item(0), top_z - base_z,
                adsk.fusion.FeatureOperations.CutFeatureOperation)
        # Open narrow edge walls into slots instead of leaving fragile slivers.
        left, right = layout["upper_bracket_stalk_x"]
        edge = None
        if 0 <= right - (x + radius) < 2.5:
            edge = [x, right + 1]
        elif 0 <= x - radius - left < 2.5:
            edge = [left - 1, x]
        if edge is not None:
            slot = component.sketches.add(offset_plane(component, base_z))
            slot.name = "Open post clearance to foot edge"
            rect_bounds(slot, edge, [y - radius, y + radius])
            extrude(component, slot.profiles.item(0), top_z - base_z,
                    adsk.fusion.FeatureOperations.CutFeatureOperation)

    # Lower only the PCB-facing surface. Keep the bed face flat and preserve
    # the full-thickness land below both load-bearing risers.
    recess_depth = layout["upper_bracket_foot_recess_depth"]
    recess_y = layout["upper_bracket_foot_recess_y"]
    riser_start_y = layout["upper_bracket_riser_y"][0]
    left, right = layout["upper_bracket_stalk_x"]
    riser_left = min(bounds[0] for bounds in layout["upper_bracket_riser_x"])
    riser_right = max(bounds[1] for bounds in layout["upper_bracket_riser_x"])
    for x_range, y_range in (
            ([left, right], [recess_y[0], riser_start_y]),
            ([left, riser_left], [riser_start_y, recess_y[1]]),
            ([riser_right, right], [riser_start_y, recess_y[1]])):
        pocket = component.sketches.add(
            offset_plane(component, top_z - recess_depth))
        pocket.name = "One millimeter PCB-side step for UnoQ capacitor clearance"
        rect_bounds(pocket, x_range, y_range)
        extrude(component, pocket.profiles.item(0), recess_depth,
                adsk.fusion.FeatureOperations.CutFeatureOperation)

    rear_base_z, rear_top_z = layout["upper_bracket_rear_plate_z"]
    risers = component.sketches.add(offset_plane(component, top_z))
    risers.name = "Two columns moving the M5-M6 bridge rearward"
    for x_range in layout["upper_bracket_riser_x"]:
        rect_bounds(risers, x_range, layout["upper_bracket_riser_y"])
    extrude(component, all_profiles(risers), rear_base_z - top_z,
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    rear_stalk = component.sketches.add(offset_plane(component, rear_base_z))
    rear_stalk.name = "Rearward upper stalk"
    rect_bounds(rear_stalk, layout["upper_bracket_stalk_x"],
                layout["upper_bracket_rear_stalk_y"])
    extrude(component, rear_stalk.profiles.item(0), rear_top_z - rear_base_z,
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    center_step = component.sketches.add(offset_plane(component, rear_top_z))
    center_step.name = "Short rearward step up to the fork crossbar"
    rect_bounds(center_step, layout["upper_bracket_stalk_x"],
                layout["upper_bracket_center_step_y"])
    cross_base_z, cross_top_z = layout["upper_bracket_crossbar_z"]
    extrude(component, center_step.profiles.item(0),
            cross_base_z - rear_top_z,
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    crossbar = component.sketches.add(offset_plane(component, cross_base_z))
    crossbar.name = "Short crossbar before the M5-M6 side rails"
    rect_bounds(crossbar,
                [-layout["mount_plate_width"] / 2,
                 layout["mount_plate_width"] / 2],
                layout["upper_bracket_crossbar_y"])
    extrude(component, crossbar.profiles.item(0), cross_top_z - cross_base_z,
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    side_steps = component.sketches.add(offset_plane(component, rear_top_z))
    side_steps.name = "Two short transitions down to the side rails"
    for x_range in layout["upper_bracket_side_rail_x"]:
        rect_bounds(side_steps, x_range, [layout["upper_bracket_side_rail_y"][0],
                                           layout["upper_bracket_crossbar_y"][1]])
    extrude(component, all_profiles(side_steps), cross_base_z - rear_top_z,
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    rails = component.sketches.add(offset_plane(component, rear_base_z))
    rails.name = "Open-center M5-M6 side rails clear of the head"
    for x_range in layout["upper_bracket_side_rail_x"]:
        rect_bounds(rails, x_range, layout["upper_bracket_side_rail_y"])
    extrude(component, all_profiles(rails), rear_top_z - rear_base_z,
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    rail_ribs = component.sketches.add(offset_plane(component, rear_top_z))
    rail_ribs.name = "Short side ribs beneath the AX650N PCB"
    for x_range in layout["upper_bracket_side_rail_x"]:
        rect_bounds(rail_ribs, [x_range[0] + 2, x_range[1] - 2],
                    [65.0, 95.0])
    extrude(component, all_profiles(rail_ribs),
            layout["upper_bracket_side_rib_height"],
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    posts = component.sketches.add(offset_plane(component, rear_top_z))
    posts.name = "M5-M6 upper PCB posts"
    for hole in upper_board_holes(layout):
        x, y = board_hole_xy(layout, hole)
        posts.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, y), mm(layout["upper_bracket_post_radius"]))
    extrude(component, all_profiles(posts),
            layout["board_support_height"] - rear_top_z,
            adsk.fusion.FeatureOperations.JoinFeatureOperation)

    pilots = component.sketches.add(offset_plane(
        component, layout["board_support_height"]
        - layout["upper_bracket_pilot_depth"]))
    pilots.name = "M5-M6 blind M3x6 PCB pilots"
    for hole in upper_board_holes(layout):
        x, y = board_hole_xy(layout, hole)
        pilots.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, y), mm(layout["upper_bracket_pilot_diameter"] / 2))
    extrude(component, all_profiles(pilots),
            layout["upper_bracket_pilot_depth"],
            adsk.fusion.FeatureOperations.CutFeatureOperation)

    anchors = component.sketches.add(offset_plane(component, base_z))
    anchors.name = "M3 clearance through the two plate anchor locations"
    for x in layout["upper_bracket_anchor_x"]:
        anchors.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, layout["upper_bracket_anchor_y"]),
            mm(layout["upper_bracket_anchor_clearance_diameter"] / 2))
    extrude(component, all_profiles(anchors), top_z - base_z,
            adsk.fusion.FeatureOperations.CutFeatureOperation)

    driver_access = component.sketches.add(
        offset_plane(component, rear_base_z))
    driver_access.name = "Vertical screwdriver access above anchor screws"
    for x in layout["upper_bracket_anchor_x"]:
        driver_access.sketchCurves.sketchCircles.addByCenterRadius(
            point(x, layout["upper_bracket_anchor_y"]),
            mm(layout["upper_bracket_driver_access_diameter"] / 2))
    extrude(component, all_profiles(driver_access),
            rear_top_z - rear_base_z,
            adsk.fusion.FeatureOperations.CutFeatureOperation)

    if component.bRepBodies.count != 1:
        raise RuntimeError("Expected one separately printable upper bracket")
    body = component.bRepBodies.item(0)
    body.name = "Upper AX650N M5-M6 bridge - print this body"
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
    drill.name = "Six 4 mm PCB holes; M3-M6 used by the two-piece mount"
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


def run(context) -> None:
    ui = None
    mount_occ = None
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
        upper_occ = mount_occ.component.occurrences.addNewComponent(
            adsk.core.Matrix3D.create())
        upper_occ.component.name = UPPER_NAME
        upper_body = create_upper_bracket(upper_occ.component, layout)
        create_board_reference(mount_occ.component, layout)
        create_usb_accessory_references(mount_occ.component, layout)
        create_uno_reference(mount_occ.component, layout)
        if (mount_occ.component.bRepBodies.count != 1
                or abs(body.volume - mount_volume) > 1e-8):
            raise RuntimeError("Child component features changed the mounting plate")

        for old in list(root.occurrences):
            if old != mount_occ and old.component.name in (
                    OLD_BOX_NAME, INTERIM_MOUNT_NAME, MOUNT_NAME,
                    DUAL_MOUNT_NAME):
                if not old.deleteMe():
                    raise RuntimeError("Could not replace the previous backpack geometry")
        mount_occ.component.name = DUAL_MOUNT_NAME

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        manager = design.exportManager
        for printable, outputs in ((body, (OUTPUT, SIM_OUTPUT)),
                                   (upper_body, (UPPER_OUTPUT, SIM_UPPER_OUTPUT))):
            for output in outputs:
                options = manager.createSTLExportOptions(printable, str(output))
                options.sendToPrintUtility = False
                options.isBinaryFormat = True
                options.meshRefinement = adsk.fusion.MeshRefinementSettings.MeshRefinementHigh
                if not manager.execute(options):
                    raise RuntimeError(f"Could not export {output}")
        if not doc.save(
                "Restore AX650N support height to 47 mm"):
            raise RuntimeError("Could not save the Fusion cloud design")
        archive = manager.createFusionArchiveExportOptions(str(ARCHIVE))
        if not manager.execute(archive):
            raise RuntimeError(f"Could not export {ARCHIVE}")
        app.activeViewport.fit()
        ui.messageBox(
            f"AX650N support height: {layout['board_support_height']:g} mm.\n"
            "UnoQ capacitor step and extended printing foot retained.\n"
            "Two print STLs, MJCF meshes, Fusion cloud design and F3D saved.\n"
            "Print with the extended screw face down; support the suspended rails."
        )
    except Exception:
        if mount_occ is not None:
            try:
                mount_occ.deleteMe()
            except Exception:
                pass
        if ui:
            ui.messageBox("BuildBackpack failed:\n" + traceback.format_exc())
        else:
            raise

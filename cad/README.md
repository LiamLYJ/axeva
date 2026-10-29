# Rescuer CAD workspace

This folder holds mechanical design references and Fusion exports for a rear
backpack that carries the replacement development board. The intended mount is
the screw interface behind the current battery location. Dimensions and hole
locations must be checked against the assembled robot before manufacturing.

## Reference geometry

- `reference/microduck_torso/`: copies of the six torso, shell, battery, and
  support meshes used by `src/mjlab_rescuer/robot/rescuer/robot.xml`. The active
  simulation meshes stay in `src/`; moving them would break the MJCF paths.
  These STL files are unitless and their coordinate values represent **meters**
  in the MJCF. When inserting one in Fusion, select **Meter** as the mesh unit.
- `reference/print_parts/fusion_compatible.3mf` and
  `fusion_fallback.stl`: copies of the printed-part collection supplied in
  `/Users/lyj/Documents/Codex/2026-10-27/new-chat/outputs/`. The 3MF declares
  **millimeters**. Its parts are arranged for printing, not in assembled robot
  positions. `tools/prepare_assembly.py` extracts its 31 mesh objects to
  `reference/print_parts/individual/`, then estimates assembly poses from the
  current MJCF. The estimated transforms and source matches are recorded in
  `fusion/assembly_manifest.json`. The script also checks every assembled
  part's quantity against the 3MF print build.
- `fusion/Rescuer_Printed_Assembly.f3d`: Fusion assembly reference made from
  those individual printed meshes. It is also saved in the Fusion cloud project
  `Rescuer_Backpack`. Part 01 is printed twice and placed at the left/right
  ankle bearings as a provisional bearing button; its 10 mm shaft matches the
  bearing bore. Part 05 is the battery-box backplate: its rear extent is placed
  0.2 mm behind that of printed battery cage part 04. The backpack
  box is mounted behind part 05. The six original MJCF
  torso meshes are included as a hidden comparison group.
- `src/mjlab_rescuer/robot/rescuer/robot.xml` includes printed part 05 as
  `battery_backplate_preview` in the default-visible visual group 2. Its mesh
  is copied into the robot assets in meters. Its provisional pose matches the
  Fusion manifest.
- The same XML now attaches the backpack box and a board-size reference to the
  trunk. The user supplied a combined box-plus-board mass of 160 g. The
  provisional inertia uses 80 g for the printed box and 80 g for the board;
  both visual geoms have no collision. The box mesh is exported from Fusion and
  copied into the robot assets in meters.
- The six copied MicroDuck meshes retain their upstream CC BY-NC-SA 4.0 terms;
  see the repository's `THIRD_PARTY_NOTICES.md`.

## Backpack design

The replacement development board's stated outline is **140 × 120 mm**. The
first Fusion model is a rear-open PLA box for a vertical 140 mm by horizontal
120 mm board. The outer box is 130 × 150 × 30 mm, with a 124 × 144 mm cavity,
3 mm walls, 2 mm mounting base, and four 6 mm-high board support pads. A 1.6 mm
board thickness is used only for the visible reference envelope. The box has
four 2.2 mm clearance holes on the 47.104 × 33.40 mm hole pitch measured from
printed part 05. They are intended for the user's M2 × 6 mm screws. The
printable file is `fusion/backpack/Rescuer_Backpack_Box.stl`; Fusion's editable
sketches and extrusions are in `fusion/Rescuer_Printed_Assembly.f3d`. The
layout assumptions are in `fusion/backpack/layout.json`.

The board mounting holes, thickness, connector locations, and cable exits are
not yet known. The current box is a fit prototype, with no lid or final board
retainer. The part-05 orientation came from approximate mesh matching; its
rearward translation is based on the printed part-04 rear face. The M2 screw
engagement and clearance to the moving legs/head need physical fit
checks before printing for use on a moving robot. The 160 g total mass is set
in MJCF, but its center of mass and inertia remain estimates until the box and
board are weighed separately. Mesh registration errors in the manifest are
surface-matching scores, not tolerances.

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
  bearing bore. In the corrected assembly, part 05 is nearer the body and part
  04 is farther back, with part 04's larger-hole face exposed toward the rear.
  The original MJCF
  torso meshes are included as a hidden comparison group.
- `src/mjlab_rescuer/robot/rescuer/robot.xml` includes printed part 05 as
  `battery_backplate_preview` in the default-visible visual group 2. Its mesh
  is copied into the robot assets in meters. Its provisional pose matches the
  Fusion manifest.
- The same XML includes an open PCB plate and board-size reference on the
  trunk. The 160 g combined mass and 80/80 g inertia split remain provisional
  until the printed mount and actual board are weighed.
- The six copied MicroDuck meshes retain their upstream CC BY-NC-SA 4.0 terms;
  see the repository's `THIRD_PARTY_NOTICES.md`.

## Backpack design

The board reference follows `AX650N_DEMO_V1_1.brd`: 100 × 136 mm with six
Ø4.0 mm plated mounting holes. The open 102 × 75.8 × 3 mm PLA plate keeps its
approximately 76.69 mm Fusion assembly height and has four nominal Ø2.8 mm
blind pilot holes at PCB M3–M6. The existing M5/M6 posts keep their locations;
the middle M3/M4 posts are added. The PCB reference is rotated 180° to match the
physically checked M5/M6 placement. The user's M3×6 screws form threads
directly in the PLA. Four separate M3 clearance holes
still align to part 04's exposed larger bores. `BuildBackpack.py` checks that the
bores face rearward before exporting. The printed assembly still needs a
physical check of screw engagement, the occupied 2 mm holes, and connector
clearance.
The 160 g total mass remains a simulation estimate until the eventual mount
and board are weighed. Mesh registration scores are not manufacturing
tolerances.

# Axeva CAD workspace

This folder holds mechanical design references and Fusion exports for a rear
backpack that carries the replacement development board. The intended mount is
the screw interface behind the current battery location. Dimensions and hole
locations must be checked against the assembled robot before manufacturing.

## Reference geometry

- `reference/microduck_torso/`: copies of the six torso, shell, battery, and
  support meshes used by `src/mjlab_axeva/robot/axeva/robot.xml`. The active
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
- `fusion/Axeva_Printed_Assembly.f3d`: Fusion assembly reference made from
  those individual printed meshes. It is also saved in the Fusion cloud project
  `Axeva_Backpack`. Part 01 is printed twice and placed at the left/right
  ankle bearings as a provisional bearing button; its 10 mm shaft matches the
  bearing bore. In the corrected assembly, part 05 is nearer the body and part
  04 is farther back, with part 04's larger-hole face exposed toward the rear.
  The original MJCF
  torso meshes are included as a hidden comparison group.
- `src/mjlab_axeva/robot/axeva/robot.xml` includes printed part 05 as
  `battery_backplate_preview` in the default-visible visual group 2. Its mesh
  is copied into the robot assets in meters. Its provisional pose matches the
  Fusion manifest.
- The same XML includes the open PCB plate and board-size references on the
  trunk. Its provisional mass and inertia follow the current assumptions in
  [the Fusion design notes](fusion/README.md); the printed mount and assembled
  electronics still need to be weighed.
- The six copied MicroDuck meshes retain their upstream CC BY-NC-SA 4.0 terms;
  see the repository's `THIRD_PARTY_NOTICES.md`.

## Backpack design

The board reference follows `AX650N_DEMO_V1_1.brd`: 100 × 136 mm with six
Ø4.0 mm plated mounting holes. The current design uses one 102 × 100 × 3 mm
PLA mounting plate. Its AX650N M3/M4 posts end at local Z = 47 mm and use
Ø2.9 mm blind pilots for the user's M3×6 screws to form threads in PLA.
Two Ø4 mm through holes at local (±45, −33) mm align with the projections of
PCB M1/M2 for the user's metal spacers. The separate M5/M6 upper bracket is
removed.

Three posts support ArduinoUnoQ. The lone post has a quarter-section relief
over its upper 5 mm to clear the adjacent servo connector. Four separate
M3 clearance holes still align with part 04's exposed larger bores.
`BuildBackpack.py` checks that the bores face rearward before exporting.
See [the Fusion design notes](fusion/README.md) for current dimensions,
printing files, assembly orientation, and mass assumptions. Screw engagement,
connector clearance, and the assembled mount still require physical checks;
mesh registration scores are not manufacturing tolerances.

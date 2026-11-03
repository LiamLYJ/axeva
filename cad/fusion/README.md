# Fusion designs

`Rescuer_Printed_Assembly.f3d` is the first assembly reference, created from
the user's 3MF printed components. It is saved in the Fusion cloud project
`Rescuer_Backpack` and exported here for local reproducibility. Individual
components remain separate mesh bodies in Fusion; the assembly positions are
visual estimates guided by `robot.xml`, not manufacturing datums or joints.
Part 01 is used twice at the ankle bearings, matching the print-build quantity;
its axial insertion depth and flange direction still need physical verification.
Part 04 is the printed battery support and part 05 is its separate backplate.
The user confirmed the physical order from the body toward the rear is part 05,
then part 04. The photo shows part 04's larger-hole face exposed toward the
rear. The exact screw path and holding strength need physical verification.

To rebuild it, run `uv run --frozen python cad/tools/prepare_assembly.py`, then
in Fusion open **Utilities → Scripts and Add-Ins** (`Shift+S`), add the
`cad/fusion/ImportRescuer` folder if needed, and run `ImportRescuer`. The script
reuses an open complete assembly, or creates a new one, then saves it to the
Fusion project and exports the local `.f3d` file.
When an existing assembly has stale part 04/05 poses, the importer replaces
only those two mesh occurrences. Their new local transforms are saved with the
cloud design; a root-context transform override alone did not survive reopen.

`BuildBackpack` creates an open 102 × 75.8 × 3 mm mounting plate
with four 8 mm-high PCB supports. The plate's Fusion assembly bounding-box
height remains approximately 76.69 mm after the existing small rotation.
The existing pair stays at local (±45, −20) mm and aligns to the physically
checked PCB M5/M6 holes after a 180° in-plane rotation of the PCB reference.
The added M3/M4 pair sits at (±36, +27) mm. All four supports have nominal
Ø2.8 mm blind pilot holes, 5 mm deep from the PCB seating face. M3×6 screws
form threads directly in the PLA; the nominal 1.6 mm PCB leaves 4.4 mm of
each screw to engage when its length is measured under the head.
The 100 × 136 × 1.6 mm PCB reference shows all six Ø4.0 mm plated mounting
holes from `AX650N_DEMO_V1_1.brd` in the user-provided SVN directory
(r19018). M1/M2 remain reference-only outside the printed plate. Connector
and daughterboard geometry are not modeled. The four 3.3 mm rear plate holes follow
part 04's nominal 2.8 mm larger bores; the surrounding 5.5–6 mm circles are
boss outer diameters. The plate sits behind part 04 and its four clearance
holes align with the exposed larger bores. `BuildBackpack` checks the direction
of those bores and reads the live `part_04` assembly transform before exporting
the mount or updating Fusion. If the open design differs from the manifest,
rerun `ImportRescuer` first. The flat plate seats on four raised boss tips;
the 4 mm gap to the surrounding face is intentional.

The M3×6 screws enter the printed supports through the PCB. The actual
printed bore sizes, PCB connector and daughterboard clearances, and screw
engagement remain unverified. The 160 g combined mass and 80/80 g
plate/board split in MJCF remain provisional.

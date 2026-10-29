# Fusion designs

`Rescuer_Printed_Assembly.f3d` is the first assembly reference, created from
the user's 3MF printed components. It is saved in the Fusion cloud project
`Rescuer_Backpack` and exported here for local reproducibility. Individual
components remain separate mesh bodies in Fusion; the assembly positions are
visual estimates guided by `robot.xml`, not manufacturing datums or joints.
Part 01 is used twice at the ankle bearings, matching the print-build quantity;
its axial insertion depth and flange direction still need physical verification.
Part 05 is the battery-box backplate. Its rear extent is aligned 0.2 mm behind
that of printed battery cage part 04; the backpack box sits behind
part 05. Its exact screw alignment still needs physical verification.

To rebuild it, run `uv run --frozen python cad/tools/prepare_assembly.py`, then
in Fusion open **Utilities → Scripts and Add-Ins** (`Shift+S`), add the
`cad/fusion/ImportRescuer` folder if needed, and run `ImportRescuer`. The script
reuses an open complete assembly, or creates a new one, then saves it to the
Fusion project and exports the local `.f3d` file.

`BuildBackpack` adds an editable rear-open box and a board-size reference to
this assembly. The box is 130 × 150 × 30 mm outside, with a 124 × 144 mm cavity
for the 120 × 140 mm board orientation. Its four 2.2 mm M2 clearance holes use
the 47.104 × 33.40 mm pitch measured from the printed part-05 backplate. The
local STL is `backpack/Rescuer_Backpack_Box.stl`; use millimeters when slicing.
To add it to a fresh Fusion assembly, open the assembly, add the
`BuildBackpack` script folder through **Utilities → Scripts and Add-Ins**, then
run `BuildBackpack`. In the current assembly, edit its sketches and extrusions
directly in Fusion; rerunning the script updates its mounting position without
overwriting the existing box geometry.

The board thickness, connectors, retention method, and screw engagement must
be checked on the physical parts before this becomes a production enclosure.
The 160 g box-plus-board mass in MJCF is user supplied; its 80/80 g distribution
is a provisional inertia estimate until both pieces are weighed separately.

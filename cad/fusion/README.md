# Fusion designs

`Axeva_Printed_Assembly.f3d` is the first assembly reference, created from
the user's 3MF printed components. It is saved in the Fusion cloud project
`Axeva_Backpack` and exported here for local reproducibility. Individual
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
`cad/fusion/ImportAxeva` folder if needed, and run `ImportAxeva`. The script
reuses an open complete assembly, or creates a new one, then saves it to the
Fusion project and exports the local `.f3d` file.
When an existing assembly has stale part 04/05 poses, the importer replaces
only those two mesh occurrences. Their new local transforms are saved with the
cloud design; a root-context transform override alone did not survive reopen.

`BuildBackpack` exports two separate PLA print parts. `Axeva_Backpack_Box.stl`
has a 102 × 95 × 3 mm plate and AX650N M3/M4 posts at local (±36, +46) mm.
The entire former lower-edge cradle group, including its two columns, shelves,
and outside lips, is removed to leave space for a camera sensor. The lower
print part's bounding box is 102 × 95 × 47 mm.
`Axeva_Upper_Bracket.stl` is a separate 106 × 139 × 40 mm stepped fork.
Its screw face extends downward to the mounting plate's lower edge at
Y = −38 mm. The main foot spans 54 × 92 mm at Y = −38–54 mm,
with a flat print-bed face at Z = 7 mm. A 1 mm deep PCB-side step
at Y = −18–38 mm leaves a 1 mm floor (Z = 7–8 mm) behind UnoQ.
The screw seats, riser roots, and bottom band retain their 2 mm thickness.
The bottom band at Y = −38–−18 mm widens to 80 mm to recover print
stability after thinning; its top edge is 1.46 mm below the UnoQ PCB.
The capacitor is absent from the PCB model, so this initial 1 mm recess
requires a physical fit check. Three Ø15 mm post reliefs (including open edge slots)
clear the Ø13 mm UnoQ posts. The two lowest screw-access holes at
Y = −25.453 mm are Ø10 mm; the upper two edge openings remain Ø8 mm.
These give access to the part 04 mounting screws. Both parts' AX650N posts
are 5 mm longer than the previous 42 mm support-height revision.
Two 10 mm wide risers join the foot to the rear web at
Z = 27–30 mm; a crossbar at Y = 55–62 mm reaches Z = 33–36 mm. Above
Y = 60 mm, only 16 mm wide side rails reach M5/M6; the center stays open
for the head. The AX650N underside is at Z = 47 mm, leaving 11 mm above
the crossbar and 17 mm above the rear rails. The M5/M6 board holes remain
at (±45, +93) mm. Two M3×6 screws pass through the bracket's Ø3.4 mm
anchor holes into Ø2.9 mm PLA pilots at (±12, +48) mm. Ø8 mm vertical
access holes above the screws provide a screwdriver path. All four AX650N
PCB supports end at Z = 47 mm and use Ø2.9 × 5 mm blind pilots for
M3×6 screws; the 1.6 mm PCB leaves about 4.4 mm screw engagement.
M1/M2 stay reserved for the RX DPHY adapter. The main plate remains 95 mm
high. The user's later request for a long printing foot increases the upper
part's local Y span to 139 mm, superseding its earlier 100 mm print-height cap.

For printing the upper support, put the extended screw face on the bed
(local −Z side, then drop the model to the build plate). The nominal contact
area after cutouts is 4,985.3 mm². With uniform solid density, the exported
STL's center of mass is at local (−0.068, 52.123, 25.106) mm: its projection
is 1.88 mm inside the nearest support-polygon edge after restoring 47 mm
posts (the previous 42 mm revision had 4.73 mm margin). The former 54 × 12 mm
face left the projection 10.35 mm outside. This checks static geometry;
infill, bed adhesion, and printer motion still affect printing. Enable slicer
supports under the suspended upper rails and rear web. This extension is a
permanent part of the support, not a removable raft.

`BuildBackpack` restricts each extrude cut to bodies in its own component.
It also checks that building the child components does not change the parent
mounting plate's solid volume or split it into several bodies.

The AX650N PCB is restored to 47 mm rearward of the plate datum, 5 mm farther
back than the previous 42 mm revision, and its USB edge faces
upward. Its local Y offset is +30 mm. The two upper bracket anchors and the
remaining supports are trial-fit features: check real PCB components, the RX
DPHY board, camera sensor space, and screw access before using them.
The fork and AX650N board still require a head sweep check over the
intended joint range. With other joints at zero, a sampled MJCF head-mesh
vertex first enters the restored AX650N board envelope at `neck_pitch = +1.003`
rad on a 0.001 rad grid; at +1.0472 rad, 94 sampled vertices lie inside the
1.6 mm board box. The unchanged printing foot also has sampled head vertices
inside solid material at +0.8 rad. The modeled joint limit is +1.047 rad.
These vertex samples establish interference,
but do not measure full surface clearance. Do not use the full positive neck
range on hardware until the board/head geometry or motion limit is revised.
The UnoQ PCB plane stays at Z = 18 mm, leaving 29 mm
between PCB planes. Its components and connectors are omitted from the light
Fusion reference, so this spacing does not establish assembled PCBA clearance.

ArduinoUnoQ V1.1 is shown between the plate and AX650N. The default reference
is its measured 68.582 × 53.343 × 1.6203 mm PCB outline, flipped about its
two-hole side so its pins face outward. The two-hole locations remain the
same as a set; the single-hole post moves from local (19.051, −24.1311) to
(19.051, +34.2635) mm. The hole pattern comes from the V1.1 plated-drill
file. The UnoQ board plane stays at local Z = 18 mm; three Ø13 mm PLA
supports seat under the PCB and have Ø2.9 × 5 mm pilots for M3×6 screws. The
user confirmed the screws pass through the physical UnoQ board. The full V1.1
PCBA STEP resides in the sibling `xgoduck_hardware` checkout. Importing that
large STEP stalled Fusion during this revision, so `uno_step_import` is false
by default. The simplified reference omits UnoQ connectors and tall parts.
Two additional reference bodies show 60 × 20 mm external devices inserted at
AX650N USB-A J16 and USB-C J17, as located in the supplied Allegro PCB file.
Their footprint centers project to local X = −33 and −16 mm; both bodies run
60 mm upward from the USB board edge (local Y = +98 to +158 mm). The
unspecified device thickness is modeled as
10 mm for visualization only. With both devices 20 mm wide, their plan views
overlap by 3 mm; check actual plugs, housings, and any offset adapters before
assuming simultaneous insertion. These bodies are separate references and
are excluded from the printed and MJCF mesh STLs; MJCF uses simple visual boxes.
The 100 × 136 × 1.6 mm PCB reference shows all six Ø4.0 mm plated mounting
holes from `AX650N_DEMO_V1_1.brd` in the user-provided SVN directory
(r19018). M1/M2 remain reference holes without printed supports; M3–M6 now
use the two-part printed mount.
The user's RX DPHY daughterboard attaches at AX650N M1/M2 through separate
metal standoffs; its geometry and connectors are not modeled. The four 3.3 mm
rear plate holes follow
part 04's nominal 2.8 mm larger bores; the surrounding 5.5–6 mm circles are
boss outer diameters. The plate sits behind part 04 and its four clearance
holes align with the exposed larger bores. `BuildBackpack` checks the direction
of those bores and reads the live `part_04` assembly transform before exporting
the mount or updating Fusion. If the open design differs from the manifest,
rerun `ImportAxeva` first. The flat plate seats on four raised boss tips;
the 4 mm gap to the surrounding face is intentional.

Run `BuildBackpack` from **Utilities → Scripts and Add-Ins** on the saved
`Axeva_Printed_Assembly` Fusion design. It exports both print STLs, their MJCF
visual mesh copies, and the local F3D archive after saving the cloud design.
The actual printed pilot fit, RX DPHY/UnoQ connector clearance, screw access,
moving-head clearance, and assembled stiffness still require physical checks.
`robot.xml` scales both STLs by 0.001. Its combined backpack inertia is
calculated from the two print meshes, the AX650N box, and the UnoQ box.
The provisional 190 g comprises 80 g for both printed parts (allocated by
their mesh volumes), 80 g for AX650N, and the user-assumed 30 g for UnoQ.
UnoQ is approximated as a uniform 68.582 × 53.343 × 1.6203 mm box centered
at local (0, 10.1324, 17.18985) mm. Its mass is included once in the existing
`backpack` inertial, using mass-weighted COM and the parallel-axis theorem;
the visual envelope does not add another 30 g. The combined COM is now
(−0.396392545, 28.437058589, 29.419055199) mm in the backpack frame.
`layout.json` records all three mass assumptions, and
`uv run --frozen python scripts/check_model.py` verifies their sum against
the compiled MJCF. CAD/STL export alone does not recalculate XML inertia.
RX DPHY and USB device masses remain excluded; weigh the assembled stack
before treating training dynamics as hardware-matched.

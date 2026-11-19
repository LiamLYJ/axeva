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

`BuildBackpack` exports one PLA print part, `Axeva_Backpack_Box.stl`.
The plate outline remains 102 × 100 mm: local X = −51–51 mm and
Y = −43–57 mm. In the bottom 20 mm (Y = −43–−23 mm), only the two
25 mm-wide side strips are shifted 16 mm rearward. Their local bounds are
X = −51–−26 mm and +26–+51 mm, Z = 16–19 mm. The central 52 mm,
X = −26–+26 mm, remains at its original Z = 0–3 mm mounting plane.
Local +Z points toward the robot's rear; no section moves vertically upward.

Each side strip connects to the upper plate with one continuous 25 mm-wide
step occupying Y = −23–−19 mm, Z = 0–19 mm. The former three separated
webs, central rearward bridge, and separate screw-seat pads are removed.
The step ends 3.5835 mm below the lowest UnoQ post root.
The fixed center plate retains the battery screw seats and access space;
the near-step screw at X = −19.056 mm remains 6.944 mm from the nearest
side step, leaving 1.944 mm beyond its 5 mm access radius.

AX650N M3/M4 posts at local (±36, +46) mm still end at Z = 47 mm and
use Ø2.9 × 5 mm blind pilots for M3×6 screws. UnoQ's placement, three
posts and capacitor relief also remain unchanged. The complete printable
part's bounding box is still 102 × 100 × 47 mm.

Two Ø4 mm through holes at local (±45, −33) mm remain aligned with the
AX650N M1/M2 projections, now passing through Z = 16–19 mm. Each hole
leaves 4 mm to its nearest side edge and 8 mm to the lower edge. The nominal
spacer seat-to-seat distance decreases from 44 mm to **28 mm**, between
the shifted plate surface at Z = 19 mm and AX650N underside at Z = 47 mm.
Account for the actual RX DPHY stack, nuts, washers, and spacer seating when
choosing the final hardware. The cloud revision for this change is
`Axeva_Backpack / Axeva_Printed_Assembly_Leg_Clearance`.

The entire separate M5/M6 upper bracket, including its printing foot,
risers, rails, and the two mounting-plate anchor bosses, is removed.
This removes the bracket structure obstructing the UnoQ H2 header;
actual plug and cable insertion clearance still requires a physical check.
The former lower-edge cradle group also remains absent to leave space for
the camera sensor. With local Z = 0 on the print bed and the posts upward, the rear-offset
side strips are overhangs: enable slicer supports beneath them and inspect
the slice preview. The model remains one connected printable part.

`BuildBackpack` restricts each extrude cut to bodies in its own component.
It also checks that building the child components does not change the parent
mounting plate's solid volume or split it into several bodies.

The AX650N PCB is restored to 47 mm rearward of the plate datum, 5 mm farther
back than the previous 42 mm revision, and its USB edge faces
upward. Its local Y offset is +30 mm. The printed posts and metal-spacer
interface are trial-fit features: check real PCB components, the RX
DPHY board, camera sensor space, and screw access before using them.
The AX650N board still requires a head sweep check over the
intended joint range. With other joints at zero, a sampled MJCF head-mesh
vertex first enters the restored AX650N board envelope at `neck_pitch = +1.003`
rad on a 0.001 rad grid; at +1.0472 rad, 94 sampled vertices lie inside the
1.6 mm board box. The modeled joint limit is +1.047 rad.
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
user confirmed the screws pass through the physical UnoQ board. The upper-right
single-hole support now has its lower-left quadrant (local -X/-Y, as viewed
in IMG_7511) removed over the top 5 mm, Z = 11.3797–16.3797 mm, for the
capacitor identified in the physical assembly. Its other quadrants retain
the original seat height and its root remains Ø13 mm. This full quarter cut
opens 90 degrees of the Ø2.9 mm pilot wall over the 5 mm engagement depth;
screw retention and actual capacitor clearance still require a print-fit check.
The upper support and its anchor bosses have now been removed from the H2
header area. The full V1.1 PCBA STEP resides in the sibling
`xgoduck_hardware` checkout. Importing that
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
(r19018). M3/M4 use printed posts; M1/M2 align with the new mounting-plate
through holes for metal spacers. M5/M6 have no printed upper support.
The user's RX DPHY daughterboard also attaches at AX650N M1/M2 through metal
standoffs; its geometry and connectors are not modeled. The four 3.3 mm
rear plate holes follow
part 04's nominal 2.8 mm larger bores; the surrounding 5.5–6 mm circles are
boss outer diameters. The plate sits behind part 04 and its four clearance
holes align with the exposed larger bores. `BuildBackpack` checks the direction
of those bores and reads the live `part_04` assembly transform before exporting
the mount or updating Fusion. If the open design differs from the manifest,
rerun `ImportAxeva` first. The flat plate seats on four raised boss tips;
the 4 mm gap to the surrounding face is intentional.

Run `BuildBackpack` from **Utilities → Scripts and Add-Ins** on the saved
`Axeva_Printed_Assembly` Fusion design. It exports the mounting-plate STL,
its MJCF visual mesh copy, and the local F3D archive after saving the cloud design.
The actual printed pilot fit, RX DPHY/UnoQ connector clearance, screw access,
moving-head clearance, and assembled stiffness still require physical checks.
`robot.xml` scales the mounting-plate STL by 0.001. Its combined backpack
inertia is calculated from that print mesh, the AX650N box, and the UnoQ box.
The remaining print mesh has volume 56283.71823271 mm³. Its provisional
53.810369403 g estimate preserves the previous effective print density:
80 g / (52941.94913176 + 30735.18426488) mm³ =
0.0009560556958946904 g/mm³. This is an estimate carried forward from the
previous two-part mass budget, not a measured PLA material density.
With 80 g for AX650N and the user-assumed 30 g for UnoQ, the combined
provisional mass is 163.810369403 g.
UnoQ is approximated as a uniform 68.582 × 53.343 × 1.6203 mm box centered
at local (0, 10.1324, 17.18985) mm. Its mass is included once in the existing
`backpack` inertial, using mass-weighted COM and the parallel-axis theorem;
the visual envelope does not add another 30 g. The combined COM is now
(-0.464315879, 22.525676576, 30.077484719) mm in the backpack frame,
with inertia recomputed for the 20 mm-high side-stepped regions and board masses.
Raising the step from 15 to 20 mm preserves the solid volume and mass; it changes
the center of mass and inertia because more of the lower plate lies rearward.
`layout.json` records all three mass assumptions, and
`uv run --frozen python scripts/check_model.py --training-scene` verifies their sum
against the compiled MJCF and checks both registered train/play scenes against
the same backpack mesh, pose and inertia. CAD/STL export alone does not recalculate XML inertia.
Unmeasured metal spacers, RX DPHY, and USB device masses remain excluded;
weigh the assembled stack before treating training dynamics as hardware-matched.

`backpack/validation.json` records the native solid bounds, cylinder locations,
and export method. If Fusion raises an internal STL-export validation error,
`BuildBackpack` uses Fusion's own mesh calculator at 0.01 mm surface tolerance
and writes a millimeter STL; the CAD and simulation copies are identical.

The 2026-11-18 side-strip change is a dimensioned clearance revision, not a
full-range clearance pass. The preceding full-width step was checked as follows;
this narrower revision has not had a new full motion sweep. A targeted recheck
of both the earlier 15 mm-high side-only STL and the current 20 mm-high
revision at the two 30° hip / 20° knee rearward poses found
lower-strip/lower-leg triangle crossings on both sides. Offline triangle intersection checks still found
lower-strip/lower-leg surface crossings at left hip_pitch=+30°, knee=−20°
and right hip_pitch=−30°, knee=+20°; other joints were neutral. A left
hip_pitch=+40°, knee=0° sample also crossed. These use the current MJCF visual
meshes and model joint coordinates, not calibrated hardware encoder angles.
Do not infer full backward-leg clearance from the static Fusion assembly;
review the intended working poses and physical geometry before final printing.

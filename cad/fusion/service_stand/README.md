# Battery service stand

Removable CAD/printing accessory for holding Axeva under the hard battery case.
It is not included in the MJCF, simulation assets, or training tasks.

Print **Axeva_Battery_Service_Stand.stl**: one connected body, in millimetres.
The STL has its flat base at Z=0. The matching F3D contains editable Fusion
features. `Axeva_Assembly_With_Service_Stand.f3d` includes the robot for fit review.
The main `../Axeva_Printed_Assembly.f3d` and the open Fusion design also include
the removable stand component.

## Geometry

- Overall envelope: 165 × 172 × 99.71 mm.
- Base: 6 mm thick, with an open area below both feet and a front tie connecting
  the two runners into a closed frame.
- Rear column: 16 × 32 mm; cantilever arm: 28 mm wide, 11.5 mm thick.
- Central triangular brace: 10 mm thick, approximately 54 × 59.21 mm in side
  profile. It transfers arm bending load into the rear column without placing
  a full-height column between the feet.
- Battery bearing pad: 11 × 28 mm, 85.89 mm above the table. Front and rear stops
  limit pitching; the gap beneath the mounting plate avoids its lower edge.
- A 6 × 3 mm transverse opening beneath the pad accepts a small retaining tie.
- Current printed-sole clearances: left 20.76 mm, right 20.00 mm. These values
  describe the current CAD pose, not every possible leg position.

## Printing and assembly

Suggested starting settings for PLA: 0.2 mm layers, 5 walls, 30–40% infill,
5 top/bottom layers. Print with the broad base flat on the bed and enable
supports beneath the arm and stops. Remove supports fully before fitting the
battery and mounting plate. Settings are a starting point, not a load rating.

Seat the hard battery case on the small central bearing pad. The stops should
locate the assembly without forcing the battery. Use a soft retaining tie for
lateral security; route it away from wiring and moving joints. A thin non-slip
pad can improve grip but increases the nominal foot height by its thickness.

Inspect fit and stability on the real assembly before powered leg movement.
The printed brace improves stiffness; it is not proof against arbitrary pushes
or violent motion. Full joint-limit clearance and dynamic loads are not certified.

## Checked on 2026-11-16

The exported STL is watertight, consistently oriented and one connected solid.
Its dimensions and volume match Fusion. The final 10 mm brace passed 500 seeded
reference-model pose samples with hip yaw/roll within ±10° and hip pitch, knee
and ankle within ±20°. This is a bounded geometric check, not proof over the
continuous workspace. Inward hip yaw near 25° can still reach the bearing arm.
`validation.json` records the results and final STL hash. The robot XML, scene
XML and simulation backpack mesh retained their pre-task SHA-256 hashes.

## Rebuilding

In Fusion, open the intended `Axeva_Printed_Assembly`, then run
`../BuildServiceStand/BuildServiceStand.py` from Scripts and Add-Ins. The script
checks the measured battery and sole pose, replaces only its named stand
component, verifies existing occurrence transforms, and saves the CAD/print
outputs. `dimensions.json` records the construction dimensions and coordinate
transform. Detailed inspection data goes under the repository's ignored
`tmp/service_stand/` directory.

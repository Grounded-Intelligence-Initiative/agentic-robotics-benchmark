# The fan station: the tee, its valves, the duct and its quick coupling, the ventilation doors

Positions are relative to the tee's drawing position (`cell.mine("survey")` `fan_station.tee`), x east, y north, z
up from the floor; each item stands within the installation tolerance (0.15 m) of the drawing.

## The tee

The two fans' outlets join in a Y collector into the tee at (0, 0, 0.80). The tee's north branch carries the duct
valve and the quick coupling (the duct leaves north); its west branch carries the bypass valve, which blows back into
the intake. Both valves are gate valves worked by handwheels on their west side, facing the walkway:

| valve | handwheel centre (relative to the tee) | its body |
|---|---|---|
| duct valve | (-0.59, +0.62, 1.10) | on the north branch, 0.86 m across |
| bypass valve | (-0.61, +0.30, 1.16) | on the west branch, 0.60 m across |

**Handwheels**: rim 286 mm across (its grip circle 0.143 m from the axis; twelve grip points round it), the axis along x
(east-west); 10 turns from fully open to fully closed; **clockwise seen from the west (the walkway) closes**; friction
about 2.5 N m (17 N at the rim). Each valve has an opening scale (0 to 10 turns closed) and a label (DUCT VALVE / BYPASS VALVE,
OPEN <- -> CLOSE). As the episode starts both are as the stoppage left them: the duct valve open, the bypass closed.

**Flows** (for planning the discharge; the fan's characteristic and the network's resistances, SI units: p in N/m2, Q
in m3/s, R in N s2/m8, p = R Q^2):

* the fan: stage 1 p = 2340 - 40 Q^2, stage 2 p = 6200 - 36.9 Q^2 (Q the fan's total flow);
* the duct branch: R_duct = 0.2553 x (heading length + 40 m) (the duct's length plus its fittings) plus the duct valve's
  resistance 20 x (1 / v^2 - 1), v its opening fraction (v = 1 - turns closed / 10; at least 0.03);
* the bypass branch: 12 + 2 x (1 / v^2 - 1) with its opening v; a closed bypass passes nothing;
* the two branches in parallel against the fan; the duct leaks 3 % of its flow on the way, the rest reaches the face.

## The duct and its quick coupling

The flexible duct (800 mm across, yellow, anti-static and flame-retardant) runs from the tee's coupling north and up to its
messenger wire (2.7 m axis height), along the crosscut through rigid sections in the two door walls, across the return
roadway, then along the heading's north roof corner to 4.5 m from the face. The KJ's duct sensor (on the duct in the
intake) shows flow / no flow.

The coupling at the tee's north outlet, (0, +1.25, 0.80): the outlet's fixed spigot and, on the duct's end, a rigid
ring (850 mm across, 2.0 kg) with a grab handle on its rim at the 10 o'clock position seen from the duct's side looking
south (its west upper quarter: 0.47 m from the axis, 30 degrees above the horizontal), a bar 28 mm across along the axis
on two posts. When the duct has come off (cause C) its end hangs from the duct's suspension about 0.25 m north of the
spigot and 0.08 m low, its axis tipped 6 degrees down; the suspension carries the ring's weight while it is guided by
hand. Pushed square onto the spigot (within 10 mm of the spigot's axis, within 3 degrees, home within 12 mm) it
engages; turned 15 degrees or more about its axis while engaged it locks. Let go before it locks, it swings back to
hanging from the duct.

## The ventilation doors

The crosscut (4.0 m wide, 3.0 m high, y = -2 to +2) joins the intake (west) and the return roadway (east). Two door
walls (non-combustible, 0.6 m thick) stand across it at x = -19.6 (door 1, the intake side) and x = -12.6 (door 2,
the return side), each with a doorway 1.6 m wide and 2.2 m high centred on y = 0 and a single steel leaf hinged on its
north jamb that swings open towards the intake (west). Each wall has a pull-lever switch on each face, on the south
side of the doorway (0.35 m south of it, 1.25 m up): a short lever hanging down 0.18 m to its grip; pull its end 25
degrees (the lever swings in the vertical plane along the crosscut) and let go. The door opens (4 s), stays open while
anyone is in its doorway (1.3 m either side of the wall), and closes (4 s) 6 s after the doorway is clear. Its safety
sensor watches the leaf's swing on the intake side (1.54 m about the hinge, plus 0.35 m): with someone in it the door
does not start opening, stays open, and opens again if it was closing. The interlock: a door opens only while the
other door is shut; both open at once never happens. The walls also carry the
duct's rigid sections overhead.

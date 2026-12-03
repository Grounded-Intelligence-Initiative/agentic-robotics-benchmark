# District 3105: the plan

The mine frame: x east, y north, z up from the floor (metres); the heading's mouth at (0, 0). What is fixed for every
episode is below; what each heading has of its own (its length, the distribution point's chainage, the fan station's
and the substation's places, the sensors', switches' and outlets' places) comes from the episode's drawing:
`cell.mine("survey")` and `cell.mine("plan")` (`services_api.md`). The equipment stands within 0.15 m of its drawing
position (its yaw exact). `district_plan.png` is the drawing of one heading of the mine, as an example.

## Roadways

| roadway | x | y | width x height | notes |
|---|---|---|---|---|
| the district intake | -31.4 to -26.6 | -75 to +60 | 4.8 x 3.2 | fresh air flows north; the lamps always on |
| the crosscut | -26.6 to -4.6 | -2.0 to +2.0 | 4.0 x 3.0 | two door walls (below); the duct passes through it |
| the district return | -4.6 to 0.0 | -40 to +110 | 4.6 x 3.0 | return air flows north; its lamps on R2 |
| the 3105 heading | 0 to L (150 - 250) | -2.4 to +2.4 | 4.8 x 3.2 | driven east; the face at x = L |
| the substation chamber | -37.4 to -31.4 | sub_y - 4 to sub_y + 4 (sub_y -38 to -30) | 6.0 x 8.0, 3.4 high | off the intake's west rib |
| the distribution point's niche | x_pd to x_pd + 13 (x_pd 30 to 60) | +2.4 to +4.6 | 2.2 deep, 2.9 high | off the heading's north rib |

**The door walls** (0.6 m thick) across the crosscut at x = -19.6 (door 1) and x = -12.6 (door 2), each with a 1.6 x
2.2 m doorway centred on y = 0 (`equipment/fan_station.md`).

## Equipment (drawing positions; the services give each episode's values)

* **The fan station**, on the intake's east rib at y = fan_y (-15 to -10): the main fan (x -28.1) and the standby
  (x -27.25) on stands, axes 0.78 m up, blowing north into the tee at (-27.65, fan_y + 3.0); the duct's quick coupling
  1.25 m north of the tee; the dual-fan starter at (-27.15, fan_y - 5.5) facing west; the KJ outstation on the rib at
  (-26.95, fan_y - 7.4), 1.1 m up; the fan management board.
* **The substation**: three PJG cabinets on the chamber's west side facing east, F0 the middle one at (-36.75, sub_y).
* **The return roadway**: the mixing point's roof hook at (-2.23, 15.0), its catch 2.765 m up; R1 (the pump's starter)
  at (-0.45, y_r1) (y_r1 38 to 46) and R2 (the lighting unit) at (-0.45, y_r2) (y_r2 50 to 58) on the east rib facing
  west; the sump pump 2 m north of R1; the measuring station with T_R 65 to 80 m north of the mouth.
* **The heading**: the belt (DSJ80) on the south side from its drive (x 16 to 24) to its tail (L - 28); the bridge
  conveyor (L - 30 to L - 12) and the roadheader at the face (L - 9 to L, cutter head down at the face); the spray pump
  (L - 24); the duct in the north roof corner (axis y = +1.85, 2.70 m up) to 4.5 m from the face; the compressed-air
  (1.20 m) and water (0.90 m) mains on the north rib with the air outlets every 50 m from x = 25 (none in the niche);
  T2 (x 10 to 15) and T1 (L - 5 to L - 3) on the south side under the roof, the CO sensor 1.2 m in-by T2; water barriers;
  the mileage boards every 50 m on the south rib.
* **The distribution point**: in the niche, fronts facing south into the heading, west to east at x_pd + 0.9 + 1.25 i:
  KBZ1, KBZ2, QBZ_BELT, QBZ_AUX, ZBZ_LIGHT; the mobile substation at x_pd + 8.2 (3.9 m long); the two ejectors in
  the east bay at x_pd + 11.6 (0.7 m apart); fire extinguishers, the sand box; the power board.
* **The roof cavities**: old roof falls, 3 to 6 m long, 2.4 to 3.6 m wide, 1.0 to 2.5 m high, anywhere from
  60 m in-by the mouth to 30 m out-by the face (not at the distribution point); the drawing does not show them (they are
  supported with timber cribs; look up).
* **The robot** starts in the intake, west side (x about -28.8), 45 to 62 m south of the crosscut.

## Switches and their loads (the plan's 20 m checks)

| switch | where | loads (the places within 20 m of which methane is checked) |
|---|---|---|
| F0 | the substation | the mobile substation (the transformer) at the distribution point |
| KBZ1 | the distribution point | QBZ_BELT, QBZ_AUX, ZBZ_LIGHT (in the niche) |
| KBZ2 | the distribution point | the roadheader (L - 6) |
| QBZ_BELT | the distribution point | the belt drive (x_belt_drive, -1.6) |
| QBZ_AUX | the distribution point | the bridge conveyor (L - 18, -0.9), the spray pump (L - 24, -1.6) |
| ZBZ_LIGHT | the distribution point | the heading's lamps (x_pd + 5, +1.8) |
| R1 | the return roadway | the sump pump (-1.0, y_r1 + 2) |
| R2 | the return roadway | the return roadway's lamps (-2.3, y_r2) |

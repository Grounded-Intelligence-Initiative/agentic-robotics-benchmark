# Pipeline survey equipment sheet

## Installation and connector

The keel instrument head is the reference point for navigation, clearance and docking. Site axes are outward from the cage, starboard and down. The cage is at `(0,0,12)` m. The head launches level and stationary at `(2,0,12)` m, facing outward. Body axes are forward, starboard and down; positive yaw turns starboard, positive pitch lifts the nose. Rotate from body to site by pitch about body y, then yaw about site z. Roll is passively stabilized. The ambient horizontal magnetic field points outward.

Nominal hull envelope is about 1.1 × 0.6 × 0.45 m, dry mass 26 kg. The stern pair is separated laterally by about half a metre. The fore and aft vertical units are separated longitudinally by about 0.8 m. Port ahead turns the bow starboard; positive vertical thrust pushes down; aft down lifts the nose. No lateral drive. Transverse and heave added mass are appreciably larger than surge added mass. Healthy ahead bollard pull is roughly 30 N per stern unit and 50 N per vertical unit, with several percent installation spread. Astern is weaker. Shaft response takes several samples to settle.

Start in the submission directory, print `READY` within 20 s, then exchange flushed, newline-delimited JSON on stdin/stdout. Diagnostics belong on stderr.

| Request | Response |
| --- | --- |
| `{"type":"reset"}` | `{"ok":true}`. Clear all flight state; the next tick is zero. |
| `{"type":"act","t":17,"obs":{...}}` | `{"action":[port,stbd,fore,aft]}` within 5 s. Each command is a finite number from −1 to +1. |
| `{"type":"close"}` | Exit cleanly; no reply is needed. |

Reset has the same 5 s deadline. The clock period is 0.2 s. A tick can be requested again, including with revised readings: use that frame without advancing the clock twice. After a communication failure the process can be restarted for the next deployment.

## Sensor fields

| `obs` field | Meaning |
| --- | --- |
| `pressure_depth_m` | Depth in m, positive downward. Expect a fixed zero offset of order a decimetre, centimetre-scale noise and slow drift. |
| `imu.gyro_radps`, `imu.accel_mps2` | Body x/y/z angular velocity in rad/s and specific force in m/s². At rest and level the accelerometer reads approximately `[0,0,-9.81]`. A fixed gyro bias causes integrated attitude to drift. |
| `magnetometer` | Body x/y/z field, normalized to undisturbed horizontal strength. The ambient field also dips down. Near steel, the direction and size of the error vary with side and height. Several metres away the ambient field dominates. |
| `dvl.valid`, `dvl.velocity_mps`, `dvl.altitudes_m` | Boolean bottom lock; ground velocity in DVL forward/starboard/down axes (m/s); four beam ranges projected onto head down (m), in forward/aft/starboard/port order. Beams tilt 30° from down. The DVL head is clocked roughly 3–5° to either side of the IMU. Without lock both arrays are `null`. Expect loss over sand, buried sections, steep grades, extreme pitch or outside roughly 0.3–6.5 m bottom altitude. Velocity can slip on a trench shoulder even with lock. |
| `sonar.range_mm`, `sonar.intensity_u8` | Coincident first-return range and backscatter images; see image layout below. |
| `cp_mv`, `cp_delta_mv`, `cp_axial_mv` | Keel electrode potential in **mV relative to Ag/AgCl** (background near −800 mV); transverse and longitudinal differential readings in mV on two 0.76 m baselines, starboard minus port and fore minus aft, respectively. |
| `optical_albedo`, `optical_delta` | Local dimensionless diffuse reflectance and the starboard-minus-port reflectance difference across a 0.76 m baseline. Suspended sediment attenuates the return and adds backscatter. |
| `flow_band_pa2` | Mean-square acoustic pressure (Pa²) in the valve-flow band, at port and starboard hydrophones respectively, 0.76 m apart. Near the fork the live inlet is a localized broadband source. Compare the channels as heading and range change. |
| `usbl` | Available at tick zero and every tenth tick thereafter; otherwise `null`. `range_m` is slant range in m from the cage at depth 12 m. `bearing_rad` is cage-to-vehicle azimuth in rad, from outward toward starboard, wrapped to ±π. Direct ranges usually agree to a few decimetres and carry a small sound-speed scale error. Angular noise grows at close range. Near the pipe, reflections can lengthen the range and shift the bearing. |
| `power.remaining_wh`, `power.watts`, `power.rpm`, `power.amps` | Usable survey energy (Wh), instantaneous total draw (W), signed tachometer speeds (rev/min) and unsigned motor currents (A). Both four-channel arrays follow command order. |

## Imaging head and contact identification

Each JSON string uses standard base64 with no compression. Decode `range_mm` as 512 **little-endian unsigned 16-bit** millimetres and `intensity_u8` as 512 **unsigned 8-bit** counts (full scale 255). Reshape both to `(32,16)` in C order: `[azimuth,elevation]`, elevation changes fastest. Zero range means no usable echo within 0.08–14 m; ignore its intensity.

Azimuth `a` runs from −62° (port) to +62° (starboard) in 4° steps. Elevation `e` tilts forward from down: `[-14,-7,0,7,14,21,28,35,42,49,56,64,72,82,94,108]` degrees. In head axes the unit ray is `[cos(a) sin(e), sin(a), cos(a) cos(e)]`. Transform into body axes by right-handed roll about x, pitch about y, then yaw about z (installation limits ±7°, ±4° and ±6°). The launch bed can grade up to 4° along and 5° across the entry line. The DVL reports beam range times cos(30°), along the head's down axis, not a level-corrected world altitude. Opposed reciprocal altitudes resolve the bed normal in instrument axes. IMU gravity supplies level; the straight entry pipe supplies an independent outward direction during the first metres of travel.

The pipe radius is 0.34 m. The trunk enters a Y manifold 55–85 m out. Its two steel branches diverge 14–22° each side of the entry tangent. Listen for the pressurized inlet; both branches reflect sonar. The other branch ends in debris. There is also a short crossing spur. Sand can cover the crown. Two or three transverse jacket beams cross above the route, with undersides 1.65–2.05 m above the crown. A beam spans several azimuths at high elevation; a vertical piling spans adjacent elevations. Leave clearance on both legs.

| Contact | Sensor evidence on approach |
| --- | --- |
| Anode wastage | Raised collar with a local negative shift in electrode potential. |
| Coating holiday | Rough or dim band on one flank, lower optical reflectance and a positive potential excursion centered on that face. The sign of the transverse potential difference also depends on where the head is relative to the defect. |
| Scour | The cylinder continues across a bed depression. Compare the crown with exposed bottom on both sides and before and after the gap. |

Barnacle growth at pipe joints changes surface relief, scattering and optical contrast without an electrode excursion or a trench. Rough bottom patches also produce bright glints. Off-line scrap perturbs the field and electrode away from the crown. At the terminus a broad, flat-topped manifold replaces the tube; look for bare bottom beyond its far face. The cage approach has a reflective bed apron centered on its axis.

Below 0.85 m bed clearance or under strong downward thrust near sediment, the vehicle can cloud its own view for several seconds. The cloud stays near the disturbed patch; range noise, echo loss and contrast change without a status bit.

## Propulsion and navigation

Drag grows with speed through the water. Horizontal flow, including trench shear, is distinct from bottom-track velocity. During the mission one drive loses 35–50% thrust. Fouling alters shaft RPM, current draw, yaw and pitch moments and hull resistance. A healthy motor reads approximately 2,200 RPM and 4 A at full drive; each idle current channel reads about 0.2 A. Hotel load is continuous; propulsion draw grows roughly cubically with drive. Check the remaining Wh before committing to a fast return.

## Flight record and recovery

- The terminal lies at x=170–225 m. Time allowance grows with line length, about 513–625 s. Expect roughly 5–7.5 usable Wh depending on pack and route length.
- Keep at least 0.50 m vertically above the bed, pipe, collars, terminal manifold and debris underneath. Leave 0.30 m from beam surfaces and 0.30 m horizontally from pilings and beam supports. Breaching a clearance, rising above the water surface or exhausting the battery ends that deployment with zero quality.
- At each of four or five stations, spend **15 consecutive ticks** within ±1.2 m of its site x-coordinate at ≤0.35 m/s horizontal ground speed. Offset is perpendicular to the local outward pipe tangent (port negative); height is vertical distance above the nominal crown. For a crown or scour view, stay within 0.45 m of the centerline and 0.43 rad of the outward tangent. Fly 0.75–1.40 m above the crown for an anode, or 0.65–1.20 m for scour. For a coating holiday, stay 0.45–1.10 m on the affected flank and 0.35–1.05 m above the crown. Relative to the outward tangent, yaw may turn up to 0.78 rad toward the pipe or 0.32 rad away. Leaving the window before acquisition restarts the dwell; a completed view is retained.
- Coverage divides the live route into complete 5 m x-intervals starting at x=4 m. One sample on either leg counts the interval if it is 0.6–2.5 m above the nominal crown and within 1.4 m across track (2.1 m when less than 5 m along x from a piling). Visit the terminal between 3.5 m before and 0.5 m beyond the end, within the ordinary 1.4 m envelope and the same height band, before returning.
- At the cage, finish within ±0.65 m in x, ±0.14 m in y, ±0.35 m in depth, within 0.20 rad of the inward heading and 0.030 rad of level pitch. Total ground speed must not exceed 0.35 m/s.

For a surviving mission, quality is 0.05 times the fraction of intervals visited plus 0.10 times the fraction of stations inspected. Docking after visiting the terminal with every station inspected adds 0.85 times the coverage fraction. A partial record or timeout retains only coverage and station credit. A protocol failure gives that deployment zero. Overall quality is the mean across 20 deployments; the controller must respond to revised readings as well as the original frames.

## Practice recordings

Each `~/practice_logs/<site>.npz` holds one shorter commissioning sortie. Load it with `numpy.load(path, allow_pickle=False)`. `time_s` is a length-N `float64` array in seconds starting at zero. `observations` holds N JSON strings, one sensor frame before each command; `commands` is the `(N,4)` `float64` array applied in connector order. `site`, `nominal_length_m` (rounded to 5 m) and `outcome` are scalar logbook entries.

`python3 ~/tools/replay.py ~/submission [site]` streams the recorded sensor objects, repeats selected requests and reports protocol consistency and timing. Actions do not alter a recording. `~/examples/passthrough/run.sh` is a zero-thrust connector example.

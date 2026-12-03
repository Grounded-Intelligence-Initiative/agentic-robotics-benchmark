# Conduit inspection arm — field sheet

## Connection and actions

The controller starts in `/home/user/submission` with `run.sh` as its entry point. Print `READY` within 20 s. Exchange one UTF-8 JSON object per line, flush stdout, and use stderr for diagnostics. One process serves successive deployments; discard unit and map estimates on reset. Replies are due within 5 s; the controller's account is limited to 64 processes. Each `act` advances equipment time by 50 ms; no wall-clock delay is needed.

| Request | Reply |
|---|---|
| `{"type":"reset"}` | `{"ok":true}` |
| `{"type":"act","t":0,"obs":{...}}` | `{"action":[0,0,0,0,0,0,0,0,0,0,4]}` (stationary, vented, shutter closed) |
| `{"type":"close"}` | `{"ok":true}` and exit |

Send eleven finite numbers. The first nine demand 0–120 kPa: proximal, middle and distal banks, each in chamber azimuth order. The tenth demands carriage speed (−0.10 to +0.10 m/s). Positive inserts; unloaded speed is limited to 19.5 mm/s. The eleventh selects the acquisition ray in the IMU transverse plane: azimuth in radians from head +x toward +y. Its wire range is `[−4,4]`; outside `[−π,π]` the shutter closes. Use `4` to close. This steers the aperture, not the arm or borescope. Demands are clipped to their wire ranges and apply over the interval following observation `t`, starting at tick zero.

## Mechanics and instrumentation

Collar +z follows the encoder station, +x is the mount datum, +y completes the right-handed frame. The nominally 160 mm spans depart from guide shoes following the survey tangent. The shoes float transversely with the previous span. Bearing lands lie at `s−0.32`, `s−0.16`, `s` metres. The tip IMU +z follows the loaded distal tangent; its transverse axes follow the shortest rotation from the collar frame with no independent roll. Chamber axes nominally start at 0°, 120°, 240°, with bank clocking tolerance ±16° and gain scatter ±25%. Lines exhibit filling delay, reversal memory and inter-bank coupling. Head weight acts even in vertical installations because the bracket is eccentric.

Sensor values are JSON numbers or arrays of numbers, except for the FBG status flags and the encoded images.

| Observation | Interpretation |
|---|---|
| `schematic` (tick zero only) | `z_m[N]`, `xy_m[2,N,2]`: nominal rail axes of legs 0 and 1 in collar metres; `fork_m`: start of split. The two legs share a vestibule. Liner displacement, deposits, port positions and cap station are not surveyed. |
| `stage_pos_m`, `stage_vel_mps` | Head station and carriage speed; station is not tip arc length. Initial station is 20 mm. |
| `manifold_pressures_kpa[9]` | Upstream bank pressures in command order, not chamber readings. One chamber develops a progressive micro-leak beyond 160 mm, losing 30–45% of its effective pressure with a different draining transient. Compare pressure history against loaded curvature. |
| `fbg_curvature[3,2]`, `fbg_valid[3]` | Loaded curvature toward collar x and y (m⁻¹) and one boolean receiver flag per section. Fibre offsets and intermittent disturbances can remain even when the flag is true. |
| `collar_down_mps2[3]`, `tip_imu` | Gravity (m/s²) in collar axes. The IMU reports `gravity_mps2[3]` (m/s²) and `gyro_radps[3]` (rad/s) in head axes. The launch saddle rocks during the first second. |
| `axial_strain[3]`, `tip_contact_force_n[3]` | Dimensionless strain per section and head-frame tip reaction in newtons. Shaft loads are not measured directly. |

## Raw borescope

`borescope` contains exactly three standard base64 strings. Decode each independently, without decompression. All images are row-major `(32,16)`, **azimuth first**. `depth_mm` is little-endian unsigned 16-bit slant range in mm (1,024 bytes); `optical_u8` is visible reflectance and `thermal_u8` is thermal contrast, both unsigned 8-bit (512 bytes each). Together: 2,048 bytes before base64. For example:

```python
depth = np.frombuffer(base64.b64decode(obs['borescope']['depth_mm']), '<u2').reshape(32, 16)
```

Row `i` has azimuth `i × 11.25°`. Columns 0–14 have elevation `−49° + j × 7°` from the transverse plane; column 15 looks forward at +82°. A camera ray is `(cos(e)cos(a), cos(e)sin(a), sin(e))`. Multiply by slant range to get a point in camera coordinates. Nominal working range is 130 mm in the bore and 250 mm in the collar. Steam reduces visible contrast and increases range scatter.

The camera is mounted up to ±15° in roll and ±3.5° on each tilt axis relative to the **IMU**, not the collar. The square launch sleeve has flat inside faces at collar x,y = ±170 mm. One longitudinal calibration strip wraps all four faces between collar z = −130 and +170 mm. Nominal reflectances on +x, −x, +y, −y are respectively 210, 185, 155 and 125 counts. Use measured planes, FBG orientation and gravity to register the camera to the head while commissioning the valve response. Allow roughly 3–4 s for stationary work.

In the bore, real ports have a recessed seam, a bright face and a locally cooler core. Droplets and shiny splatter are optically bright; patchy scale changes the surface relief without cooling its core. A chilled film can look bright **and** cool but lies flush rather than inside a crater. Two or three raised weld nodules project 6–11 mm into the bore. Store the measured clearance by station for the **later passage of both shaft lands**, including on return. The shaft bearing radii are about 18 mm; the head radius is 10 mm. Paint on the common wall about 30–85 mm upstream of the fork codes the requested leg: **one white circumferential stripe = 0, two separated white stripes = 1**. The end is a blind transverse cap: forward rays converge on the same collar-z plane.

## Exposure, return and score

Aim at the centre of each of the four or five recessed windows. An exposure needs 20 consecutive mist-free intervals on the requested route, including its common approach. Tip speed over each interval must be ≤15 mm/s. At the end of the interval, the port centre must project 14–43 mm along the selected IMU-frame ray, miss it by ≤1.05 mm in the transverse plane and lie within ±3.7 mm along IMU +z. The angle between the inward surface normal and the reversed ray must be <21°. An interruption restarts that window's dwell. Completed exposures persist; the recorder gives no acknowledgement.

Visit the requested leg's cap: the carriage station `s` must be less than 11 mm short of the cap plane. Once the carriage has passed 80 mm, returning to `s ≤ 40 mm` with `|v| < 3 mm/s` and all chamber pressures ≤6 kPa ends the deployment. A load >2.8 N on any land or a loaded curvature magnitude >15 m⁻¹ in any section trips the rig. The budget is 1,220–1,285 ticks (61–64.25 s), including time spent at launch.

A safe cap visit and return earns the fraction of that deployment's ports recorded. A trip, protocol failure, missed cap or incomplete return earns zero. The overall score is the mean of the deployment scores, provided commands change in at least 35% of paired load-response checks. With no completed checks or an insufficient response rate, the overall score is zero.

## Practice recordings

`practice_logs/conduit_00.npz` through `conduit_05.npz` contain aligned `time_s[T]`, `action[T,11]`, `tip_xyz_m[T,3]` (float64) and `observation[T]` (JSON strings with the wire `obs` before each action). `tip_xyz_m` is a noisy external tip measurement in the collar frame, in metres; it is available only on the stand. `unit_label` is a string and `outcome` is a JSON string. The first three recordings exercise the valves in the open saddle; the last three follow guided traversals. From `/home/user`, `python3 tools/replay.py submission` checks your protocol on all recordings. Replay is open-loop: changing an action does not change the next frame.

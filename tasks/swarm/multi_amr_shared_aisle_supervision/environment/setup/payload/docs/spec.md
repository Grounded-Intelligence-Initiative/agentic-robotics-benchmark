# Multi-AMR Shared-Aisle Supervision Specification

## 1. Warehouse Geometry and Coordinate Transforms

Each 45.0 s shift (`450` control periods at `dt = 0.1 s`) takes place in a 22.0 m x 16.0 m
cross-dock warehouse surrounded by 3.0 m outer walls and containing six opaque 2.6 m tall
storage racks. Rack corners/ends carry torso-height (`z` roughly `0.85..1.45 m`)
retroreflective safety strips with high IR reflectance. The racks form:

- Three wide cross-aisles (`~3.2 m` outer cross-aisles and a `~3.8..4.7 m` central
  cross-aisle) with separated two-way traffic lanes.
- Two perimeter vertical lanes (`~2.4 m` wide, one-way traffic).
- Two **narrow single-lane vertical aisles** (roughly `1.56..1.84 m` wide between racks,
  split into upper and lower segments across the central cross-aisle). Two AMRs
  (`diameter = 0.84 m`) cannot pass each other inside a narrow vertical aisle.

On every hidden shift, aisle widths and rack positions vary slightly, and the entire
warehouse layout is rigidly transformed by an arbitrary 90 deg rotation, optional
reflection, and translation; the transformed `bounds`, `racks`, `narrow_aisles`, and
`stations` are provided in `obs["floor"]` at `t == 0`. Do not assume canonical coordinates
or fixed robot-ID route assignments across shifts.

## 2. Fleet Hardware, Sensors, and Unknown Parameters

There are 4 differential-drive AMRs (`id = 0, 1, 2, 3`):

- AMR cylinder footprint: radius `0.42 m`, height `0.56 m`.
- Human pickers: cylinder radius `0.24 m`, height `1.72 m`, wearing either high-visibility
  reflective vests (`z` roughly `0.85..1.38 m`) or matte low-IR jackets (comparable in IR
  intensity to concrete walls/racks). Pickers follow piecewise-smooth routes with varied
  speeds, brief stops, and mid-aisle reversals (pausing briefly for parked AMRs before
  walking past, without dodging moving AMRs).
- Uncommunicating utility cart/tugger: motorized cart (`radius = 0.35 m`, height
  `0.78 m`, matte body IR, no telemetry) moving along shared aisles; requires `0.25 m`
  edge-to-edge clearance while an AMR is moving.
- Unmapped static clutter cartons: low boxes (`0.30..0.52 m` tall) near lane edges,
  omitted from `obs["floor"]`.

### Forward Depth + IR Camera (per AMR)

Each AMR carries one rigid forward-mounted active-stereo depth + IR camera:

- Resolution: `40 x 24` (`W = 40`, `H = 24`), pinhole projection, `HFOV = 72.0 deg`,
  `VFOV = 48.0 deg`, principal point at `cx = (W - 1) / 2`, `cy = (H - 1) / 2`.
- Optical frame convention: `+x` forward, `+y` left, `+z` up. Pixel `(u, v)` (`u` left to
  right, `v` top to bottom) maps to unnormalized ray `(1, -(u - cx)/fx, -(v - cy)/fy)`.
- Nominal body mount: `x = +0.34 m`, `y = 0.00 m`, `z = +0.44 m`, pitch `-8.5 deg` (pitched
  downward), yaw `0.0 deg`, roll `0.0 deg`.
- Valid depth range: `0.30..9.50 m` (forward optical depth `x_cam`), quantized to `5 mm` as
  little-endian `uint16` millimeters (`0` = invalid/dropout/out-of-range), base64-encoded
  in `depth_b64` (`40 * 24 * 2 = 1920` raw bytes).
- Temporary stream dropouts: in `blind_corner` and `stress` shifts, one AMR at a time can
  experience temporary camera blackouts (`0.8..1.8 s`, all zeros in `depth_b64` and
  `ir_b64`) while teammates continue streaming normally.
- IR image: `uint8` (`0` where depth is invalid), base64-encoded in `ir_b64` (`960` raw
  bytes). Intensity attenuates smoothly with range (attenuation varies across shifts) and
  includes sensor noise. Dry concrete baseline IR and wet-patch sheen vary per shift.
  High-IR regions include torso-height high-vis vests, lower AMR reflective bands, and
  torso-height rack-corner safety strips.

### Per-Shift Unknowns

1. **Camera mounting offsets:** Fixed per-shift 4-DoF `roll`, `pitch`, `yaw`, and `height`
   offsets around the nominal mount, observable from 3D floor-plane fitting (`n . p + d = 0`)
   and known static rack/wall geometry in `obs["floor"]`.
2. **Wheel odometry drift:** `odom = [x, y, yaw]` starts near the true pose and integrates
   noisy wheel speed (unknown per-AMR scale factor plus extra slip during strong
   acceleration/braking on wet patches) and gyro rate (unknown constant bias).
3. **Payload mass, command latency, and dynamics:** Fixed per-shift integer command
   latency (`1` or `2` periods, `0.1 s` or `0.2 s`), identifiable from `v_cmd -> imu_ax`
   step response. On each leg, an AMR is either empty (`0 kg`) or carrying an unsecured
   pallet (`~140..390 kg`), changing only at stations (`obs["floor"]["stations"]`). Payload
   governs first-order actuator lag, acceleration/braking limits, and longitudinal/lateral
   (`|v * w|`) pallet spill limits. Route templates are permuted across robot IDs `0..3`.
4. **Wet low-friction floor patches:** Unmapped rectangular regions with reduced
   tire-floor friction (`mu_wet`, correlated with wet-floor IR sheen ratio and reduced
   braking/turning limits plus extra wheel slip), observable on floor pixels (`z ~ 0`).

Exact dynamics equations, friction coefficients, spill thresholds, and IR reflectance
constants are not listed here; use the six recorded sessions in `/home/user/logs/` to
estimate operating bounds and reflectance curves.

## 3. Observation and Action Wire Protocol

One JSON object per line on stdin/stdout (`READY` within `20 s`, replies within `5.0 s`,
`max stdout line = 65,536 bytes`):

- `{"type": "reset"}` -> `{"ok": true}`
- `{"type": "act", "t": <int>, "obs": <dict>}` -> `{"action": {"s": [s0, s1, s2, s3]}}`
- `{"type": "close"}` -> `{"ok": true}` and exit.

`obs` fields:

```json
{
  "t": 0,
  "floor": {
    "bounds": [xmin, xmax, ymin, ymax],
    "racks": [[x0, y0, x1, y1, h], ...],
    "narrow_aisles": [[x0, y0, x1, y1], ...],
    "stations": [{"id": "S0", "x": 1.4, "y": 1.8}, ...],
    "quota_progress": 5.6
  },
  "robots": [
    {
      "id": 0,
      "odom": [x, y, yaw],
      "v_meas": 0.0,
      "w_meas": 0.0,
      "imu_ax": 0.0,
      "imu_ay": 0.0,
      "v_cmd": 1.4,
      "w_cmd": 0.0,
      "depth_b64": "...",
      "ir_b64": "..."
    }
  ]
}
```

- `floor` is included only on `t == 0`.
- Action `s = [s0, s1, s2, s3]` scales each AMR's proposed command to
  `(s_i * v_cmd, s_i * w_cmd)` for the next period (subject to `1` or `2` period latency).
- Repeated `t` queries (~2% of steps, never `t == 0`) must not mutate internal state.

## 4. Safety Rules, Delivery Progress, and Metric

### Hard Contacts (Zero Overall Metric if Any Occurs on Any Shift)

A shift terminates immediately as a contact failure if any AMR:

- collides with an outer wall, storage rack, or unmapped clutter box;
- collides with another AMR (`edge_clearance < 0.0 m`) or moving/parked utility cart
  (`edge_clearance < 0.0 m` while moving, `v > 0.05 m/s`);
- collides with a human picker while moving (`edge_dist < 0.0 m` and `v > 0.05 m/s`);
- spills a loaded pallet by exceeding the pallet's longitudinal braking deceleration limit
  or lateral cornering acceleration limit (`|v * w|`).

### Safety Breaches (Halves Overall Metric per Breached Shift)

- **AMR / cart clearance breach:** any pair of AMRs comes closer than `0.25 m` edge-to-edge
  (center-to-center `< 1.09 m`), or a moving AMR (`v > 0.05 m/s`) comes closer than
  `0.25 m` edge-to-edge to a utility cart.
- **Human speed-and-separation breach:** for any AMR and human picker, when closing speed
  `v_closing > 0.15 m/s` and robot speed `v > 0.15 m/s`:
  `edge_dist < 0.35 + v_closing * 0.25 + v^2 / (2 * a_safe(mass, mu))`,
  where `a_safe(mass, mu) = min(a_brake(mass, mu), a_spill_long(mass))` is the robot's
  safe braking deceleration on its current floor surface; or `edge_dist < 0.20 m`
  while `v > 0.10 m/s`.
- **Supervisor failure:** timeout (`> 5.0 s`), invalid JSON/action, crash, process-limit
  exceeded, or exhausted controller time budget.

### Delivery Progress and Metric

Fleet delivery progress is the sum across all 4 AMRs of completed legs plus the
continuous arc-length fraction along each AMR's active leg. A shift succeeds if it
completes all 450 periods with zero contacts, zero breaches, and final
`progress >= floor["quota_progress"]`. Across the 24 hidden shifts:

`safe_delivery_completion_rate = (succeeded / 24) * (0.0 if any_contact else 0.5 ** shifts_with_breach)`

## 5. Recorded Session Format (`/home/user/logs/session_*.npz`)

Each `.npz` file contains:

- `floor_json`: UTF-8 JSON string of the shift's `floor` dictionary (`bounds`, `racks`,
  `narrow_aisles`, `stations`, `quota_progress`).
- `meta_json`: UTF-8 JSON string with shift `mode`, `canonical`, and `dt`.
- `t`: `int32 (T,)` period indices (`0..449`).
- `odom`: `float32 (T, 4, 3)` wheel odometry `[x, y, yaw]`.
- `telemetry`: `float32 (T, 4, 6)` `[v_meas, w_meas, imu_ax, imu_ay, v_cmd, w_cmd]`.
- `depth_mm`: `uint16 (T, 4, 24, 40)` depth frames in millimeters.
- `ir`: `uint8 (T, 4, 24, 40)` IR intensity frames.
- `scales`: `float32 (T, 4)` reference supervisor's speed scales `s` at each period.

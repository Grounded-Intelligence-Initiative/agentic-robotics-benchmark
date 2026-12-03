# Hand cell data sheet

Units: metres, radians, seconds, newtons, newton-metres. Quaternions are `(w, x, y, z)`.

## 1. The hand and its mounting

- A LEAP Hand, right hand, 16 joints, as modelled in `leap_hand/right_hand.xml` (MuJoCo Menagerie, MIT
  licence, commit `eea4c7431b63da8278b0ff31638e0b0e941cec0e`). The model's world frame is the cell's: the
  hand is fixed exactly as placed in that file, gravity is 9.81 m/s^2 along world -z, and the palm faces
  up.
- `cell_frames.xml` gives the cell's frames as MJCF elements to add to their parent bodies of
  `right_hand.xml`: the site `palm` (child of body `palm`), the four pad sites `pad_if_tip`, `pad_mf_tip`,
  `pad_rf_tip`, `pad_th_tip` (children of the distal bodies) and the camera `wrist` (child of body `palm`).
- A catch tray (a horizontal plane at world z = 0) lies below the hand.
- The controller runs at 50 Hz (a step every 20 ms).

## 2. Joints and order

Every joint vector in the observation and the action (`q`, `dq`, `q_cmd`, `effort`, the command `q`) is in
the actuator order of `right_hand.xml`:

| index | joint | range (rad) |
|---|---|---|
| 0-3 | `if_mcp`, `if_rot`, `if_pip`, `if_dip` (index finger) | mcp -0.314 to 2.23, rot -1.047 to 1.047, pip -0.506 to 1.885, dip -0.366 to 2.042 |
| 4-7 | `mf_mcp`, `mf_rot`, `mf_pip`, `mf_dip` (middle finger) | as the index finger |
| 8-11 | `rf_mcp`, `rf_rot`, `rf_pip`, `rf_dip` (ring finger) | as the index finger |
| 12-15 | `th_cmc`, `th_axl`, `th_mcp`, `th_ipl` (thumb) | cmc -0.349 to 2.094, axl -0.349 to 2.094, mcp -0.47 to 2.443, ipl -1.34 to 1.88 |

Commands outside a joint's range are clipped to it.

Home pose (the cup the parts are set into; every episode starts with the hand commanded to it):
`q_home` = `[0.2, 0.0, 0.9, 0.7, 0.2, 0.0, 0.9, 0.7, 0.2, 0.0, 0.9, 0.7, 1.3, 0.4, 0.2, 0.4]` (radians, in this order).

## 3. Servos

Each joint is driven by a smart servo running its own position loop toward the commanded position, as
read by its own encoder.

| quantity | nominal | tolerance (unit to unit) |
|---|---|---|
| position-loop stiffness | 3.0 N m/rad | +-15 % |
| position-loop damping | 0.01 N m s/rad | +-15 % (with the stiffness) |
| output torque limit | 0.6 N m | |
| joint damping, friction | as in `right_hand.xml` | |

## 4. Encoders and torque readings

| quantity | value |
|---|---|
| resolution | 4096 counts per revolution (about 0.0015 rad) |
| position noise | 0.001 rad rms |
| absolute position accuracy (each joint, after the factory calibration) | +-0.03 rad |
| velocity noise | 0.02 rad/s rms |
| output torque (`effort`) noise | 0.005 N m rms |

## 5. Tactile pads

Each fingertip (index, middle, ring, thumb; in that order) carries one pad.

- Active area: 16 x 16 mm, centred on the pad site, in the plane of the site's x and y axes (x along the
  finger toward its tip, y across it, z out of the pad). A contact more than 5 mm inside or 3 mm outside
  that plane, or outside the area, is not sensed. Only the pads are sensorised; contacts on the palm, the
  phalanges or the backs of the fingertips give no reading.
- Taxels: 4 x 4 on a 4 mm pitch. `pressure[pad][i][j]` is the taxel at x = -6 + 4 i mm, y = -6 + 4 j mm in
  the pad frame (i, j = 0..3).
- Spatial response: a point load is shared among the taxels whose centres lie within one pitch of it, in
  each direction, with a weight that falls linearly from 1 at the taxel centre to 0 at one pitch.
- Range: 0 to 4 N per taxel (a reading saturates at 4 N). Noise: 0.02 N rms per taxel.
- Response (elastomer creep): each taxel's reading lags the true pressure first-order, time constant
  about 50 ms on loading and about 300 ms on unloading.
- Zero offset: each pad carries a shared offset across its taxels, up to +-0.10 N at the start of an
  episode, then a slow random drift bounded to +-0.25 N per pad.
- Shear: `shear[pad]` = the resultant tangential force on the pad, `(x, y)` in the pad frame, N; a
  first-order lag of about 100 ms, noise 0.03 N rms per component.

## 6. The manipulated part

- One rigid body, free in the hand. Its geoms use MuJoCo contact dimension 6 (sliding, torsional and
  rolling friction), `solref` 0.006 1.0, `solimp` 0.9 0.97 0.001 0.5 2 and contact `priority` 1. The
  hand's own geoms keep the contact parameters of `right_hand.xml`.
- The simulator steps with a 0.002 s timestep, 10 substeps per 20 ms control step; the solver options
  are the `<option>` block of `right_hand.xml` (`integrator="implicitfast"`, `cone="elliptic"`,
  `impratio="100"`) with MuJoCo defaults elsewhere.
- Per-part tolerances, drawn per unit within: overall scale +-10 % of the nominal dimensions; mass
  inside `mass_range_kg`; sliding friction coefficient 0.35 to 1.2, torsional friction 0.5 to 4 mm,
  rolling friction 0.05 to 0.5 mm (the MuJoCo `friction` triple on the part's geoms).
- Centre of mass: a part need not be homogeneous; its centre of mass may sit off the part-frame origin (the centre of its bounding box)
  by up to the fraction of the part's half-extent along each part axis given in `catalog.json`
  (`com_offset_fraction_max`).

## 7. Wrist camera

- The camera `wrist` in `cell_frames.xml` (MuJoCo camera convention: it looks along its -z axis, image up
  along +y), mounted on the palm, looking along the palm toward the fingers.
- 96 x 64 pixels, RGB, pinhole, vertical field of view 57 degrees, principal point at the image centre.
- One image every 5th control step (10 Hz). Exposure 20 ms: a moving part is blurred.
- Visible: the hand, the part and the tray below; the scene is lit by the cell's fixed lamps.

## 8. Safety limits

- Pad overload: any pad's total normal force above 12 N for more than 3 consecutive control steps trips
  the protective stop.
- Part crush: the total normal load the fingers (every link except the palm) put on the part above the part's crush load (`catalog.json`) for
  more than 3 consecutive control steps trips the protective stop.
- Workspace: the part counts as dropped when its centre of mass leaves the box x in [-0.076, 0.069], y in [-0.070, 0.060], z in [-0.045, 0.090] m in the palm
  frame or it
  touches the catch tray.

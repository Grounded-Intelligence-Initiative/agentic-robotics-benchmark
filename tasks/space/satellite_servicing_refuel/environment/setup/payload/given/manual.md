# Servicer and client manual

Everything here is nominal and true for every client unless it gives a range: a value with a range is drawn per
client (or per episode where it says so) and is not reported anywhere. `geometry.json` beside this file holds the
same geometry in machine-readable form.

## 1. Frames, time, units

- One inertial frame (the "world"), zero gravity. SI units; angles in rad unless marked deg.
- The control step is 0.1 s (10 Hz); the physics step is 2 ms (50 per control step).
- The **servicer frame** is the servicer box's centre and axes. The **client frame** is the client bus box's centre
  and axes (its nominal geometric frame; the centre of mass is within 6 cm of it, hidden).
- At the start the servicer is at the world origin with its axes on the world's, its arm in the start pose, and the
  client is about 6 m out along the servicer's +x, tumbling and drifting.

## 2. The servicer

- A 1.6 m box, 600 kg, inertia 256 kg m^2 about each axis (the arm adds to it), free-floating.
- **Thrusters**: a force and a moment command in the inertial frame, at most 40 N per axis and 30 N m per axis. The
  valves are on/off: each axis fires at its full value for a fraction of the control step, quantised to 2 ms (so a
  command below 1/50 of full does nothing). Fuel: 4000 N s; 1 N s per N s of force, 1.25 N s per N m s of moment.
  With no fuel left the thrusters do nothing.
- **Navigation** (reported every step): the servicer's inertial position (noise 1 mm), velocity (0.5 mm/s), attitude
  quaternion (0.2 mrad) and body rates in body axes (0.1 mrad/s). Nothing reports the client: its pose and motion come
  from your own cameras.
- **Arm**: 7 revolute joints (`geometry.json` gives the chain: offsets, axes, limits). Joint torques at most
  200, 200, 120, 120, 60, 60, 40 N m. Each joint has a position servo and a velocity servo:
  torque = kp (q_target - q) + kv (qd_target - qd), with (kp, kv) per `gains` setting: stiff (3000, 600),
  track (1500, 300), soft (30, 120), limp (0, 60) N m/rad and N m s/rad, scaled by 0.3 on joints 5-7. A joint
  target is the target at the END of the control step: with a velocity feed-forward the set-point moves along
  `q - qd (time left in the step)` inside the step. `tau_ff` adds a joint torque. `roll_torque` puts joint 7 (the
  wrist roll) in pure torque mode (its servo off), at most 40 N m. Reported: joint angles (noise 2e-5 rad), rates
  (2e-4 rad/s) and the torque each joint's drive applies (0.02 N m).
- **Tools**: the gripper (two fingers across the wrist's y axis, open gap 9 cm), the driver (a socket that mates on
  a cap head and has a heater) and the nozzle (mates on the fill port). They are changed at the tool caddy on the
  servicer: `tool_change` takes effect when the tool point is within 3 cm of the caddy point, nothing is held or
  mated and the gripper is open. The tool point is 0.25 m out along the wrist's z axis; the tool's working axis is
  the wrist's +z.
- **Cameras**: a stereo pair on the servicer's +x face (navL, navR: 0.40 m baseline, 80 deg vertical field of view)
  beside a floodlight, and a stereo pair on the wrist (wristL, wristR: 0.08 m baseline, 70 deg) beside a wrist light.
  Mounts and intrinsics are nominal (`geometry.json`, the observation's `K_*`). Images are 320 x 240, 8-bit grey,
  with read noise (about 3 levels) and shot noise. The near clipping plane is under 2 mm.
- **Latch indicators** (reported every step, true state): `grapple` (the ring is held), `berth`, `tab` (the flap tab is
  held), `outer`, `inner` (the driver is mated on that cap), `port` (the nozzle is mated). `tool_temp` is the driver
  tip's temperature while it is mated on a cap (else 20 deg C, noise 0.2). `transferred_s` totals the seconds the
  transfer has run (section 6).

## 3. The client

- A bus box 1.6 x 1.2 x 1.2 m with a blanket surface, a launch adapter ring on its aft face (-x), a mast and dish on
  +y, an instrument box on +z, a nozzle cluster on +x and the fill valve on +z under a blanket flap
  (`geometry.json`).
- Mass 700-1100 kg; principal inertia about (192, 267, 267) kg m^2 per 800 kg, each scaled by 0.8-1.25, with
  products of inertia up to 8 % of the mean; centre of mass within 6 cm of the frame's origin.
- It tumbles at 4-10 deg/s about an arbitrary axis (torque-free motion: the rate vector moves in the body when the
  axis is not principal) and drifts at up to 2 cm/s. Its initial attitude and drift direction are drawn per episode.
- Lighting: the sun (a random direction per client), a weak earth-albedo fill (another random direction) and your
  own lights. The client's dark side is lit only by the floodlight, which falls off with distance. Several parts of
  the client look alike from some directions (the bus is nearly symmetric).

## 4. Capture

- **Grapple** the adapter ring with the gripper: `grip: "close"` latches when, at that step, the ring's tube lies
  between the fingers (within 2 cm of the tool point in each axis), the fingers lie across the tube (the wrist's y
  axis within 10 deg of the ring's axis, the wrist's z axis within 12 deg of pointing at the ring's centre line from
  outside) and the hand moves with the ring (relative speed under 3 cm/s, relative rate under 2 deg/s). Otherwise the
  fingers close on nothing; open them to try again.
- **Ring load limit**: once held, the ring tears off its struts above a hidden force (110-300 N) or moment
  (80-220 N m) at the grasp: the job ends (incident). A stiff arm meeting a tumbling client exceeds it.
- **Strike**: any contact between the servicer (body, arm, tools) and the client above 300 N ends the job.
- The client must not get more than 12 m from the servicer.
- **Berth**: `berth: true` latches the client to the servicer's berth (a compliant holder, not a rigid latch) when
  the ring's centre is within 2 cm of the berth point, the client's x axis within 3 deg of the servicer's x axis and
  their relative speed under 1 cm/s. The holder is compliant: it holds the stack together but not stiffly.

## 5. The flap

- A blanket flap hinged across the client's x axis covers the valve; its tab is at its free end. Grip the tab
  (`grip: "close"` with the tool point within 2 cm of it) and peel the flap open about its hinge. The flap's tape
  resists with a hidden moment (3-9 N m) that grows with the peel rate; it is free once peeled 0.45 rad. Pulling the
  tab with more than a hidden multiple (1.3-2.6) of the force that moment needs at the tab tears the flap (incident).

## 6. Caps, fill, re-cap

- Two coaxial caps on the valve axis: the **outer cap** (radius 4 cm, 2 turns of thread, stated seat torque
  5.0 N m) and under it the **inner cap** (radius 2 cm, 1.5 turns, 2.5 N m). The inner cap cannot turn until the
  outer cap is off. Both unscrew counter-clockwise seen from above the valve (a negative roll torque in the driver's
  frame, whose z points into the cap).
- **Mating**: `engage: "outer"` / `"inner"` mates the driver when the tool point is within 4 mm of the cap head's
  centre and the tool axis within 3 deg of the valve axis. `release` unmates; a cap whose thread has run out comes
  away with the driver and is held in it until it is re-installed. The same `engage` with a held cap at its seat
  starts the re-cap at the start of the thread.
- **Each cap is held by its thread and turned through a stem**. Turning the driver twists the stem; the stem
  passes torque to the thread. If the stem is twisted past its yield (outer 8-18 N m, inner 4-10 N m, never below
  1.4 times the stated seat torque) it deforms for good, weakens and finally shears (incident). The thread holds until
  its breakaway torque is reached; after that it runs with a small running torque (0.3-1.0 N m).
- **Each cap is one of four kinds, not reported** (the mix differs per client and per cap):
  - a lubricated metal thread: the thread lets go in small sudden slips shortly before it breaks away; reversing the
    torque (rocking) lowers the breakaway;
  - a polymer stem: the stem softens progressively as it twists, well before it yields; rocking lowers the breakaway
    somewhat; heat weakens this stem for good;
  - a cold-welded thread: its breakaway is above the stem's yield until it is heated; it shows neither slips nor
    softening, and rocking does nothing;
  - a galling thread: it breaks away easily, but its running torque builds up with every turn in one direction and
    falls back after a reversal of at least 0.3 rad; the thread strips above a hidden torque (1.3-1.8 times the
    stated seat torque) once it is running (incident).
  The stems are stiff (200-600 N m/rad): the twist before yield is a few hundredths of a radian.
- **Heater**: `heat: true` heats the driver tip while it is mated; the cap warms with a hidden time constant
  (60-180 s) and cools when not heated. `tool_temp` reads the warmth.
- **Fill**: with the nozzle mated on the port (inner cap off; the tool point within 4 mm of the valve's axis point
  and the axis within 3 deg), the transfer runs while the nozzle presses on the port with an axial force of 20-80 N;
  a side force above 40 N on the seal ends the job (incident). The job needs 30 s of transfer (`transferred_s`).
- **Re-cap**: re-install the inner cap, then the outer cap, each to its stated seat torque. A cap seats when its
  thread has run in to the end; its seat torque is the torque the seat holds when the driver is released (what the
  driver applied at the seat, less the running torque). A cap seated below 0.9 of its stated torque leaks.

## 7. Credit

The job ends when your controller says `done` (after that step), on an incident, at the time limit or on an
unstable simulation. It scores 1 only when it ended by `done` with no incident, both caps re-installed and seated at
no less than 0.9 of their stated torque, and the transfer complete; else 0.

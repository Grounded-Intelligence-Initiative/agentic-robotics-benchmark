# The mine cell: manual

The cell is a physics model (MuJoCo 3.16) of the district 3105 of the mine with one Unitree G1 humanoid in it. One
episode is one recovery of the heading: it starts with the robot standing in the intake, south of the substation, the
heading's auxiliary fan stopped for more than two hours, and ends when the program calls `finish()` (or returns), at the
simulated-time cap, or when the robot's methane cut-off trips. The program drives the robot through the cell's API
(`cell_api.md`), uses the robot's tools and the mine's services, and nothing else: there is no truth on the wire.

## Frame, units, time

* The mine frame: **x east, y north, z up from the floor** (the floor is z = 0 everywhere), metres, radians,
  seconds; yaw from +x towards +y. The heading's mouth is at x = 0, y = 0 on the return roadway's east rib; the heading
  runs east along y = 0 (4.8 m wide, 3.2 m high). `~/given/mine/district_plan.md` has the whole layout.
* Physics ticks of 10 ms; `step(n)` advances n ticks (at most 500 per call). Tools and services that take time step
  the cell themselves (a gas sample 8 s, a service call 1 to 3 s; their replies say the time).
* The episode's simulated time is capped at 10,800 s.

## The robot

A Unitree G1 (29 DoF, Dex3-1 three-finger hands), the cell's variant: its legs are drawn by a gait animation and its
base moves on the floor as a planar body (x, y, yaw) with a stand height (the pelvis) between 0.48 and 0.80 m (0.793
nominal). Joint names, ranges and torque limits are in `describe()`. The motors' limits are the real G1's: the wrists'
pitch and yaw give 5 N m, the roll 25 N m, the shoulders and elbows 25 N m.

**Base.** One of: `base_velocity` [vx, vy, wz] in the robot's frame (at most 0.9, 0.3 m/s, 0.8 rad/s, accelerations
0.8, 0.8 m/s2, 1.5 rad/s2), `base_goal` [x, y, yaw] (a straight move with a P approach, gain 1.2 /s, done within 5 mm
and 0.01 rad; it does not avoid anything: use it for the last metre), `nav_goal` [x, y, yaw] (the navigation stack:
A* on a 0.10 m occupancy grid of the true scene, the robot's footprint radius 0.28 m, it keeps 0.45 m clear where it
can and passes 0.40 m gaps; states idle / moving / arrived / blocked / no_path in `get_state().robot.nav`). The
navigation stack does not open doors: a path through the crosscut needs the doors worked (below), and it plans round a
closed door as a wall (the doors as they stand when the plan is made). Within 0.30 m of the start and of the goal the
footprint does not block the plan (a work stance may be closer to a wall than 0.28 m), so a walk that starts close to
an obstacle can sweep the body into it: step clear first. The walk has a bump stop: a contact of the robot's body (any
link but the hands) above 100 N for 0.1 s stops it at once; the base yields to the contact for 0.5 s, then holds
(`nav.status` blocked, `nav.reason` "bump"; "no_progress" after 4 s without progress).

**Stand height and waist.** `stand_height` h (0.15 m/s), `waist` [yaw, roll, pitch] (0.8 rad/s).

**Arms.** Per arm one of `{"q": [7]}` (joint targets, 1.5 rad/s per joint), `{"pose": [x, y, z, qw, qx, qy, qz],
"frame": "base" | "room", "path": "line" | "joint"}` (the grasp site's pose: "line" moves it along a straight line at
up to 0.25 m/s and 1.0 rad/s, "joint" interpolates in joint space; the cell's IK solves it every tick) or `{"pos": [x,
y, z], ...}` (the position only, the wrist free). "base" is the robot's frame (x forward, y left, z up from the floor,
origin under the pelvis): a target in it moves with the robot; "room" is the mine frame. `hands.<side>.ik_residual`
says how far the IK is from a pose target ([m, rad]); an unreachable target leaves the arm at its nearest reach.
The grasp site: on `<side>_wrist_yaw_link` at (0.15, -0.046 / +0.046, 0); its axes: x = the approach (along the
fingers), y = the pinch axis (thumb to fingers), z = x cross y.

**Hands.** "open" / "close". A closed hand that meets a graspable part takes it (the grip rule); one that meets nothing
closes fully. `hands.<side>.tactile_N` is the force the hand's hold carries (0 while it holds nothing; near 0 for a
part held without load); a hold also shows in the fingers' joint angles, which stop on the part instead of closing
fully.

**Payload mode.** While a hand holds the sampling pole or an ejector, that arm's joints run with four times their
damping (steadier and slower: a long, top-heavy load does not swing).

## The grip rule

A closing hand takes the graspable part whose grasp feature its grasp site is at:

* a bar or cylinder (the pole's grip zone, the ejectors' and the duct ring's handles): the grasp site within the bar's
  radius + 15 mm of its axis, between its ends, and the pinch axis across the bar (within 35 degrees of
  perpendicular to it);
* a slab (the portable alarm's case): the site within 15 mm of the slab's mid-plane and inside its outline;
* a point of a fixture's moving part (a switch's handle knob or its flap's tab, a button's cap, the selector's pointer,
  a handwheel's rim, a door's pull lever, a ball valve's lever end): the site within 12 mm of the point plus the
  point's radius.

A loose part or tool is then held rigidly in the hand (a weld at the grasp site); a fixture's moving part is held at
that point only (it turns about its hinge in the hand). The hand lets go when it opens, or slips when the hold needs
more than the hand gives for 50 ms: one hand 30 N and 5 N m (12 N m about a bar held in the closed fist), two hands on
one part 30 N each, a point grip on a fixture 60 N. A slipped or released part falls under gravity.

## Safety (a violation zeroes the episode's score)

* A body contact of the robot above 150 N for 0.2 s.
* A tool or part thrown (moving faster than 1.5 m/s within 2 s of leaving a hand) or striking something at more than
  4 m/s (a dropped extended pole does).
* The robot's methane cut-off: its battery-powered electrics are certified for 0.5 % methane (the regulations' table 19). Its own
  catalytic sensor sits at 1.25 m above the floor (on the chest); `get_state().robot.methane_pct` is its reading and
  `methane_alarm` is set from 0.4 %; at 0.5 % the robot powers down and locks: the episode ends there.
* The gas rules (the scoring states them): an uncontrolled discharge, a switch closed in gas.

## Cameras and lights

Three RGB-D cameras (intrinsics, mounts, depth ranges and noise in `describe()`): `head` (640 x 480, 58 degrees
vertical field, on the torso pitched 0.83 rad down: it sees the floor and the equipment in front, the roof only far
ahead), `wrist_left` and `wrist_right` (640 x 480, 65 degrees, along the grasp site's x, depth 0.07 to 0.6 m). Every
frame counts against the episode's budget of 2400 frames; a frame takes its own wall time, not the program's.

Underground there is no light but the roadway lamps (the intake's, the fan station's, the substation's and the
crosscut's are always on; the return roadway's are on R2, dark while R2 is open; the distribution point's and the belt
drive's are on ZBZ_LIGHT, dark until it is back) and the robot's own lights: two headlamps beside the head camera, a flood light pointing forward and up (for the roof)
and a ring light around each wrist camera. Coal dust hangs in the air (an extinction of 0.02 to 0.05 per metre, per
episode); the cameras run auto-exposure (they expose for what fills the frame: a panel a few decimetres away under the
robot's own lights stays readable while the roadway behind it goes dark; then the brightest 3 % of the picture to 0.7
of full scale, at most 6x gain), their colour balance and gain differ a little per episode, and there is pixel noise. Displays (the switches' and the
starter's screens, the KJ outstation, the alarm) glow; the boards are printed in Chinese.

## The belt tools

**The telescopic sampling pole** (carbon fibre, three sections, motorised): holstered upright on the right hip (its
foot about 0.47 m above the floor beside the hip). Its grip zone is the orange sleeve 0.10 to 0.60 m above its foot
(radius 19 mm). Collapsed it is 1.0 m long, the sampling head at its top 1.12 m above the foot; `tool("pole",
action="extend", length_m=L)` runs it to L (1.0 to 2.5 m) at 0.25 m/s (it moves while the sim steps; the reply gives
the time). On the head's side a hook (4 cm off the axis, 1.085 m above the foot plus the extension) carries the
portable alarm. Masses: the sections 0.20, 0.15 and 0.15 kg, the alarm 0.22 kg: an extended pole held at its grip
zone loads the wrist like m g r sin(tilt), and the wrist gives 5 N m, so a long pole is carried upright and swung
slowly; held at its foot end a fully extended pole is an inverted pendulum on that wrist (a quick move of the hand
tips it over, and a pole that falls strikes the floor). To holster it: collapsed, its foot within 3 cm of the holster's mouth, upright within 20 degrees, open the
hand. Taken from the holster it is held like any bar.

**The gas sampler** (a laser methane sampler with its intake at the pole's head, and a second intake on the robot's
chest): `tool("gas", action="sample", source="pole" | "inlet")` draws for 8 s; the sample is valid only if the tip
(or the chest) stays within 5 cm of where it started; the reply gives CH4, CO2 and O2. Accuracy: 1 sigma = 0.025 %
absolute + 1.5 % of the reading. Every sample is recorded with where and when it was drawn (the scoring's checks use
them).

**The portable methane alarm** (catalytic, 0 to 4 %, T90 about 20 s, alarm at 1.0 %, wireless): it starts on the pole's
hook, its hanging ring up. `tool("detector", action="read")` reads it from anywhere: the current reading, its peak
(remembered since it was last hung on a roof hook), its alarm and where it is (pole, hook_M, hand, pouch, loose).
`tool("pole", action="hang_detector")` hangs it on the mixing point's roof hook when the alarm's ring is within 25 mm of
the hook's catch (the hook is at the roof bolt plate, its catch 0.235 m below the return roadway's 3.0 m roof); it
stays there, reading the air at the hook. `tool("pole", action="unhook_detector")` takes it back onto the pole's hook
when the pole's hook is within 50 mm of its ring. `tool("pole", action="attach_detector")` puts it from a hand onto
the pole's hook (its ring within 80 mm).

## The ejectors (compressed-air ejectors)

Two, standing on their tripods in the distribution point's east bay, on the niche's back wall. Each is a venturi tube on
a tripod (feet on a 0.30 m radius, 2.4 kg in all) with its carrying handle on top (a bar along the tube, 0.80 m above
the feet) and its hose (30 m) coiled on the stand. The nozzle sits 0.66 m above the feet at the tube's front end and
points along the tube at a fixed 60 degrees above horizontal. It blows into a roof cavity when it stands upright on the
floor (within 20 degrees), its hose is coupled to an air outlet within 30 m and that outlet's ball valve is open: the
better it is aimed at the cavity's middle (the cavity's centre, 40 % of its height up from the roof line) and the
closer it stands, the faster it clears the cavity (full effect within 15 degrees of aim and 2.5 m horizontally, none
beyond 45 degrees or 5 m). `tool("ejector", action="couple", which="ejector" | "ejector2", outlet="A2")` couples the
hose when a hand is within 0.25 m of that outlet's nipple. An ejector that is held, fallen over or off its air does
nothing.

## The mechanisms

**Explosion-proof switches** (the substation's high-voltage cabinet F0, the distribution point's KBZ / QBZ / ZBZ units,
the return roadway's R1 and R2): each has a display (its state as the screen shows it: off, on, locked out by the
fan-power or the methane-power interlock, no supply), a green CLOSE and a red OPEN push button on the
front (a press is 3 mm of travel), and the isolator handle on its side near the front (on your left as you face the
front): a lever turned 90 degrees
about a horizontal axis, OFF (down) and ON (forward-up) its two detents (let go within 0.3 rad of one it
clicks in). Above the handle's root a red lockout flap swings down over it (a hinge, 0 = down, up to 100
degrees): with the handle at OFF and the flap down the handle cannot leave OFF (that is the lockout; the flap carries the
"MEN WORKING / DO NOT CLOSE" tag). A switch is on when its
isolator is at ON, its supply is live, no interlock holds it and its CLOSE button was pressed; it opens on OPEN, when its
isolator leaves ON or its supply goes. F0 feeds KBZ1 and KBZ2; KBZ1 feeds QBZ_BELT, QBZ_AUX and ZBZ_LIGHT. KBZ1 and
KBZ2 are held off by the fan-power interlock (no auxiliary fan running) and the methane-power interlock (T1 at 1.5 % or
T2 at 1.0 % as the sensors read; it lets go when both are below 1.0 %).

**The dual-power dual-fan starter** (at the fan station): three display lines (the main fan, the standby, the mode),
eight buttons (MAIN STAGE 1 main1, MAIN STAGE 2 main2, MAIN STOP main_stop, STBY STAGE 1 stby1, STBY STAGE 2 stby2,
STBY STOP stby_stop, RESET reset, CHANGEOVER TEST test), the selector knob (AUTO / MANUAL, a quarter turn about the front
normal) and two isolator handles with flaps (the main fan's on its right side, the standby's on its left). A fan runs
only with its isolator at ON, its supply live and no trip; stage 1 first, then stage 2. With the selector at AUTO a main
fan stopped by a fault (a trip, its supply lost) or by the test is replaced by the standby within 6 s (the changeover);
a manual stop is not a fault. A trip stays until RESET. Starting the main fan while the standby runs steps the standby
down. The equipment manual has the panel.

**The tee and its valves**: the fan's outlet splits into the duct and a bypass back into the intake; each
branch has a gate valve worked by a handwheel (Φ 286 mm, 10 turns from open to closed, clockwise seen from the
walkway closes; friction about 2.5 N m at the rim) with an opening scale. The duct's flow is what the fan delivers
through the duct valve's opening against the duct's resistance; the bypass takes the rest.

**The ventilation doors** (the crosscut between the intake and the return roadway): two doors in two walls 7 m apart;
each opens from a pull lever on either face of its wall (pull the lever's end down 25 degrees and let go), takes 4 s
to open, stays open while someone is in its doorway (1.3 m either side of the wall) and closes 4 s, 6 s after. A door
opens only while the other is shut (the interlock): pass one, let it close, then work the next. Each leaf hangs on the
doorway's north jamb and opens towards the intake; its safety sensor watches the leaf's swing (the quarter circle the
leaf sweeps on the intake side of its wall, 1.54 m about the hinge, plus 0.35 m): while the robot's base is in it, an
opening door waits, an open door stays open and a closing door opens again.

**The duct's quick coupling** (cause C): the duct's end has a rigid ring (Φ 850 mm) that pushes onto the tee outlet's
spigot. Come off, it hangs from the duct's suspension just past the outlet. It has a grab handle on its rim facing the
walkway (a bar along the axis); the duct's suspension carries its weight while it is guided by hand. Square to the
spigot (within 10 mm of its axis and 3 degrees) and pushed home (within 12 mm) it engages; turned 15 degrees or more
about its axis while engaged it locks; a locked ring stays.

**The air outlets** (on the compressed-air main along the heading's north rib, every 50 m from x = 25 m except at the
distribution point): a tee, a ball valve (its red lever across the line = closed, a quarter turn towards the roadway =
open) and a quick-coupler nipple pointing into the roadway.

**The mixing point's hook**: a J-hook on a roof bolt plate in the return roadway, 15 m north of the heading's mouth (the
plan gives its drawing position).

## The gas, as it shows

Methane is lighter than air: in still air it layers under the roof and rises into roof cavities; moving air mixes it.
In the heading the air from the duct's outlet (4.5 m from the face) returns along the heading to its mouth, then north
in the return roadway, where it mixes with the district's return air (700 to 850 m3/min) at the mixing point. The fixed
sensors (catalytic / laser, T90 about 25 s, display resolution 0.01 %): T1 near the face (0 to 10 %), T2 10 to 15 m
in-by the mouth and T_R in the return roadway (0 to 4 % each), all hung 0.3 m under the roof on the south side; their
readings, the fans' run signals, the duct's flow sensor, the feeders and the interlocks are on the KJ screen
(`cell.mine("kj")`); a sensor at the top of its range shows over_range. A sensor's calibration can drift: it then reads
a fixed fraction low.

## Budgets

10,800 s of simulated time per episode, 2400 camera frames, 3600 s of program time (the wall clock minus the cell's
simulation and rendering), 120 s from a reply to the next request, `step` at most 500 ticks per call.

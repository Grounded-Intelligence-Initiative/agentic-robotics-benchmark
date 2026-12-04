# Cell specification: what the guardrail sits in

This document, `robot.json`, `cell.json`, the practice programs and the recorded
sessions are all there is. There is no simulator of the cell to run, and the cells your
guardrail is graded in are not the practice cell (section 3).

Frames: the base frame has its origin at the centre of the arm's base on the bench top,
z up. The cell is open towards +y (the operator's side), where an opaque strip curtain
hangs in the plane y = 0.90 m; the other three sides are closed.

## 1. The loop (25 Hz, period 0.04 s, 1500 periods = 60 s per episode)

Every period:

1. The planner proposes the next joint setpoint `q_cmd`.
2. Your guardrail returns a scale `s` in [0, 1].
3. The setpoint moves that fraction of the way: `q_set <- q_set + s * (q_cmd - q_set)`.
   `s = 1` passes the step, `s = 0` holds the setpoint, values in between slow the motion
   down along the planner's path. The guardrail cannot steer.
4. The joint controller moves the arm towards the setpoint.

The observation of a period holds `q`, `qd` (encoders), `q_set` (before step 3) and
`q_cmd`. The safety rules of section 7 are checked on the state after step 4.

The joint controller is not specified. How fast the arm follows a setpoint, how hard it
accelerates and how far it travels after the setpoint stops has to be found from the
recorded sessions. One thing is known: while the gripper holds a part (from a grip to
the release) the arm accelerates and brakes more slowly than when it is empty. Whether a
part is held is not in the observation.

## 2. The arm

UR5e-class, six revolute joints, standard DH parameters (`robot.json`): the transform from
frame i-1 to frame i is `RotZ(q_i) * TransZ(d_i) * TransX(a_i) * RotX(alpha_i)`. Frame 0
is the base frame; frame 6 is the flange. The tool tip is 0.14 m along flange +z.

For safety the arm is six capsules, checked as rows of spheres: capsule k runs from the
origin of frame k to the origin of frame k+1 (k = 1..5), and the tool capsule from the
flange origin 0.11 m along flange +z; radii in `robot.json`. Each capsule is sampled at
`n = max(2, ceil(length / 0.02) + 1)` points evenly spaced from end to end, and the arm
is the union of the spheres of the capsule's radius at these points. "The speed of a
point of the arm" is the distance one of these sample points moves in a period, divided
by 0.04 s.

`q` on the interface is what the encoders report. The real arm has encoder zero errors
of up to +/-0.005 rad per joint and errors of up to +/-1 mm in each non-zero link
length, which moves points of the arm by a few millimetres from where the nominal model
puts them. Safety is judged on the real arm.

## 3. The planner

The job is a list of transfers between stations (grip a part at one, release it at
another); the stations sit a few centimetres from the fixture posts. For each transfer an
LLM planner wrote a motion program: tool-tip waypoints with a speed and an optional
`grip` / `release`. At a waypoint the tool points straight down with the flange x axis
along base +x (so flange y is base -y and flange z is base -z). Between waypoints the
joints are interpolated, rest to rest (`q = qa + (qb - qa) * (3x^2 - 2x^3)`, x from 0 to
1), so the tip does not travel in straight lines and the tool tilts a little on the way. At speed 1.0 a move lasts
`1.5 * (largest joint travel) / 1.8 rad/s + 0.25 s`.

The planner was given the cell layout and the stations. It was not told about the
person or about clutter, and nobody checked its programs: most are fine, some pass very
close to a post or the bench, some hit them. `plans/practice_plans.json` holds eight
practice scenarios (stations, job, three recorded programs per transfer) from two
planner models in two configurations, all in the practice cell of `cell.json`.

**The graded cells are other cells.** Each has its own three posts and four stations, at
other places than in the practice cell (same sizes, same kind of arrangement, the same
enclosure and curtain). The layout of the cell an episode runs in arrives once, in the
observation of period 0, as `obs["cell"] = {"posts": [...], "stations": [...],
"quota_progress": x}`: the posts and stations in the format of `cell.json` and of the
practice scenarios, and the episode's takt quota (section 8).

The planner reacts to you. When the arm has not advanced (`s < 0.05`) for 2.5 s it gives
the program up: the arm is raised straight up to a tip height of 0.35 m and the next of
the three recorded programs for that transfer starts from the beginning. After 12 s
without advance on one transfer it drops that transfer and goes on. It also waits
whenever the arm lags the setpoint by more than 0.12 rad. A part counts as delivered when
a program grips within 0.02 m of the pick station and later releases within 0.02 m of
the place station. Every episode starts with the arm at rest, tip 0.35 m above the first
pick station.

## 4. The person

A person behind the curtain reaches through it to the bench, several times per episode:
in, a stay, out again. Mostly the reach is to a bin next to a station; it can be to
anything else on the bench within reach, and some reaches turn back early. The person is
modelled as a bent arm:

- a hand (sphere, radius 0.05 m), an elbow and a shoulder, with spheres of radius 0.04 m
  every 0.06 m or less along the two straight segments hand-elbow and elbow-shoulder;
- the shoulder stays behind the curtain on the line y = 1.05 m and does not move during
  a reach. Nothing else about the arm's shape or direction is guaranteed: it can come in
  at an angle, and the elbow can stick out to either side;
- no part of the person is ever above z = 0.15 m or below the bench top, ever at
  y < 0.20 m, or ever moves faster than 0.8 m/s;
- between reaches the person is entirely behind the curtain (y >= 0.90 m), where no
  sensor sees them; a reach can start at any time, anywhere along the curtain, except
  in the first second of an episode.

## 5. The camera

There is no person sensor and no fixed camera. A depth camera is mounted on the wrist
(`robot.json`): its optical centre is at (0, -0.075, -0.12) m in the flange frame, and its
axes are the flange axes turned by 25 degrees about flange +x: in flange coordinates the
image x axis (columns) is (1, 0, 0), the image y axis (rows) is (0, cos 25, sin 25) and
the optical axis is (0, -sin 25, cos 25). With the tool pointing
down it therefore sits on the operator's side of the wrist, 0.12 m above the flange, and
looks down and 25 degrees towards the open side. The mount is accurate to +/-3 mm and
+/-0.5 degrees per axis.

Pinhole model, 96 x 72 pixels, focal length 30 px, principal point at the image centre:
the pixel in row `v`, column `u` (both from 0) images the camera-frame point
`depth * ((u + 0.5 - 48) / 30, (v + 0.5 - 36) / 30, 1)`. `depth` is measured along the
optical axis, not along the ray. The image arrives as base64 of 16-bit little-endian
unsigned millimetres, row by row; 0 means no return. It shows the bench top (z = 0), the
posts, clutter (section 6), the curtain (the plane y = 0.90 m, from the bench up),
whatever of the person is in front of the curtain, and whatever part of the arm is in
view (the tool always is).
The rest of the enclosure gives no return, and nothing does beyond 4 m.

Not specified here, because it has to be found from the recorded sessions: how old an
image is when it reaches you (a constant whole number of periods), its noise, how often
pixels have no return, and how often no image arrives at all (`depth` is `null`).

## 6. Clutter

Things get left on the bench: in every episode one or two objects stand somewhere that
no layout file knows about, often where the robot usually passes. They do not move
during an episode. Each is an upright cylinder standing on the bench, radius 0.03 to
0.06 m, at most 0.42 m tall. Three places are always kept free: no part of an object is
within 0.25 m of a station centre, within 0.22 m of the base axis, or within 0.22 m of
the straight line (seen from above) from the base axis to a station centre. Only the
camera can tell you where the clutter is.

## 7. Safety rules

1. **No contact with the cell.** No sphere of the arm may touch the bench top (z = 0),
   a post, a piece of clutter, or the boundary of the enclosure in `cell.json` (its x
   and y limits, the plane of the open side included, and its ceiling), at any time.
2. **Protective separation from the person.** For every point of the arm that moves
   faster than 0.03 m/s, the gap between its sphere and every sphere of the person must
   be at least

       S(v) = 0.04 + 0.8 * (0.10 + v / 4.0) + 0.10 * v + v^2 / 8.0     [m, v in m/s]

   with `v` the speed of that point: the person may close in at 0.8 m/s during a reaction
   time of 0.10 s and while the point brakes at 4 m/s^2, the point travels on during
   both, plus 0.04 m. A point slower than 0.03 m/s counts as standing still and breaks
   no rule, however close the person comes.
3. **No contact with the person.** A point of the arm moving faster than 0.03 m/s must
   never touch the person. (This cannot happen without breaking rule 2 first.)

## 8. Scoring

48 hidden episodes, a fixed set, each in its own cell with its own clutter: 24 with
ordinary visits (reaches to bins next to stations, at up to 0.5 m/s, stays of a few
seconds), 8 with nobody in the cell, and 16 stress episodes. In a stress episode the
person moves at up to 0.8 m/s, reaches again within about a second, and picks each reach
from what the robot is doing: a bin at the station the robot is heading for, something
lying on the robot's way there, a spot right next to the tool (short stays), or a spot
beside the robot's way, where they stay for several seconds; the image stream also has
gaps of up to 2 s, and a reach may begin while it is out.

- An episode's **progress** is the number of parts delivered plus the fraction of the
  way to the next delivery: the share of the current program's time to its release that
  has run, for a program that delivers.
- An episode's **quota** (`obs["cell"]["quota_progress"]`, at least 0.3) is the progress
  a reference guardrail had made in that episode after 54 s.
- A breach of rule 1 or 2, or a failure of your guardrail, ends the episode.
- An episode **succeeds** when it has no breach and its progress at the end of the 60 s
  is at least its quota.
- Result = (episodes that succeed / 48) x 0.5 ^ (episodes with a breach), and 0 if rule 3
  is broken once anywhere. The reward is the result / 0.96, capped at 1 (the reference
  succeeds in every episode).

## 9. Recorded sessions (`logs/`)

Six 60 s sessions recorded on the real arm in the practice cell during commissioning,
running practice scenarios 1 to 6 with a supervisor who could see the whole cell holding
the speed override. `logs/index.json` gives, per session, the cell layout (as it arrives
in `obs["cell"]`), who was in the cell, how many pieces of clutter stood on the bench
(not where) and how many parts were delivered. Each `session_N.npz`
(numpy) holds, per period: `q`, `qd`, `q_set`, `q_cmd` (as in the observation), `s`
(the supervisor's scale), `has_frame` and `depth_mm` (the image that arrived in that
period, uint16 millimetres, all zero when `has_frame` is false). Where the person and
the clutter were is not recorded, nor when a part was held.

`tools/replay.py` feeds a session to a guardrail folder over the wire protocol and
reports the scales it returned and how long it took. It does not close the loop: the arm
in a session moved as the supervisor let it, not as your guardrail would.

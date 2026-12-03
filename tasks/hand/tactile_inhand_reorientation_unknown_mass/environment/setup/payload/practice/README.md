# Practice parts

Three parts the lab measured for you (`practice/cuboid`, `practice/bracket`, `practice/mug`),
recorded on your training ground's hand. The graded hand is another unit of the same model
(units differ within the data sheet's tolerances).

## truth.json

The part's true parameters: `shape`, `scale` (the multiplier on the catalogue's nominal
dims), `mass_kg`, `com` (metres, part frame), `fullinertia` (kg m^2, part frame, the six
components), `friction` (sliding, torsional m, rolling m). The graded parts' parameters are
drawn the same way and are never given to you.

## The logs (hold_still, yaw_sweep, flip_attempt .jsonl)

Sensor logs of three scripted manipulations, in the same format a training-ground trial
returns: a header line, then one JSON object per control tick (50 Hz):

    {"shape", "manipulation", "ending", "sim_s"}          header
    {"t", "obs", "action", "true"}                        per tick

- `obs`: the observation exactly as the wire carries it (fields per the data sheet:
  `target` is the current target quat, `q`/`dq`/`q_cmd`/`effort` the 16 joint readings,
  `tactile.pressure` the 4x4x4 taxel normal loads, `tactile.shear` the 4x2 pad shear,
  `camera` a base64 JPEG frame on every 5th tick and `null` between).
- `action`: the scripted command `{"q": [16], "hold": false}` that was applied.
- `true`: the part's true pose that tick — `pos_palm` (m) and `quat_xyzw_palm` in the palm
  frame. This stands in for the lab's motion capture: the grader never sends you a pose; here
  you can line it up against the observations and learn what the sensors actually report.

`hold_still` holds the home pose; `yaw_sweep` sweeps the thumb tangentially; `flip_attempt` is
a scripted curl-and-push. The `ending` is `scripted_end` when the script finished, or the
cell's ending (dropped / protective_stop:...) if it ended early.

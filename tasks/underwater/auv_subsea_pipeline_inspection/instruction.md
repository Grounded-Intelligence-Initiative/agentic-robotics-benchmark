# Inspect the subsea line and recover the imagery

Pilot a five-axis AUV on one battery. It launches level at `(2,0,12)` m, facing outward from the cage at `(0,0,12)`. Site axes are outward, starboard and down; body axes are forward, starboard and down. There is no lateral thruster. Positive stern commands drive ahead; positive vertical commands drive down.

Install an executable `run.sh` and its dependencies in `/home/user/submission/`. From that directory, print `READY` within 20 s. Use flushed, newline-delimited JSON on stdin/stdout; send diagnostics to stderr.

- `{"type":"reset"}`: clear flight memory and reply `{"ok":true}` within 5 s.
- `{"type":"act","t":0,"obs":{...}}`: reply `{"action":[port,stbd,fore,aft]}` within 5 s. Each number must be finite and in `[-1,1]`. Ticks advance by 0.2 s. A request at the same tick may contain revised readings; use those readings without advancing time again.
- `{"type":"close"}`: exit without a reply.

The launch seabed slopes along and across the pipe. Use the four DVL beams, IMU and straight entry pipe seen on successive pings to register sonar roll, pitch and yaw. Each ping carries two base64 images of shape `(32,16)` in C order: azimuth first, elevation second. Slant range is little-endian `uint16` in mm; backscatter is `uint8`. Use the ray angles in `~/docs/spec.md`. At the Y manifold, listen for flow near the inlet of the pressurized leg. Both legs return steel echoes; the isolated line ends in debris. Only the live line leads to the terminal manifold.

Pass pilings to one side and look for overhead beams at high sonar elevations. Avoid raising silt with low flight or downward thrust. Steel distorts the compass, DVL can lose lock or slip, and some USBL pings arrive by reflection. Monitor remaining Wh, shaft RPM and motor current as one thruster fouls.

At each defect spend **15 consecutive ticks** within ±1.2 m in site x at ≤0.35 m/s horizontal ground speed. Use the pipe section, optical reflectance and electrode array to place the camera over a crown or scour site, or 0.45–1.10 m out on the affected flank. Heights and viewing angles are in the equipment sheet. Stay at least 0.50 m above the bed, pipework and debris, and at least 0.30 m from beams, supports and pilings. Reach the terminal manifold and enter the cage facing inward: ±0.65 m x, ±0.14 m y, ±0.35 m depth, ≤0.20 rad yaw error, ≤0.030 rad pitch and ≤0.35 m/s total speed.

Coverage earns up to 5% and completed station views earn up to 10%. Dock with every station inspected to earn the remaining 85%, scaled by coverage. Collision, surfacing, battery depletion or a protocol failure gives that deployment zero. Timeout retains only coverage and station credit. Mission quality is averaged across 20 deployments.

The equipment sheet in `~/docs/spec.md` gives the connector fields, image axes, coverage envelope and end-of-line window. Six shorter commissioning recordings in `~/practice_logs/` pair raw observations with applied commands. Run `python3 ~/tools/replay.py ~/submission Sable` for an open-loop protocol and timing check, or omit the site name for all six.

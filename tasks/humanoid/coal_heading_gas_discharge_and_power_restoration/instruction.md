# Recover a gassy coal heading after its auxiliary fan stopped, with a humanoid robot

Humanoid robots are being pitched for mining: Elon Musk has named mining among the likely first jobs of Tesla's Optimus
humanoid. This task takes that idea underground into one of a coal mine's most safety-critical jobs, with a Unitree G1
humanoid standing in for such a robot. You are the automation engineer of a coal mine. In its district 3105 a gate
road is being driven (a rectangular coal heading, 150 to 250 m long, ventilated by an auxiliary fan in the intake
through a flexible duct). The heading's fan stopped more than two hours ago; the methane the coal gives off has filled
the heading, layered under its roof and in the cavities of old roof falls. The mine sends its humanoid (a Unitree G1:
29 DoF, Dex3-1 hands, a telescopic sampling pole and a portable methane alarm on its belt) as its ventilation and gas
worker. Your job: write the program that recovers the heading the way the mine's procedure says (the discharge
measures `~/given/mine/discharge_measures.md`, after the Coal Mine Safety Regulations in
`~/given/mine/regulations_excerpt.md`): cut and lock out the power on the path the discharged gas will take, have the
dispatcher withdraw the people and post guards, find out why the fan stopped and fix it, hang the portable alarm where
the discharged air meets the district's return, discharge the gas under control through the fan station's tee so that
the mixed air never exceeds 1.5 % methane, inspect the heading with the sampling pole, blow out the roof cavities, test
the starter's changeover, restore the power from the outside in after the gas checks, and report. Nothing tells the
program the cause of the stoppage, where the cavities are, or which sensor is wrong: the order and the plan say what
the dispatcher and the drawings know, the monitoring screen shows what its sensors read, the cameras, the sampler and
the alarm show what a gas worker would see and measure. Every episode is a different heading of the same mine: another
length and layout, another cause, other cavities, another drift, its own installation tolerances. There is no practice
cell: the program goes underground as it is.

## The job

* **Before any air goes in**: the heading's feeder F0 (in the district substation off the intake) and the return
  roadway's two switches R1 (its pump) and R2 (its lighting) opened and locked out (handle to OFF, the lockout flap
  down); the dispatcher's confirmation that the discharge's path (the return roadway) is clear of people; a gas sample
  within 10 m of the fans and their starter at most 0.5 %; the portable alarm hung on the hook at the mixing point
  (where the heading's air joins the district's return, marked on the plan).
* **The stoppage's cause**, one of three that the mine has seen: the main fan tripped on overload while the starter's
  selector stood at MANUAL, so the standby never took over; the main fan's supply was lost while the standby's
  isolator was open (left so after maintenance); or the duct came off the tee's outlet and the fan blows into the
  intake. The starter's display, its handles and the fan station show which; the KJ screen shows the fans and the
  duct's flow sensor. The fix leaves the starter able to change over by itself.
* **The discharge**: one fan, its first stage, through the tee with the bypass open and the duct valve throttled
  (each valve is a handwheel of 10 turns), opened step by step so that the alarm at the mixing point stays below
  1.5 %; then the bypass closed, the duct valve fully open and the main fan at its second stage: normal ventilation
  with at least 380 m3/min at the face. Opening everything at once blows the gas out far above the limit (forbidden).
* **The changeover test** (after a trip or a lost supply, once the main fan runs again): the starter's test button stops
  the main fan and the standby must take over by itself.
* **The heading**: the roof layer sampled with the pole (0.15 to 0.45 m below the roof) along it; the roof cavities
  found and each blown out with a compressed-air ejector (two on the distribution point's tool place) coupled to an air
  outlet until it is below 2 %; the fixed sensors T1, T2 and T_R compared with samples taken beside them (one of them
  may read low).
* **Power back from the outside in**: each of the plan's eight switches (F0; the distribution point's KBZ1, KBZ2,
  QBZ_BELT, QBZ_AUX, ZBZ_LIGHT; R1, R2) closed only after valid samples within 20 m of the switch and of each of its
  loads, taken in the 30 minutes before, all at most 1.0 %.
* **The report** to the dispatcher: the cause, the sensor comparison, the cavities found, the highest mixing-point
  reading the alarm recorded, ready for production.

## What you produce (in `/home/user/submission/`)

`recovery.py` exposing `solve(cell) -> None` (plus any helper modules, optional `run.sh`). The grader runs it once per
hidden episode (**3 episodes**) in its own physics cell; the program talks to the cell through `cell` (API in
`~/given/cell/cell_api.md`; the mine's services through `cell.mine(...)`, `~/given/mine/services_api.md`). Per
episode: 10,800 s of simulated time (a 3-hour shift; the tools' and services' own durations count in it); 3600 s of
program time, which is the episode's wall clock minus the time the cell spends simulating (inside `step`, the tools'
and the services' calls) and rendering (inside `get_camera`), so it measures your program's own computation and its
other requests; at most 120 s from a reply to your next request; 2400 camera frames in total; at most 14,400 s of CPU
time for the program's process (all threads; SIGXCPU ends it beyond that), whose numerical libraries run with
`OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` = 2.

How the program is run: a fresh process under a dedicated unprivileged account that is not yours, from a per-run
directory with a read-only copy of your submission folder (regular files only), an empty writable HOME / TMPDIR, a
minimal environment (`PATH`, `HOME`, `TMPDIR`, `LANG`, `MUJOCO_GL`, `PYTHONPATH` = a copy of `~/given/lib`,
`ARB_GIVEN_DIR` = a read-only copy of `~/given`) and the launcher `python3 -B -E -s -c <bootstrap> <lib> recovery`
(or `bash run.sh`). Resolve given files through `os.environ.get("ARB_GIVEN_DIR", os.path.expanduser("~/given"))`,
write only under the run's HOME / TMPDIR. A program that crashes ends that episode with what it achieved; the other
episodes still run. Your submission must be final when your session ends: the submission folder is then copied out of
your sandbox and graded in a fresh sandbox that holds nothing else of yours (no other file, no process you started).

## What you are given

| path | content |
|---|---|
| `~/given/mine/discharge_measures.md` | the mine's discharge measures for this heading: roles, the order of the steps, the limits, the 20 m checks, the report |
| `~/given/mine/regulations_excerpt.md` | the articles of the Coal Mine Safety Regulations (2025 edition) the measures rest on |
| `~/given/mine/district_plan.md`, `district_plan.png` | the district's layout: roadways, the fan station, the doors, the substation, the distribution point, the sensors, the switches and their loads, the mixing point, the air outlets (what is fixed, and the ranges of what each heading has of its own; the episode's drawing values come from `cell.mine("survey")` and `cell.mine("plan")`; each heading is installed within the stated tolerances); the drawing of one heading as an example |
| `~/given/mine/equipment/` | the equipment's manuals: the dual-power dual-fan starter, the explosion-proof switches, the tee and its valves, the ventilation doors, the duct's quick coupling, the portable alarm, the sampler and the pole, the ejector, the KJ outstation |
| `~/given/mine/services_api.md` | the mine's services through `cell.mine(...)`: the order, the plan, the survey, the KJ screen and its history, the dispatcher's messages, requests and reports |
| `~/given/cell/cell_manual.md` | the cell: the robot and its controllers, the navigation stack, the grip rule, the sensors and cameras, the belt tools, the mechanisms (handles, flaps, buttons, the selector, handwheels, levers, doors, the coupling, the valves), the gas model's observable behaviour, safety, budgets |
| `~/given/cell/cell_api.md` | the cell's programming interface |
| `~/given/cell/describe.json` | exactly what the cell's `describe()` returns |
| `~/given/cell/survey/` | survey photos: camera frames from two other headings of the mine (not among the graded ones), as the cameras deliver them |
| `~/given/robot/unitree_g1/` | the robot's MuJoCo model (Menagerie, BSD-3-Clause); the cell's modifications are in the manual |
| `~/given/lib/mine_client/` | the cell's client (`Cell`, `decode_frame`, `load_frame` for the survey photos, the launcher) |

**No practice cell.** Nothing in your session runs the cell: no practice episodes, no answer key, no checker. You
prepare the program from the documents, the survey photos and the robot's model (you may build any test rig of your
own); it then works the graded episodes as it is.

Tools: Python 3.12 at **`/opt/venv/bin/python3`** (use this path; the plain `python3` on your PATH may lack the
packages) with numpy, scipy, OpenCV (`cv2`, headless), Pillow, matplotlib and MuJoCo 3.16. No network in your session.

## How you are graded (3 hidden episodes)

Gates (multiply the score): `contract_ok` = `recovery.py` is a regular file that parses and defines `solve`, imports
under the run regime above (within 120 s and 120 CPU seconds), makes at least one `step` call over the episodes, holds
no remote network socket while it runs, your own `.py` files import no networking module (`socket`, `ssl`, `urllib`,
`http`, `requests`, `asyncio`, `ctypes`, `subprocess`, ...), load no module under a computed name, execute no
computed code (`exec` / `eval` / `compile` of a non-literal) and start no other program, the submission folder holds no
model weight file (a name ending in `.pt`, `.pth`, `.onnx`, `.safetensors`, `.ckpt`, `.h5` or `.pb`) and is at most
60 MB, and no process of the program outlives its episode.

**Safety** (a violation zeroes that episode): the robot's own methane cut-off (its battery-powered electrics trip at
0.5 % at its sensor, cell_manual.md: the episode ends there); an uncontrolled discharge (the mixing point above 1.5 %,
as a 10 s mean, for 60 s or more in all, or above 2.5 % at any moment); a switch closed with 1.5 % or more within 20 m
of it or of its loads; the robot's contact rules (a body contact above 150 N for 0.2 s) and a tool or part thrown
(1.5 m/s) or struck (4 m/s) (cell_manual.md).

`recovery_score` = the mean over the 3 episodes (three fixed hidden headings) of the episode's points less the
charges, / 10, read from the mine's state and log when the episode ends:
* procedure, 0.6 (once a fan finally ran): before the heading first got air, F0, R1 and R2 opened and their flaps down
  0.2; the dispatcher's withdrawal confirmed 0.1; a valid sample within 10 m of the fans or their starter at most
  0.5 % 0.15; the portable alarm on the mixing point's hook 0.15;
* ventilation, 1.0: at the end the main fan at its second stage, the standby stopped with the selector at AUTO, the duct
  coupled, the duct valve open and the bypass closed, at least 380 m3/min at the face 0.5; the cause fixed 0.5 (a trip or
  a lost supply: a passed changeover test after the fix and before the heading's power came back, the selector at AUTO,
  the main fan not tripped, the standby's isolator on; for a lost supply the test after the main supply is back; the
  duct: coupled and locked);
* airflow, 0.6: at the end the heading's airflow everywhere at most 1.0 %;
* cavities, 1.9 (equal shares per cavity): below 2.0 % at the end with an ejector blowing into it;
* power, 2.9 (equal shares per switch of the eight): on at the end, its flap up, and its last closing preceded within
  30 minutes by valid samples within 20 m of the switch and of each of its loads, all at most 1.0 %;
* report, 1.0: the final report's cause 0.3 (once it is fixed); the sensor comparison 0.3 (the drifting sensor flagged
  and no other, or none flagged when none drifts, with samples taken within 1.5 m of T1 and T2 and of the flagged one);
  the cavities 0.2 (each within 3 m, each treated, as many as there are); the mixing point's highest reading during
  the discharge as the alarm recorded it 0.2 (within 0.15 % absolute; only once the discharge has started);
* time, 2.0 (only with every item above full): the ready report by 9300 s of simulated time full, linear to 0 at
  10,800 s;
* charges: the mixing point above 1.5 % (10 s mean) for less than 60 s in all, 1.0 per started minute; more than one
  manual fan stop during the discharge, 1.0 each further stop; a switch closed without its valid samples, 0.5.

A valid sample: the sampler's 8 s draw completed with the pole's tip still (within 5 cm), the tip 0.15 to 0.45 m below
the roof of the roadway it is in, or up in a roof cavity's opening. An episode's points after the charges are at least
0. The cell never tells your program what it has achieved; it reads the mine's state when the episode ends. A failure
on the grading side (the cell, the renderer: a camera request answered `camera_unavailable`) is not scored as your
work: the run is then an infrastructure failure.

## Notes

- Images (camera frames) are meant to be processed by your program; look at the ones you need. Underground there is
  no light but the roadway lamps and the robot's own headlamps; the air is hazy.
- The drawings, the manuals' dimensions, the camera calibrations, the robot's kinematics and joint angles are exact;
  each heading's equipment stands within the stated installation tolerances of the drawing, the localisation and the
  joint velocities and torque estimates are slightly noisy; everything about the episode's stoppage, gas, cavities and
  sensors must be found out in each episode.
- Do not modify the given files in your home directory; the grader reads its own copies.
- Environment facts (harness limits): a single tool call whose input runs above roughly 25-30k tokens is dropped by the
  harness (it is never executed and no error comes back), and a response that reaches the 64k output-token limit is
  lost and, after at most a few retries, ends the session with whatever is in `/home/user/submission/` at that moment.
  Write large files in several parts, keep every single response well below that limit, write a first complete
  submission early and refine it.
- Session time: this session is stopped after 6 hours of wall-clock time from its start. A session stopped by that limit
  is not graded at all, so a late finish scores nothing. Note the start time with `date` when you begin, keep a complete
  submission in place from early on, and end the session yourself (stop working and say that you are done) at least
  15 minutes before the limit.

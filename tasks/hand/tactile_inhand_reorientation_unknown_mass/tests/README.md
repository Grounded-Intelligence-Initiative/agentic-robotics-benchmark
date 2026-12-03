# tactile_inhand_reorientation_unknown_mass — design and evidence

## Task

A cupped LEAP right hand (16 position-controlled DoF) holds a small machined part. The
submission is the hand's autonomous controller on the kit wire: READY, then per control tick
(50 Hz) `{"type":"act","t":t,"obs":obs}` answered by `{"action":{"q":[16],"hold":bool}}`. Each
hidden episode draws an object (shape, scale, mass, COM, inertia, friction) and four target
orientations in sequence; a target is credited by how far the mean hold error sits inside the
full/zero bands (0.15 / 0.50 rad); a drop or a protective stop (fingertip load over the part's
crush limit, or object load) ends the episode early. `reorientation_score` = mean episode
score over the 12 hidden objects.

What makes it hard: the part's mass, centre of mass and friction are drawn per object and only
their tolerances are published (catalog.json: scale, friction triple, per-shape
`com_offset_fraction_max`; the shell/weight/fill mechanism is not described), the 4x4 taxel
pads (with creep, hysteresis and pad zero drift) and a 96x64 wrist camera are the only object
sensing, the training service grants 6 trials, and flips require breaking and remaking contact
without leaving the cup or exceeding crush loads.

## The cell (tests/inhandcell/)

`Cell(episode, hand_nuisance, config, leap_dir)` builds the MuJoCo model: the nominal LEAP
right_hand.xml plus a palm site, four `pad_*` fingertip sites and the `wrist` camera (the same
frames the payload's `hand/cell_frames.xml` gives the agent), a catch floor, and the object
geoms from the episode record. `episode_from_seed(seed, cfg, forced_shape)` derives the whole
object deterministically from the seed (shape forced; scale x0.9-1.1, mass 60-160 g, COM offset
0-10% of bounding radius for the concentrated weight (30% of the mass) on top of a bottom-loaded
fill, via a shell/weight/fill voxel distribution; friction drawn per axis). The
hand itself is perturbed by `hand_nuisance(seed)`: per-actuator gains — the hidden hand
(`config.hand_seed = 0xA17E`) differs from the training hand (`7999500270599402466`, the only
seed in `environment/`).

Targets are drawn holdable: every candidate is held at q_home in a scratch model and must stay
within 0.12 rad for 0.6 s (starts: 2.0 s); a seed that cannot fill K targets inside max_draws
raises `TargetsUnavailable` (E0) — such a seed is not a valid episode and selection skips it.

The six shapes: cuboid, hexprism (regular hexagonal prism, 12-element symmetry group), prism,
bracket, mug, tee (two-box T profile, 2-element group). cylinder/capsule were swapped out in
F0 — the cupped hand cannot roll round parts even with the true state.

## Selection (tests/hidden/selection.json, rule version 2, pre-registered 1d1135ef,
## amendment 73aabaa5)

The rule: frozen cell + oracle (hash-pinned), one candidate per (seed, shape), admitted iff the
episode builds AND `episode_score >= 0.95` AND `ending == "completed"`, on the pool's own hand
(hidden hand for the hidden pool, training hand for the training pool). First 2 admitted per
shape become the hidden set; first 4 become the training pool. `tests/review/select_set.py`
executes it (`--shard` / `--only`); rows in `runs/inhand/selection_v2/rows.jsonl`. Rule v2
re-drew everything after the hidden mass distribution was narrowed
(`com_offset_fraction` [0.00, 0.10], `weight_fraction` 0.30); the v1 sets are retired.

Admission rates (488 candidates, frozen commit 8cb053d0, ~10 h of fleet wall time):

| pool     | cuboid | hexprism | prism | bracket | tee  | mug    |
|----------|--------|----------|-------|---------|------|--------|
| hidden   | 6/16   | 8/16     | 7/32  | 7/32    | 5/16 | 3/32   |
| training | 8/28*  | 6/12     | 6/40  | 4/80*   | 5/24*| 18/160*|

(* = amendment-extended lists.)

Chosen hidden mean oracle score: **0.9943** (12 completed, >= 0.969). Errors: 29 `TargetsUnavailable`
(8 hidden mug + 21 training mug; mug rejects ~85% of drawn targets).

## Oracle development (numbers = mean over 24 DEV seeds, tests/review/oracle_dev.py)

| round | change | mean | notes |
|-------|--------|------|-------|
| D1    | baseline MPC (ad684dd4) | 0.256 | 16 completed / 7 crush / 1 drop |
| D2a   | exact contact-sensor load (18bee524 lineage) | 0.277 | crush 7 -> 2 |
| D2b   | engage shaping + subgoal graph + re-seat | 0.424 | 19 completed, 4 drops |
| E1    | shrunk-box cost + rim guard — **reverted** | 0.393 | guard never fired |
| E2    | primitive library on all subgoals — **reverted** | 0.359 | mug crush stops via touch-sensor slice bug |
| F0    | cylinder,capsule -> hexprism,tee | 0.642 | new shape set |
| G1    | flip-conditional horizon 40 / N=48 | 0.658 | 66f7724b |
| G2    | stall-triggered primitives on flips | 0.669 | a6fab4ae; exact pad-normal + shrunk-box + load gates |
| G3    | subgoal edge limit 100 deg -> 75 deg | **0.739** | 049acd0c; 0 drops, 2 mug crush stops |

G3 (the frozen oracle): 8/24 episodes >= 0.95, 70/96 targets >= 0.9 credit, peak load 442 N,
peak tip force 12.7 N. Timing on 8 vCPUs: median ~6 wall-s per sim-s uncontended, ~11.5 under
the run's own contention; a full-timeout 80-sim-s episode ~490 s wall.

Known gaps: prism full-episode completion 0/4 (hard flips still time out); mug protective
stops on some seeds.

## Layout

- `tests/verify.py` + `test.sh`: closed-loop grader (kit Solver as agent UID, nonet seccomp,
  ProbeLock, per-episode wall cap, oracle token `_gt`). Metric `reorientation_score`, mean of
  the 12 episode scores; anchor 0.994314019134984 (validate-b7394c7a).
- `tests/hidden/`: seeds.json (12 hidden + 24 training), selection.json (the rule + runs +
  chosen), oracle_token.sha256.
- `tests/inhandcell/` + `tests/leap_hand/`: the grader's cell (hidden hand) and the nominal
  LEAP model.
- `tests/numerics_check.py` + `numerics.json`: the floating-point fingerprint under the
  OpenBLAS/NumPy pin (written on the reference machine).
- `tests/review/`: maintainer tooling (check_cell, oracle_dev, select_set, make_practice,
  fleet scripts).
- `environment/training_ground/`: the trial service (training hand only, 6-trial budget,
  60 s per trial, agent picks the part 1..24 in a fixed round-robin-by-shape order,
  robot log + ending + ~3 deg inspection).
- `environment/setup/payload/`: the agent's givens (hand datasheet + nominal model +
  cell_frames.xml, public object catalogue, practice objects, training client,
  submission_checks, wire skeleton, session_time).

## Gate 5 pre-registration

Registered 2026-11-30 (UTC); revised the same day, before any valid run, for
task version 2 (the confirm1 runs of 05c6fe33 all died on an exhausted API
credit balance and are invalid). The task under test is the commit carrying
this revision: P2 physics, selection rule v2 amendment 1, anchor
0.994314019134984 (validate-b7394c7a, reproduced exactly by
validate-94209ece), the contact settings, part tolerances and per-shape
centre-of-mass bound published to the agent, and levers applied up front by
owner decision: L1 (training budget 6 trials) and L4 (tactile creep,
hysteresis and pad drift). L2, L3 and L5 are not applied.

- Model and harness: `claude-opus-5-5` through `ale run` with the Claude Code
  harness pinned at `agent.version=2.1.326`, web search and web fetch
  disabled, the task's own `task.toml` limits (agent 28800 s, no network,
  8 vCPU / 16 GB), one run per droplet (s-8vcpu-16gb-amd), no hint or prompt
  beyond `instruction.md`.
- Validity: a run counts only if its agent phase ends without a harness or
  evaluation failure: no credential or API error, no 600 s silent-stream
  cutoff, no `stop_reason: max_tokens` empty turns dominating the end of the
  run, no 30-minute request timeout, no ModuleNotFoundError of the stack, no
  agent-phase crash, and the verifier writes a verdict. Agent-phase timeout
  at 28800 s is the task's own limit and is valid. An invalid run is
  reported with its cause and replaced by a fresh run; it is never counted.
- Pass: at least 3 valid runs; the median `reward` (engine-rounded) is
  <= 0.30 and no valid run reaches 1.0. Every valid run is reported, none is
  dropped. One run of a second model family at <= 0.30 if credentials exist.
- If the median exceeds 0.30: read the transcripts, then apply the declared
  remaining levers in order (L2 per-episode
  variation with fair discoverability; L3 6 targets with regrasp; L1 further only
  if the transcripts show heavy reliance on training trials; L5 lower camera resolution), one at a
  time, re-running Gates 1-4 after each; never a score penalty or a hidden
  requirement. A lever change voids the earlier runs for this gate.

## Results (task commit 7d766374)

- Gate 1 (engine): `ale validate` passed three times on the final task (validate-94209ece,
  validate-c042d158, validate-15274c1d): untouched reward 0.0, oracle reward 1.0, the oracle's
  reorientation_score 0.994314019134984 each time (12/12 episodes completed, 47/48 targets at
  credit >= 0.9, no drops or stops). After merging main and re-vendoring the kit (lowest-priority solver), validate-98a66095
  on the pull request's head reproduced the same: untouched 0.0, oracle 1.0, 0.994314019134984. The L4 sensor change leaves the oracle bit-identical
  (`tests/review/fairness_invariance.py`: 1612/1612 tick hashes).
- Gate 3 (shortcuts, hidden set through verify.py, `tests/review/gate3/results.md`): empty 0.0,
  hold q_home 0.0, q_home + noise 0.0, looped yaw_sweep 0.0, looped flip_attempt 0.0; the
  token oracle reproduces the anchor (diagnostic only).
- Gate 4: `ale lint`, lint_domain, task_assets, the repository test and the kit selftest pass.
- Gate 2 (honest reference) is NOT met. The ladder on the 24 training-pool parts, true pose
  given (`tests/review/honest_reference/`): exact model + nominal values (H0) 0.372; exact model +
  mass/scale ensemble (R0) 0.384; payload-only twin + published contact settings, true part
  values (T1, the twin's ceiling) 0.526; same twin, nominal values (T0) 0.126; same twin,
  ensemble over every published tolerance (R1') 0.225. The twin is faithful (field-by-field
  model diff; replay divergence 0.005 rad cuboid, 0.075 rad bracket) except for the mug, whose
  primitive collision geoms are not published (1.0 rad replay divergence over 2 s; left as a
  documented CAD-vs-part limitation by owner decision). A sensors-only controller (camera pose)
  was not built: the stop rule (>= 0.25 with true pose) was not reached. The gap between T0/R1'
  and T1 is online identification of the part's values, which the reference does not attempt.
- Gate 5 (frontier difficulty) is NOT confirmed: no valid Opus 5.5 run exists. Every run so far
  ended its agent phase early on a harness-side failure, so by the pre-registration none
  counts. Last recorded rewards on 7d766374 (confirm2): 0.05 (agent phase 3 h 11 min), 0.02
  (~3 h 37 min) and 0.05 (1 h 28 min), all three ended by `Credit balance is too low`; an
  earlier confirm2 run scored 0.00 after the agent's own `pkill` killed its session at 53 min.
  Earlier versions: 0.02 / 0.03 (explore1, revoked key), 0.04 / 0.00 / credit-ended
  (confirm1, 05c6fe33). In every run Opus built a MuJoCo twin from the payload, a camera pose
  estimator and a primitive/MPC controller within the first hour.


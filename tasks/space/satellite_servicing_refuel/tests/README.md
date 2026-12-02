# satellite_servicing_refuel: maintainers' notes (verify stage only; never shown to the agent)

## 1. What the task is

A free-floating servicer (thrusters, a 7-DoF arm, a gripper, a cap driver with a heater, a fill nozzle) captures a
tumbling client satellite by its launch adapter ring, detumbles and berths it, peels the blanket flap off the fill
valve, removes two coaxial threaded caps, runs the transfer and re-caps both to their stated torque. The agent
writes a closed_loop controller (`run.sh`); `verify.py` drives it over the kit's stdio wire (READY / reset / act /
close, probe pairs through `sat_grade.FlatProbeLock`) on the fixed hidden set `hidden/episodes.json`: 10 episodes,
one on each hidden client of `clients.json`. The metric `mean_episode_credit` is the mean of the per-episode credit
(`episode.py`, all or nothing); the reward is the kit's `ratio_rewards` against `anchor.json`.

What the task is built on:
1. **closed loop with probe pairs**: joint targets, thrust and tool switches only; no pose service for the client or
   the tool point, no inverse kinematics;
2. **camera-only relative navigation**: the client's pose, tumble and drift come only from two stereo pairs
   (navigation and wrist) under a random sun, a weak albedo fill and the servicer's own lights, against the manual's
   nominal geometry; the client's look-alike faces make wrong pose locks possible;
3. **a capture with hidden limits**: the grapple latches only with the hand matched to the ring's motion (2 cm,
   3 cm/s, 2 deg/s); the ring tears off above a hidden load (110-300 N, 80-220 N m), so a stiff arm on a tumbling
   client fails; the berth holder is compliant;
4. **per-cap hidden kind revealed only through the wrist** (`sat_sim.draw_client`): a micro-slip thread, a softening
   polymer stem (weakened for good by heat), a cold-welded thread (needs heat) and a galling thread (needs reversals,
   strips above a hidden torque); each with its breakaway, stem yield, damage to shear, rocking and heater response.
   Any limit exceeded is irreversible and ends the job.

## 2. Files

- `sat_sim.py` (the servicing model; `mli.png` is its blanket texture), `sat_env.py` (observation, action, probe
  copy, truth), `episode.py` (end, credit): byte-identical copies in `environment/commission_service/`.
- `sat_grade.py` (episode loop, probe pairs, budget), `verify.py` (privilege drop, seccomp launcher, numerics and
  render self-tests, verdict), `nonet_exec.py`, `numerics_check.py` + `numerics.json` (written in the task image),
  `robotics_grader/` (the kit, byte-identical to `shared/robotics_grader/`).
- `review/make_sets.py` (development clients, hidden candidates, salts), `review/candidates/` (the 16 candidates),
  `review/run_local.py` (the grader's loop over the real wire without root), `review/select_set.py` (the hidden set),
  `review/make_given.py` (the agent's geometry.json from the model's constants), `review/naive_baseline/` (the
  reference with every hidden-value step replaced by a generic one), `review/test_budget.py` (an over-budget reply,
  an episode's last included, is not applied), `review/test_review.py` (the checks of section 5),
  `review/proto/` (the feasibility prototypes and their measurements, dev notes outside the repository).

## 3. The reference and the anchor

`solution/oracle/oracle.py` reads the token truth (loaded into a shadow copy of the model by `oracle_main.py`) and
plans every move from it; each reply's joint targets are re-expressed from that copy's own joint readings (so probe
pairs differ). The hidden set holds the first 10 candidates, in index order, that the reference completed over the
real wire (`hidden/episode_selection.json` records every candidate run). `anchor.json` records the reference's
measured value on the set.

## 4. Measurements

See `anchor.json` and the pull request; dev notes outside the repository.

## 5. Checks for issues found on sibling tasks (`review/test_review.py`)

- a reply that exhausts the controller's time budget is not applied or scored, an episode's last included
  (`review/test_budget.py`);
- the probe copy is as consistent as the real observation: nothing reported is computed from another reported
  quantity (no tool pose), so forward kinematics cannot tell the copies apart; the check measures that the real
  joints' noise and the copy's offsets are both present and within the stated bounds;
- the renderer's near plane is 0.0002 of the model's extent, 1.7 mm (`<map znear="0.0002"/>`);
- the latch indicators equal the simulation's own constraint state at every step of a reference run, also after a
  cap is removed and after the gripper is opened;
- a retry (an `engage` or `grip` that does not latch) leaves no state behind: the latch stays false and a second try
  is judged afresh;
- frames are drawn and charged once per camera bit of the applied action; the probe copy's reply does not add a
  charge.

# rov_seabed_artifact_excavation: maintainers' notes (verify stage only; never shown to the agent)

## 1. What the task is

A work-class ROV recovers generic ceramic finds (jars, bowls, sherds), partly or wholly buried in silt, from a
2 m x 2 m excavation grid frame on the seabed into the padded basket on its skid. The agent writes a closed_loop
controller (`run.sh`); `verify.py` drives it over the kit's stdio wire (READY / reset / act / close, probe pairs
through `rov_grade.IdleAwareProbeLock`) on the fixed hidden set `hidden/episodes.json`: 10 episodes, one on each
hidden site of `sites.json`. The metric `mean_episode_credit` is the mean of the per-episode credit (`episode.py`,
all or nothing); the reward is the kit's `ratio_rewards` against `anchor.json`.

What the task is built on:
1. **closed loop with probe pairs**: low-level commands only (body thrust, Cartesian or joint arm steps, pump,
   jaws, clamp, lamps); no pose service, no inverse kinematics beyond one damped least-squares step, no "is free"
   or "where is the find" signal;
2. **self-made turbidity**: the dredge's spill, thruster wash near the bottom and contacts with the silt put silt
   into a 3-D plume grid that moves with the gusting tidal current, diffuses and settles; the cameras see through it
   (attenuation along each ray up to the depth buffer, lamp backscatter, ambient veil), behind flat ports (OpenCV
   radial distortion, per-site intrinsics) on mounts that are off nominal per site;
3. **per-find hidden state revealed only at a cost**: burial; breakout force (side suction falling with the
   exposure, base suction seeping off over a hidden time once exposed); lift limit lowered by every pull (fatigue);
   grip limit, much lower across a flaw that is visible only on a clean, lit, close look; friction; impact limit;
   dredge stand-off. Any of them exceeded breaks the find, irreversibly;
4. **a vehicle in a current**: station-keeping with a lagging thrust command, a clamp that takes a rail only when
   seated within 4 cm and 12 deg, a hard strike on the frame ends the dive; navigation with heading bias and DVL
   scale error; the frame's pose hidden (+-0.40 m, +-12 deg), found from four checkerboards.

## 2. Files

- `rov_sim.py` (the site model), `rov_env.py` (observation, action, probe copy, truth), `episode.py` (end,
  credit): byte-identical copies in `environment/commission_service/`.
- `rov_grade.py` (episode loop, probe pairs, budget), `verify.py` (privilege drop, seccomp launcher, numerics and
  render self-tests, verdict), `nonet_exec.py`, `numerics_check.py` + `numerics.json` (written in the task image),
  `robotics_grader/` (the kit, byte-identical to `shared/robotics_grader/`).
- `review/make_sets.py` (development sites, hidden candidates, salts), `review/run_local.py` (the grader's loop
  over the real wire without root), `review/select_set.py` (the hidden set), `review/naive_baseline/` (the
  reference without calibration and without breakout knowledge, pulling at once), `review/test_budget.py` (the
  regression test for the budget check after a reply's charge: an over-budget reply, an episode's last included,
  is not applied).

## 3. The reference and the anchor

`solution/oracle/oracle.py` reads the token truth and plans every move from it; each reply's Cartesian steps are
measured from the observed tool positions and its roll and pitch moments from the observed attitude (so probe pairs
differ). The hidden set holds the first 10 candidates, in index order, that the reference completed over the real
wire (`hidden/episode_selection.json` records every candidate run). `anchor.json` records the reference's measured
value on the set.

## 4. Measurements

See `anchor.json` and the pull request; dev notes outside the repository.

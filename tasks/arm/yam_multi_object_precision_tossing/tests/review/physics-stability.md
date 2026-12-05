# Free-body rotational stability

This records the physics-fix checkpoint at 6dba8c4a, before the subsequent
reference timing calibration described in reference-calibration.md.

The shared scene builder uses MuJoCo 3.3.7 `implicit` at the existing 2 ms
step. `implicitfast` omits the gyroscopic velocity derivatives and injected
rotational energy into tumbling task objects before contact. Changing the
common builder covers sorting objects, wood, rings, slot pucks and exported MJCF.
Masses, inertias, collision geometry, contact parameters, actuator gains,
reference motions, success criteria and reward thresholds are unchanged.

## Evidence

- Actual reference rollout: layout/noise seed 2, fixed per-piece Gaussian offset
  with 5 mm per-axis standard deviation shared between position and target.
  The original medium ring failed at 21.814 s with BADQACC index 68 and reached
  39.89 m/s. `fixtures/ring_divergence_actions.json` preserves all four actions.
  Its production-path replay now completes 24 s without a numerical failure.
- Contact-free zero-gravity spin [50, 30, 40] rad/s for six seconds: 12/13
  original objects gain more than 1% energy. All 13 remain energy-bounded with
  implicit. The sphere has isotropic inertia and passes both versions.
- Floor-contact stress: all 13 objects launched at 5.5 m/s with angular velocity
  [150, 90, 120] rad/s complete six seconds without numerical warnings or energy
  exceeding the initial total. Compiled object masses and inertias are positive;
  principal moments satisfy the triangle inequality. No separate mass, inertia
  or contact-parameter defect was established by this audit.
- Original-physics regressions: 13 failed, 1 passed. Fixed task suite: 72 passed.
- Unchanged reference, 32 nominal layouts (seeds 0..31): 268/416 completions.
  Another 27 layouts cover per-axis Gaussian standard deviations 5, 10 and
  20 mm on seeds 17, 0..7. All 59 rollouts complete without numerical failure.
- Paired seeds 0..7: original 66/104, fixed 67/104. Public seed 17 changes from
  13/13 to 12/13; this is not an outcome-preserving physics change.
- ALE validate-7724da79: untouched reward 0, oracle 65/104, reward 1,
  zero aborted layouts, all eight probes passed. Historical reward thresholds
  are retained; this run validates them against the new physics.

The spin/drop controls are deliberately synthetic stress tests. Author rollouts
and the authenticated oracle use privileged observations; they do not establish
ordinary RGB-D completability. The latter remains a separate deferred review item.
The measured physics fingerprint was regenerated; controller math is unchanged.
No velocity clamp, artificial damping or recovery reset masks instability.

## Regression commands

In the task's Linux test image with pytest installed, run the task suite including
`tests/test_free_body_stability.py`. Its first test isolates each real compiled
object and checks rotational energy on every step; its second replays the actual
failed action sequence through `ArenaRound.step`. The existing MJCF export test
checks exact stepped-state equality after export/reload. Run `numerics_check.py`
in the built image and `ale validate` through the pinned engine after physics edits.

## Upstream reference

MuJoCo 3.3.7 computation documentation describes the gyroscopic limitation:
https://github.com/google-deepmind/mujoco/blob/3.3.7/doc/computation/index.rst

Evidence for this change is archived in the originating Codex chat's
`outputs/yam-physics-fix`, including per-layout actions/results, synthetic controls,
red/green logs and ALE verification. Original diagnostic evidence is in
`outputs/yam-ring-repro`.

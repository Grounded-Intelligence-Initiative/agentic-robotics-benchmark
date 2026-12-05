# Continuous scoring across action boundaries

## Defect and correction

The physical world persisted across actions, but `ArenaRound.step` restarted its
hold, release, free-flight, net-crossing and lateral-sweep history at every
six-second action. It also observed only the currently selected item. Valid
events spanning an action boundary or a change of selected item/arm could lose
credit. A previously credited item regrasped during another selection could
retain stale landing eligibility.

Event state now belongs to each item. Each arm retains its 81-tick heading
history. Every physics tick updates all previously selected items; never-selected
items remain ineligible for incidental credit. Simultaneous receiver checks are
evaluated before assigning new landing flags, so only already-landed support
items qualify and dictionary order cannot create support eligibility.

The integrator, model, actuator update, simulation calls, six-second action
duration, twenty-action budget, success thresholds, normalization and reference
parameters are unchanged. Historical scores are not guaranteed unchanged: this
corrects which continuous physical events qualify.

## Causal evidence

The independent RGB-D-only AGP study produced three successful wood trajectories
under the original evaluator (wood04 trials 50, 52 and 54). All three replay
successfully before and after this correction. For each trajectory, a diagnostic
then splits the identical physical command stream at the final throw waypoint,
while the piece is airborne. The original evaluator reports failure after this
split; the corrected evaluator reports success. Every simulated tick's qpos,
qvel, qacc and time has the same SHA256 across both partitions and implementations.
Variable call duration is test instrumentation only, not a policy capability.

A production-duration example is ring-small04 trial 1: all three actions remain
six seconds. Its frozen AGP actions replay as failure under the original evaluator
and success under the correction, with an identical complete physics trace.
The fresh wood05 verification remains successful under both evaluators.

A separate experiment inserting a 3.25-second windup hold failed under both
evaluators. That timing change also changes physical interaction and is not
evidence of a repaired successful trajectory. It is retained in the audit.

## Validation

- Initial event regressions: 7 failed, 4 passed before the correction.
- Full task suite including event and real-trajectory regressions: 91 passed.
- Six subsequently added support/order regressions: all passed.
- Coverage includes cross-action hold/release/flight, changing item or arm,
  signed lateral sweep, net crossing, short hold/flight, wrong contact, regrasp,
  unselected objects, simultaneous support and same-tick support removal.
- ALE validate-6389b11b passes: untouched reward 0, reference reward 1, 68/104,
  zero numerical aborts, all eight responsiveness probes passed. These fresh
  random layouts are not a paired comparison with earlier validation runs.
- Independent code review found no blocking implementation issue.

Evidence is in the current review chat's outputs/yam-agp-next/boundary-audit,
with the public-derived regression fixture at review/fixtures/agp-wood-success.json.
The study image is yam-physics-fixed:continuous-scoring, image ID
sha256:23fb77122097bc3ba34c79b1f665b7fd4578b857732b4d7694456f6b9eeaac6b.

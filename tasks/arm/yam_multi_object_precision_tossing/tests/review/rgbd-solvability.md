# Iterative RGB-D-only solvability study with AGP Next

## Scope and current evidence

The owner requested iterative tuning on one representative layout per piece,
not a one-shot frontier-model evaluation or a sweep over all layouts. The study
uses the selected public layout (seed 17) and records each reset as a separate
training trial. Results across trials must not be presented as one complete
thirteen-piece episode.

All thirteen pieces now have terminal-confirmed successes and independent replays:

| Piece | Fresh native AGP trial | Actions | Independent replay |
| --- | --- | ---: | --- |
| Wood | wood05 / 1 | 2 | Success before and after the continuity correction |
| Small ring | ring-small04 / 1 | 3 | Success with continuous scoring; old evaluator misses it |
| Medium ring | ring-medium02 / 47, 48 | 3 | Both successful sequences replay successfully |
| Large ring | ring-large01 / 84 | 4 | Success |
| Left item 0 (orange) | left02 / 117 | 3 | Success |
| Left item 1 (blue) | left-item1-01 / 52, 54, 56 | 3 | All three successful sequences replay successfully |
| Left item 2 (yellow oval) | left-item2-01 / 36, 41 | 3 | Both successful sequences replay successfully |
| Left item 3 (orange oval) | left-item3-01 / 10 | 3 | Success |
| Left item 4 (violet) | left-item4-01 / 70, 72 | 3 | Both successful sequences replay successfully |
| Left item 5 (yellow round) | left-item5-01 / 5 | 3 | Success |
| Medium disk | slot-medium01 / 118 | 8 | Success |
| Large disk | slot-large02 / 17 | 6 | Success |
| Small disk | slot-small09 / 47, 49 | 6 | Both successful sequences replay successfully |

Wood also had three terminal-confirmed successes before the evaluator correction
(wood04 / 50, 52, 54). Its original and fresh verification trajectories replay
successfully. The small-ring old/new replay has an identical complete physics
trace; only event bookkeeping changes its credit. See continuous-scoring.md.
The final small-disk branch transfers the successful large-disk history,
remeasures its own geometry, and adjusts its grasp and throw through public trials.
Medium and large disks use face regrasp procedures discovered by the native
policy. Neighboring release timings failed; these are existence proofs, not
robustness estimates.

## Policy information boundary

An independent gpt-6-astra native model session calls an AGP Next task adapter.
Initial sessions used medium reasoning; continuations use high reasoning and
retain their native policy history and previously emitted public observations.
The medium-disk branch also receives a verbatim, provenance-recorded failed
small-disk checkpoint written by another AGP continuation from public inputs.
The large-disk branch resumes the successful medium-disk policy history, then
identifies and measures its new target from fresh RGB-D. The small-disk
branches transfer these own-policy lessons with the same information boundary.
The adapter reuses the RoboDojo AGP runner's unchanged pixel-candidate measurement,
label handling, quaternion conventions and arm-step expansion. Public robot FK
and scipy IK compile stages to ordinary joint waypoints. This is a task-specific
adapter, not the original RoboDojo ControlRuntime or a real-hardware bridge.

The policy receives RGB-D, public camera/own-robot calibration, proprioception
and terminal per-item binary rewards. It does not receive object poses, physical
properties, contact labels, private dynamics rollouts or reference motions. Shell,
apps, plugins, web and policy subagents are disabled. The coordinating chat does
not generate the successful robot actions; maintainer replay scripts only verify
frozen model-authored actions. Private evaluator evidence is outside the policy
filesystem and is not fed back into policy prompts.

The policy can propose batches of up to eight independent candidates. Each gets
its own reset, at most twenty ordinary six-second actions, and a terminal result.
Execution failure locks that trial and forces failure. Historical depth queries
read only previously emitted public RGB-D; their labels cannot enter live plans.
Read-only crops enlarge existing public RGB pixels. A public-calibration-only
kinematics query supplies FK, the world geometric Jacobian and J*qdot for
caller-specified joint states; it predicts neither dynamics nor object flight.
The adapter has twenty-one passing tests plus real native-MCP protocol checks
and independent source review.

## Interpretation and remaining work

This is author-side development support, not an additional practice service in
the released task. Original official runtime and isolation limits remain intact.
Historical trial counts include deliberate diagnostic probes, interrupted runs
and failures under the defective evaluator; they are not an unbiased difficulty
or first-attempt success-rate estimate. All raw records are retained.

Successful native sessions save perception evidence and exact action recipes.
A subsequently frozen ordinary controller is recorded in ordinary-controller/.
It passes the actual isolated protocol and response checks and scores12/104
(reward0.19) over eight fresh layouts, with8/8 probes and zero aborted layouts.
Its schedule attempts wood and up to six left pieces. This remains distinct
from the separately reset thirteen-piece evidence above. See that fixture's
audit-report.md for the earlier limited cross-layout performance and failed
iterations. The subsequent fixed-source audit at1435dbc5 scores10/104
(reward0.16), passes8/8 probes with zero aborted layouts, and passes ALE's
reportable-provenance check. See ordinary-controller/fixed-audit-report.md.

Public evidence: current chat outputs/yam-agp-next/verified-sessions and
verified-public-cases.json. Full study records are retained in the author's
yam-agp-next workspace on the validation host. Credentials are excluded from
all exported evidence.

## Reproduce the thirteen verified cases

`fixtures/agp-selected-layout-successes.json` contains one frozen successful
model-authored sequence per verified piece. From the task directory, run
`PYTHONPATH=environment MUJOCO_GL=egl python tests/review/replay_agp.py` in the
task's physics environment. This is a maintainer audit, not an evaluated policy:
it replays saved actions and checks terminal rewards on the studied layout.
The final fixture audit reports `13 independently reset cases passed`.
The source native policies measured RGB-D and developed these actions through
iterative trials; this audit does not measure perception or held-out performance.

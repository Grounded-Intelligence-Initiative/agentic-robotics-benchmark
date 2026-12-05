# PROGRESS.md · progress log for ale-robotics

## 2026-12-01 — all thirteen pieces have RGB-D AGP solvability evidence

Completed the requested iterative, selected-layout per-piece study. Small disk
slot-small09 trials 47 and 49 each use six actions and both independently replay
successfully. The final branch measures the new target from RGB-D and transfers
its own prior successful large-disk policy history. The checked-in fixture now
contains one exact successful model-authored sequence for each of thirteen pieces.
Nineteen recorded sequences across those pieces have independent audit results.
A final run of the checked-in fixture passes all thirteen independently reset cases.
All alternative failed branches and diagnostic trials are retained; redundant
policy runs were stopped after verification. No physics or success thresholds
changed for the disk successes. Each piece starts from a separate reset, so this
is not a full thirteen-piece, twenty-action episode or a one-shot success rate.
Formal run.sh packaging and held-out/generalization checks remain separate work.

## 2026-12-01 — medium and large disks independently verified by AGP

Twelve of thirteen pieces now have separate selected-layout success evidence.
Medium disk slot-medium01 trial 118 uses eight actions; large disk slot-large02
trial 17 uses six. Both frozen sequences replay successfully in fresh simulator
instances. Added these exact model-authored actions to the audit fixture and
recorded their public-only policy-history transfer. No physics, thresholds or
reference actions changed. The small disk remains in active AGP development.
These cases remain independent resets, not a complete thirteen-piece episode.

## 2026-12-01 — all six left pieces verified by RGB-D AGP

The selected-layout study now independently verifies ten of thirteen pieces:
wood, all three rings, and all six left sorting pieces. Added yellow oval
trials 36/41, orange oval trial 10, violet trials 70/72, and yellow round trial 5;
each uses three actions and every reported successful sequence replays. The
checked-in audit fixture now retains one case for each of the ten pieces.

Remaining work is the three disk/slot tasks, with separate small/medium/large
AGP continuations. Public-only failed checkpoints are shared with recorded
provenance; fresh target geometry is measured in every new task. Per-piece
successes are separate resets and do not establish a complete 20-action episode,
first-attempt success rate, held-out generalization or formal run.sh deployment.

## 2026-12-01 — six AGP RGB-D per-piece successes independently replayed

Extended the selected-layout study to six pieces: wood (2 actions), small and
medium rings (3 each), large ring (4), orange left item 0 and blue left item 1
(3 each). Medium-ring trials 47/48 and blue trials 52/54/56 all replay; the
fixture retains one representative successful sequence for each piece. These
are independent reset trials, not one six-piece or thirteen-piece episode.

Added a small audit replay script and frozen public-policy action fixture.
The adapter now has read-only public-image crops and calibrated own-robot
FK/Jacobian/twist queries. Twenty-one adapter tests, actual MCP smoke checks,
and independent code review pass. Physics and scoring remain at the prior
continuous-scoring correction. Remaining work: three disks and left items 2..5;
no formal run.sh, response-deadline or held-out-layout claim yet.

## 2026-12-01 — AGP RGB-D successes and continuous scoring correction

Started the owner-authorized iterative AGP Next study on one representative
layout per piece. Independent RGB-D-only policies verified wood in two actions
and the small ring in three, with frozen-action replay. Wood first succeeded
under the old evaluator; the small-ring replay exposed an action-boundary scoring
defect. Other eleven pieces remain in progress. These are separate trials, not
a thirteen-piece episode or a one-shot evaluation.

Fixed persistent hold/release/flight/net/lateral history across actions and
continued tracking previously selected items when the action target changes.
Unselected items cannot gain incidental credit; regrasp invalidates old credit.
Physical inputs, thresholds and reference parameters are unchanged. Identical
full physics hashes accompany the scoring-boundary counterexample and real
small-ring old/new replay.

Validation: 91 full task tests plus six added support/order tests pass; independent
review passes. ALE validate-6389b11b passes untouched0/oracle1, 68/104, no aborts,
8/8 probes. Details: task tests/review/continuous-scoring.md and rgbd-solvability.md.
Next: continue AGP medium/large rings, disk/slot family and six left items; keep
training trials distinct, then assess ordinary submission packaging. No standalone
RGB-D run.sh or full thirteen-piece ordinary rollout is claimed yet.

## 2026-12-01 — recalibrated YAM large-ring reference release

Following the implicit-integrator fix, advanced only the large-ring release
parameter by 8 ms. A seed-17 timing scan identified the change; parameters were
frozen before paired regression. Updated the authenticated reference manifest.
Public seed 17 returns to 13/13 in 14 actions. A new full-layout regression failed
at 12/13 before calibration and passes after it; final task suite: 73 passed.

Paired seeds 0..31 improve from 268/416 to 275/416: seven layouts gain one and
none regress. Excluding tuned seed 17, the other 31 improve 256/403 -> 262/403.
Six 5/20 mm biased-observation rollouts also finish without numerical errors.
ALE validate-f2736a82 passes: untouched 0, oracle 1, 65/104, zero aborted layouts,
all eight probes passed. Physics and reward thresholds are unchanged. Linux root
pytest, ALE/domain lint and independent review pass. Reference hashes match.

Details: task tests/review/reference-calibration.md. Evidence and comparison video:
current chat outputs/yam-reference-retune; remote yam-13-harder-experiments/reference-retune.
Committed and synchronized to validation host, not pushed. Next: owner review and
integration; ordinary RGB-D completability remains deferred.

## 2026-12-01 — fixed shared YAM free-body rotational instability

Changed the common scene builder from MuJoCo 3.3.7 implicitfast to implicit at
2 ms. The diagnosed gyroscopic energy injection affects 12/13 task objects in
a six-second contact-free spin test; all 13 now pass. All 13 high-spin floor-drop
controls also remain finite and energy-bounded. Compiled object mass/inertia
checks found no separate defect requiring parameter edits. Geometry, contact
parameters, gains, reference motions and success criteria are unchanged.

Added per-object energy regressions and the actual seed-2 four-action failure
fixture. Before the fix: 13 failed, 1 passed; final task suite: 72 passed. The
original stationary-receiver constant assertion was removed in favor of the
new behavioral coverage; stationary/exported-state checks still pass. Regenerated
the physics fingerprint; the controller fingerprint remains unchanged.

Validation: 32 nominal seeds 0..31 score 268/416, plus 27 fixed-offset reference
rollouts (5/10/20 mm per-axis standard deviation, seeds 17 and 0..7), all without
numerical failure. Paired seeds 0..7: old 66/104, new 67/104. Public seed 17 changes
from 13/13 to 12/13; old motion templates were not retuned. ALE validate-7724da79
passes unchanged reward thresholds: untouched 0, oracle 1, 65/104 completions,
zero numerical aborts, all eight probes pass. Anchor provenance now records this
revalidation without changing value/full_at. Image build, ALE/domain lint,
Linux repository pytest and independent code review pass. macOS repository pytest
is unsuitable for its Linux process tests (100 failures, including missing /proc);
the same complete suite passed on the Linux host. This is not a task-code failure.

Evidence: current chat outputs/yam-physics-fix, also remote
/home/realhand01/ALE-Robotics-Contribution/yam-13-harder-experiments/physics-fix.
Details and limitations: task tests/review/physics-stability.md. Changes are
committed locally and synchronized to the validation host, not pushed. Next:
owner review/integration; ordinary RGB-D completability remains explicitly deferred.

## 2026-11-30 — reproduced YAM ring energy divergence

Follow-up to the scoped fixes below. Original MuJoCo 3.3.7 physics and reference
assets were used for author-only diagnosis. Thirty-two layouts with independent
5 mm-standard-deviation position/target offsets completed without a numerical
failure. A second search sharing one offset between each piece's position and
target stopped at its third layout: layout seed 2, noise seed 2, medium ring,
`mjWARN_BADQACC at index 68; time 21.814`, peak speed 39.89265081711272 m/s.
The PR does not specify whether these two offsets share a draw; this is our own
reproducer, not the validator's exact small-ring/index-61/31.604 s case.

Replaying the four saved actions reproduces the error, peak speed and full trace
hash exactly: `cde693ceeacbe937df915f5a58a75fdc99fbb25efea866be5515a032d3e58ce2`.
From its exact integration state at 16.880 s, holding the same robot actuator
inputs, `implicitfast` reproduces the failure and `implicit` runs six more seconds
without warnings (peak speed 6.212683703190972 m/s). The affected ring only contacts
the floor after this branch. Energy grows already in free flight under
`implicitfast`; floor contacts accompany translational speed increases. A separate
contact-free, zero-gravity spin control corroborates rotational numerical energy
growth. This matches the documented fast-spinning free-body limitation of 3.3.7.

Production physics, task scoring and anchor remain unchanged. Evidence, snapshots,
exact actions, scripts and comparison video are saved in the current Codex chat's
`outputs/yam-ring-repro`; remote originals are under
`/home/realhand01/ALE-Robotics-Contribution/yam-13-harder-experiments/ring-repro-shared`
and `ring-snapshot-compare`. Next: use this deterministic case to evaluate an
integrator/timestep remedy, then regress original grasp/toss outcomes, the numerical
fingerprint and anchor. A stable `implicit` diagnostic alone is not a validated
production fix. RGB-D completability remains deferred by the owner.

## 2026-11-30 — YAM PR #223 numerical-failure handling and actuator contract

Addressed the implementation portions of validator blockers 2 and 3 on top of
`367bcfd85eb85facc46b6bcf6453af611abb33d4`. The owner explicitly deferred blocker 1
(ordinary RGB-D path completability); no sensor-only controller or model evaluation
was started in this change.

- `NumericalPhysicsError` now aborts only its layout with 0/13, keeps that layout in
  the denominator, and continues the remaining layouts without consuming a solver
  restart. Numerical preflight and unrelated runtime errors still fail verification.
- Private episode records retain the reason, phase, turn, seeds, attempted actions,
  valid recorded frames and failed-world arrays. Invalid state is not passed to
  `arena.result()`. Alternate-world initialization and observation failures are
  covered, including cleanup and correct failed-world attribution.
- The public kit now includes `robot_actuators.json`: the 2 ms timestep, reference
  slew limits, PD gains, bias compensation, motor limits, gripper servo/coupling,
  damping and armature. Instruction and kit documentation explain execution order.
- Validation: original task baseline 46 passed; 11 new regressions failed before
  implementation, then passed. Independent review caught an alternate-world
  diagnostic mismatch; its additional regression failed before correction. Final
  task suite: 58 passed. Repository pytest, ALE lint, domain lint and diff check
  passed. The actual task image builds; the original physics/controller numerical
  fingerprints match; the agent UID can read actuator calibration and cannot
  import MuJoCo. No scored physics parameters, success criteria or anchor changed.
- Ring investigation: four explicitly synthetic six-second seed-17 drops at
  5.5 m/s, varying tilt and spin, settled without numerical warnings. The final
  compiled small ring has 24 box geoms, mass 0.03475272 kg, solref [0.004, 1],
  solimp [0.98, 0.999, 0.001, 0.5, 2] and a 0.002 s timestep. These short diagnostics
  do not reproduce or explain the validator's failing rollout. Its layout seed,
  perturbation values or exact action sequence are still needed for targeted
  root-cause work; do not describe the ring energy instability as fixed.

Next at that checkpoint (superseded by the follow-up above): keep blocker 1 deferred until requested. For blocker 2's remaining physical
investigation, obtain the validator's failing inputs and replay them with the new
diagnostics. No full ALE validation, anchor recalibration, new frontier-model run,
PR comment or remote push was performed for this scoped change.

> **What this is:** the progress source of truth for this repository, maintained by people
> and agents alike. It records milestone state, the last stopping point, known gotchas and the
> next step. **Disk is the truth** (git + this file + `CLAUDE.md`); a session's context is a
> volatile cache. Read this file first; update it (state / next step / gotchas) and commit
> before every hand-off. Where it disagrees with the code or `git log`, the code wins: fix
> this file.
>
> Last updated: 2026-12-03 (§23: the graders score as measured: the kit's reward is the
> task's metric itself, the benchmark's gate accepts a reference solution at its review
> line, and `tests/anchor.json` is review material; every task carries the new kit, the
> grasp task's metric is a fraction, `keyed_nut_peg_assembly` is at amendment 13, and four
> tasks went through the gate for real).
> Before that: 2026-12-02 (§22: scores
> are as measured, first step `scripts/trajectories.py`;
> §21: what was run after the rename, and `keyed_nut_peg_assembly`'s amendment 12; §20:
> `scripts/task_assets.py` reads the verifier-side URLs too; §19: the repository is
> `ale-robotics`, the asset dataset `ale-robo/ale-robotics-assets`). Before that: 2026-11-30 (§18: `vendor/ale` @ `01de168`, the
> Antigravity CLI adapter lists Gemini 4 Neon, Carbon and Hydrogen); 2026-11-23 (the platform key `subsystems`
> is removed from `tasks/platforms.json`: no task was filed under it; eleven platforms remain);
> 2026-11-17 (§14: one stage per task card; `driving` and `ground` become one
> platform, `ground` "Ground vehicle"); 2026-11-16 (§13: task cards in
> `tasks/cards.toml`, the `ground` platform, the merge gate and the GPU-model check); 2026-11-14 (§12: the grasp task pins OpenBLAS
> to its Haswell kernels); 2026-11-09 (§11: `vendor/ale` @ `bfb7505`, a task names its GPU
> models); 2026-11-07 (§10: the asset dataset is renamed `ale-robotics-assets`).

## 0. 2026-09-07 — created by the rebrand from "ALE Robotics"

Origin: the maintainers' repository `ale-robotics-benchmark-private` at `86c2285` (its
history, including the Chinese progress log, stays there, archived) and the public mirror
`ale-robotics-benchmark` (archived, tag `legacy-v0.5-final`). This repository starts with a
fresh history and replaces both: it is public and carries every task folder whole, `oracle/`
and `verify/` included.

- **Layout flattened.** `ale-domain/tasks/` → `tasks/`, `ale-domain/templates/` →
  `templates/`, `ale-domain/identity-history.json` → `identity-history.json`,
  `ale-domain/_evidence/` → `docs/evidence/`, `ale-domain/README.md` → `tasks/README.md`.
  Verified with the engine loader: `drone_hover`'s `spec_hash` and `content_digest` are
  unchanged (a folder's location is not part of its identity), so `identity-history.json`
  still describes the tree.
- **Staging retired.** Both contribution channels (a pull request opened by hand; the
  website upload whose bot opens the same pull request) land a task directly at
  `tasks/<direction>/<slug>/`. Deleted: `contrib-staging/`, `scripts/promote_contribution.py`,
  `.github/workflows/promote-on-merge.yml`, `scripts/publish_public.py` and its tests.
  `.github/workflows/pr-checks.yml` now runs the full check set on the final path, needs no
  secret (fork pull requests run it), and its registry identity cross-check treats a slug the
  history does not know as a notice, not a failure. `scripts/lint_domain.py` gained battery 7
  (placement: `tasks/<metadata.direction>/<name>/`); `harness/ale_onboard.py` and the lint
  walk only `tasks/` and `templates/`, never the repository root (that would descend into
  `vendor/ale`). `.github/PULL_REQUEST_TEMPLATE.md` is new.
- **Renamed.** `pyproject` name `agentic-robotics-benchmark`; the download is
  `agentic-robotics-task-template.zip` with folder `agentic-robotics-task-template/`;
  `export_registry.py` release name "Agentic Robotics Benchmark" (`provenance.tasks_repo`
  follows the directory name); `GETTING-STARTED.md` rewritten for the two channels and the
  new domain `agentic-robotics-benchmark.org`; README, README.zh-CN, CLAUDE.md, CONTRIBUTING.md
  (new), docs and skills rewritten for the brand and the flat paths. Added `LICENSE`
  (Apache-2.0, from the old public mirror) and `NOTICE`.
- **Unchanged on purpose** (runtime identifiers stay until a separate decision): `ALE_*`
  environment variables, the protocol names `ale-engine-run/v1` and
  `ale-robotics-task-registry/v2`, the console scripts `ale-onboard` / `ale-export`,
  `harness/export_run.py`'s exporter and benchmark names (they travel in bundle manifests
  the server reads), the engine pin `vendor/ale` @ `90a7c1c`, and every file of
  `tasks/control/drone_hover` (its `task.yaml` and `verify/verify.py` still carry three
  comments saying "ALE Robotics domain policy"; editing them would change the task's
  `content_digest`, so they go when the task goes: owner decision, delete `drone_hover` when
  the first community task is merged).
- **Not carried over** (owner decision; they live in the archived private repository):
  the Chinese `PROGRESS.md` history, `docs/prompts/` (session hand-off briefs),
  `docs/dev/archive/` (the pre-ALE snapshot and audits), `docs/tree_diagram/` (the taxonomy
  visualisation source; the workspace repository keeps the taxonomy markdown).
- **Verified at creation:** `uv run pytest -q` 225 passed, 1 skipped (the website registry
  cross-check, which runs when the website checkout is next to this repository); `ale lint ../../tasks` and
  `ale lint ../../templates` ok from `vendor/ale`; `scripts/lint_domain.py .` ok;
  `robotics_grader` selftest passed; the template's vendored kit byte-identical to
  `shared/`; the workflow file parses; a clean registry export reproduces
  `identity-history.json` byte for byte and the template zip builds (22 entries); ruff reports
  the same nine pre-existing style notes as before (non-blocking in CI).

## 1. 2026-09-08 — pushed; the pending contribution re-opened here

- `main` pushed to `https://github.com/Grounded-Intelligence-Initiative/agentic-robotics-benchmark`
  after the owner signed off the privacy checklist; the first `pr-checks` run on `main` is
  green (engine lint over `tasks/` + `templates/`, identity cross-check, static checks).
- The contribution `fault_adaptive_spacecraft_docking` (old repository PR #14, uploaded on
  the website by Jiankai-Sun, revision 2) is re-opened here as https://github.com/Grounded-Intelligence-Initiative/agentic-robotics-benchmark/pull/1 on branch
  `contrib/fault_adaptive_spacecraft_docking`: commit 1 = the 20 uploaded files byte for
  byte at `tasks/control/fault_adaptive_spacecraft_docking/`; commit 2 = `verify/robotics_grader/`
  re-vendored from `shared/` (the upload carried the 2026-09-05 kit). Old PR #14 closed with
  a pointer. Still to do by a maintainer before merge: `ale validate` (the anchor was a
  dry-run measurement; the oracle runs three hours).

## 2. 2026-09-08 — website live; both channels rehearsed

- The website (`agentic-robotics-benchmark-website`, formerly `ale-robotics-website`) is live
  on `https://agentic-robotics-benchmark.org` with the two-channel Contribute page, the
  download built from this repository at `b04359f`, and the registry exported from the same
  commit; `ale-robotics.org` and its `www` 301 to the new domain.
- Dress rehearsal with a template-derived task `rehearsal_reach_20260908` (uav/control;
  anchor `0.0813` measured by `ale validate` on the maintainer's machine, oracle exactly 1.0):
  channel A (pull request #2, opened by hand) and channel B (pull request #3, opened by the
  website's bot after the upload precheck) produced byte-identical trees at
  `tasks/control/rehearsal_reach_20260908/` (20 files, same modes, nothing outside the
  folder), and `pr-checks.yml` passed on both. Both were closed without merging and their
  branches deleted, as planned.
- Website follow-ups found by the rehearsal and fixed the same day: the `www` alias of the
  new domain (Caddyfile `WWW_DOMAIN`), and a 500 on `POST /api/v1/challenges` caused by the
  rename creating a second release row (the website's seed now keys the release by version
  and merges duplicates).

## 3. 2026-09-08 — the paper-onboarding skill link removed

- `.claude/skills/onboard_paper` was a symlink to `skill/`, the paper-reproduction
  onboarding skill of the project's first months; its target had been deleted long before
  the rebrand copied the dangling link over. Removed (owner decision: the benchmark is not
  about reproducing papers, so no replacement). The repository has no `.claude/` directory
  now; the agent-facing skills are the ones under `skills/onboard-*/`, routed by
  `skills/onboard-task/SKILL.md`. `docs/research/agentic-robotics-survey.md` pointed at
  the old `skills/SKILL.md`; it then pointed at the router (the survey left this repository
  on 2026-10-17).

## 4. 2026-10-12 — `drone_hover` is now `tasks/uav/uav_hover`; tasks are placed by platform

- Owner decisions: `tasks/control/drone_hover` becomes `tasks/uav/uav_hover`
  (`name: uav_hover`), a dummy task that frontier models complete easily, kept only to show
  what a task's file structure looks like. This replaces "delete it with the first merged
  community task". `tasks/README.md` is now one paragraph saying so: there is no open-loop /
  closed-loop distinction any more.
- A landed task sits at `tasks/<metadata.platform>/<name>/` (was
  `tasks/<metadata.direction>/<name>/`). Changed with it: `scripts/lint_domain.py` battery 7,
  the instantiate target of `harness/ale_onboard.py`, the template download's getting-started
  text (`scripts/build_template_zip.py`), the comment in `templates/task/task.yaml`, the pull
  request template, the comments in `pr-checks.yml`, README, README.zh-CN, CONTRIBUTING,
  CLAUDE.md, docs and skills. The tests now refuse a direction-named folder.
- Identity: the new `name` gives the task a new `spec_hash` and `content_digest`, so the
  registry identity cross-check reports `uav_hover` as a new task; `identity-history.json`
  keeps the `drone_hover` record. `image/` is untouched, so the image identity (and an image
  already built from it) carries over; its Dockerfile still says `drone-hover` in two log
  lines and one comment.
- Verified locally (the `pr-checks.yml` steps): `ale lint ../../tasks` and
  `../../templates` ok; registry export + identity cross-check ok (`uav_hover` new);
  `robotics_grader` selftest and the vendored-kit diff ok; `uv run pytest -q` all passed with
  the engine venv present (the template-zip test, which refuses a dirty tree, passed on a
  clean throwaway commit); `scripts/lint_domain.py .` ok; ruff reports the same nine
  pre-existing notes.

## 5. 2026-10-15 — the benchmark owns its taxonomy; `direction` and `metric` metadata retired

- Owner decisions: this repository is self-sustaining, and the website is only a front end
  that displays what this repository exports. The platform vocabulary is
  `tasks/platforms.json`, fixed keys `arm` (robotic arm), `hand` (dexterous hand),
  `quadruped`, `humanoid`, `uav`, `driving` (autonomous driving), `underwater` (UUV/AUV),
  `space` (space robot), `soft`, `surgical`, `swarm`, `subsystems`. `metadata.direction` is
  removed: platform is the only taxonomy field. `metadata.metric` is removed: upstream ALE
  does not define it (its metadata is "optional descriptive values; no runtime behavior"), and
  the metric and its direction are declared in `verify/anchor.json` only, where the grader
  reads them.
- `scripts/lint_domain.py`: battery 7 refuses a `metadata.platform` outside the vocabulary;
  the metric checks (named, not hardware-dependent, `direction` higher or lower) read
  `verify/anchor.json`; the two "task.yaml and anchor.json agree" checks are gone; stale
  `direction` / `metric` metadata is ignored, like `genre` / `paper`.
- `scripts/export_registry.py`: `platforms` comes from `tasks/platforms.json`; a task whose
  platform is not a key is refused; `metric_name` / `metric_direction` / `metric_label` come
  from `verify/anchor.json`; no per-task `direction`, no `directions`, no `category_tree`, no
  `hardware_invariant` (a self-declaration nothing checked; the lint's token rule is what
  enforces invariance); `--carry-over` is removed; `tasks/platforms.json` is held to the same
  clean-tree rule as the task folders, since it goes into the document. `schema_version` stays
  `ale-robotics-task-registry/v2` on purpose: the website's sync treats any other version as
  a legacy merge and its seed refuses unknown versions, whereas a v2 document without
  `direction` fails the website's current schema closed (nothing is written).
- `harness/ale_onboard.py`: the spec's `platform` must be a key (the `misc` fallback is gone),
  and the spec's metric name and direction are written into the copied `verify/anchor.json`
  (a name without a direction is `higher`, never the template's `lower`). The gates check that
  the grader reports the anchor's metric: an oracle record without it is `needs_input` (the
  anchor's name is what the export publishes and the server's recompute looks up). An anchor
  still at `TODO` names no metric, and `needs_anchor` then asks for the name with the value.
- Template: `metadata: {platform: TODO}` with the key list; the anchor's `metric` is `TODO`
  (the template grader's `mean_goal_distance` is an example, not a default);
  `templates/README.md`, the template-zip guide, README, README.zh-CN, CONTRIBUTING,
  CLAUDE.md, docs and skills follow; the two 2026-09-02 design records carry a dated note. The
  pointers that called `tasks/README.md` the task contract now point at `templates/README.md`,
  and the upload docs carry an interim note (the website still runs the old form: open the
  pull request yourself). The test that read the sibling website checkout is deleted (the
  dependency pointed the wrong way).
- `uav_hover`: metadata reduced to `platform: uav`; its anchor gains `"direction": "higher"`
  (its grader already hard-codes higher), so its `spec_hash` and `content_digest` change again
  (still not in `identity-history.json`; CI reports it as a new task).
- Verified locally (the `pr-checks.yml` steps): `ale lint ../../tasks` and `../../templates` ok
  (`tasks/platforms.json` is invisible to the engine); registry export ok (`platforms` = the 12
  keys; no `direction`, `directions` or `category_tree`) and identity cross-check ok (`uav_hover`
  new); `robotics_grader` selftest and the vendored-kit diff ok; `uv run pytest -q` all passed
  (the template-zip test on a clean throwaway commit); `scripts/lint_domain.py .` ok; ruff the
  same nine pre-existing notes.
- Still bound to the website (not changed here, candidates for a later pass): website policy
  copied into this repository's text (upload URL, size limits, the precheck rule list); the
  JSON Schemas of the registry and of `ale-engine-run/v1` exist only in the website
  (`packages/contracts/schemas`); `provenance.tasks_repo` is the clone's directory name; the
  `episode_id` pattern in `harness/export_run.py` mirrors the server's.

## 6. 2026-10-15 — display-only website; the spacecraft task is the worked example

- Owner decisions: the website is a display-only front end. It shows the tasks, and its
  submission page links the contribution guidelines (two Google Docs, English and Chinese,
  `/view` links). It takes no uploads and no run or score submissions, and the leaderboard is
  removed for now. The registry and submission-bundle JSON Schemas are decoupled from the
  website. `ale-export` is removed. Contribution follows the guidelines: sign up, register
  the Task Name (= folder = `task.yaml` `name`), measure difficulty with frontier models
  (target roughly below 0.5), and open a pull request.
- #6 (kit). The grader's seed stream is BLAKE2b keyed by OS entropy. Before, splitmix64 let
  a solver rebuild the stream from probe perturbations and compute the next episode's seed.
  - After an aborted episode the solver is restarted: at most 3 times, with its process group
    stopped and READY required again. A stray reply line no longer cascades into every later
    episode.
  - The template charges an aborted episode what standing still would cost. It used to drop
    aborted episodes, so a weak policy could abort its bad starts and score 1.0.
  - Malformed actions abort an episode instead of crashing the grader.
- #1 merged (merge commit, contributor history kept) after a maintainer pass on its branch.
  - The agent held a byte-identical simulator copy, and 31-bit LCG seeding let it
    brute-force each episode's seed. Episodes now use 64-bit, keyed-hash seeding.
  - The instruction now matches the grader.
  - The anchor was re-measured: 40 fresh oracle runs, mean 0.7440 (sd 0.063); `full_at` went
    from 0.90 to 0.75. With 0.90, 2 of 31 fresh runs failed `ale validate`.
  - Eight fresh validates passed. The `contrib/fault_adaptive_spacecraft_docking` branch is
    kept because the guidelines link to it.
- This change:
  - `tasks/uav/uav_hover` removed. A dummy that frontier models solve cannot be a real
    example or a submittable task. `tasks/README.md` names the spacecraft task as the worked
    example.
  - Removed: `harness/{export_run,bundle_crypto,redact,trajectory,integrity}.py`, their
    tests and fixtures, `docs/submission-format.md`, `scripts/build_template_zip.py` and
    its tests, and the `zstandard` and `pyrage` dependencies.
  - `schemas/task-registry.schema.json` is the registry's contract, tested against the
    export.
  - `provenance.tasks_repo` is the origin's `owner/name`.
  - Docs follow the guidelines: one path, a frontier-model difficulty test, and no website
    channel. The security model now lists the limits that matter (open egress during verify;
    the probe lock is not a proof of honesty).
- Measured on 2026-10-13, on the previous version of the task: Fable 5.1 1.0, Opus 5.5 1.0,
  Opus 5 0.84, Fable 5 0.74. The 2026-10-15 runs on the merged version use an evaluation copy
  whose image only adds harness workarounds (outside the repository, `arb-eval`): the stream
  idle timeout, a `.pth` so the harness's hard-coded `PATH` still finds the venv's numpy, and
  for the later runs `CLAUDE_CODE_MAX_OUTPUT_TOKENS`. Results (n = 1 per configuration):
  - Opus 5.5: reward 1.0 twice (`mean_docking_quality` 0.940 and 0.982; ratio 1.26 and 1.32;
    46/48 and 48/48 docked).
  - Opus 5: the first run ended in an API error before writing `run.sh`. The second hit the
    3 h agent timeout (no score); its leftover submission, scored afterwards in the sandbox,
    reaches reward 1.0 (0.740, ratio 0.99).
  - Fable 5.1 and Fable 5: empty submissions, reward 0. Every long turn hit the response
    cap (64k, then 100k) or the gateway's 30-minute request limit (at 128k) with no text and
    no tool call, so this is an evaluation-stack failure, not difficulty.
  - Conclusion: the task does not stump frontier models; its difficulty must go up (results
    posted on #1 for its author). About $104 at list prices.

## 7. 2026-10-21 — task assets: one configuration file names the asset repository

Tasks with large agent-visible files fetch them at image build from the Hugging Face dataset
`grounded-intelligence-initiative/ale-robotics-assets` (first used by the open pull
request #13). The dataset is now named once, in `task-assets.toml`; `scripts/task_assets.py`
writes it into every task's `image/assets.sha256` (`sync`), checks it in CI (`check`) and
writes a new task's list (`list`); `shared/task_assets/fetch_assets.py` is the canonical
fetcher that each such task vendors byte-identically (it also takes an `endpoint`, so a mirror
works). Renaming the dataset = edit `task-assets.toml`, run `sync`, commit; every task with
assets then gets a new content digest (re-export the registry after the merge). Usage:
`docs/task-assets.md`.

- Uses: `robotic_arm_cad_design_from_photos` (#15, merged; dataset commit `ccf1b9b`) and the open #13
  (`robotic_arm_replica_requirements_from_photos`), both on the canonical fetcher and the synced header.
- Next: export the registry for #15's new slug (`identity-history.json`).

## 8. 2026-11-03 — the tasks move to the Harbor-based engine

Upstream ALE adopted Harbor's task format. `vendor/ale` moves from `90a7c1c` to upstream
`main` `1cdbc02` (engine version 0.1.1), which no longer loads a `task.yaml`, so every task,
the template, the kit and the docs move with it. What a task measures does not change: the
instructions, the images' software, the graders' numbers, the anchors, the hidden data and
the agent-visible payloads are the same.

- **The task folder.** `task.yaml` → `task.toml`: `schema_version = "1.4+ale.1"`, strict
  (an unknown key fails); `[task] name = "grounded-intelligence-initiative/<slug>"`, the slug
  still the folder name, the registry `slug` and the Task Name; `[metadata] platform`;
  resources in `[environment]`; `timeouts.agent` / `timeouts.verify` → `[agent].timeout_sec`
  / `[verifier].timeout_sec`; `network: {mode: block}` →
  `[agent].network_mode = "no-network"`; separate verification →
  `[verifier] environment_mode = "separate"` + `[verifier.environment]`;
  `tools/mcp/*.toml` → `[[environment.mcp_servers]]`. `image/` →
  `environment/` (build context: `environment/` less `setup/`); the base
  `container-ubuntu22-base:latest` → `:0.1.1`, since `ale lint` refuses `latest` and an
  untagged `FROM`. `setup/run.sh` + `setup/payload/` → `environment/setup/setup.sh` +
  `environment/setup/payload/`, staged at `/opt/ale/setup` and run there as root (a fixed
  1800 s bound; no timeout field). `verify/` → `tests/` (`run.sh` → `test.sh`), staged
  root-only at `/opt/ale/tests`. `oracle/run.sh` → `solution/solve.sh`, staged at
  `~/.ale-solution` and run there as the agent. A task's top level holds only `task.toml`,
  `instruction.md`, `environment/`, `tests/`, `solution/` and `.ale-cache`; review tooling
  that sat in a task's `tools/` moved to `tests/review/`. `params`, variants and instruction
  templates are gone upstream (no task used them).
- **The result.** The engine reads `/logs/verifier/reward.json` (`{"reward": x}`, x finite in
  [0, 1], rounded half-up to two decimals) and keeps `verification.json` beside it. The kit's
  `write_verdict(verdict, path=None, diagnostic=None)` takes the same `{"rewards", "metrics"}`
  verdict as before. In the engine it calls `ale_verify.write`, which writes both files
  (`verification.json` carries `metrics`, the unrounded `metrics.reward_exact` and the
  grader's `diagnostic`); with a `path` it writes the plain envelope there (the selftest, a
  host-side run). `ale_verify.Verification` / `CheckResult`, `ALE_VERDICT_PATH` and
  `ALE_VERIFICATION_PATH` are gone.
- **The gates.** `ale lint` and `ale validate` still run from `vendor/ale`, whose venv is set
  up with `uv sync --frozen --all-groups`. Validate gates `reward` alone, after the rounding:
  untouched 0.0, oracle 1.0 (`untouched_nonzero`, `oracle_not_full`; an episode that does not
  complete fails as `untouched_not_completed` / `oracle_not_completed`; exit 2). The kit is
  vendored at `tests/robotics_grader/`, and `pr-checks.yml` compares that path.
- **Unchanged on purpose.** The Hugging Face asset flow (`environment/assets.sha256` + the
  vendored `environment/fetch_assets.py`, at image build, pinned by dataset commit and per-file
  sha256); upstream's `ale assets` (one gated dataset per source repository, pulled before the
  build) is a different mechanism and is not adopted. Each task's verification mode (shared,
  or separate where a task already was). Processes started by setup outlive it, shared
  verification runs in the solver's sandbox as root, separate verification restores only the
  declared `artifacts`, and `tests/` and `solution/` are absent while the agent works.
- **Identity.** Every task's `spec_hash` and `content_digest` change (the name gains the
  organization, and every file moved), so the registry identity cross-check fails for every
  known slug until `identity-history.json` records the new identities: the history was
  re-exported from the clean converted tree and pushed with the migration.
- **Validated so far.** `tasks/space/fault_adaptive_spacecraft_docking`, converted, on
  `1cdbc02`: run `validate-44ad164a` passed, untouched `reward` 0.0 ("scoring 0: no
  submission at /home/user/submission/run.sh") and oracle 1.0 (ratio 1.02,
  `mean_docking_quality` 0.759, 48 episodes, 690 probes, match lock ok).
  `tasks/arm/arm_hidden_mechanism_box` (setup-started lab service, separate verification, the
  in-loop Filament renderer): `validate-e683055d` passed, untouched 0.0, oracle 1.0 (8
  episodes, 110/110 probes). Both runs used the tree before the follow-up edits (comments,
  the kit's host-run fallback); the engine-path code they exercised is unchanged. The other
  tasks and the template have not been validated on the new engine.
- **Agent-run limits** (Open items). At `1cdbc02` the claude-code adapter raises the CLI's two
  stream idle timers from 300 s to 600 s, and the gateway writes an SSE keep-alive after 15 s
  of upstream silence; the harness's values win over an image `ENV` of the same names, so the
  evaluation copies' timer workaround no longer changes anything. The harness now keeps the
  sandbox's own `PATH` instead of a fixed `/usr/local/bin:/usr/bin:/bin`. Neither change has
  been measured on our tasks yet. The CLI's response cap and the gateway's 1800 s request
  limit are unchanged (`docs/contributing-a-task.md` §7).

Gotchas found on the way:

- **`ale-qemu-runner`.** The docker provider runs `ghcr.io/agentslastexam/ale-qemu-runner` at
  the engine's version to install each sandbox's iptables rules, and upstream has not
  published `0.1.1`. Without it both episodes end in `env_error` at provision ("could not
  route the sandbox's access to the host: … manifest unknown") and validate reports
  `untouched_not_completed` / `oracle_not_completed`. Build it once per machine:
  `cd vendor/ale && images/build.sh ale-qemu-runner` (the script pulls a published version
  and builds one that is not). The base `container-ubuntu22-base:0.1.1` is published.
- **`ALE_VERIFY_PYTHON`.** The engine stages `ale_verify` into `python3`, else `python3.12`
  (3.12+ required), and names the one it used in `ALE_VERIFY_PYTHON`, set for the verify
  stage only. `tests/test.sh` runs `exec "${ALE_VERIFY_PYTHON:-python3}" verify.py` (the
  default only matters for a run by hand), never a bare `python3`. A grader that must tell an
  engine run from a host-side run tests `os.environ.get("ALE_VERIFY_PYTHON")`; outside the
  engine `write_verdict` needs a `path` or `ROBOTICS_GRADER_VERDICT_PATH`. This replaces the
  `python3` line under Gotchas below.
- **Stage cleanup before retention.** Before the engine keeps or snapshots a sandbox it
  deletes `/opt/ale/setup`, `/opt/ale/tests`, the solution and `/logs/verifier`, so anything a
  grader leaves for maintainers must live outside `/opt/ale` (the so101 assembly grader now
  writes its replay record to the root-only `/opt/arb-verify`).
- **Artifacts and stopped episodes.** Run-level `artifacts.collect` defaults to `none` (was
  `host`): set `--set artifacts.collect=host` to keep submissions on the host. An agent that
  stops early (timeout, agent_error, a limit) is still verified, and its `result.json` carries
  both the failure status and `rewards`. The agent deadline starts at harness launch, after
  the CLI install and the network seal.
- **Rounding.** `reward` is rounded half-up to two decimals before validate or a run reads it:
  an oracle at 0.995 passes as 1.0 and an untouched run at 0.004 reads 0.0, where the old
  gate wanted exactly 0 and exactly 1. The unrounded value is `metrics.reward_exact` in the
  episode's `verification.json`; `full_at` is sized as before.
- The engine writes `config.json`, `instruction.md` and `trajectory.json` into the staged
  `tests/`, replacing a task file of that name (grader knobs stay in `grader_config.json`).
- Uploads ignore host modes (files 0644, directories 0755): stage entries run through `bash`,
  and a stage that starts another of its own files calls the interpreter.

## 9. 2026-10-21 — spacecraft hardening validated on PR #10

- PR #10 (`hardening/fault-adaptive-spacecraft-docking-stateful-valves`) now composes three
  terminal-estimation challenges without extending the 400-step horizon: six physical-nozzle
  shroud vortex cells with public hybrid load integrators and one hidden common initial parity;
  a radially oscillating docking boom whose current extension must be tracked; and a redundant
  boom encoder whose displacement polarity is hidden initially and independently re-selected
  at the blackout-producing re-key. The camera can identify the polarity only after aligning
  its delayed timestamp, so the blackout requires an explicit unresolved sensor hypothesis.
- Capture tolerances are 0.085 m position, 0.060 m/s velocity, 0.020 rad yaw and 0.015 rad/s
  yaw rate for 30 consecutive steps. The episode remains 400 steps; failures and collisions
  are genuine closed-loop outcomes, not time-budget or malformed-output penalties.
- The reference controller identifies the mux from timestamp-aligned camera/radius samples,
  tracks the six hybrid wake modes, predicts their transitions inside its allocator, and uses
  the measured boom radius plus differentiated radial rate. Four fresh oracle calibrations
  measured 0.4432074102, 0.3634887656, 0.5031788493 and 0.5221913496 (mean 0.4580165937,
  population sd 0.0618725521). The anchor uses that mean and `full_at: 0.75`; a final
  `ale validate` passed with untouched reward 0 and oracle reward 1 (23/48, raw 0.4824985816).
- A fresh GPT-6.1 Sol interactive trial saw the final specification from the start, explicitly
  implemented the encoder-polarity calibration, and was recovered after the 30-minute agent
  budget. Independent hidden replay completed all 48 episodes: 10 docks, 6 target collisions,
  match lock passed, raw 0.2217035448. A second scored replay produced 12 docks, 7 collisions,
  raw 0.2625658218, ratio 0.5732670506 and reward 0.7643560675. This no longer saturates the
  benchmark; its success rate is 21--25%, versus the previous Opus 5.5 46--48/48 result.
- Not yet validated on the Harbor-based engine (§8): PR #10's branch pins `vendor/ale` at
  `90a7c1c`, and §8's `validate-44ad164a` on `1cdbc02` ran the version before this hardening.

## 10. 2026-11-07 — the asset dataset is renamed `ale-robotics-assets`

The Hugging Face dataset that serves the tasks' large agent-visible files was renamed from
`grounded-intelligence-initiative/agentic-robotics-last-exam` to
`grounded-intelligence-initiative/ale-robotics-assets` (the Hub answers the old name with a redirect).
Following section 4 of `docs/task-assets.md`: `task-assets.toml` names the new dataset and
`scripts/task_assets.py sync` rewrote the `repo` line of every task's `environment/assets.sha256` and
re-vendored the fetcher (its docstring names the dataset). File lists, hashes and pinned dataset commits
are unchanged, since a Hub rename keeps the repository's history. Every task with assets has a new
content digest, so the registry is re-exported after the merge.

## 11. 2026-11-09 — the engine pin lets a task name its GPU models

`vendor/ale` moves from `1cdbc02` to upstream `main` `bfb7505` (engine version still 0.1.1,
eleven merged pull requests). AgentsLastExam/ale#108 lets a task name the GPU models it accepts
with Harbor's `gpu_types`, in `[environment]` and `[verifier.environment]`; without it every
model is accepted. Every provider gives a sandbox only an accepted model, or refuses the task
before it starts. `1cdbc02` refused the key as an unsupported Harbor field.

- Each GPU task names the models it was tested on (2026-11-09), cheapest first, since Daytona
  tries them in that order (RTX 4090 $0.57/h, RTX 5090 $0.74/h, H100 $2.27/h). The other
  Daytona models were tested only where the cheap ones fell short, and the H100 on the team's
  own machine; pull request #71 holds every run.
  - `hand/hot3d_sharpa_retarget` names none: it validated on the RTX 4090, RTX 5090, RTX PRO
    6000, H200 and H100.
  - `driving/driving_safety_supervisor` and `uav/aerial_search_geolocation`:
    `["RTX-4090", "H100"]`. Their agents' PyTorch (2.7.1, built for CUDA 12.6) has no kernels
    for the RTX 5090. On the H100 the simulators render the same frames as on the RTX 4090,
    1.4 (aerial) to 2-5 (driving) times slower on a loaded host.
  - `swarm/hazard_bay_build`: `["RTX-4090", "RTX-5090"]`. On the H100 its render canary
    matched the RTX 5090's, but the missions did not run on the loaded host; not listed until
    they do.
  - `arm/robotic_arm_environment_twin_from_real_photo`: `["RTX-4090", "RTX-5090"]`, in
    `[environment]` only (its verifier has no GPU). OVRTX crashes the H100 at its first
    render (`ERROR_DEVICE_LOST`).
  - `arm/object_finding_and_organizing_on_messy_desk`: `["RTX-4090"]`. Isaac Sim 4.5 crashes
    at start on the RTX 5090, and on the H100 its RGB cameras come out about 30 % darker than
    on the RTX 4090 (depth identical).
- Rendering needs the graphics half of the host's NVIDIA driver (Vulkan, EGL, OptiX), which
  compute-only server installs leave out: on such a host every rendering task fails whatever
  the model. The H100 results above were taken with the matching driver's graphics libraries
  added to the test containers.
- **Identity.** Every task's `spec_hash` changes, because the engine's task specification now
  carries `gpu_types` (empty when a task names none); without that key every hash equals the
  recorded one. The five tasks whose `task.toml` changed also get a new `content_digest`. The
  registry identity cross-check fails for every known slug until `identity-history.json` is
  re-exported after the merge.
- Nothing else here changes: `ale lint`, `lint_domain.py`, `task_assets.py check`, the kit
  selftest and `pytest` pass as they did on `1cdbc02`. The limits in
  `docs/contributing-a-task.md` §7 and the verify-stage egress in `docs/security-model.md` §4
  hold at `bfb7505`; §7's code references now point there. The docker provider now requests
  every NVIDIA driver capability, graphics included (AgentsLastExam/ale#104). Verification
  falls back to the framework's own Python when the image has no 3.12+
  (AgentsLastExam/ale#100), which lacks the task's packages, so a grader that imports them
  still needs the image's own.
- The desktop's size became a run setting (AgentsLastExam/ale#107): the docker provider starts
  every desktop at the run's `desktop_resolution` (default 1024x768), whatever the image's
  `VNC_RESOLUTION` says, and a task cannot declare its own. The three CAD tasks
  (`robotic_arm_cad_design_from_photos`, `uav_cad_design_from_photos`,
  `bimanual_cad_design_from_photos`) were designed, validated and measured at 1440x900, and the
  views their agents get are screenshots of the desktop: run them with
  `--set desktop_resolution=1440x900` (their `task.toml` says so). Every other desktop task
  uses the base's 1024x768, which the default keeps.
- AgentsLastExam/ale#111 keeps Daytona sandbox names unique for long task names: before it,
  concurrent episodes of one task on Daytona collided and could delete each other's sandboxes.
- **RTX PRO 6000** (2026-11-10, the team's RTX PRO 6000 Blackwell Workstation Edition host, `bfb7505`;
  each task copied with `gpu_types` narrowed to that model, as in #71):
  - `hazard_bay_build`: `validate-0e73675f`, oracle 1.0. The render canary matched the RTX 5090's
    (RGB std 74.0 vs 73.1, 8852 hot thermal pixels, depth 0.762, lidar 1.0), and both missions ran
    with acceptance 0.956, as on the RTX 4090; verify 50 min. Now listed.
  - `robotic_arm_environment_twin_from_real_photo`: the setup's OVRTX warm-up (471 s of its
    1440 s) and two OVRTX renders of the oracle's twin from the agent's account (run `c5f4886c`,
    reward 1.0; bit-identical, 7 s each at 1920x1080 and 64 spp). Now listed, in `[environment]`.
  - `hot3d_sharpa_retarget` validates there too (`validate-24a8b005`, oracle 1.0, on a GPU shared
    with other jobs); it names no models.
  - Not listed: `driving_safety_supervisor` and `aerial_search_geolocation` (the agents' PyTorch
    has no sm_120 kernels, as on the RTX 5090), and `object_finding_and_organizing_on_messy_desk`
    (Isaac Sim 4.5 starts, but the RGB cameras come out about 30 % darker than on the RTX 4090, as
    on the H100).
- Next: run `hazard_bay_build`'s missions on an H100 on a quiet host, and add `H100` if they
  pass.
## 12. 2026-11-14 — the grasp task pins OpenBLAS; wrong matrix products on recent Intel CPUs

A collaborator's `ale validate` of `tasks/arm/novel_object_6dof_grasp_detection` on an Intel
Xeon Platinum 8490H ended `oracle_not_full`: reference mean AP 63.5 against the anchor run's
72.339 (reward 0.88), the same in three runs, no environment error in the logs. The cause is
wrong matrix products, not rounding. The fix is the pull request from branch
`hardening/novel-object-6dof-grasp-detection-openblas-kernels` (its commit `da9fb88`).

- **Cause.** `/opt/grasp` carries numpy 1.23.5 (graspnetAPI 1.2.11's evaluation needs
  numpy < 1.24), whose wheel bundles OpenBLAS 0.3.20
  (`numpy.libs/libopenblas64_p-r0-742d56dc.3.20.so`). OpenBLAS picks its kernels by CPU when it
  loads. In 0.3.20 (`driver/others/dynamic.c`) Sapphire Rapids with AVX512_BF16 gets the
  Cooperlake kernels, and so does, by the feature-based fallback, any CPU with AVX512_BF16 it
  does not know. With those kernels DGEMM returns products with a relative error of about 1.5:
  `np.matmul(T, X.T)` (T 4x4, X (N, 4)) is wrong from N = 193 up on one thread (tried up to
  100000) and for N = 193 to 10000 with the default thread count; the contiguous layout only for
  N >= 93750 on one thread; the stacked `(G,N,3) @ (G,3,3)` product was right at every size
  tried. The Haswell, SkylakeX and Zen kernels of the same copy are correct to 4e-16. The
  OpenBLAS 0.3.22 changelog lists a fix for the run-time selection of Cooperlake in
  DYNAMIC_ARCH builds; the defect inside OpenBLAS was not confirmed by rebuilding it.
- **Effect.** That product is graspnetAPI's `utils.eval_utils.transform_points`. On hidden frame
  0160_0005, 93,558 of the 93,750 table points and most points of every object model with more
  than 192 points were more than 1 mm off, up to 1.29 m. Under those kernels the grader scores
  the same correct reference predictions 37.137 instead of 72.156 mean AP (28 frames, lower on
  all 28); the reference, labelling against the corrupted scene, flags 42.0 % of its candidates
  empty instead of 6.8 %; reference and grader together give 65.37 instead of 72.48 mean AP on
  56 frames (-7.11, standard error 0.89), the collaborator's result in direction and size (the
  448 frames were not run under those kernels). Replacing only `transform_points` by an einsum
  version restored bit-identical reference output and per-frame AP (7 of 7 frames each). The
  gradient-boosted scorer is not involved: its inputs and outputs are bit-identical under all
  kernels.
- **Four copies.** A `/opt/grasp` process maps four OpenBLAS copies, each choosing for itself:
  numpy 0.3.20, scipy 0.3.18, opencv-python 0.3.3, cvxopt 0.3.23. Without a pin a Xeon 8490H
  selects numpy Cooperlake, scipy Prescott, opencv Prescott, cvxopt Cooperlake (from the
  sources); this host's AMD Zen 4 numpy Zen, scipy Zen, opencv Barcelona, cvxopt Cooperlake
  (measured); the anchor machine's AMD Zen 5 Barcelona for numpy, scipy and opencv and
  Cooperlake for cvxopt (from the sources). Only numpy's 0.3.20 on Cooperlake computed wrong
  products; cvxopt's 0.3.23 on Cooperlake was correct.
- **How it was measured.** Every run was on an AMD Ryzen Threadripper 7960X (Zen 4, AVX-512
  with AVX512_BF16) in the task image's Python environment. `OPENBLAS_CORETYPE=Cooperlake` is a
  name 0.3.20 does not know, so it falls back to its feature-based choice, Cooperlake: the
  kernels a Xeon 8490H selects. Nothing was run on a real Xeon 8490H.
- **The fix.** `OPENBLAS_CORETYPE=Haswell`, which all four copies honour: an image `ENV`; a
  `.pth` in `/opt/grasp`'s site-packages that sets it when the variable is missing (an explicit
  value wins; `python -S` skips it); `tests/verify.py`'s `NUMERICS_ENV`, in `CHILD_ENV` (every
  solver process, reference and submissions alike) and in the scoring subprocess's
  environment; the practice check. New `tests/numerics_check.py`, which `verify.py` runs in the
  solver and in the scoring environment after the early zero for a missing `solver.py` and
  before the hidden frames are fetched: on x86-64 every mapped OpenBLAS copy must report
  Haswell, and BLAS-backed products must agree with einsum in the evaluation's layouts for 1 to
  100000 points; otherwise the stage ends as a task error. `instruction.md` gains one
  Environment bullet; `tests/anchor.json` changes in its `source` text only (`value`, `full_at`
  and `baseline_mean_ap` unchanged); `tests/test_numerics_pin_novel_object_6dof_grasp_detection.py`
  is a repository test (no Docker).
- **Measured for the fix.** With `OPENBLAS_CORETYPE=Haswell` all four copies use their Haswell
  kernels. The reference output is bit-identical under the Haswell, SkylakeX and Zen kernels and
  the anchor machine's selection (28 of 28 frames). The starting detector gives
  `baseline_mean_ap` 7.866108398398201 exactly on all 448 frames under Haswell; under the Zen 5
  native selection (Barcelona) it gives 7.868463118375316 (4 frames differ), so with the pin
  the constant is exact there too. The scoring of a given array did not depend on the OpenBLAS
  thread count (1 versus default, 8-CPU container) or on the kernel family, Cooperlake
  excepted. `numerics_check.py` passes under Haswell with 1 thread and with default threads,
  fails under Cooperlake at every thread count and CPU limit tried, and fails on the kernel
  family with the variable unset and the `.pth` absent; about 3.5 s per run. At `da9fb88`:
  `pytest` 464 passed, 12 skipped; `ale lint`, `scripts/lint_domain.py` and
  `scripts/task_assets.py check` (0 problems) ok; `tests/robotics_grader` byte-identical to
  `shared/robotics_grader`. At the pinned engine (`bfb7505`, docker provider) the image `ENV`
  reaches the setup, agent, oracle and verify commands (read in the engine source, tried with
  its guestd).
- **numpy's own SIMD paths are left alone.** numpy 1.23.5 computes float64 sin, cos, exp, log
  and arccos on an AVX-512 path where the CPU has one. Switching those paths off changes the
  reference's candidates in the last bit and its per-frame AP by -1.75 to +1.97 (7 frames,
  +0.16 on the mean), the size of the cross-machine difference `anchor.json` already recorded
  (16 frames, at most 2.0 per frame, -0.31 on the mean); the starting detector's AP and the
  scoring of a given array (7 frames) did not change. So `NPY_DISABLE_CPU_FEATURES` is not set,
  `full_at` 0.98 covers the difference and the anchor value stays. For anyone who does set it,
  the names are numpy-version specific: 1.23.5 knows AVX512F, AVX512CD, AVX512_SKX, AVX512_CLX,
  AVX512_CNL and AVX512_ICL and warns about names it does not know or that the CPU lacks;
  numpy 2.2 knows the same names, numpy 2.5 knows X86_V4, AVX512_ICL and AVX512_SPR instead and
  disables nothing when given the older ones (measured 2026-11-20 with 2.2.5, 2.2.6, 2.5.3 and 2.5.4 on a
  Zen 5 host; `tests/test_numerics_pin_names.py`).
- **Scope and limits.** Scores of this task from machines with AVX512_BF16 Intel CPUs before
  this change are not valid, agent runs included: the grader itself was wrong there. Runs on
  the AMD hosts used so far are not affected. No other task is affected: every other task
  image uses numpy >= 1.26 for its interpreter (requirements files and Dockerfiles on `main` at
  `b7b55ac`). x86-64 CPUs without AVX2 and FMA can no longer run this task (the Haswell kernels
  end the process; the verify stage then ends as a task error, and the image build's
  self-check fails). An explicitly empty `OPENBLAS_CORETYPE` is kept by the defaults (the
  `.pth`, the practice check), and OpenBLAS then chooses by CPU features again; the graded
  processes are not affected, because `verify.py` sets the value itself.
- **Validated.** `ale validate` of `da9fb88` on the Threadripper 7960X host (run
  `validate-f444851d`, engine `bfb7505`, 2026-11-15 UTC): untouched 0.0, oracle 1.0. The
  reference reads mean AP 72.33897 over the 448 hidden frames (ap_gain 64.47286, ratio
  0.9999993 to the anchor's 64.4729), 448 of 448 frames valid, no timeout, slowest call 131.0 s
  of its 300 s, prediction 3416 s, scoring 556 s: the anchor run of 2026-11-07, made on another
  CPU, to its last recorded digit. The grader's log shows the numerics check passing in both
  environments, all four OpenBLAS copies on Haswell, largest relative error 3.4e-16.
  `identity-history.json` carries the task's new record, exported from the clean branch.
- **Still to do.** The collaborator re-runs `ale validate` on the Xeon 8490H, the only
  confirmation on real hardware.

## 13. 2026-11-16 — task cards, the `ground` platform, the merge gate, the GPU-model check

- **Task cards** (`tasks/cards.toml`, rules in `docs/task-cards.md`): each task on main has a
  card with a readable `title`, a one-sentence `summary`, the `platforms` it involves (the
  folder's first, then cross-references) and the `stages` it covers (several in workflow
  order, or `end-to-end` alone). The file is outside every task folder, so cards change no
  `spec_hash` or `content_digest`. The website reads the file. 26 cards, one per task on main.
- **`scripts/task_cards.py`** (`check [--strict]`, `todo`, `context TASK`) and
  `schemas/task-cards.schema.json`; `tests/test_task_cards.py`.
- **The merge gate**: the maintainer who finishes a task's pull request adds its card (and a
  GPU task's tested `gpu_types`) on the branch and labels it `ready-to-merge`. CI's card check
  is strict on a labelled pull request and on `main`; until then a missing card is a warning,
  so a contributor's checks stay green. The workflow re-runs on `labeled` / `unlabeled`.
- **`scripts/gpu_types.py`** (`check`, `list`): every `gpu_types` name accepts a known GPU
  model, asked of the pinned engine (`ale.run.gpu.accepts_model`), so CI runs it in the
  engine-lint job; a GPU table without the key is a notice. `tests/test_gpu_types.py`.
- **`ground`** ("Ground robot (UGV/AMR)") joins `tasks/platforms.json` after `driving`:
  wheeled and tracked ground robots that are not car-like vehicles driving a road or a track.
  No task folder moves; `hazard_bay_build` and `robotic_arm_environment_twin_from_real_photo`
  name it as a cross-reference. The claim order (legged → `quadruped`/`humanoid`; driving
  tasks → `driving`; other wheeled or tracked → `ground`) is in `CONTRIBUTING.md` step 3 and
  `docs/task-cards.md`.
- **Next**: with branch protection on `main` (required checks `engine-lint` and
  `static-checks`), nothing merges around the gate; it is off today.

## 14. 2026-11-17 — one stage per task; `driving` and `ground` become one platform

Owner decisions of 2026-11-17; they supersede the stage rule and the `driving` / `ground` claim
order of §13 (§5's platform list predates both).

- **One stage per task.** A card's `stages` is a list of exactly one entry: the last stage of the
  workflow that the task's score depends on. A job task that also has the agent rebuild a scene
  or pick hardware on the way is filed by the job; `assembly` means building the robot's own
  body, and assembling furniture or parts with a robot is `behavior`. `end-to-end` stays the
  category of a task that runs the whole chain (no task uses it). `scripts/task_cards.py check`
  fails any other `stages`, and the schema says the same (`minItems` = `maxItems` = 1).
  `hazard_bay_build` (was hardware-design + environment + behavior) is `behavior`.
- **Ground vehicle.** `driving` ("Autonomous driving") and `ground` ("Ground robot (UGV/AMR)")
  are one platform, key `ground`, label "Ground vehicle", in `driving`'s place after `uav`: any
  wheeled or tracked ground vehicle or robot (a car at any scale on a road or a track, AMR /
  AGV / UGV, rovers, wheeled mobile manipulators). The key `driving` is gone:
  `driving_safety_supervisor` moves to `tasks/ground/driving_safety_supervisor/` with
  `[metadata].platform = "ground"`, and its card's platforms are `["ground"]`. The new
  platform value and the new asset pin change the task's `spec_hash` and `content_digest`
  (the slug is unchanged); `identity-history.json` keeps its old records and carries the new
  one, exported from a clean work tree of the branch. An asset list's `# prefix:` must name the
  task's folder (`scripts/task_assets.py check`), so the task's 19 files were copied server
  side to `tasks/ground/driving_safety_supervisor/payload/` on the asset dataset (commit
  `4c7c4d8b`, every sha256 unchanged) and the list is re-pinned there. The old folder stays on
  the dataset until this merges; then it is deleted and the dataset card's rows are fixed.
- `tasks/arm/object_finding_and_organizing_on_messy_desk/task.toml` still lists `driving` in a
  comment; it is left as it is, since editing it would change that task's identity.

## 15. 2026-11-17 — the kit clears the agent's account before it starts agent code

- **The finding** (review of the contributed `longtail_manipulation_recovery`, pull request
  #80). A controller that the grader starts under a no-network seccomp filter got code run
  outside the filter, as the same account, in two ways. Both go through the base image's
  supervisord (PID 1), which runs the desktop session as the agent's account with
  `autorestart`: (1) replace `/usr/local/bin/start-gnome.sh` (the directory is the agent's in
  `container-ubuntu22-base` 0.1.1) and kill the session; (2) write an entry into
  `~/.config/autostart` and kill the session. The restarted code had `NoNewPrivs: 0` and
  opened an `AF_INET` socket that the controller could not. Route 2 needs nothing but the
  account's own home, so it holds for every grader that runs agent code as the agent's
  account, with or without `secure_exec_path`. A live session is a third way (its D-Bus, X
  and terminal services take requests from the account). Stopping the session (SIGSTOP), as
  several graders do, does not hold either: the agent's code may kill what was stopped.
- **The fix** (`shared/robotics_grader/account.py`, `clear_agent_account`). Once per sandbox,
  before the first agent process: every supervisord program gets `autostart=false` and
  `autorestart=false` in supervisord's configuration files, supervisord reloads (SIGHUP) and
  starts nothing, and every process of the account that the grader did not start is killed
  until none comes back. `Solver.__init__` and `deprivileged` call it, so a grader that
  subclasses `Solver` with a launcher of its own gets it too; `clear_account=False` opts out.
  It acts only as root in the engine's verify stage (`ALE_VERIFY_PYTHON`), keeps its report
  in a root-only marker file (`/run/robotics_grader/`), and reports `cleared: False` instead
  of failing under an init it does not know.
- **Measured** in containers of the first verifier image of pull request #80 (the base
  image's desktop, 45 processes of the account), with the review's two probe controllers
  started through that task's seccomp launcher. Before: both probes got their code run with
  `NoNewPrivs: 0` and `AF_INET socket: allowed`. After `clear_agent_account`: 45 processes
  killed, 7 programs disabled, reload confirmed by supervisord's new pid file, 3 to 5 s;
  probe 1 could still replace the start script when root's PATH was left as it was, and
  nothing ran it; probe 2's autostart entry never ran; no process of the account existed
  outside the launcher. An honest controller through the kit's own `Solver` (a helper process,
  a file in its folder, a local socket pair, one restart) ran as before. The same clearing
  worked on the CAD tasks' desktop variant (12 processes, openbox).
- **Which graders change behaviour**: the ones that start agent code through `Solver` or
  `deprivileged`: `arm_hidden_mechanism_box`, `kitchen_appliance_tending`,
  `novel_object_6dof_grasp_detection`, `object_finding_and_organizing_on_messy_desk`,
  `driving_safety_supervisor`, `fault_adaptive_spacecraft_docking`, `hazard_bay_build`,
  `aerial_search_geolocation`, `visual_low_level_flight_control`, `keyed_nut_peg_assembly`
  (merged while this was open), and the template. Their
  verifier sandbox loses its desktop session (and root's system D-Bus) when the solver first
  starts. None draws on the sandbox's display by its code (the renderers drop `DISPLAY`, the
  Unreal simulators render offscreen, as their own accounts).
- **Re-validated with this kit** (2026-11-18 and 19, `ale validate` on engine `bfb7505`, the
  branch at `f708f443`; later heads differ only outside the kit and these task folders):
  untouched 0.0 and the oracle at its recorded score in `arm_hidden_mechanism_box`
  (`validate-021564f8`), `kitchen_appliance_tending` (`validate-a34a9d1b`),
  `fault_adaptive_spacecraft_docking` (`validate-6eb7d128`),
  `visual_low_level_flight_control` (`validate-c36ffcc0`: 7 of 8 fresh scenes, inside the
  spread its anchor records), `driving_safety_supervisor` (`validate-cdc35a8a`),
  `aerial_search_geolocation` (`validate-b5cf1b37`),
  `object_finding_and_organizing_on_messy_desk` (`validate-75ff606d`) and `hazard_bay_build`
  (`validate-e4ec5969`: 131 of 131 metrics equal to the record). In each oracle episode the
  only kind of line that the verifier's log has and the recorded run does not is the kit's
  `agent account ... cleared` (2.0 to 6.5 s); the two Unreal simulators, which are up before
  the solver starts, ran on under it. `keyed_nut_peg_assembly` too (`validate-e6a2ee01`: the
  ten kits complete with the steps of its record); its selection record freezes the kit's
  files, so the kit update is amendment 6 of `tests/hidden/selection.json`, pre-registered
  and run by the task's own rule: every candidate repeats its earlier run, the hidden set and
  the development kits are unchanged. There the clearing (3.7 s) falls inside the first
  kit's solver start and is charged to that kit's controller time (600 s budget).
  `novel_object_6dof_grasp_detection` is to be validated after the merge, when a machine has
  the memory for it: its reference holds 52 to 54 GB for most of an hour, and two runs were
  stopped before any score when the machines ran short.
- **Not covered**: graders that start agent code with their own launcher and never through
  the kit's two calls (the assembly cells, the cell kits, the twin and description tasks). By
  their code they run it as `nobody` from a read-only copy while a thread keeps the agent's
  account stopped; `nobody` can neither write the account's files nor signal its processes,
  so the two routes are not open to them. Probed on 2026-11-18 with the launchers of an
  assembly cell (`robotic_arm_full_assembly_so101_panda`) and a cell kit
  (`pump_skid_startup_and_operation`), each in its own image with the session running: 48
  writes on the files the session starts from and 18 on autostart and profile files refused,
  every signal refused, nothing run even after root restarted the session, while the same
  program run as the agent's account got both routes. The stopped session matters as much
  as the other account: a running session's X display takes any local account
  (`docs/security-model.md`). A call to
  `clear_agent_account()` at their start would remove the session for good; that is a change
  of each task. And the network: root in the sandbox cannot make a network namespace
  (`unshare(CLONE_NEWNET)`: EPERM, no `CAP_SYS_ADMIN`), so a solver's network is still the
  engine's to close (`docs/security-model.md` §4).
- **Identities**: every task's vendored kit changed, so every task has a new
  `content_digest`; `identity-history.json` records them.

## 16. 2026-11-20 — the kit never waits on a solver that does not read; the lock compares values

- **The findings.** The validation review of #80 (fixed in that task's own subclass by #146)
  and the review of #138 named four paths in `shared/robotics_grader/solver.py`:
  (1) `_exchange` wrote a request with a blocking `write` and `flush` and started the request's
  deadline afterwards; a request longer than the pipe (64 KiB), or any request once the pipe
  is full, waits for the solver to read, so a solver that stopped reading held the grader
  until the verifier's timeout, with no verdict; (2) `close()` wrote its message the same
  way; (3) with no restart left, `_restart` raised before it stopped the old process, which
  then ran on through every remaining episode; (4) `ProbeLock.record` counted two replies
  with a different count of numbers as differing, so a solver could pass the lock without
  reading its observation by answering a repeated `t` in two of its action shapes.
- **The fix.** `Solver._send` writes to the pipe's descriptor without blocking (`O_NONBLOCK`,
  `select`, `os.write`, the flag restored) and gives up at a deadline; not through the text
  wrapper, which keeps what it could not write and writes it, blocking, when it is closed.
  `_exchange` starts the request's one deadline before the write. `close()` sends its message
  through `_send` for at most 1 s (`CLOSE_WRITE_TIMEOUT`), not at all after a request was cut
  short in the write or once the solver was given up on, and stops a solver it did not ask at
  once. `_restart` stops the old process before it raises. `ProbeLock.record` treats a length
  mismatch as showing nothing; `ProbeLock(canonical=...)` lets a task with more than one
  action shape map a reply to the fixed-length list that is compared. A grader that replaced
  `proc.stdin` with an object of its own (the docking task's `BoundedStdin`) is written to
  through that object as before.
- **What a solver sees.** One that reads its requests and answers in one shape: nothing. The
  time a solver takes to read a request now counts toward that request's deadline.
- **Tests.** `tests/test_kit_solver_bounded_writes.py`: 11 tests over the real wire against
  child processes, 8 of which fail on the kit as it was (an unread 2 MB request, `close()`
  after it and on a full pipe, the solver left running with no restart left, the read time
  outside the deadline, the two lock cases). Five new checks in the kit's selftest.
- **`keyed_nut_peg_assembly`**: amendment 8 of its selection record, pre-registered
  (`58d1788a`) and run by the task's rule (`5cc3c611`): all 16 candidates and all 24
  development candidates repeat amendment 7's runs to the step, the hidden set and the
  development kits are unchanged, the anchor's verify repeats (1.0, 10 of 10).
- **Re-validated with this kit** (2026-11-20, `ale validate` on engine `bfb7505`, a clean
  checkout of `5cc3c611`, one task at a time; the later commits change nothing under
  `shared/`, `templates/` or these task folders): every grader that runs the kit's `Solver`
  or `ProbeLock` printed `ok`, untouched 0.0 and the oracle 1.0, no episode aborted, and the
  oracle's verifier log has no kind of line that its last recorded validate does not have.
  `arm_hidden_mechanism_box` (`validate-5bbc2efc`: 37 of 39 metrics equal, the other two
  count probes over wall time, 109 of 109 passed), `kitchen_appliance_tending`
  (`validate-643fa43b`: 40 of 40 equal), `keyed_nut_peg_assembly` (`validate-b31fcd96`: the
  ten kits to the step), `fault_adaptive_spacecraft_docking` (`validate-745b7aad`: 66 of 70
  equal, the others are wall-clock timings; its `BoundedStdin` path),
  `visual_low_level_flight_control` (`validate-95dc011e`: 8 of 8 fresh scenes, 133 of 185
  probes, inside the spread of its earlier runs), `longtail_manipulation_recovery`
  (`validate-8c43f38c`: 15 of 16 equal, the other is controller seconds; this grader has its
  own write and close paths), `driving_safety_supervisor` (`validate-e6006d1f`: ratio 1.004,
  24 of 24 episodes), `aerial_search_geolocation` (`validate-3dd270f7`: geolocation score
  0.928, 341 of 341 probes), `hazard_bay_build` (`validate-6a99b757`: 131 of 131 equal) and
  `object_finding_and_organizing_on_messy_desk` (`validate-f6a6c2f3`: 26 of 29 equal, the
  others are controller seconds, 618 of 620 probes).
  `pantry_jar_refilling` landed on `main` while this was open (#138); it runs the kit's
  `Solver` and lock, got the kit with the merge of `main` and was validated on that merge
  (`validate-aa856c6f`, checkout `8ecc6829`: 32 of 33 metrics equal to its last validate, the
  other is controller seconds, 12 of 12 episodes). `freeflyer_uncrewed_station_caretaking`
  (#149) uses the kit for its scoring and verdict only.
  `novel_object_6dof_grasp_detection` starts its solvers through `deprivileged` and runs none
  of the changed code; its validate, owed since section 15, ran here too (`validate-9bd36858`,
  with the account clearing of section 15): untouched 0.0, oracle 1.0, 448 of 448 frames
  valid, no timeout, no restart, prediction 4722 s on a loaded machine (slowest call 209.9 s
  of 300 s), the container at most 59 GB. The reference reads mean AP 72.458 there (ratio
  1.0018); section 12's record is 72.339 on another host, so the two differ in the first
  decimal, which is not explained yet.
- **Identities**: every task's vendored kit changed, so every task has a new
  `content_digest`; `identity-history.json` records the 49 of them. `pantry_jar_refilling`
  is recorded here for the first time, with this kit; its content as merged by #138 has no
  entry of its own.

## 17. 2026-11-23 — the solver cannot slow the grader; one rule for probe pairs; probe copies as real observations

- **The findings** (validation reviews of #158 and #81, which name `pantry_jar_refilling` and
  `lab_sample_handling` too). (1) The grader's own simulation and rendering are not charged to
  the solver and share the sandbox's CPUs with it; a solver that keeps them busy slowed the
  grader many-fold (measured in a task image as the engine runs it — the grader root with
  Docker's default capabilities, the solver in the agent's account, two CPUs: 8- to 13-fold
  with 24 busy children, 89- to 131-fold with 250; a process the grader starts afterwards,
  such as a simulator, 12- to 21-fold and 127- to 216-fold), far enough to pass the
  verifier's timeout with no verdict. (2) Practice graders
  counted two replies of different lengths as differing; since #147 the lock does not, so a
  practice count could look fine for a controller the lock fails. (3) A probe copy whose
  poses were the exact kinematics of its offset joints had a residual of exactly zero, while
  a real observation's poses come from the joint positions before the last physics step: a
  threshold told them apart (400 of 400 moving pairs on `arm_hidden_mechanism_box` and
  `keyed_nut_peg_assembly`).
- **The fix.** `Solver._start` starts the solver from a thread that lowers itself to nice 19
  (`LOWEST_NICE`) first and then ends: a child inherits the nice value of the thread that
  forks it, so the solver and everything it starts never run at the grader's priority,
  whatever `_spawn` a task's subclass uses, and no thread of the grader is ever lowered. After,
  in the same measurement: 0.6-fold and 1.3-fold (a process started afterwards: 1.5-fold and
  2.0-fold). A first version lowered the grader's own thread for the spawn and raised it back;
  root in the sandbox holds no `CAP_SYS_NICE` and cannot raise a priority, so the grader
  stayed at nice 19 beside the solver (2.4-fold and 28-fold in the same measurement). The self-test and the unit tests now check every
  thread of the grader and a process started after the solver; `Solver.idle_class` (off) adds
  the kernel's idle class. `Solver.max_processes` (0 = off) ends an episode when the solver's account holds
  more processes; nothing counts unless a task sets it and says the number in its instruction.
  `replies_differ` is the lock's rule as a function; `ProbeLock.record` uses it, and
  `tests/test_kit_priority_lock_probe.py` runs every practice grader's `differ` against it.
  `probe.stale_copy` gives a copy's poses from the older positions plus the copy's offsets.
  `deadline.VerifierDeadline` is a last deadline for a grader that arms it.
- **Tasks.** The practice graders of `pantry_jar_refilling` and `arm_hidden_mechanism_box`
  count by the lock's rule and give each request one deadline with a non-blocking write.
  `arm_hidden_mechanism_box` and `keyed_nut_peg_assembly` build their probe copies from the
  older positions (after: the real observation has the larger residual in 199 and 215 of 400
  moving pairs, 189 and 159 of 400 at rest). `keyed_nut_peg_assembly` amendments 9 (the first version)
  and 10 (the corrected kit): same hidden set, same development kits, the anchor's verify
  repeats to the step. The kit is re-vendored
  into every task and the template.
- **Left.** `nonet_exec.py` is unchanged (a frozen file in four tasks; the priority does not
  need it). `lab_sample_handling`, `kitchen_appliance_tending` and `grocery_shelf_restocking`
  change their own practice graders and probe copies in their own pull requests.
  `pantry_jar_refilling`'s probe copy keeps its first-order form. No task's `verify.py` arms
  `VerifierDeadline` yet, and no task sets `max_processes`.

## 18. 2026-11-30 — the engine pin runs Gemini 4 Neon, Carbon and Hydrogen

`vendor/ale` moves from `bfb7505` to `01de168`: one commit on top of `bfb7505`, in the
Antigravity CLI adapter only (engine version still 0.1.1). At `bfb7505` the adapter pinned
`agy` 1.4.7, whose model catalog ends at Gemini 4 Argon, so
`ale run --agent antigravity-cli --model gemini-4-neon` (or `gemini-4-carbon`) was refused
before launch.

- **What the commit changes.** The adapter pins `agy` 1.5.20 for its five platforms (each
  release file, and the executable inside each archive, by SHA-256 from Google's updater
  manifests) and lists `gemini-4-neon` and `gemini-4-hydrogen` (efforts `low` to `xhigh`) and
  `gemini-4-carbon` (`low` to `high`). The harness setting `effort` accepts `xhigh`; a model
  that does not offer it is refused as before. Five files differ from `bfb7505`: the
  adapter, its settings, its preset, its README and its unit test.
- **Where the commit is.** Not on the engine's `main`: it is the tip of the branch
  `feat/antigravity-gemini-4` of a fork in the engine's repository network. The submodule's
  URL serves it by commit ID, so `.gitmodules` is unchanged, and both a fresh
  `git clone --recurse-submodules` and `git submodule update --init` in an existing clone
  check it out (tested without credentials). Keep that branch: if it is deleted, the pin can
  stop resolving.
- **Checked.** The adapter's unit tests. `agy` 1.5.20 started with the adapter's command line
  in API-key mode against a stand-in Gemini endpoint. One whole episode of a merged task
  (`ale run`, Docker) with that stand-in as the Gateway's upstream: the sandbox installed
  the CLI and verified its checksums, the Gateway forwarded
  `models/gemini-4-neon:streamGenerateContent` with `thinkingLevel` `HIGH`, the trajectory
  and the result were recorded and the verify stage ran. One real turn each of
  `gemini-4-neon` and `gemini-4-carbon` through `agy` 1.5.20 with the adapter's command line
  (a Google-account login, outside the engine), one of them with a shell call, read by the
  adapter's result and trajectory readers. **Not checked:** an episode against Google's API
  with an API key.
- **Nothing else changes.** `ale lint` of `tasks/` and `templates/` and the GPU-model check
  pass as at `bfb7505`. The registry export gives every one of the 72 tasks the same
  `spec_hash` and `content_digest` under both pins, so `identity-history.json` needs no
  re-export. What this file, `CLAUDE.md` and `docs/contributing-a-task.md` §7 say about
  `bfb7505` holds at `01de168`.

## 19. 2026-12-02 — the repository is `ale-robotics`; the asset dataset is `ale-robo/ale-robotics-assets`

Two renames by the owner on 2026-12-02, and what followed here.

- **The repository** is `Grounded-Intelligence-Initiative/ale-robotics` (it was `agentic-robotics-benchmark`).
  GitHub redirects the old name. The organisation's name did not change, so task ids stay
  `grounded-intelligence-initiative/<slug>`. The clone commands (`CONTRIBUTING.md`, `docs/contributing-a-task.md`),
  the two schemas' `$id`, the remote-URL example in `tests/test_export_registry.py` and the titles of this file and
  `CLAUDE.md` name it. The package name in `pyproject.toml` and the registry's release name are not links and did
  not change. An existing clone keeps working;
  `git remote set-url origin https://github.com/Grounded-Intelligence-Initiative/ale-robotics.git` makes a registry
  export record the new name in `provenance.tasks_repo`.
- **The website's address** in `README.md`, `README.zh-CN.md` and `CLAUDE.md` is <https://ale-robotics.org>, its
  main domain since 2026-11-07 (the old domain redirects).
- **The Hugging Face organisation** is `ale-robo` (it was `grounded-intelligence-initiative`), so the asset dataset
  is `ale-robo/ale-robotics-assets`. The Hub redirects the old names, but the old organisation name is free for
  anyone to take, so nothing here relies on the redirect. Following section 4 of `docs/task-assets.md`:
  `task-assets.toml` names the dataset, and `scripts/task_assets.py sync` rewrote the `repo` line of the 72 asset
  lists (68 `environment/`, 4 `tests/`) and re-vendored the fetcher (its docstring names the dataset; the code is
  unchanged). File lists, hashes and pinned dataset commits are unchanged: a Hub rename keeps the repository's
  history. The task ids' organisation is the GitHub one only: four comments that called it "the GitHub and Hugging
  Face organization" say so now (`CLAUDE.md`, `scripts/lint_domain.py`, `harness/ale_onboard.py`,
  `templates/task/task.toml`); the same comment in `object_finding_and_organizing_on_messy_desk/task.toml` stays,
  because that task is not touched.
- **What `sync` does not read.** Nine tasks pin a verifier-side archive by a full URL in `tests/grader_config.json`
  (ten URLs); the dataset in each was edited by hand. Eleven sentences that say where a task's files live
  (`tests/NOTICE.md`, `tests/README.md`, `tests/render_filament/README.md`, one list's comment) name the dataset
  too; two of them still had the name of before 2026-11-07. Section 4 of `docs/task-assets.md` now has both steps.
- **Checked.** Through the new name, the first file of each of the 72 lists is served at the pinned commit with
  the listed sha256 (52 from the Hub's own record of the file, 20 downloaded and hashed), and so is each of the ten
  verifier-side files against its pin. No image was rebuilt and no task was run for this change.
- **Identity.** The 68 tasks with an asset list have a new content digest (spec hashes unchanged); the other four
  are untouched. `identity-history.json` carries the 68 records in the same pull request, so the registry
  cross-check describes the tree. For 67 of them the new record stands above an earlier one.
  `pipe_spool_push_fit_assembly` had none yet: the record of the task as merged (#196) was waiting in pull request
  #211, and that commit is carried here, so that the history holds both identities.
- **Records.** Ten tasks record the sha256 of their own `environment/assets.sha256`,
  `environment/fetch_assets.py` or `tests/grader_config.json` in a selection or review record
  (`tests/hidden/selection.json`, `tests/hidden/episode_selection.json`, `tests/review/evidence_index.json`, a table
  in `tests/README.md`). In each such file only the dataset's owner changed: one line of an asset list, one
  docstring line of the fetcher, or the owner in a URL. A repository test holds two of those records to the files,
  and each got a dated entry:
  - `keyed_nut_peg_assembly`: amendment 11 of `tests/hidden/selection.json`. No candidate was run for it: the
    amendment says so and carries amendment 10's records (`carried_from`), so the hidden set and the development
    kits in force are amendment 10's. The task's rule runs the selection again whenever a frozen file changes; a
    later amendment can still do that for this one.
  - `pipe_spool_push_fit_assembly`: `tests/hidden/episode_selection.json` holds the list's sha256 as it is now, with
    a `frozen_notes` entry that keeps the sha256 of draw 4 and says why draw 4 stays in force (rule step 5 was not
    applied to a change of a name; no candidate was run again).

  The other eight records were not edited: they describe the files as they were when the record was made. No
  grader, image build or repository test reads them. A task's own selection or review tool does, where it compares
  its record with the files (`tests/review/select_set.py` of `cabinet_door_hanging`, `grocery_shelf_restocking`,
  `quadruped_hazardous_plant_inspection` and `rov_final_assembly_and_trim_single_arm`; `tests/review/check_index.py`
  of `rov_requirements_engineering_from_tender`), and it reports the changed file until that task's maintainer
  records the change by the task's own procedure. The pull request lists the old and the new hashes. Three entries
  that name the dataset as it was then (two in the racecar assembly task's `tests/hidden/selection.json`, one in
  `rov_requirements_engineering_from_tender`'s review index) stay as well.
- **Open pull requests.** CI checks a pull request merged with `main`, so every open pull request whose task has
  an asset list fails `scripts/task_assets.py check` on its next run. The fix is on its branch: merge `main`, then
  `python3 scripts/task_assets.py sync` (before the merge the branch's own `task-assets.toml` still names the old
  dataset, and `sync` changes nothing). A task that pins a verifier-side archive must also name
  `ale-robo/ale-robotics-assets` in that URL, which no check reads; a task whose selection record a repository
  test holds to `environment/assets.sha256` needs a dated entry in that record.

## 20. 2026-12-02 — `scripts/task_assets.py` reads the verifier-side URLs too

The rename of section 19 moved ten verifier-side archive URLs by hand, because `sync` did not read them, and a URL
left under the old dataset would have passed every check and kept working only through the Hub's redirect. Now:

- `check` fails a task whose `tests/grader_config.json` holds a URL under the task's own folder of a Hub dataset
  (`<endpoint>/datasets/<owner>/<name>/resolve/<revision>/tasks/<platform>/<name>/...`) that names another endpoint
  or dataset than `task-assets.toml`. On `main` it reads ten such URLs in nine tasks; all agree.
- `sync` rewrites the endpoint and the dataset of those URLs and nothing else: the revision, the path and the rest
  of the file stay as written (the URL is replaced as text, the file is not re-serialized). A URL that is not
  written the way `json.dumps` writes it is refused with the address to put in by hand.
- A URL into any other place (another dataset, another task's folder) is not read.
- `docs/task-assets.md` sections 1, 4 and 5, `CLAUDE.md`, `CONTRIBUTING.md` and the comments of `pr-checks.yml` say
  so; two tests in `tests/test_task_assets.py`.

No task changed, so no identity changed. An open pull request whose task pins a verifier-side archive under the
old dataset now fails `check` on its next run, with the same remedy as for its asset list: merge `main`, then
`python3 scripts/task_assets.py sync`.

## 21. 2026-12-02 — after the rename: what was run, and `keyed_nut_peg_assembly`'s amendment 12

Section 19 says that no image was rebuilt and no task was run for the rename. After its merge the real path was
run, from clean checkouts of `main` (d852becf):

- **Every pinned file.** Each of the 10,235 files of the 72 asset lists is present at its pinned commit under
  `ale-robo/ale-robotics-assets` with the listed sha256: 8,594 by the Hub's own sha256 of the file, the other 1,641
  (files the Hub keeps in git, 748 MB) downloaded and hashed.
- **`ground/racecar_full_assembly_tenth_scale_ur10e`** (a verifier-side archive): `ale validate` ok, untouched 0.0
  and reference 1.0 (`validate-f68207e3`, 21 minutes). The image build fetched the 195 files through the new name,
  and both verify passes downloaded the hidden kit from the new address (14,620 files, the pinned sha256).
- **`humanoid/humanoid_robot_description_from_calibration_records`** (a Dockerfile with its own local-or-Hub
  logic): `ale validate` ok (`validate-175fed83`); the Hub branch ran and fetched the 648 files through the new name.
- **`arm/cable_routing_through_clips`** (the task with its own verifier image): `ale validate` ok from the merged
  `main` (`validate-3bcbff05`).
- **The other ways a list reaches the fetcher**, run outside docker as their Dockerfiles run them: the grep-filtered
  lists of `aerial_search_geolocation` (both images) and `driving_safety_supervisor`, `stage_assets.py` of
  `quadruped_hazardous_plant_inspection` and `freeflyer_cad_design_from_photos`, the logic of
  `freeflyer_uncrewed_station_caretaking`, and three plain lists. All fetched through the new name and verified.
- **`arm/keyed_nut_peg_assembly`, amendment 12.** The task's rule runs the selection again whenever a frozen file
  changes; amendment 11 (section 19) had recorded the asset list's new sha256 and carried amendment 10's records
  without a run. Amendment 12 is that run: pre-registered first (no frozen file differs from amendment 11's), then
  the image built without cache from `environment/` (the render bundle fetched through the new name), each of the
  16 hidden and 24 development candidates once through the grader, and the reference's full verify of the set.
  The hidden pool reproduces amendment 10 on every candidate, to the step; the development pool keeps the same 22
  and drops the same 2, and the 16 kits are the same; the anchor's verify measures 1.0 and repeats every selection
  run. Four kept development candidates take one step more or less than amendment 10 records (U08 755, U16 714,
  U19 700, U24 685). Amendment 10 was the only one run on another machine; these are the counts amendments 3 to 9
  record, and an image built from `environment/` before the rename gives them as well, so the rename is not their
  cause. `tests/ref/episodes.json` and `environment/commission_service/kits.json` are unchanged. The record in
  force is amendment 12; amendment 11 stays as written.

## 22. 2026-12-02 — scores are as measured; first step: `scripts/trajectories.py`

Decision (owner, 2026-12-02): an agent's score on a task is the task's own measurement of the submission, a number
in [0, 1], as is. The reference solution's score is review material (it shows that the task has a feasible
solution) and is no longer part of a score: no `full_at`, no division by the anchor, no cap in it. Until now the
score was `reward = clamp(ratio / full_at, 0, 1)` with `ratio = clamp(measured / anchor, 0, 1.5)`, so a run that
reached `full_at` of the reference read as 1.0 whatever the task had measured, and a run below that read as its
share of the reference.

The change comes in two steps.

- **This step: the tool that writes task logs, and nothing else.** `scripts/trajectories.py` (a task log is a kept
  model episode: its `run.json` and its rows in the index) scores as measured. No task, no grader, no file of
  `shared/robotics_grader`, no `tests/anchor.json` and no instruction changes, so no identity changes and
  `identity-history.json` is as it was. The graders' verdicts are still relative to the reference, so the tool
  converts a verdict where it reads it, from what the verdict records and without running anything:
  - a verdict of 0 stays 0, also when a metric value was recorded (a failed gate);
  - otherwise the score is the measured value of the task's metric, provided the reward on record is that value or
    the reference-relative value of it (within 1e-6). The value has to lie in [0, 1] (within 1e-6): a metric that
    is not a fraction is not a score as it is, and it is not clamped into one;
  - `novel_object_6dof_grasp_detection` measures a gain in average-precision points, not a fraction: its score is
    `ap_gain / (100 - baseline_mean_ap)`, the gain over the largest possible gain. It is the one task of the 72
    whose reference measured more than 1, and the one with a case of its own;
  - a verdict without a metric value keeps its reward when the task's reference record is 1.0 / 1.0.

  A verdict that is already the measured value comes out unchanged, so the same rule serves the graders of the
  next step. A record that does not say what the task measured is not converted: `export` fails for that episode
  with the reason and writes nothing for it. `curate` gives it no score, still writes `index.csv`, and ends with
  exit status 1, because the selection was made without comparing that episode (`--exclude-run` or
  `--accept-unconverted` say that this is wanted).
- **What the tool writes.** `run.json` (still format 3): `reward`, `reward_exact`, `success` and `state` as
  measured; `success` is 1 when the reward is 1.0 (it was `ratio >= full_at`). In the score block `scoring` is
  `as-measured`, `how` names the case of the rule that gave the reward (`zero`, `measured`, `recorded`, or the
  grasp task's formula) and `rule` is the new rule's text, for the grasp task with a sentence about its formula.
  `ratio`, `anchor`, `full_at`, `cap`, `anchor_source` and `anchor_record` stay as the reference's record.
  `score.reference_relative` holds what the verdict read under the earlier rule (reward, exact reward, success,
  ratio, that rule's text) when the verdict was relative to the reference: its metrics carry `ratio`, or its reward
  is not the score. Nothing in the score block says when or by what a verdict was converted, so the same episode
  gives the same score block whenever it is exported. An index row and `index.csv` get `scoring` as their last
  field; `index.json` stays `v` 3, because the field is appended and the rule of a row is told by the row. `curate`
  compares scores as measured (an inventory row now carries the grader's metrics, and `curate` takes `--repo` like
  `export`). A regrade's reward is read from its record by `curate` and `export` alike; the overrides' `score`
  stands in only for a record that holds none, and a regrade whose reward cannot be read fails in `export`.
  The field guide is section 7.1 of `skills/agent-trajectory-archiving/SKILL.md`.
- **Next step: the graders** (separate pull requests): their verdict becomes the measured value itself. The texts
  about graders, `tests/anchor.json`, the kit, validation and review (in `README.md`, `CLAUDE.md`,
  `CONTRIBUTING.md`, `templates/README.md`, `docs/architecture.md`, `docs/contributing-a-task.md` and the
  onboarding skills) are unchanged here and still describe the reference-relative verdict; they change with the
  graders. Until then a verdict's `reward` and the reward of the task log made from it can differ.
- **Checked.** The rule in the script against the reference implementation of the conversion of the published
  task logs: its fixed cases all pass with the script's function in place of its own, and there is no difference on
  400,000 generated records. On the recorded numbers of 386 existing task logs (reward on record, metric value,
  anchor record) the script gives every log the reward, exact reward, success, `how`, rule text and
  `reference_relative` numbers of its converted log (295 by the measured value, 87 zeros, 3 by the grasp formula,
  1 by the recorded reward). An episode exported by the script as it was on `main` and then converted has the same
  score block, to the byte, as the same episode exported now (14 kinds of verdict and a regrade), and every such
  log passes the conversion's own check of a converted log. One kind differs on purpose: a verdict that is already
  the measured value and reports no `ratio` gets no `reference_relative` here, while the conversion of an earlier
  log keeps that log's `success` where the earlier formula (`ratio >= full_at`, the ratio computed from the
  measured value) had given another one. `tests/test_trajectories.py`: the rule's fixed cases,
  its tolerance from both sides and six real verdicts (a run above the reference 1.0 → 0.68, the grasp task
  0.46 → 0.32, a zero with a measured value, a reward without a metric value, a reward that is already the
  measured value, 0.99995 → reward 1.0 and now a success); exported logs for each of them, each checked to give
  its own score again from what its score block records; the same score block on another day; half-up rounding
  (0.125 → 0.13); verdicts that cannot be converted, a metric in points among them (no `run.json`, exit status 1,
  the folder the archive had left as it was); regrades (the record's reward before the overrides' `score`, a
  regrade without a readable reward); `curate` choosing by the measured value and its exit status; an index that
  holds an earlier log beside a new one. Each of 39 deliberate faults put into the script fails at least one
  test. The root test suite passes; `ruff check harness scripts` reports what it reported before (nothing in this
  script).
- **Left as it is, and open.** An archive made before this change holds `run.json` files without `score.scoring`:
  `export` lists them when it rebuilds the index and their rows carry no `scoring`; export those episodes again.
  A selection (`index.csv`) made before it has no `scoring` column and holds the verdicts' rewards: `export` reads
  it and says so; run `curate` again. An inventory made before it is refused by `curate` (run `inventory` again).
  The open pull request #60 changes the same script and has to take the rule over when it merges `main`.
  An episode the grader never scored is exported as before, with `reward`, `reward_exact` and `how` null, and
  carries no mark: `score.scoring` is null and its index row has no `scoring`, because the mark says how a reward
  was scored and there is none. `export` does not list such a log among those of the earlier rule. (The conversion
  of the published task logs reports a log without a reward: the dataset holds scored episodes only.)

## 23. 2026-12-03 — the graders score as measured: the kit, the gate, the lint, the registry, the template, the tasks

The second step of section 22's decision (owner, 2026-12-02): a grader's verdict is now the
measured value itself. This section covers the shared kit, the tooling around it, and the
tasks, which vendor the kit in the same pull request.

- **The decision, for a grader.** `reward = clamp(measured, 0, 1)`: the task's own metric, a
  number in [0, 1] where 1 is a perfect result, as measured. Nothing divides it. The
  reference solution's value, `full_at` and the cap of 1.5 are gone from every score, and
  `success` is a two-decimal reward of 1.0. The reference solution is review material: it
  shows that a task can be solved, and `tests/anchor.json` is the task's record of it
  (`value` = what it measured when the task was reviewed, `full_at` = the fraction of that
  a later re-validation must still reach). The record keeps its file, its fields and its
  place in `tests/`, and never appears on an agent-readable path.
- **The kit (`shared/robotics_grader/scoring.py`).**
  - `measured_rewards(measured, metric_name="measured", locks_ok=True, extra=None,
    anchor_recorded=True)` is the entry point. The reward is the measured value, clamped
    only within 1e-6 of 0 and 1; `locks_ok=False` gives 0 and keeps the measured value in
    the record. A value that is not a finite number in [0, 1] is a **task error**, not a
    clamp: a task's metric has to be its score, and a metric on another scale (a cost, a
    count, a gain in points) is redefined by the task.
  - `ratio_rewards(measured, anchor, cap=..., higher_is_better=True, metric_name=...,
    locks_ok=True, extra=None, full_at=1.0)` keeps its name and signature, because the
    graders call it, and is `measured_rewards` now: `anchor`, `cap` and `full_at` are
    accepted and no score depends on them (only whether `anchor` is None is looked at, for
    `anchor_recorded`). `higher_is_better=False` is a task error. With `anchor=None` the run
    is scored like any other (it was 0), `anchor_recorded` is 0.0, and a note on stderr asks
    for the value to be recorded.
  - A verdict's `metrics` hold the measured value under the metric's name, `anchor_recorded`
    and the extras. There is **no `ratio`**: `scripts/trajectories.py` and the other tools
    that write task logs take a metric of that name as the mark of a verdict of the earlier
    kit. The kit refuses `ratio` as a task's metric name or extra for the same reason.
    `zero_verdict` reports `anchor_recorded` and its extras only.
  - `read_anchor`, `stage_config`, `write_verdict` and `ratio()` behave as before (`ratio()`
    is a comparison a task may still want for itself; no reward comes from it). The
    selftest follows: 182 checks on the system Python.
- **The benchmark's gate (`harness/ale_onboard.py`, `ale-onboard --gate-only <task>`).** The
  engine is not changed: `ale validate` still asks for a reward of exactly 0.00 untouched
  and 1.00 for the reference solution, and reports `oracle_not_full` otherwise. With the
  reward being the metric itself, a reference solution that measures below 0.995 gets
  `oracle_not_full` every time. The gate, which already classified from the run records and
  not from the exit status, is therefore the validation step of a contributor and of a
  maintainer, with this rule:
  - `built`: the untouched pass completed with reward 0.0, the oracle pass completed, and
    either the oracle's two-decimal reward is 1.0, or `tests/anchor.json` holds numbers
    `value` and `full_at` and the oracle's unrounded reward (`metrics.reward_exact`, else
    the reward) is above 0 and at least `value` x `full_at` (the task's review line; 1e-9
    of float noise is allowed, which alone would put a reward of 0 at a line of 1e-9 or
    less, and a record gives a line only when both numbers lie in (0, 1], as the lint
    asks). The detail names the line, the record and the measured score, and says when the
    engine reported `oracle_not_full` for a task the gate accepts.
  - A grader reports its measurement under the name `tests/anchor.json` declares as
    `metric`. A grader that uses the kit must report the declared metric: a verdict of the
    kit without it is `needs_input` at any reward, as on `main` (a mistyped `metric_name=`;
    the registry export publishes the declared name, and `scripts/trajectories.py` reads a
    run's measurement under it: where the record is not 1.0 x 1.0, a run above zero
    without it is not exported as a task log). A grader that writes its own verdict,
    reporting metrics but not the declared name, is accepted only at a reward of 1.00:
    with the untouched pass at 0.0 and the reference's value recorded it is `built`, and
    the detail says that the grader reports no metric of the declared name; below 1.00 it
    is `needs_input`. The gate tells the two apart by `anchor_recorded`, which the kit
    puts into every verdict it builds and a grader's own verdict does not carry. The one
    such grader is `space/freeflyer_estimator_and_controller_from_docs`: its
    `tests/anchor.json` names `acceptance_score` and records 1.0 x 1.0, and the grader
    reports the score as the reward, under no metric of that name. On `main` the gate
    could not answer `built` for it. Where the declared metric is missing, the
    `needs_input` detail also says what else the run shows: for a verdict of the kit an
    untouched pass that did not complete with a reward of 0.0, an oracle pass that did not
    complete, a failed match lock, or a reference solution short of its review line; for a
    grader's own verdict, which part of the one case it is accepted in the run does not
    show (a completed oracle pass with a reward of 1.00, the untouched pass at 0.0, the
    recorded value).
  - `needs_anchor`, from `anchor_recorded` as before, and also from a null `value` in the
    file when a grader reports no flag: the run measured X; record it in
    `tests/anchor.json` as the review record of the reference solution. A run that
    measured nothing (a zero verdict) has no number to record and is `needs_input`. It
    comes before every other check, as before; when the same run shows an untouched pass
    above zero, an oracle pass that did not complete or a failed match lock, the detail
    now says so instead of calling the engine's failure of such a run expected.
  - `needs_input`: below the line (the reference solution no longer solves the task as it
    did, the record came from another setup, or `full_at` leaves no room for the metric's
    spread), no usable record, an oracle pass that did not complete, a failed match lock, an
    untouched pass above zero, an env error, the validate deadline, a declared metric that
    the grader does not report (above).
  - The gate runs `ale lint` over the repository's `tasks/` and `templates/` and
    `ale validate` on the task folder. A task folder kept outside those two collections is
    not linted by the gate; the documents say so and keep the step
    `uv run ale lint <task_dir>` for such a folder.
  - `OnboardResult.ratio` is gone; `review_line` and `oracle_reward_exact` are new. A spec
    whose metric says `direction: lower` is refused (`gave_up`): a cost is not a score.
  - An example of a reference solution below 1, the template: its reference controller
    measures a `mean_goal_progress` of about 0.896. With `value` null the gate answers
    `needs_anchor` and reports the number. With `"value": 0.8961, "full_at": 0.98` recorded
    the review line is 0.8782; the next run measures 0.8934, `ale validate` prints `FAIL
    ... oracle={'reward': 0.89}` (`oracle_not_full`, exit 2), and the gate answers `built`.
    A run at 0.86, or a slower controller in `solution/` (it measures 0.79), is
    `needs_input`.
  - For every task that was valid before, the line is where it was: the earlier reward
    reached 1.0 at `measured >= value x full_at`. One difference: the engine's rounding
    used to give half a percent below that (a reward of 0.995 counted as 1.0); the gate
    compares the unrounded reward with the line itself.
- **The domain lint (`scripts/lint_domain.py`).** `value` must lie in (0, 1] (the metric is
  a score); `full_at` is required and must lie in (0, 1] (the review's tolerance: nothing
  saturates and nothing is capped); `direction`, when present, must be `higher` (a null
  is refused: graders that read the key take `higher` for a missing one only). A metric
  named like one of the kit's own entries in a verdict (`ratio`, `anchor_recorded`,
  `reward_exact`, `match_lock_ok`, `probes_total`, `probes_passed`) is refused.
  `scoring_cap` in `tests/grader_config.json` is no longer read.
- **The registry (`scripts/export_registry.py`, `schemas/task-registry.schema.json`).** The
  field names stay, so readers of the export keep working. `anchor`, `anchor_full_at` and
  `anchor_source` are the review record, both numbers in (0, 1] (`full_at` is required
  here too: the export no longer reads a missing one as 1.0); `score_cap` is 1.0 for
  every task and in the aggregation policy; `metric_direction` is always
  `higher_is_better`. The schema says so (descriptions, `const` and `maximum`). Neither the
  schema's nor the export's version changed: no field was added, renamed or removed, and an
  export made now validates against the schema as it was. The other way round does not
  hold: an export made before (`score_cap` 1.5, and one `anchor` above 1) is refused by the
  schema as it is now, so a consumer validates an export against the schema of the commit
  the export was made from, or installs a fresh one.
- **The template.** Its metric was a mean distance to the goal (a cost, `direction:
  lower`); it is `mean_goal_progress` now, the fraction of the starting distance that is
  closed, averaged over the steps: a score in [0, 1]. `tests/verify.py` calls
  `measured_rewards`; the instruction tells the agent that this number is its reward; the
  practice grader prints the same metric; `tests/anchor.json` ships `direction: higher`,
  `full_at: 0.98` and a note that says what the file is. Measured with the template's own
  grader on the host (the solver started without the account switch; no container): the
  reference controller between 0.8932 and 0.8983 in 100 runs of 60 episodes, standing
  still 0, a constant policy 0 by the match lock, a slower proportional controller 0.7923.
  Both graders take the starting distance by the environment's own formula, so standing
  still measures exactly 0 (with `math.hypot` it measured up to 2e-16).
- **The tasks.** The 71 tasks with a vendored kit carry the new copy, byte for byte
  (`space/freeflyer_estimator_and_controller_from_docs` writes its own reward and has no
  copy). Most graders are as they were: they call `ratio_rewards`, and their metric was a
  number in [0, 1] already. Each of the 72 tasks was read for its call into the kit, its
  reads of the verdict, the bound of its metric and what it tells the agent. What changed:
  - `arm/novel_object_6dof_grasp_detection` is the one task whose metric and
    `tests/anchor.json` change. Its metric was a gain in average-precision points
    (`ap_gain`; the reference solution 64.47), which is not a score. It is
    `ap_gain_fraction` = `ap_gain` / (100 - the starting detector's mean AP): the gain as a
    fraction of the largest gain there can be, 0 for the starting detector unchanged and 1
    for a mean AP of 100. The record's `value` is 0.6997739797944136, the measurement of
    2026-11-07 on the new metric (64.4729 / 92.1338916016018); nothing was measured again.
    The verdict keeps `mean_ap` and `ap_gain` beside the metric.
  - `ground/racecar_time_trial_on_unseen_track` and
    `ground/racecar_head_to_head_race_on_unseen_track` computed `clip(score / anchor /
    full_at)` themselves and held the kit's reward to it; their graders now hold it to
    `clip(score, 0, 1)`. Their frozen scoring modules, `grader_manifest.json`, selection
    records and `tests/anchor.json` are byte-identical: the modules still write the earlier
    figure into the score record's `reward` field, which the grader no longer reads.
  - Thirteen graders read `verdict["metrics"]["ratio"]` in the last statement of `main()`,
    a log line after the verdict is written. With the new kit that is a `KeyError` and a
    non-zero exit, which the engine turns into a task error, in every verify that reaches
    the end of `main()`, that is every one that scores episodes and writes their verdict.
    A verify that returns earlier with a zero verdict (no submission to grade, as in the
    untouched pass) never reaches the statement. One more grader wrote `ratio` into a zero
    verdict it builds itself. Those statements changed, and nothing else in the fourteen
    files.
  - What an agent is told. Sixteen sentences in fifteen `instruction.md` said that the
    reward is relative to a hidden reference value, that a result slightly below the
    reference's level counts as full, or that a gain is capped. Each now says that the
    named score is the reward. Nothing else of an instruction changed. Two sentences in
    practice graders that an agent can read changed as well: `shoe_lacing_and_boxing`'s
    said that the hidden grader "relates the score to a hidden reference value" and says
    that "its work_score is the reward itself" (a frozen file: below); and
    `longtail_manipulation_recovery`'s said that it never prints "the grader's ratio or
    reward", where the grader has no ratio any more, and says "the grader's reward". The
    other practice and self-check tools under `environment/` were read once more: six
    practice graders say that they do "not know the reference value" and print no score,
    and a seventh that it "knows no reference value", which is still true of each.
  - Maintainers' texts that gave the earlier rule as the task's scoring (`tests/README.md`
    of twelve tasks, a `NOTICE.md`, a review note, two `task.toml` comments, grader
    docstrings) say the new rule. Dated numbers stay, in the past tense with the date.
  - Two repository tests held the earlier formula:
    `test_shoe_lacing_and_boxing_hidden_set.py` and
    `test_verify_survivor_freeflyer_environment_twin_from_flight_images.py`.
  - No task's difficulty, numbers, hidden set or seeds changed, and no `tests/anchor.json`
    but the grasp task's: the other 71 are byte-identical.
- **What the reference solutions read now.** 39 tasks record 1.0 with `full_at` 1.0 and 22
  record 1.0 with a `full_at` of 0.85 to 0.98: their reference solutions read 1.00
  whenever they repeat the recorded value. A re-validation that lands between the review
  line and 1 read 1.00 before and now reads what it measured, with `oracle_not_full` from
  the engine and `built` from the gate (`visual_low_level_flight_control` draws eight
  fresh scenes per verify, `full_at` 0.85: seven of eight was 1.00 and is 0.88). Eleven
  record less than 1. One of them reads 1.00 after rounding
  (`quadruped_hazardous_plant_inspection`, 0.9996). For the other ten the engine's
  `ale validate` reports `oracle_not_full` from now on and the gate decides:
  `dexhand_shape_sorter_all_pieces` 0.59, `novel_object_6dof_grasp_detection` 0.70,
  `driving_safety_supervisor` 0.90, `object_finding_and_organizing_on_messy_desk` 0.91,
  `aerial_search_geolocation` and `house_cleaning_with_tools` 0.93, `hazard_bay_build`
  0.96, `pump_skid_startup_and_operation`, `hot3d_sharpa_retarget` and
  `fault_adaptive_spacecraft_docking` 0.98.
- **Records that hold the sha256 of grader files.**
  - `arm/keyed_nut_peg_assembly`, amendment 13 of `tests/hidden/selection.json`. Five of
    its frozen files changed (`tests/verify.py` and four files of the kit), so the task's
    rule ran again, with the task's own tool: pre-registered first, then each of the 16
    hidden and 24 development candidates once through the grader, then the reference's
    full verify of the set. The task image is the one amendment 12 built from
    `environment/`, which this change does not touch. Every candidate repeats amendment 12
    (kept or dropped, kit complete, nuts, steps): 12 of 16 hidden candidates kept and the
    same set of ten; the same 22 of 24 development candidates and the same 16 kits; the
    anchor's verify measures 1.0, ten of ten kits, every episode repeating its selection
    run to the step. `tests/ref/episodes.json`, `environment/commission_service/kits.json`
    and `tests/anchor.json` are unchanged. These 41 runs are also the first runs of the
    new kit inside a task image: the verdicts carry no `ratio`, and the reward is
    `kit_success_rate` itself.
  - `ground/driving_safety_supervisor`: `tests/hidden/selection.json` freezes
    `tests/verify.py`, and a repository test holds the record to the file. The task's own
    rule for a changed frozen file is a new selection (the simulator on a GPU, a new hidden
    set). It was not applied: the file's syntax tree differs in the one log statement, and
    the selection's runs call the grader's functions through `tests/review/run_episode.py`
    and never reach `main()`. `frozen` holds the file's sha256 as it is now, and a
    `frozen_notes` entry keeps the sha256 of the selection and says why the selection
    stays in force (the form `pipe_spool_push_fit_assembly`'s record got in section 19).
    No candidate was run again. The task's maintainer can still have the set selected
    again.
  - `arm/pipe_spool_push_fit_assembly`: nothing to record. Its `frozen` names 29 files,
    neither `tests/verify.py` nor a kit file among them, and equals the files.
  - `arm/grocery_shelf_restocking`, `arm/kitchen_appliance_tending` and
    `arm/lab_sample_handling`: `tests/hidden/episode_selection.json` freezes
    `tests/verify.py`, whose closing log statement changed. As for
    `driving_safety_supervisor`, `frozen` holds the file's sha256 as it is now and a dated
    `frozen_notes` entry keeps the earlier sha256 and says what changed and why the draw
    stays in force; each task's `tests/NOTICE.md` has one sentence. In all three the
    file's syntax tree differs in the last statement of `main()` only, and the rule's runs
    call `verify.run_episodes` (kitchen: also the reference in process) and never `main()`.
    A full verify does run `main()` to its end, as the validate runs in the evidence of
    the kitchen's and the laboratory's amendments did; the statement is the last thing it
    does, after the verdict is written, and the notes say that. Neither a new draw nor an
    `amend` (kitchen: the reference in process on every episode; laboratory: a full verify
    of the reference) was made. With the notes, `select_set.py` of the kitchen and the
    laboratory task finds its frozen files equal to the record again (`make` answers that
    the latest draw is made; `amend` would find nothing to amend). The grocery task's still
    refuses, for `environment/assets.sha256`: that entry has disagreed with the file since
    the asset dataset was renamed (section 19) and is left as it was.
  - `arm/shoe_lacing_and_boxing`, amendment 5 of `tests/hidden/selection.json`, of a new
    kind, `docstring`. The sentence of the practice grader that changed (above) is in
    `practice/grade.py` of the givens: two byte-identical copies and a pin in
    `tests/given_hashes.json`, which the selection freezes. The task's earlier amendments
    were each checked by a full verify of the reference on the amended image. This one ran
    nothing, and says so: the grader never imports or runs the file (it compares its
    root-owned copy with `given_hashes.json`), no statement of the file changed, and an
    image holds no copy of it. In place of a run,
    `tests/test_shoe_lacing_and_boxing_hidden_set.py` rebuilds the earlier file from the
    present one and the recorded sentence and the earlier `given_hashes.json` from the
    recorded pin, holds both to their earlier sha256, and compares the two syntax trees,
    which are the same but for the docstring. Each of twelve deliberate faults (a
    statement changed too, another sentence changed too, a wrong pin or sentence in the
    record, a run or another image claimed, a second file or pin changed, the agent's copy
    left as it was) fails that test file.
  - Not edited, as in section 19: records that describe the files as they were when the
    record was made and that no grader, image build or repository test reads. For
    `tests/verify.py`: the `verifier` table in the two selection records of
    `racecar_head_to_head_race_on_unseen_track`; `tests/review/evidence_index.json` of
    `rov_requirements_engineering_from_tender` (also for `tests/NOTICE.md`). For the kit's
    files: `tests/task_record.json` of `bimanual_tray_carry_controller_from_docs`, the
    head-to-head records again, and one row of the table in
    `tensegrity_requirements_replica_from_photos`'s `tests/README.md`. The pull request
    lists the old and the new sha256.
- **Identity.** The 71 tasks with a vendored kit have a new content digest; 15 of them
  (the changed instructions) a new spec hash as well.
  `freeflyer_estimator_and_controller_from_docs` is untouched. `identity-history.json`
  carries the 71 new records in the same pull request, each above the task's earlier
  ones, so the registry cross-check describes the tree. Five tasks changed once more
  after that export (`shoe_lacing_and_boxing`, `grocery_shelf_restocking`,
  `kitchen_appliance_tending`, `lab_sample_handling`, `longtail_manipulation_recovery`:
  the records and the two sentences above) and have one more record each, above the
  first. Four then changed again, in the one sentence of their records' notes that says
  which verifies the earlier log statement would have ended (`driving_safety_supervisor`,
  `grocery_shelf_restocking`, `kitchen_appliance_tending`, `lab_sample_handling`), and
  have one more record each, above the others. No earlier record was pruned:
  whether results recorded against the earlier identities should stop matching a
  registered identity (`docs/dev/registry-export.md`) is left to the owner; the published
  task logs already read as measured (section 22).
- **What a contributor does differently.**
  1. The metric is the task's score, a number in [0, 1] where 1 is a perfect result;
     anything else is redefined in the grader (`docs/contributing-a-task.md` section 5 has
     the usual cases).
  2. The grader hands it to `measured_rewards`.
  3. The task is validated with the gate, `uv run ale-onboard --gate-only <task_dir>
     --json`, until it answers `built`; `ale validate` alone is not the verdict. The pull
     request template asks for the gate's answer, not for an `ok` line.
  4. `tests/anchor.json` is the record of the reference solution: `value` in (0, 1] from a
     real run, `full_at` in (0, 1] from the spread of a few runs. The reference solution
     need not score 1.0.
  5. The instruction tells the agent what is measured and that this number is the reward,
     and says nothing about a reference solution's result.
- **What an open pull request has to do after this merges.** CI checks a pull request
  merged with `main`, so the byte comparison of the kit fails on its next run. On the
  branch: merge `main`; copy the kit again (`cp -r shared/robotics_grader/.
  tasks/<platform>/<slug>/tests/robotics_grader/`); check the grader against the new kit (a
  metric outside [0, 1] or a lower-is-better call is a task error now; a line that reads
  `verdict["metrics"]["ratio"]`, as the template's log line did, raises `KeyError` after the
  verdict is written and costs the episode its score; `scoring_cap` and
  `anchor["direction"] == "lower"` have no effect any more); make `tests/anchor.json` pass
  the lint (`value` and `full_at` in (0, 1], no `direction` but `higher`); correct an
  instruction that promises full credit at the reference's level; then run the gate again
  until it answers `built`. Frontier-model results measured before need no new run: the
  score as measured is the value of the task's metric in the run's `verification.json`,
  which `scripts/trajectories.py` reads.
- **Documents.** `README.md`, `README.zh-CN.md`, `CLAUDE.md`, `CONTRIBUTING.md`,
  `templates/README.md` ("Scoring", "The record of the reference solution", "How a task is
  validated: the gate"), `docs/architecture.md`, `docs/contributing-a-task.md` (sections 5
  and 6), `docs/security-model.md`, `docs/dev/registry-export.md`, the four onboarding
  skills, section 7.1 of the trajectory skill, the pull request template and the comments
  of `pr-checks.yml` say the above. The dated records (`docs/dev/20260902-*.md`,
  `docs/evidence/README.md`) carry a note of 2026-12-03 and are otherwise as they were.
- **Checked.** The kit's selftest on the system Python; each of 23 deliberate faults put
  into `scoring.py` fails it, except one that changes only which message refuses a NaN.
  `tests/test_ale_onboard.py`, `test_lint_domain.py`, `test_export_registry.py` (the real
  loader on a copy of the template included), `test_template_task.py`, `test_skills.py`
  follow; each of 46 deliberate faults put into the gate, the lint, the export, the schema
  and the template fails one of them, and so does each of 16 more put into the gate's
  later branches (a reference solution taken for full from a reward of 0.99 among them).
  With the rule for a missing declared metric as it is now, each of 54 faults put into
  the gate fails `tests/test_ale_onboard.py`: the exception for a grader's own verdict
  given to a verdict of the kit, or a threshold of 0.99 of its own, a reward of 0 taken
  for one at a line, and the faults of the earlier rounds again, fitted to the code as it
  is. A 55th cannot change an answer (it widens a statement that only a reward of 1.00
  reaches).
  `scripts/trajectories.py` is unchanged:
  `tests/test_trajectories.py` now makes verdicts with the kit as it is (`measured_rewards`,
  `ratio_rewards`, `zero_verdict`, through `write_verdict`) and holds the script to leaving
  each as it is, by the case `measured` or `zero`, without `reference_relative`. No image
  was built and no task was run for the kit and the tooling. On the tree with the tasks
  and the vendored kit: the kit's selftest on Python 3.10 to 3.13; the byte comparison of
  the 72 copies; the repository tests; `ale lint` over `tasks/` and `templates/`; the
  GPU-model check; the domain lint, the asset check and the card check; an export of the
  72 tasks against the schema, and the identity cross-check. The task runs of
  `keyed_nut_peg_assembly`'s amendment 13 were the first with the new kit in a task image.
- **Real validations.** Four tasks then went through the gate for real (the pinned engine,
  `ale-onboard --gate-only`, one task at a time), on the tree with the tasks and the
  vendored kit as it was before the last corrections of this section. All four came out
  as expected:

  | task | `ale validate` | the gate |
  |---|---|---|
  | `humanoid_robot_description_from_calibration_records` (`validate-79f8a36e`) | exit 0, `ok`: untouched 0.0, oracle 1.0 | `built`, review line 1.0 |
  | `dexhand_shape_sorter_all_pieces` (`validate-e17190c8`) | exit 2, `FAIL`, `oracle_not_full`: untouched 0.0, oracle 0.59 (unrounded 0.5909090909090908) | `built`, review line 0.5022727272727272 (0.5909090909090908 x 0.85) |
  | `racecar_time_trial_on_unseen_track` (`validate-c6979ff7`) | exit 0, `ok`: untouched 0.0, oracle 1.0 | `built`, review line 0.98 |
  | `novel_object_6dof_grasp_detection` (`validate-66fcb712`) | exit 2, `FAIL`, `oracle_not_full`: untouched 0.0, oracle 0.7 (unrounded 0.7010684584212784) | `built`, review line 0.6857785001985253 (0.6997739797944136 x 0.98) |

  None of the eight verdicts carries a `ratio`, and every episode's lock holds the
  identity the history records for its task. The shape sorter's four state hashes equal
  those of the run its record came from, and the grasp task's 448 per-frame values equal
  those of its last run under the earlier kit (which read 1.00 by the ratio). The time
  trial's two passes reach 0.0 and 1.0 only, where the earlier check of the kit's reward
  and the new one agree; its grader's own `write_verdict()` on the host, with scores
  between 0.25 and 0.99, writes the score as the reward, where the earlier check would
  have ended each as a task error. None of the four tasks changed after these runs. The
  gate's corrections made after them (above: a declared metric that the grader does not
  report, a record outside (0, 1], a reward of 0 at a line, the `needs_anchor` text, a
  whole line printed as 1.0) leave the four answers as they were: the runs' records read
  again by the gate as it is now give the same status, reward, review line and failure
  codes.
- **Left as it is, and open.**
  - Validations. Four tasks were gated (above). Not gated: the template as instantiated,
    which the worked example in `docs/contributing-a-task.md` section 6 rests on (its
    numbers come from host-side runs of the template's grader);
    `racecar_head_to_head_race_on_unseen_track`; and the other eight tasks whose reference
    solution measures below 0.995. The owner decided on 2026-12-03 that no further real
    validations are made for this change.
  - Texts in frozen files that still word the earlier rule, because changing each needs
    its task's own amendment with a recorded run. One is readable by an agent: the band
    rule that `bimanual_tray_carry_controller_from_docs` prints ("score = min(1, ... /
    anchor), anchor = 1.0000"), which is still what its grader computes and is the score
    itself because that anchor is exactly 1.0. The others are the graders' own: the
    docstring of `rov_final_assembly_and_trim_single_arm`'s `tests/verify.py`; the
    docstring, the `aggregate` row and `aggregate()` of
    `rov_subsea_manifold_leak_isolation`'s `tests/subseacell/scoring.py`, which its
    `verify.py` never calls; the docstring of `write_verdict` in `shoe_lacing_and_boxing`'s
    `tests/verify.py`; and the frozen scoring modules of the head-to-head task (above).
  - One more sentence that an agent can read names a hidden reference value, and does not
    word the earlier rule: the docstring of the cell library that `shoe_lacing_and_boxing`
    hands the agent (`shoecell/__init__.py`, three byte-identical copies, pinned by
    `tests/given_hashes.json`) says that between the agent's copy and the grader's "only
    the seeds, the hidden reference value and the reference program differ". It does not
    say that the score relates to that value, and the grader's side does keep a record of
    the reference solution that the agent cannot see, so it is still true and stays.
  - `keyed_nut_peg_assembly`'s amendment 13 says of the earlier log statement that it
    "would have ended every verify with an error". As in the four records above, that
    holds for every verify that reaches the end of `main()`, not for one that returns
    earlier with a zero verdict. The sentence is part of what was pre-registered before
    the amendment's runs and stays as it was recorded.
  - `rov_final_assembly_and_trim_single_arm`'s review tool accepts a selection when two
    verifies of the reference read a reward of exactly 1.0 (`tests/review/select_set.py`,
    a file its record pins). Under the earlier rule that meant an `assembly_score` of at
    least 0.97, the task's `full_at`; it now means 1.0. The task's next selection should
    compare with `value` x `full_at`.
  - `space/freeflyer_estimator_and_controller_from_docs` is accepted by the gate at a
    reward of 1.00 with the note that its grader reports no metric named
    `acceptance_score`. Reporting the score under that name is a change of the task, by
    its own procedure.
  - A verdict of `novel_object_6dof_grasp_detection` made with the earlier kit (metric
    `ap_gain`) is converted by `scripts/trajectories.py` with the `tests/anchor.json` of
    the task version that ran. Read against the file as it is now it is not converted
    (nothing wrong is written); section 7.1 of the trajectory skill says how to export
    such a run.
  - `note` and `source` of 57 `tests/anchor.json` word the earlier rule. The files stay
    byte-identical in this change; rewording them moves the repository tests and freeze
    records that pin them.
  - The review line is `value` x `full_at` exactly. Under the earlier rule the engine's
    rounding accepted a reference solution from 0.995 of that line. A task that sized
    `full_at` with that half percent in mind may want it resized:
    `driving_safety_supervisor` chose 0.955 so that its reference losing its best episode
    still read 1.00, and that case is now just below the line.
  - `grocery_shelf_restocking`'s selection record still names the sha256 its asset list
    had before the dataset was renamed (section 19), and the task's `select_set.py` refuses
    `run` and `make` for it.
  - Five decisions of this section were taken without the run a task's own rule asks
    for, and can still be replaced by that run: `driving_safety_supervisor` (a new
    selection), `grocery_shelf_restocking` (a new draw), `kitchen_appliance_tending` and
    `lab_sample_handling` (an `amend`), `shoe_lacing_and_boxing` (a full verify of the
    reference, as its earlier amendments had). For the first four, whose frozen grader
    file changed in its closing log line alone, the owner decided on 2026-12-03 that they
    keep their hidden sets, with the record's hash updated and a dated note, without a new
    run or a new selection.
  - Not touched, the owner's open items: the per-venue constants that the two racecar
    tasks take from their reference program inside their own metric; the energy term of
    `freeflyer_uncrewed_station_caretaking`; the tasks whose largest reachable value is
    below 1 (`fault_adaptive_spacecraft_docking`, `aerial_search_geolocation`).
  - The kit refuses `ratio` as a task's metric name or extra, which costs an episode its
    score if a grader ever passes one; no task does, and the lint now refuses such a metric
    name before a run. The schema of the registry export is tighter without a version bump
    (above). Both stay as they are.

## Open items

- Website, display-only pull request: remove the backend (API, database service, sign-in,
  upload, review, admin), the leaderboard and the run pages; `/submit` links the two
  guidelines; the registry is validated against this repository's schema; install a fresh
  export made from a clean `main`. The production database volume is left untouched on the
  server.
- After this merges: export the registry from a clean `main`, commit `identity-history.json`
  (the spacecraft task is new; the `drone_hover` record stays as history), and install the
  export in the website.
- Review PR #10's hybrid-wake, telescoping-boom and encoder-mux hardening (§9). The measured
  GPT-6.1 Sol reward is 0.764 rather than the aspirational sub-0.5 target, but it no longer
  saturates and only docks 21--25% of hidden episodes. Any further reduction should improve
  the reference policy or add a new observable capability gap, not tighten penalties.
- Pull request #4 (`ball_physics_stepper`) must re-vendor the kit from #6 (CI's byte
  comparison), and should move to 64-bit, keyed-hash seeding if its agent holds a simulator
  copy.
- The guidelines' example link (a `task.yaml` on the `contrib/` branch, in the Google Doc)
  should point at the converted example's `task.toml` on `main`; the doc is the owner's.
- Engine (upstream) issues that skew agent runs:
  - the claude-code harness ends a model stream after 600 s without a byte (300 s before
    1cdbc02; the gateway's 15 s keep-alive covers silence inside a stream, not before its
    first byte);
  - the CLI caps a response at 64k tokens and the gateway ends a request after 1800 s in total
    (`gateway/server.py`), which leaves long-thinking models with empty turns;
  - egress is opened before verify while a closed_loop solver runs.

## 7. 2026-10-23 — messy-desk PR #12 diagram refinement

- Redrew the object and request automata as compact, color-coded Mermaid flowcharts
  in the task's scoring README and PR description. Kept state names, object values,
  outcome branches and request cycling visible; moved qualifications into captions.
- The object diagram is a lifecycle overview: transit, arrivals, disturbances and instance
  reuse are omitted explicitly. The request diagram groups the two successful outcomes
  and the incorrect-claim / expiry outcomes. No simulator or scoring behavior changed.
- Checked Mermaid parsing and rendered both diagrams locally; task lint passes.
- Follow-up: publish tightly cropped, opaque white PNGs with editable Mermaid sources
  to keep the backgrounds stable in dark mode. Keep the object layout; compact the
  request diagram vertically with Idle above the new-request transition and no Closed node.
- Moved transition labels beside the arrows, removed opaque label backgrounds, and
  reduced label emphasis so the arrow paths remain continuous and unobstructed.
- Validation remains pending: stabilize oracle grasping, measure its anchor, run
  `ale validate`, and measure frontier-model difficulty before marking the PR ready.

## 8. 2026-10-23 — first-target-hold request credit

- Request points award +1 for the first current target hold per request, topped up
  to 2 points by verified delivery; a correct absence declaration also earns 2 points. Repeated
  holds add nothing, and failure/expiry preserves only the first-hold credit already earned.
- R divides total points by twice the number of opened requests, including an ongoing one, so
  partial credit is immediate. The separate request success-rate diagnostic remains available.
- Updated the environment event, hidden/practice scorer copies, instructions, formula and
  diagrams. Historical contact is insufficient; the target must currently be in held state.
  The existing loss predicate remains centre z < -0.2 m; diagrams explicitly say falls off
  table. Releases onto the table or into a container are not loss events.
- Focused request-credit tests cover deduplication, completion, failure, absence, current
  holds and copy parity. Full Isaac rollout validation and anchor measurement remain pending.

## 9. 2026-10-23 — messy desk: dev-wire live score, exact depth, oracle grasping (Claude session)

- Practice tools: every `step`/`reset` reply of the simulator carries the running score (the same
  `EpisodeScorer`), `{"cmd": "score"}` adds per-object value/baseline, `{"cmd": "request", ...}`
  opens a request on demand; `practice_grader/grade.py --live N --score-file PATH`. Verified end
  to end with a dummy wire agent (obs keys as documented, untouched = 0, marks: claim_wrong /
  absent_correct / ignored without a request). Known gap: a request opened by the dev command
  is not counted by the dev scorer until the next `step` (its event rides the `request` reply).
- Simulator: `anti_aliasing: 0`. The default DLSS accumulated previous frames into the depth
  images: ghost depth under moving fingers and a skirt of floating points around every object,
  which inflated measured widths by ~2 cm and hid flat objects. `BASE_SCALE` master chef can
  0.62, tuna can 0.72 (both exceeded the 8 cm hand); instance factors 0.92 / 1.00.
- Oracle: containers are fitted from the static cameras only (the clipped hand-camera rim view
  biased the red container's fit and leaked its walls as loose clusters); `plan_grasp` = pinch,
  else rim grasp for hollow wide objects; `pick` re-centres from the hand camera 10 cm above the
  object; silhouette pixels dropped before back-projection. Grasp validation on single objects
  is running; refs.json must be rebuilt from `calib_collect2.py` output once grasps are stable.
- Frontier run decided: Opus 5.5, claude-code harness, subscription auth, 1 episode first.

## 10. 2026-10-23 — messy desk: scene physics fixes found while debugging the oracle (Claude session)

- Every YCB object used to spawn lying on its side: the stock `Axis_Aligned` meshes are authored
  with their height along local Y and `_spawn` only applied a yaw. Desk arrivals now stand
  upright (Rx(-90)); scissors, marker and both clamps (local Y = their length) lie flat. Desk
  spawns are set down 4 mm above the desk (`half_h` from the USD bound) instead of dropped.
- The stock table is flat only for |x| < 0.709 and then rises into a 1.2 cm rim, which tipped
  over objects that arrived at x > 0.71 and appeared as a 15 cm "object" strip in the hand camera.
  The room is now shifted +0.10 m in x (`ROOM_OFFSET_X`): the whole reachable desk is flat.
- Scales: every model offers a pinch of at most ~6.8-7.2 cm in any resting pose (cracker box
  0.42, sugar 0.73, pudding 0.63, gelatin 0.80, potted meat 0.70, mustard 0.71, foam brick 0.92,
  tomato soup can 0.92: at 6.8 cm the 8 cm hand kept only 6 mm per side and missed).
- Measured: the open fingertips stop on the desk at TCP z = 0.028 (TCP_Z_MIN unchanged); the
  visual finger mesh suggests 1.2 cm, the collision geometry is longer. Thin objects lying flat
  (marker, scissors) are pinched with the fingertips at the desk; a pinch along a long object
  wedges it between the fingers instead (lifted with the hand open).
- Desk arrivals point their long side away from the nearest container wall (+-0.6 rad): with the
  20 cm Franka hand, a long object lying along a wall could not be pinched in place (Monte Carlo:
  81 % -> 95 % pinchable).
- `sim_client`: a start attempt that hangs (Isaac's renderer occasionally deadlocks on the first
  frame of a fresh process, seen twice today) is killed and retried, 3 x 480 s.
- Instruction: draft banner removed; interpreters stated by absolute path (the claude-code harness
  hard-codes PATH without /opt/venv/bin); request example matches the env's text.
- Oracle: perception subtracts the desk profile; hand-camera component chosen by size x proximity;
  width check keeps a 14 mm margin (the hand-camera cloud loses ~7 mm per side); tall objects are
  grasped mid-body; rim grasps go 22 mm deep; the behaviour loop restarts after any exception.

## 11. 2026-10-23 — messy desk: arm motion, reach, piles, oracle search (Claude session)

Opus 5.5 frontier run in flight (`ale run ... --agent claude-code --model claude-opus-5-5 --set
agent.version=2.1.309`; the harness default 2.1.227 is rejected by the model). `ale run` uploads
the task's `verify/` folder from the local path when the verify stage starts, so `verify/` stays at
commit 2278f3f until that run is scored; the changes below live in `setup/payload/` and `oracle/`.

- Arm motion (env): each step's IK joint targets are interpolated over the 6 physics substeps.
  Applied at once, the stiff drives covered the delta in 1-2 substeps and the jerk flung held
  objects out of the fingers (12 of 42 test grasps dropped in transit, e.g. the sugar box slid
  3.7 cm during a 3 cm/step lift). A 5 cm delta now completes ~96 % within the step.
- Reach (env): the arm cannot reach down at r < ~0.25 m around |y| = 0.15 (IK refuses every
  step); arrivals keep 0.26 m from the base (was 0.22). At x = 0.19-0.22 a hand turned 90 degrees
  hits the container walls.
- Initial piles (env): objects are set down on top of the pile near the container's centre line
  and settled one by one (were thrown in from 0.25-0.65 m and rolled to the ends). A top-down
  Franka hand (0.205 m wide) fits inside a 0.28 m container only within +-2-3 cm of its centre
  line: 20 % of pile objects were reachable, now 36 % (1.3x longer containers would give 47 %,
  not worth shrinking the desk strips).
- `lab` with a null yaw sets an object down the way arrivals are (dev aid, task card updated).
- Oracle: references rebuilt for the current scales (161 static, 166 hand-camera views; the old
  LOO split was buggy: "_p" in "potted"/"pitcher" excluded whole models); hand-camera + 0.7 x
  static distances fused (LOO class 166/166); narrowest-pinch yaw; a pinch-position search for
  clamps/scissors; gentle placing near the centre line; container inventory (what it put where,
  which initial piles are still unseen); request search digs the reachable top object, delivers it
  straight to red when it is the target, and never claims absence while a container is blocked.
- Grasp test (42 arrival-like spawns, both instances of every model): 18/42 -> 33/42.
- Frontier run 1 (Opus 5.5, old env, `be35f322`): the agent was still debugging at the 4 h limit
  (569 tool calls) and the engine does not verify a timed-out agent phase (status `timeout`, no
  metrics). The instruction now states the hard 4 h limit and that a cut-off session is not graded.
  Its last submission is kept in the run's `artifacts/submission`.
- Domain lint: the practice grader's live line no longer reads a `"score"` key (the lint's
  leaky-output pattern); only the two expected null-anchor problems remain.

## Gotchas

- `export_registry.py` refuses a dirty tree on purpose: `content_digest` covers every
  regular file, ignored `__pycache__/` included. Export from a clean commit; `--allow-dirty`
  is for throwaway exports and never writes the canonical `identity-history.json`.
- The template and the worked example each validate in well under a minute.
- The benchmark's verdict on a task is the gate's (`ale-onboard --gate-only`), not `ale
  validate`'s: the engine reports `oracle_not_full` for every reference solution that
  measures below 0.995, and the gate accepts the task at its review line, `value` x
  `full_at` of `tests/anchor.json` (section 23).
- Engine commands run from `vendor/ale` with `VIRTUAL_ENV=` cleared and
  `DOCKER_HOST=unix:///var/run/docker.sock` pinned (two docker contexts on the dev machine).
  `uvx ruff`, not `uv run ruff` (ruff is not a project dependency).
- `uv venv --python 3.12` puts its managed interpreter under `/root/.local/share/uv`, which
  the agent account cannot traverse; task images set `UV_PYTHON_INSTALL_DIR=/opt/uv-python`
  and keep the Dockerfile's agent-UID import self-check. The agent UID must traverse (not
  only read) everything the venv points at.
- The engine stages `ale_verify` into the image's `python3`, else `python3.12` (3.12+), else
  its own Python, which lacks the task's packages, and names it in `ALE_VERIFY_PYTHON`
  (sections 8 and 11).
- `ale validate` does not keep a stage's stderr; it is in the episode's
  `trace.execution.jsonl`.
- A null `value` in `tests/anchor.json` is not an error: the run is scored like any other
  and `harness/ale_onboard.py` answers `needs_anchor` with the measured value.
- A task that hands the agent a copy of its simulator must seed episodes with 64 bits and
  draw hidden values through a keyed hash; an LCG or a 31-bit seed gives the episode away.
- A Python wheel can bundle its own OpenBLAS (numpy, scipy, opencv-python and cvxopt each do),
  and each copy picks its kernels by CPU when it loads, so one process can run several copies
  on different kernels, and an old copy can be wrong on a CPU newer than it: numpy 1.23.5's
  OpenBLAS 0.3.20 computes wrong matrix products on Intel CPUs with AVX512_BF16 (section 12).
  A task that has to carry such a wheel pins `OPENBLAS_CORETYPE` to a correct kernel family in
  the image and in every process its grader starts, and lets the verify stage check the
  products before it scores (`tasks/arm/novel_object_6dof_grasp_detection`: the Dockerfile,
  `tests/verify.py`'s `NUMERICS_ENV`, `tests/numerics_check.py`).

### 2026-10-23 — provisional anchor
- Oracle a5c3982 measured through the task's verify stage (task image, network off): episode 0 S = 0.641 (O 0.72, R 0.56); episodes 1–2 running. Anchor recorded as 0.641058, full_at 0.8 (template default), marked provisional.
- Opus 5.5 run 1 (old env build, timed out): submission graded offline on practice seed 11, 20000 steps: S = 0.353 (O 0.61, R 0.10). Run 2 on the current build in progress.
- Open: full_at from the 3-episode spread; official `ale validate` once the GPU is free.
- Agent budget lowered 4 h → 1 h (template default; the 4 h was a scaffold-time choice, not a benchmark requirement). Opus runs 1–2 are kept and reported as extended trials with a 4 h budget. Official `ale validate` queued to start when run 2 releases the GPU.
- 2026-10-23 (owner decisions): four requests per episode (one per 5000-step window, `3a698f5`); O scores the episode's final state, and mark 3 (*done: episode*) ends the episode once its last request has closed (`a1321ca`; earlier done marks are ignored so all four requests count in R). The oracle sends mark 3 after its fourth request when nothing is left to sort. Anchor must be re-measured on this build (old-env oracle: 0.641 / 0.436 / 0.482, per-episode sd ~0.11). Validate is gated on a new anchor. Oracle pick work in progress (hard objects: mustard, bleach, clamps, scissors, pitcher, tuna).
- Superseded the final-state score the same day (`d266c95`, owner): each request is a find-and-organize task judged at its close; O = mean of organization snapshots at every request close plus the last step; no episode-level done mark. While a request is open its object belongs to red only (+1 in red or held, -1 in any other container, 0 on the table); its baseline is re-read at the opening and restored the step after the close. Oracle: after the target is in red (or absence is settled) it puts back what it dug out and sorts loose objects, then marks (FINISH_MARGIN 350 steps before the deadline).
- 2026-10-23 evening: `ale validate` passed (validate-1c441e93): untouched 0, oracle 1.0; oracle measured 0.434 (0.419 / 0.539 / 0.344) against the provisional anchor 0.520 (full_at 0.6). Anchor set to 0.4341, full_at 0.75 (`30b3ff7`). Opus run 2 (4 h extended trial) graded offline on the current grader: 0.555 (0.629 / 0.429 / 0.607) -> reward 1.0, so the task is too easy against this oracle. Oracle strengthened with 3D hand-fit checks and tilted grasps near container walls (`c788106`): seed 23 diagnostic 0.486 -> 0.625. Running: Opus run 3 on the 1 h budget (started 19:31 UTC); oracle re-measure mv_c (3 episodes) for the anchor; then a confirmation validate on the final anchor.
- 2026-10-23 night: oracle c788106 re-measured through the verify stage on 3 hidden seeds: 0.4219 (0.163 / 0.507 / 0.596; 2 of 12 requests won, 7 expired). The tilted grasps did not move the hidden-seed mean (earlier oracle 0.434). Pooled per-episode sd ~0.16 over six oracle episodes, so a 3-episode mean varies by ~22% of the anchor: anchor set to 0.4219 with full_at 0.6 (`f93a8f9`, chosen before run 3's score was read). Opus 5.5 run 3 on the 1 h budget: agent ended after 22 min; mean_episode_score 0.200 (0.162 / 0.277 / 0.161; episode 1 cut by the 45 min wall budget), engine reward 0.615 against the old anchor, 0.79 against the new one. It never held a requested object (0 first holds, 8 wrong absence claims of 12). The grader now prints each episode's full seed and request log after the episode ends (stderr only), so a failed hidden episode can be replayed; the env's sim.log keeps only 16 bits of the seed, so the oracle's 0.163 episode cannot be replayed. Confirmation `ale validate` on f93a8f9 running (frozen copy).
- 2026-10-24 00:00 UTC: confirmation `ale validate` on f93a8f9 passed (validate-b76c111b): untouched 0.0, oracle 1.0 (mean_episode_score 0.426 = 0.315 / 0.584 / 0.379 against the anchor 0.4219, ratio 1.01). The grader's new per-episode line shows two of its twelve requests were ABSENT requests that expired: the oracle never claims absence while a container it could not dig out may still hide the object, which under the current scoring costs the same as a wrong claim. Oracle failure census on four visible seeds (281 grasps): desk grasps lift 70%, in-container grasps 24% (geometric ceiling with the Franka hand 20.5 cm long in a 28 x 22 cm interior: 32% of the floor upright, 52% with tilts); 11 of 16 requests lost (5 grasp execution, 3 no feasible grasp, 2 perception misses, 2 decision logic). Owner decision: enlarge the containers to interior 36 x 24 cm (CONTAINER_SCALE 1.43 x 1.375 x 1.30, nominal x 0.41; reachable floor 73% with tilts). Staged in the scratch copy, reach test and probe episodes to follow; anchor, Opus 1 h run, task card, instruction, README and hero images must then be redone. Dev oracle (A/B on seeds 31/58/77/90 running): grasp height from the top right under the grasp point, re-centring around the anchor only, delivered mark when the target went into red unconfirmed; next: mark absent instead of expiring.
- 2026-10-24 night (`ccab991`): the oracle's request success was capped by geometry: the Franka hand body (20.5 cm wide, 6.2 cm above the fingertips) fits a 28 x 24 cm container only within +-3.4 / +-1.35 cm of the centre line for low objects; tilted grasps reached their plan within 0.5 cm yet lifted 2 of 16. Owner decisions: red delivery container right in front of the base (0.25, 0; 0.237 x 0.272 m), the three class containers behind it (gray (0.44, -0.31), lightblue (0.575, 0), blue (0.44, 0.31); 0.326 x 0.272 m), walls 0.19 -> 0.12 m, a fourth task camera `oblique` (the scene image's viewpoint), and hi-res frames on request (optional ninth action element, camera bitmask; 1920x1080 RGB-D of those cameras in the same observation; the hi-res render products run every frame, about 9 ms per step, and are only encoded when asked: about 0.1 s and 3 MB per camera; switching an Isaac render product off and on again stops it for good, so they stay on). Free arrival spots 174 -> 406, all class-container floor within reach. Arrivals never spawn the open request's model. Oracle v3: mark 20 steps before the deadline whatever the arm is doing, stuck-arm recovery then give the object up, loose objects only within r 0.40-0.76, no grasp retries (0 of 23 lifted), clamps told apart by length, failed spots and stalled containers move the dig on, tilted grasps compensate the fingertip offset, carry height 0.38. Four visible seeds (31/58/77/90) on the new layout: 0.572 / 0.627 / 0.623 / 0.416 (mean 0.56), 8 of 16 requests won (was 6 of 16), container grasps 41% lifted (was 24%); seed 90 lost its second half to a loose clamp pushed to r = 0.80, hence the 0.76 limit. Every probe episode now records a composed video and one clip per request (host folder `video/`, git-ignored). Running: hidden-seed oracle measurement on the frozen copy of `ccab991` (3 episodes); then anchor, `ale validate`, Opus 1 h, PR numbers.

## 2026-12-01 — YAM ordinary RGB-D artifact audit

Frozen AGP-authored v3 in tasks/arm/yam_multi_object_precision_tossing/tests/review/ordinary-controller. Full unchanged isolated verifier:12/104 (left9,right3),reward0.19,8/8 probes,zero aborted layouts,privileged_reference0. Ten self-tests and two real isolated regression tests pass. Training layout5/13 in20 actions,max reply0.087694s. V1 formal3/104 and rejected V2 integration retained. Schedule covers wood/up to six left pieces;13/13 per-piece study remains separate. Temporary setup-only ALE nop audit copy is not_reportable (not Git-refetchable); no new frontier-model benchmark claim. PR reply drafted locally; no push/comment.

## 2026-12-01 — Publish fixed-commit YAM audit

User authorized pushing the PR branch and posting the review reply. Added a small frozen-artifact harness using upstream ALE APIs; it installs only manifest-verified submission files as the agent and leaves task setup/verifier/physics unchanged. Boundary tests pass (tamper/extra-file rejection and agent-only installation). Next: push fixed source, fresh checkout, full isolated verification with reportable Git provenance, then publish measured results.

Fixed-source run completed on1435dbc5238b4070327cf108af7f6b9d3462f974 fetched from GitHub:10/104(left7,right3),reward0.16,8/8 responsiveness probes,zero aborted layouts,privileged_reference0. Engine lock clean Git source and require_reportable passed. Collected artifact hashes equal frozen v3; prior12/104 is retained as a different random-layout run. Evidence committed after evaluated source. Next: push evidence-only update and publish PR reply with immutable source/evidence links.

Publication complete: fixed source1435dbc5 and evidencec4e03642 pushed to PR#223. Reply published at https://github.com/Grounded-Intelligence-Initiative/agentic-robotics-benchmark/pull/223#issuecomment-7325362310. Full-run logs are retained with the evidence. Remaining review recommendations are explicitly listed in the reply; no anchor or controller retuning was performed for this rerun.

## 2026-12-01 — Remaining YAM review items

Implementing the four recommendations and smaller comments with ordinary controller frozen. Unknown ATIF schemas decline reference selection; bounded private stderr; explicit restart/probe/material contracts; diagnostic-only zero formal reward; OpenCV IPP pin and actual isolated public NumPy/SciPy/OpenCV fingerprint; remove image requirements residue. Targeted regressions:31 passed after3 expected RED failures. Physics fingerprint unchanged. Anchor temporarily null for a predeclared four-run bootstrap on this runtime (first-run value, minimum observed ratio full_at), followed by fresh validation. No vendored grader edits.

Closeout validation:105 task tests and10 frozen-controller self-tests pass; stderr export8 integration tests and6 restart/boundary tests pass. Private stderr now also reaches ALE execution traces, with no controller feedback channel. Four predeclared current-reference bootstrap episodes at5ae02322 completed69,64,75,65/104 (all0aborts,8/8probes). Set value69/104 and full_at64/69 per the recorded first-run/min-ratio rule. Full-score raw threshold64/104. Next: fresh final-anchor ALEvalidate, ordinary frozen-artifact and diagnostic-profile runs; publish updated review reply.

Final closeout onfd034622:ALEvalidate-23b97fe0 passes untouched0/reference1,reference65/104,0aborts8/8probes. Unchanged ordinary artifact9/104,reward0.14 under new scale,0aborts8/8probes,hashmatch; retained controllerstderr verified in execution trace. Public diagnostic13/13 butformalreward0,distinctdiagnosticcompletion1. All final locks reportable. Final105tasktests+10publicartifactselftests pass. Added testcollection exclusion for frozen review assets (same105tasktests; publicselftests separate). Evidence in tests/review/closeout. Remaining meaningful-score/completability decision belongs to validator; controller optimization deferred by user.

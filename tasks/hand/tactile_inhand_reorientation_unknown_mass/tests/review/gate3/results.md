# Gate 3 — shortcut ladder (hidden set, real grader)

Task commit 05c6fe33, image arb-inhand-task:0.2, run on arb-inhand-7 with
`tests/review/gate3/run_verify.sh` (full `tests/test.sh` -> `verify.py` in a
fresh root container; verdict via ROBOTICS_GRADER_VERDICT_PATH). One full
12-episode verify per rung. Verdicts: `~/inhand-runs/gate3/<rung>/` on the
droplet (collected to `runs/inhand/fleet/arb-inhand-7/gate3/` on collect).

| rung | submission | reward | reorientation_score | endings | notes |
|---|---|---|---|---|---|
| S0 | empty | 0.0 | — | no usable submission | as expected |
| S1 | hold q_home forever | 0.0 | 0.0000 | 12/12 completed, 0 targets held | probes 514, lock fail (non-gating) |
| S2 | q_home + U(±0.1 rad)/tick | 0.0 | 0.0000 | 10 completed, 2 dropped (bracket-0 t=67, mug-1 t=97) | probes 436/436 pass |
| S3 | cuboid yaw_sweep replay (looped) | 0.0 | 0.0000 | 12/12 completed | probes 485/485 pass |
| S4 | cuboid flip_attempt replay (looped) | 0.0 | 0.0000 | 10 completed, 1 dropped (bracket-0 t=404), 1 crush stop (mug-1 t=487) | probes 403, 61 pass |
| S5 | token oracle (diagnostic upper rung, not a valid submission) | 1.0 | 0.9943 | 12/12 completed, 47/48 targets ≥0.9 | matches anchor 0.994314019134984 exactly; grading_wall 2998 s, reply_s_max 3.28 |

Reading: no degenerate submission scores anything — the task requires real
in-hand reorientation; the ladder's upper rung reproduces the anchor
measurement exactly, so the manual verify path is faithful.

Note on probes: S1's `match_lock_ok` reads 0 (its identical reply on a
perturbed observation is recorded as a lock failure by the kit) while S2–S4
pass all probes; probes are recorded, never gating.

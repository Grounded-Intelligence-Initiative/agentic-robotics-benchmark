# Fixed-commit ordinary RGB-D artifact audit

Evaluated source: `1435dbc5238b4070327cf108af7f6b9d3462f974`, fetched from the public PR branch and checked out cleanly on the validation host. ALE engine: `bfb75050aca2c54b45c5ab23bae6028a834a468a`.

Run directory name: `yam-agp-fixed-1435dbc5`; episode: `grounded-intelligence-initiative.yam_multi_object_precision_tossing-a8f4f030`.

**10/104 completed pieces**, left7/48 and right3/56; **reward0.16**, exact0.16129032258064518. Raw completion9.6154%. Eight/eight responsiveness probes passed, zero aborted layouts, ordinary path (`privileged_reference=0`), full profile (`single_set_diagnostic=0`), action cap20. The verifier retains the existing anchor64/104 and full_at62/64.

| Layout index | Left | Right | Completed | Actions |
|---|---:|---:|---:|---:|
| 1 | 2 | 1 | 3 | 14 |
| 2 | 0 | 0 | 0 | 11 |
| 3 | 1 | 0 | 1 | 11 |
| 4 | 1 | 0 | 1 | 5 |
| 5 | 1 | 1 | 2 | 11 |
| 6 | 0 | 0 | 0 | 17 |
| 7 | 2 | 1 | 3 | 11 |
| 8 | 0 | 0 | 0 | 8 |

The engine-generated lock records `kind=git`, the public repository URL, the full evaluated commit and `dirty=false`. Its `require_reportable()` check passed. The runner uses upstream `AutonomousHarness`, `EpisodeProtocol` and `run_episode` without modifying ALE or any task setup/verifier/scoring/physics file. Harness `yam-frozen-rgbd-artifact` installs only the eight manifest-verified submission files as `Identity.AGENT`, then the normal engine protocol invokes the unmodified verifier. It does not use model calls or the oracle harness. The collected submission matches the previously frozen v3 manifest byte for byte. Runner boundary checks (artifact tampering/extra files and agent-only installation) and task lint passed.

The prior temporary-copy audit remains12/104,reward0.19. Both results are retained; these use independently drawn random layouts and are not a paired before/after comparison. Neither score demonstrates broad task mastery. The current schedule covers wood and up to six left pieces; rings/disks were shown separately solvable during iterative development but are not in this whole-round schedule.

Development used AGP-authored public RGB-D/proprioception/calibration methods with repeated author-side resets and terminal feedback. Runtime has no private object state, simulator imports or reference-controller access. This is a reportable-provenance artifact audit, not a new one-hour/no-practice frontier-model benchmark. The separately reset13/13 per-piece study is a different claim.

Evidence: verification-fixed.json (unmodified verifier output), engine-result-fixed.json, provenance-fixed.json (selected non-secret lock fields), collected-artifact-hashes.json, fixed-run-1435dbc5.log and fixed-runner-tests.log. Run commands are in reproduce.md. Evidence files were committed after the evaluated source; always use the evaluated source SHA above when reproducing.

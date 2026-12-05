# Reference timing calibration under implicit physics

The public seed-17 reference initially scored 12/13 after the numerical stability
fix. The only missed item was the large ring: it was picked and released, but
missed the post. A 19-candidate one-variable scan on seed 17 changed release
timing only (0 and +/-2, 4, 6, 8, 10, 15, 20, 30, 40 ms). Advancing release by
8 ms scored successfully. This choice was frozen before the paired layout sweep.

Only the timing element of `right_ring_large_play_piece` in
`solution/learned-games.json` changed, from -0.007475662216907352 to
-0.015475662216907353 seconds. The other five parameters and all other motion
entries remain unchanged. The authenticated reference manifest digest was updated.
Physics, actuator settings, success conditions and reward thresholds are unchanged.

## Validation

- Added a complete public-layout regression: before the change it failed with
  only the large ring missing; after the change all 13 items score in 14 actions.
- Final task suite: 73 passed. Linux repository suite and domain/engine lint pass.
- Paired seeds 0..31: 268/416 before, 275/416 after. Seven layouts improve by one
  completion each; none regress. Excluding the tuned seed 17, the other 31 layouts
  improve from 256/403 to 262/403. These are author-side reference diagnostics.
- Six additional biased-observation rollouts, seeds 17/0/2 at 5 and 20 mm per-axis
  Gaussian standard deviation, complete without numerical warnings.
- ALE validate-f2736a82: untouched reward 0, oracle reward 1, 65/104 completions,
  zero aborted layouts, all eight probes passed. Its randomized layouts are not
  the same layouts as the preceding ALE validation, so compare paired results
  above when assessing the timing change.
- Independent review found no blocking issues and verified all nine reference
  manifest hashes against their files.

This recalibrates the privileged reference; ordinary RGB-D completability remains
separately deferred. It does not claim that all random layouts score 13/13.
Evidence and a six-second before/after video are archived in the originating
Codex chat's `outputs/yam-reference-retune`.

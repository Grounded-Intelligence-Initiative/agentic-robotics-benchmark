# Two-slip dispatch | reviewer notes

The participant contract is [instruction.md](../../instruction.md). Grade the fraction
of six fresh homes where the entire job was physically completed; partial progress
is diagnostic. V6's Astra scores and the [earlier V7 pilot](v7-results.json) do not
measure this revision.

![Four real onboard observations from public home 617](onboard/dispatch.jpg)

| Control | Full missions | What it establishes |
| --- | --- | --- |
| Map-assisted author controller | 12/12 (206-479 of 700 ticks) | The physical task is feasible across 9-16 rooms and 454-856 square meters in the recorded sample. |
| Same public home, correct route for its work order | 4/4 | Each of the four work orders can be completed on the same layout. |
| Same routes assigned to a different order | 0/12 | A memorized path is not enough. |
| Correct physical route, photos missing or filed under the wrong label | 0/8 | Physical cleaning alone cannot satisfy the evidence requirement. |
| Camera-only service-bay routine | 0/6 full; 6/6 cartons staged | An unprivileged controller can make real progress; this is not a full hidden reference. |

[Per-case controls](dispatch-controls.json) and [public successful action sequence](onboard/success-617.jsonl).
The action sequence also passed through the native ALE container on public home 617:
one episode, zero aborts, two verified photos and raw full-mission rate 1.0. The test
fixture fixes only the home draw; it is not a score on hidden homes. ALE's normalized
reward is deliberately uncalibrated until a full unprivileged reference is measured.
The four image files with captions from the previous single-slip edition are historical;
the montage above and the reproducible action sequence show this edition.

The work slips are independent. On the same geometry, `--order-key 0` through
`--order-key 3` produce all four combinations while keeping the initial instruction,
floor material, dirt and camera positions identical. A segmentation pass on the actual
pre-action camera scene checks the visible ink; it is never a participant observation.
The verifier tracks removal times, mat entries, subsequent docking and protected
powder independently of what the participant reports.

From the task directory, with the pinned packages and Mesa OSMesa:

```sh
python tests/diagnostics/test_task.py -v
python tests/diagnostics/ego_reference.py --seeds 617 804 2110 5201 5202 5203
python tests/diagnostics/ego_reference.py --seeds 617 --order-key 3
python tests/diagnostics/replay_ego.py
python tests/diagnostics/paired_dispatch.py --seed 617
python tests/diagnostics/public_gate.py --ale /absolute/path/to/ale --out /new/diagnostic/directory
```

The author pilot uses map geometry and pose for navigation. It must read both ink
colors from rendered pixels, file real frames, and execute ordinary physical actions.
It is a feasibility witness only. The normal agent and the unprivileged reference
run through the same public RGB/odometry interface. Neither gets to call this pilot.
Native acceptance requires measuring the unprivileged submission; do not substitute
a map-assisted result for it or normalize to a non-completing baseline.

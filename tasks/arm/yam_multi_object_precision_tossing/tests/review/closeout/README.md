# Remaining YAM review items: implementation and validation

Runtime evaluated at **fd03462255b3612292184dac4d5c4c165bd32908**, pinned ALE **bfb75050aca2c54b45c5ab23bae6028a834a468a**. Subsequent changes only add test-collection configuration and audit evidence. The eight-file ordinary controller remains byte-identical to its frozen v3 manifest. Shared/vendored robotics_grader is unchanged.

| Review item | Implemented behavior | Evidence |
|---|---|---|
| Current anchor and full_at | Four independent eight-layout reference runs gave 69,64,75,65/104 in provision-start order. Predeclared first-run anchor 69/104; minimum observed ratio full_at64/69. Full reward now needs 64/104. | anchor-calibration.json; parent ../anchor-calibration.json |
| Numerical pins and public arithmetic | OPENCV_IPP=avx2 in both .pth files and scrubbed launcher; NumPy, SciPy, OpenCV probes executed via nonet_exec as the controller UID using public Python. Independent private physics fingerprint retained. Instruction lists all pins. | tests/numerics.json; runtime-check.log; test_numerics.py |
| Unknown ATIF schema | A protected, valid JSON trajectory with an unknown schema declines reference authorization and uses the ordinary path. Malformed or unsafe files still fail closed. | test_reference.py |
| Restart policy | Instruction states timeout/crash/protocol/no-action behavior, three restarts maximum, failed/fourth-restart handling and invalid-action distinction. | test_isolation.py four-process crash regression |
| Stderr | Root-only1 MiB payload cap per process plus truncation marker, drain excess continuously, emit each completed bounded log once into the retained verifier execution trace. | stderr-export-tests.log; restart-export-tests.log; final-summary.json |
| Responsiveness denominator | Instruction states actual executed probes, separately from the unchanged104-piece completion denominator. | instruction.md |
| Materials wording | Static color/shape does not reveal independently randomized density/friction/contact stiffness; only scored-action observations can inform adaptation. | instruction.md and public-kit README |
| Public-layout diagnostic | Formal reward always0; separate diagnostic_only and diagnostic_completion_fraction. | diagnostic-verification.json:13/13 in 14actions, diagnostic completion 1, formal reward 0 |
| Physics requirements residue | /tmp/physics-requirements.txt removed in the installation layer after use. | runtime-check.log, rebuilt task image |

## Final runs

- `validate-23b97fe0`: untouched reward 0, reference reward 1; reference 65/104 (left 42,right 23), zero aborted layouts,8/8 responsiveness probes.
- Frozen ordinary artifact:9/104 (left 7,right 2), reward 0.14, zero aborted layouts,8/8 probes, privileged_reference0. Collected artifact hashes match the frozen manifest and actual verifier stderr is retained in trace.execution.jsonl.
- Diagnostic:13/13 in 14actions, diagnostic_completion_fraction1, diagnostic_only1, formal reward 0.
- All four final episode locks pass require_reportable, with clean Git source at the evaluated commit.

The four calibration episodes used anchor=null, so their formal rewards were0 while their raw completion metrics supplied the calibration. No run was selected for a favorable score. The independent65/104 validation was not used to set the four-run scale. Physics fingerprint stayed e86c64747cfea325a9ed6630caa0722439f3a64c2b1de83f72df409ad30584bb. Reference code, success predicates and ordinary controller were not retuned.

## Tests and reproduction

Final task suite: **105 passed in 126.34s**; frozen artifact self-tests in public Python: **10 passed**. Additional targeted regression runs:41 passed; stderr/ordinary integration8 passed; restart/export6 passed. These targeted counts overlap the full suite and are not additive. New regressions were checked against pre-fix code (three initial expected failures; stderr export also failed before its implementation).

Run task tests in the disposable root task-test image using the private Python environment and PYTHONPATH containing environment/ and tests/. The frozen review artifacts are excluded from pytest module collection by tests/conftest.py; they are exercised through test_ordinary_controller.py and their self-tests run separately with /opt/venv/bin/python. Both collection routes resolve the same 105 task tests. The image check verifies runtime fingerprints and absence of /tmp/physics-requirements.txt. Run the controller self-tests from its submission directory in public Python.

Full-profile ALE validation uses ALE_ENV_FILE containing YAM_EVALUATION_PROFILE=full. Ordinary reproduction uses tests/review/ordinary-controller/run_fixed.py with --commit fd03462255b3612292184dac4d5c4c165bd32908 and a new external --runs-dir. The diagnostic uses ALE run --agent oracle with ALE_ENV_FILE selecting single-set. Keep PYTHONDONTWRITEBYTECODE=1 and DOCKER_HOST=unix:///var/run/docker.sock; use the pinned ALE interpreter. The bootstrap is ALE run --agent oracle --episodes 4 --concurrency 2 --episode-retries 0 --require-reportable on 5ae02322 with the documented null anchor.

Historical ordinary results12/104 and10/104 use different layouts and the former scale (full credit at 62/104). The new9/104 result is a regression run, not controller optimization. The earlier13/13 RGB-D proof is separately reset per-piece development. Development permitted author-side iterative resets and terminal feedback; no new one-hour/no-practice model benchmark claim is made. Whether limited ordinary performance meets the validator's meaningful-score requirement remains for review.

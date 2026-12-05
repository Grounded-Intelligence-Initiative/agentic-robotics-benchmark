# Reproduce the frozen ordinary-controller audit

## Clean fixed-commit audit (current entry point)

Fetch this PR branch and check out the full commit to evaluate in a clean checkout. Use the Python interpreter from ALE commit bfb75050aca2c54b45c5ab23bae6028a834a468a. Set PYTHONDONTWRITEBYTECODE=1 so importing the review checks cannot dirty the task. Keep run output outside the checkout.

```sh
export PYTHONDONTWRITEBYTECODE=1
printf 'YAM_EVALUATION_PROFILE=full\n' > /tmp/yam-full.env
export ALE_ENV_FILE=/tmp/yam-full.env
export DOCKER_HOST=unix:///var/run/docker.sock
TASK=tasks/arm/yam_multi_object_precision_tossing
REVIEW=$TASK/tests/review/ordinary-controller
COMMIT=$(git rev-parse HEAD)
/path/to/pinned/ale/.venv/bin/python "$REVIEW/check_fixed_runner.py" "$REVIEW/run_fixed.py"
/path/to/pinned/ale/.venv/bin/ale lint "$TASK"
/path/to/pinned/ale/.venv/bin/python "$REVIEW/run_fixed.py" --commit "$COMMIT" --runs-dir /absolute/new/run-directory
```

run_fixed.py uses ALE's AutonomousHarness, EpisodeProtocol and run_episode APIs without modifying the engine or task. The harness uploads only the eight manifest-verified public artifact files as Identity.AGENT and marks run.sh executable as that same user. It makes no model calls. Its name is yam-frozen-rgbd-artifact and its integrity hashes both the runner and artifact manifest. The standard verifier selects the ordinary path from the actual engine trajectory. The runner requires a clean pinned task, the pinned engine, a completed full-profile episode, passing isolation probes and an engine lock that passes require_reportable(). It does not require a particular completion score.

## Historical temporary-copy audit


Use the ALE checkout/framework recorded in provenance-v3.json and the task revision recorded with this report. The artifact contains only runtime source, public robot calibration, RGB-D baseline, and AGP-authored development recipes. Install the eight files at /home/user/submission and keep run.sh executable.

The review fixture lives at tests/review/ordinary-controller. In the task image, run submission/self_test.py with the public Python environment. Run tests/test_ordinary_controller.py with the private test environment as root. Private test/evaluator source must not be readable by the submission user. check_isolated.py uses the task's actual IsolatedSolver; it checks repeated time-zero observations, a reset, one probe, the 20-action episode and response timing.

For the full author-side audit, stage a copy with stage_evaluation.py:

```sh
python3 stage_evaluation.py TASK_SOURCE FROZEN_ARTIFACT AUDIT_TASK
printf 'YAM_EVALUATION_PROFILE=full\n' > full.env
ALE_ENV_FILE="$PWD/full.env" ale lint AUDIT_TASK
ALE_ENV_FILE="$PWD/full.env" ale run AUDIT_TASK --agent nop --episodes 1 --episode-retries 0 --runs-dir RUNS --run-id yam-agp-ordinary-v3 --set artifacts.collect=host --set logging.native_logs=debug
```

The staging script verifies that setup/setup.sh is the only changed existing file. It adds a setup-only installer and frozen payload; verifier, scoring, reference and physics sources remain unchanged. The nop harness performs no model development and lets the standard verifier select the ordinary isolated path. Assert privileged_reference=0, single_set=0, eight layouts, 104 scored pieces, action limit20 and eight passed probes in verification.json.

This audit uses a temporary local task copy. ALE therefore labels it not_reportable (task source is not Git-refetchable). It is an author artifact audit through the formal verifier, not a new reportable frontier-model benchmark run. Publishing the frozen source and rerunning from a refetchable revision is separate work. The setup installer is only in the audit copy, not the released task.

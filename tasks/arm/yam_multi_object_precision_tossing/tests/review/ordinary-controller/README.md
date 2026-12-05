# Ordinary RGB-D controller review fixture

Read audit-report.md for measured results and limitations, reproduce.md for audit commands, and artifact-manifest.json for the frozen submission hashes. submission/ is the AGP-authored ordinary runtime. The evaluator installer is used only in temporary audit copies.

Use run_fixed.py for clean Git-identified audits; reproduce.md documents the pinned-engine command. check_fixed_runner.py verifies the artifact integrity and agent-only installation boundary. stage_evaluation.py describes the historical temporary-copy method only.

Latest result: fixed-audit-report.md records the clean source commit1435dbc5 audit at10/104,reward0.16, with reportable engine provenance. audit-report.md retains the earlier temporary-copy12/104 result.

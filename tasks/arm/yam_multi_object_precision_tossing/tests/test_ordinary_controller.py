"""Real RGB-D end-to-end regression; only in a disposable task container."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
REVIEW = HERE / "review" / "ordinary-controller"

class OrdinaryControllerTests(unittest.TestCase):
    @unittest.skipUnless(os.geteuid() == 0 and Path("/.dockerenv").exists(),
                         "requires trusted root in a disposable task image")
    def test_rgbd_artifact_completes_training_layout_under_isolation(self):
        with tempfile.TemporaryDirectory() as artifact, tempfile.TemporaryDirectory() as evidence:
            os.chmod(artifact, 0o755)
            shutil.copytree(REVIEW / "submission", artifact, dirs_exist_ok=True)
            result = subprocess.run([sys.executable, str(REVIEW / "check_isolated.py"),
                                     "--submission", artifact, "--output", evidence],
                                    capture_output=True, text=True, timeout=360)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            summary = json.loads((Path(evidence) / "summary.json").read_text())
            self.assertGreater(summary["completed"], 0)
            self.assertEqual(summary["privileged_reference"], 0)
            self.assertEqual(summary["probe"]["match_lock_ok"], 1)
            self.assertEqual(summary["actions"], 20)
            self.assertLess(summary["maximum_reply_seconds"], 15)

    @unittest.skipUnless(os.geteuid() == 0 and Path("/.dockerenv").exists(),
                         "requires trusted root in a disposable task image")
    def test_variable_color_layout_continues_after_wood(self):
        from isolated_solver import IsolatedSolver
        from workcell import ArenaRound
        with tempfile.TemporaryDirectory() as artifact:
            os.chmod(artifact, 0o755)
            shutil.copytree(REVIEW / "submission", artifact, dirs_exist_ok=True)
            world = ArenaRound(23)
            try:
                with IsolatedSolver(submission=artifact, step_timeout=15) as solver:
                    solver.reset()
                    for step in range(2):
                        action = solver.act(step, world.observation())
                        self.assertNotEqual(action, {"finish": True})
                        world.step(action)
                    action = solver.act(2, world.observation())
                    self.assertNotEqual(action, {"finish": True},
                                        "A changed color distribution must not discard every left target")
                    world.validate_action(action)
            finally:
                world.close()

if __name__ == "__main__":
    unittest.main()

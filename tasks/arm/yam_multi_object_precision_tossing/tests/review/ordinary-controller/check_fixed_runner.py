"""Audit-boundary tests, run with the pinned ALE environment."""
import asyncio
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace

runner = Path(sys.argv.pop(1))
spec = importlib.util.spec_from_file_location('fixed_runner', runner)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class FrozenArtifactTests(unittest.TestCase):
    def test_artifact_rejects_changed_and_extra_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copytree(runner.parent / 'submission', root / 'submission')
            shutil.copy(runner.parent / 'artifact-manifest.json', root)
            module.verify_artifact(root)
            (root / 'submission' / 'unexpected.txt').write_text('extra')
            with self.assertRaises(ValueError):
                module.verify_artifact(root)
            (root / 'submission' / 'unexpected.txt').unlink()
            (root / 'submission' / 'controller.py').write_text('changed')
            with self.assertRaises(ValueError):
                module.verify_artifact(root)

    def test_installs_only_frozen_submission_as_agent(self):
        calls = []
        class Sandbox:
            async def upload_dir(self, source, target, *, identity):
                calls.append(('upload', Path(source), target, identity.value))
            async def exec(self, argv, **kwargs):
                calls.append(('exec', argv, kwargs['identity'].value))
                return SimpleNamespace(exit_code=0, timed_out=False, stderr='')
        harness = module.FrozenArtifactHarness(runner.parent)
        result = asyncio.run(harness.launch('', Sandbox(), SimpleNamespace(home='/home/user'), timeout_sec=15))
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(calls[0], ('upload', runner.parent/'submission', '/home/user/submission', 'agent'))
        self.assertEqual(calls[1][2], 'agent')
        self.assertNotIn('oracle', harness.name)
        self.assertTrue(harness.integrity().startswith('sha256:'))

if __name__ == '__main__':
    unittest.main()

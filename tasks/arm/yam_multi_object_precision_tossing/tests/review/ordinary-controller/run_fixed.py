"""Run the frozen public-input artifact through unmodified ALE episode APIs.

This is an author artifact audit, not a model-development episode. Run with the
pinned ALE interpreter and PYTHONDONTWRITEBYTECODE=1 from a clean Git checkout.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from ale.core.config import RunConfig
from ale.core.harness import AgentRun, AutonomousHarness
from ale.core.lock import RunLock
from ale.core.sandbox import Identity
from ale.core.verdict import Status
from ale.run.episode import run_episode
from ale.run.protocol.episode_protocol import EpisodeProtocol
from ale.run.provenance import (
    ProvenanceInputs, agent_provenance, framework_provenance, gateway_provenance,
)
from ale.run.providers import ProviderRegistry
from ale.run.secrets import resolve_task_variables
from ale.run.sources import resolve
from ale.run.tasksets.manifest import load_tasks

ENGINE_COMMIT = 'bfb75050aca2c54b45c5ab23bae6028a834a468a'


def verify_artifact(root):
    expected = json.loads((root / 'artifact-manifest.json').read_text())['sha256']
    files = list((root / 'submission').iterdir())
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError('The frozen artifact must contain only regular files')
    observed = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    if observed != expected:
        raise ValueError('Frozen artifact does not match its complete manifest')
    return expected


class FrozenArtifactHarness(AutonomousHarness):
    name = 'yam-frozen-rgbd-artifact'

    def __init__(self, root):
        self.root = root
        self.hashes = verify_artifact(root)

    def version(self):
        return '1'

    def integrity(self):
        content = Path(__file__).read_bytes() + json.dumps(self.hashes, sort_keys=True).encode()
        return 'sha256:' + hashlib.sha256(content).hexdigest()

    async def launch(self, instruction, sandbox, session, *, timeout_sec):
        verify_artifact(self.root)
        target = session.home + '/submission'
        await sandbox.upload_dir(str(self.root / 'submission'), target, identity=Identity.AGENT)
        result = await sandbox.exec(
            ['chmod', 'u+x', target + '/run.sh'], identity=Identity.AGENT,
            timeout_sec=timeout_sec,
        )
        if result.timed_out or result.exit_code != 0:
            raise RuntimeError('Could not install frozen artifact: ' + result.stderr)
        return AgentRun(exit_code=0, final_message=(
            'Installed hash-verified AGP RGB-D artifact as agent; no model calls, '
            'no reference selection and no task modifications. ' + self.integrity()
        ))


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--commit', required=True, help='Expected full task Git commit')
    parser.add_argument('--runs-dir', required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    task_dir = root.parents[2]
    resolved = resolve(str(task_dir))
    if not resolved.source.is_reproducible or resolved.source.commit != args.commit:
        raise ValueError('Task must be clean, Git-refetchable and at the requested commit')
    if framework_provenance().commit != ENGINE_COMMIT:
        raise ValueError('Use the pinned ALE engine commit ' + ENGINE_COMMIT)
    run_dir = args.runs_dir.resolve()
    if run_dir == task_dir or task_dir in run_dir.parents:
        raise ValueError('Write run evidence outside the task source')
    if run_dir.exists():
        raise ValueError('Use a new run directory; existing evidence is never overwritten')
    settings = RunConfig.model_validate({
        'agent': {'name': FrozenArtifactHarness.name, 'model': 'none'},
        'artifacts': {'collect': 'host'}, 'logging': {'native_logs': 'debug'},
    })
    tasks = load_tasks(resolved.task_dir)
    if len(tasks) != 1:
        raise ValueError('Expected exactly one YAM task')
    resolve_task_variables(tasks, oracle=False, protected={})
    harness = FrozenArtifactHarness(root)
    provenance = ProvenanceInputs(
        source=resolved.source, agent=agent_provenance(harness, 'none', settings),
        gateway=gateway_provenance(settings), config_hash=settings.config_hash,
        timeouts=settings.timeouts,
    )
    result = await run_episode(
        tasks[0], EpisodeProtocol(harness, timeouts=settings.timeouts),
        ProviderRegistry(settings), run_dir=run_dir, model='none',
        seed=settings.seed, collect_artifacts=True, provenance=provenance,
        logging_policy=settings.logging, verification_config=settings.verification,
        sandbox_retention=settings.sandbox_retention,
        phase_callback=lambda phase: print('phase:', phase.value, flush=True),
    )
    if result.verdict.status is not Status.COMPLETED:
        raise RuntimeError(str(result.verdict))
    locks = list(run_dir.glob('*/lock.json'))
    if len(locks) != 1:
        raise RuntimeError('Expected exactly one engine lock')
    lock = RunLock.model_validate_json(locks[0].read_text())
    lock.require_reportable()
    verification = json.loads((locks[0].parent / 'verification.json').read_text())
    metrics = verification['metrics']
    for key, expected in {'privileged_reference': 0, 'single_set_diagnostic': 0,
                          'episodes': 8, 'action_limit': 20,
                          'probes_total': 8, 'probes_passed': 8,
                          'episodes_aborted': 0}.items():
        if metrics[key] != expected:
            raise RuntimeError(f'Acceptance mismatch: {key}={metrics[key]}')
    print(json.dumps({'reportable': True, 'commit': lock.task.source.commit,
                      'episode': locks[0].parent.name, 'verification': verification}, indent=2))


if __name__ == '__main__':
    asyncio.run(main())

"""Task-local confinement for the canonical stdio Solver; kit remains unchanged."""
import os
import json
from pathlib import Path
import pwd
import stat
import subprocess
import sys
import tempfile
import threading

from robotics_grader.account import clear_agent_account
from robotics_grader.solver import Solver
from robotics_grader.stage import agent_user, secure_exec_path


STDERR_LIMIT = 1024 * 1024


class IsolatedSolver(Solver):
    def __init__(self, *args, **kwargs):
        if os.geteuid() != 0:
            raise RuntimeError('isolated solver requires the trusted root verifier')
        report = clear_agent_account(force=True)
        if not report.get('cleared'):
            raise RuntimeError('agent account could not be cleared before confinement')
        for path in ('/opt/station', '/opt/physics'):
            metadata = os.lstat(path)
            if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != 0 or metadata.st_mode & 0o077:
                raise RuntimeError('private simulator directory is not root-only: ' + path)
        if kwargs.get('clear_account') is False:
            raise RuntimeError('isolated solver cannot retain the agent account session')
        self.stderr_logs = []
        self._stderr_reported = set()
        self._stderr_workers = []
        super().__init__(*args, **kwargs)

    def _spawn(self):
        secure_exec_path()
        account = pwd.getpwnam(agent_user())
        launcher = Path(__file__).resolve().with_name('nonet_exec.py')
        command = [sys.executable, '-I', '-S', str(launcher), '--uid', str(account.pw_uid),
                   '--gid', str(account.pw_gid), '--cwd', self.submission, '--', '/bin/bash', self.entry]
        directory = Path('/logs/verifier/controller-stderr')
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o077:
            raise RuntimeError('controller stderr directory must be root-only')
        log_fd, name = tempfile.mkstemp(prefix='process-', suffix='.log', dir=directory)
        read_fd, write_fd = os.pipe()
        try:
            proc = subprocess.Popen(command, cwd='/', stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=write_fd, text=True, bufsize=1,
                                    start_new_session=True, close_fds=True, env={'PATH': '/usr/bin:/bin'})
        except BaseException:
            os.close(read_fd)
            os.close(log_fd)
            raise
        finally:
            os.close(write_fd)
        self.stderr_logs.append(Path(name))
        worker = threading.Thread(target=self._drain_stderr, args=(read_fd, log_fd), daemon=True)
        worker.start()
        self._stderr_workers.append(worker)
        return proc

    @staticmethod
    def _drain_stderr(read_fd, log_fd):
        remaining = STDERR_LIMIT
        truncated = False
        with os.fdopen(read_fd, 'rb', buffering=0) as stream, os.fdopen(log_fd, 'wb') as log:
            while chunk := stream.read(65536):
                saved = chunk[:remaining]
                log.write(saved)
                remaining -= len(saved)
                truncated |= len(chunk) > len(saved)
            if truncated:
                log.write(b'\n[stderr truncated after 1048576 bytes]\n')

    def _stop(self, grace):
        super()._stop(grace)
        for worker, path in zip(self._stderr_workers, self.stderr_logs):
            worker.join(timeout=2)
            if not worker.is_alive() and path not in self._stderr_reported:
                # ALE retains verify-stage stderr in trace.execution.jsonl; arbitrary
                # private files in /logs/verifier are not automatically exported.
                print('[controller-stderr] ' + json.dumps({
                    'file': path.name, 'text': path.read_bytes().decode('utf-8', errors='replace'),
                }), file=sys.stderr, flush=True)
                self._stderr_reported.add(path)

"""Open-loop wire and timing check using recorded commissioning frames."""

import argparse
import json
from math import isfinite
import os
from pathlib import Path
from queue import Empty, Queue
from select import select
import signal
import subprocess
from threading import Thread
from time import monotonic

import numpy as np


def action(line):
    values = json.loads(line)['action']
    if not (isinstance(values, list) and len(values) == 4 and all(
            type(value) in (float,int) and isfinite(value) and -1 <= value <= 1 for value in values)):
        raise ValueError('expected four finite commands in [-1,1]')
    return np.asarray(values)


def replay(entry, logs):
    launch = monotonic()
    with subprocess.Popen(['bash', str(entry)], cwd=entry.parent, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, bufsize=1, start_new_session=True) as pilot:
        lines = Queue()
        writer = pilot.stdin.fileno()
        os.set_blocking(writer, False)

        def receive():
            for line in pilot.stdout:
                lines.put(line.strip())
            lines.put(None)

        def answer(deadline):
            try:
                line = lines.get(timeout=max(0., deadline-monotonic()))
            except Empty as exc:
                raise TimeoutError('flight computer deadline expired') from exc
            if line is None:
                raise EOFError('flight computer closed stdout')
            return line

        def send(message, deadline):
            data = memoryview((message+'\n').encode())
            while data:
                remaining = deadline-monotonic()
                if remaining <= 0 or not select([], [writer], [], remaining)[1]:
                    raise TimeoutError('flight computer did not read request')
                try:
                    data = data[os.write(writer,data):]
                except BlockingIOError:
                    continue

        try:
            Thread(target=receive, daemon=True).start()
            if answer(launch+20) != 'READY':
                raise ValueError('expected READY')
            ready = 1000*(monotonic()-launch)
            for log in logs:
                with np.load(log, allow_pickle=False) as recording:
                    frames = recording['observations']
                latency, repeated = [], []
                for tick, frame in enumerate(frames):
                    if tick == 0:
                        deadline = monotonic()+5
                        send('{"type":"reset"}', deadline)
                        if json.loads(answer(deadline)).get('ok') is not True:
                            raise ValueError('expected ok=true on reset')
                    message = f'{{"type":"act","t":{tick},"obs":{frame}}}'
                    start = monotonic()
                    send(message, start+5)
                    values = action(answer(start+5))
                    latency.append(1000*(monotonic()-start))
                    if tick % 89 == 0:
                        deadline = monotonic()+5
                        send(message, deadline)
                        delta = float(np.max(np.abs(action(answer(deadline))-values)))
                        repeated.append(delta)
                        if delta > 1e-4:
                            raise ValueError(f'{log.stem}: identical frame at t={tick} changed action by {delta}')
                print(json.dumps(dict(site=log.stem, frames=len(frames), ready_ms=ready,
                                      mean_ms=np.mean(latency), p95_ms=np.percentile(latency,95), max_ms=max(latency),
                                      repeat_max=max(repeated))), flush=True)
            deadline = monotonic()+5
            send('{"type":"close"}', deadline)
            if pilot.wait(timeout=max(0.,deadline-monotonic())) != 0:
                raise ValueError('flight computer exited with an error')
        finally:
            if pilot.poll() is None:
                os.killpg(pilot.pid, signal.SIGKILL)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('entry', type=Path, help='controller directory or run.sh')
    parser.add_argument('site', nargs='?', help='site name (default: all)')
    args = parser.parse_args()
    logs = sorted((Path(__file__).resolve().parents[1]/'practice_logs').glob('*.npz'))
    if args.site:
        logs = [path for path in logs if path.stem == args.site]
    if not logs:
        parser.error('no matching commissioning recordings')
    entry = args.entry.resolve()
    replay(entry/'run.sh' if entry.is_dir() else entry, logs)

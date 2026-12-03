"""Run a controller on a fixed observation recording. Actions do not change the trace."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np


async def replay(entry, path):
    with np.load(path,allow_pickle=False) as recording:
        observations = recording['observation']
        applied = recording['action']
    start = time.monotonic()
    proc = await asyncio.create_subprocess_exec('/bin/bash',str(entry),cwd=entry.parent,
        stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,start_new_session=True)
    async def exchange(packet):
        proc.stdin.write((json.dumps(packet,allow_nan=False)+'\n').encode())
        await proc.stdin.drain()
        reply = json.loads(await proc.stdout.readline())
        if not isinstance(reply,dict):
            raise ValueError('expected a JSON object')
        return reply

    async def handshake(kind):
        if (await exchange({'type':kind})).get('ok') is not True:
            raise ValueError(f'{kind} requires ok=true')

    async def finish():
        await handshake('close')
        proc.stdin.close()
        if await proc.wait()!=0:
            raise ValueError('controller exited unsuccessfully')

    try:
        if (await asyncio.wait_for(proc.stdout.readline(),20.)).strip()!=b'READY':
            raise ValueError('expected READY')
        ready = time.monotonic()-start
        await asyncio.wait_for(handshake('reset'),5.)
        latency,actions = [],[]
        for tick, frame in enumerate(observations):
            packet = {'type':'act','t':tick,'obs':json.loads(frame)}
            start = time.monotonic()
            reply = await asyncio.wait_for(exchange(packet),5.)
            latency.append((time.monotonic()-start)*1000)
            action = reply.get('action')
            if not isinstance(action,list) or len(action)!=11 or any(type(value) not in (int,float) for value in action):
                raise ValueError(f'tick {tick}: expected eleven numeric setpoints')
            values = np.asarray(action,dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f'tick {tick}: expected finite setpoints')
            actions.append(values)
        await asyncio.wait_for(finish(),5.)
    finally:
        if proc.returncode is None:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except PermissionError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            except ProcessLookupError:
                pass
            await proc.wait()
    demands = np.array(actions)
    limited = np.clip(demands,[0.]*9+[-.1,-4.],[120.]*9+[.1,4.])
    clipped = np.count_nonzero(np.any(demands!=limited,axis=1))
    valves = limited[:,:9]
    print(f'{path.name}: open-loop OK; {len(actions)} frames; READY {ready*1000:.1f} ms; '
          f'act mean/p95/max {np.mean(latency):.2f}/{np.percentile(latency,95):.2f}/{max(latency):.2f} ms; '
          f'pressure min/mean/max {valves.min():.2f}/{valves.mean():.2f}/{valves.max():.2f} kPa '
          f'(applied mean {applied[:,:9].mean():.2f}); peak |feed| {np.abs(limited[:,9]).max():.4f} m/s; '
          f'{clipped} clipped frames')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('controller',type=Path)
    parser.add_argument('recording',type=Path,nargs='?')
    args = parser.parse_args()
    entry = (args.controller/'run.sh' if args.controller.is_dir() else args.controller).resolve()
    logs = [args.recording] if args.recording else sorted((Path(__file__).resolve().parents[1]/'practice_logs').glob('conduit_*.npz'))
    if not logs:
        parser.error('no commissioning logs found; specify a recording')
    for path in logs:
        try:
            asyncio.run(replay(entry,path))
        except (OSError,ValueError,OverflowError,TimeoutError) as exc:
            sys.exit(f'{path.name}: protocol error: {str(exc) or "deadline expired"}')


if __name__=='__main__':
    main()

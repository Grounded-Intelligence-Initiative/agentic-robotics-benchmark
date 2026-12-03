"""Replay recorded observations through your controller over the grading wire.

    /opt/venv/bin/python3 ~/practice_grader/check_wire.py LOG.jsonl [--submission ~/submission]

LOG.jsonl: one {"t": int, "obs": {...}} per line (a practice log in
~/practice/<part>/ holds exactly this in its "ticks" list). The controller
is started like the grader starts it (bash run.sh in a fresh copy of the
submission, READY within 120 s, each reply within 30 s, one JSON object per
line, replies at most 64 KiB, only AF_UNIX sockets, the numerics pin) and
each recorded observation is sent as {"type": "act", "t": t, "obs": obs}.
Reports protocol errors, the slowest replies and whether every action was a
valid {"q": [16 finite numbers], "hold": bool}. No physics and no score.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import submission_checks as SC  # noqa: E402

READY_S = 120.0
STEP_S = 30.0
MAX_LINE = 65536


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sub = next((a.split("=", 1)[1] for a in sys.argv[1:]
                if a.startswith("--submission=")),
               os.path.expanduser("~/submission"))
    if not args:
        print(__doc__)
        return 2
    ok, why, _ = SC.check_submission(sub)
    if not ok:
        print("REFUSED:", why)
        return 1
    rows = [json.loads(l) for l in open(args[0]) if l.strip()]
    tmp = tempfile.mkdtemp(prefix="checkwire-")
    work = os.path.join(tmp, "submission")
    shutil.copytree(sub, work, symlinks=True)
    env = SC.run_environment(tmp, tmp)
    proc = subprocess.Popen(
        SC.nonet_argv(["bash", "run.sh"]), cwd=work, env=env,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, universal_newlines=True, bufsize=1)
    errors, slowest = [], []
    try:
        import select
        def read_line(deadline_s, what):
            end = time.monotonic() + deadline_s
            buf = ""
            while time.monotonic() < end:
                r, _, _ = select.select([proc.stdout], [], [],
                                        max(0.05, end - time.monotonic()))
                if not r:
                    continue
                # os.read, not .read(1): the text-mode buffer would prefetch
                # the chunk, drain the fd, and leave select blocking while the
                # rest of the line sits in the buffer.
                b = os.read(proc.stdout.fileno(), 1)
                if not b:
                    raise WireError("closed stdout during " + what)
                buf += b.decode("utf-8", "replace")
                if buf.endswith("\n"):
                    return buf
                if len(buf) > MAX_LINE:
                    raise WireError("reply line over 64 KiB")
            raise WireError("deadline exceeded during " + what)
        deadline = time.monotonic() + READY_S
        while time.monotonic() < deadline:
            if read_line(max(0.01, deadline - time.monotonic()),
                         "READY").strip() == "READY":
                break
        else:
            raise WireError("no READY within 120 s")
        proc.stdin.write(json.dumps({"type": "reset"}) + "\n")
        proc.stdin.flush()
        rep = json.loads(read_line(STEP_S, "reset"))
        if not rep.get("ok"):
            raise WireError("reset refused: %r" % rep)
        for row in rows:
            t0 = time.monotonic()
            proc.stdin.write(json.dumps(
                {"type": "act", "t": int(row["t"]), "obs": row["obs"]}) + "\n")
            proc.stdin.flush()
            rep = json.loads(read_line(STEP_S, "act"))
            dt = time.monotonic() - t0
            slowest.append(dt)
            act = rep.get("action")
            if not (isinstance(act, dict) and isinstance(act.get("q"), list)
                    and len(act["q"]) == 16
                    and all(isinstance(v, (int, float)) and v == v
                            for v in act["q"])):
                errors.append((row["t"], "bad action: %r" % (rep,)[:160]))
        proc.stdin.write(json.dumps({"type": "close"}) + "\n")
        proc.stdin.flush()
        read_line(STEP_S, "close")
    except WireError as e:
        errors.append((None, str(e)))
    except (ValueError, OSError) as e:
        errors.append((None, "protocol error: %s" % e))
    finally:
        proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)
    slowest.sort(reverse=True)
    print(json.dumps({
        "requests": len(rows), "errors": errors[:10],
        "slowest_replies_s": [round(s, 2) for s in slowest[:5]],
        "ok": not errors}, indent=1))
    return 0 if not errors else 1


class WireError(Exception):
    pass


if __name__ == "__main__":
    sys.exit(main())

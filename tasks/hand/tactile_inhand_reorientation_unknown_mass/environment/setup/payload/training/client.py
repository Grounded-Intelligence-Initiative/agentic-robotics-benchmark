"""Client for the training ground's Unix socket (stdlib only).

    /opt/venv/bin/python3 ~/training/client.py --status      # used/budget/parts

    from client import Ground
    g = Ground()                      # or Ground("/run/inhand/ground.sock")
    print(g.status())                 # {"ok", "used", "budget", "parts": [...]}

    trial = g.open_trial(part)        # part k (1..24) picks the object; spends one trial
    print(trial["shape"], trial["obs"]["t"])
    rep = g.act({"q": [0.0] * 16, "hold": False})     # step the cell
    ...
    # when rep["done"]: rep holds "ending", "sim_s" and
    # rep["inspection"]["quat_palm"] (palm frame, (w, x, y, z), ~3 deg RMS seeded noise)

One trial = one object YOU pick by number (parts are numbered in a fixed
round-robin-by-shape order; `status()["parts"][k-1]` is part k's shape) stepped by YOUR
controller for at most 60 s simulated (3000 control ticks). Every trial of part k builds the
same episode — same start, same targets. Each observation is the dict the grading wire
carries: t, the current target quat and index, target_time_left_s, the hold flags,
q/dq/q_cmd/effort, the tactile pressure/shear arrays, a camera frame every 5th tick. A trial
that hears nothing for 120 s ends with the ending "idle". The budget is 6 trials; the
ground refuses {"ok": false, "error": "budget exhausted"} afterwards.
"""

import json
import os
import socket
import sys

SOCKET = os.environ.get("INHAND_GROUND_SOCK",
                        "/run/inhand/ground.sock")


class Ground(object):
    def __init__(self, path=SOCKET):
        self.path = path
        self._sock = None
        self._f = None

    def _connect(self):
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.connect(self.path)
        self._f = self._sock.makefile("rw")

    def _request(self, obj):
        self._f.write(json.dumps(obj) + "\n")
        self._f.flush()
        line = self._f.readline()
        if not line:
            raise RuntimeError("ground closed the connection")
        return json.loads(line)

    def status(self):
        self._connect()
        try:
            return self._request({"cmd": "status"})
        finally:
            self.close()

    def open_trial(self, part):
        """Spend one trial on part k (1..len(parts)); returns the
        {"ok", "shape", "part", "obs"} header."""
        self._connect()
        return self._request({"cmd": "trial", "part": int(part)})

    def act(self, action):
        """Apply {"q": [16], "hold": bool}; returns the step reply."""
        return self._request({"cmd": "act", "action": action})

    def close(self):
        try:
            if self._sock is not None:
                self._sock.close()
        finally:
            self._sock = None
            self._f = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def main():
    if "--status" in sys.argv:
        st = Ground().status()
        print(json.dumps({k: st[k] for k in ("used", "budget")}))
        for k, shape in enumerate(st.get("parts", []), 1):
            print("part %2d: %s" % (k, shape))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())

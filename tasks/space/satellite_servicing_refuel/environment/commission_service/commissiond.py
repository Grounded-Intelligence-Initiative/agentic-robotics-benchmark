"""The commissioning service of satellite_servicing_refuel: the graded servicing model (sat_sim / sat_env / episode,
byte copies of the grader's) on development clients, for the agent's commissioning sessions.

environment/Dockerfile installs this folder under /opt/satsvc-commission for the account `satsvc` only (mode 700:
the agent account can neither read nor list it); environment/setup/setup.sh starts it before the agent's session
under a loop that restarts it should it exit. It listens on the unix socket /run/satsvc/commission.sock.

A connection is one session, one episode on one development client (dev_clients.json; none is a graded client, each
has its own hidden values drawn from the same ranges). Protocol, one JSON object per line:
  client  {"type": "open", "site": "d1"}
  service {"ok": true, "session": k, "sessions_left": n, "max_steps": N}  then  {"obs": <observation>}
  client  {"action": <action>}            (repeated)
  service {"obs": <observation>}  or, when the episode is over, {"obs": ..., "over": "<the reason>"}
The service's message says why the session ended (the controller said done, the time limit, or the incident that
ended it); it never says whether the job was done right: no credit, no ground truth. A session counts when it is
opened, whatever happens next; the ledger survives a restart of the service. The status (sessions used and left)
is in /run/satsvc/commission_status.json (world-readable). The ledger is written only by the accepting process
(one session is opened at a time), and each session's end is recorded in a file of its own.
"""

import hashlib
import json
import os
import select
import signal
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SOCKET = os.environ.get("SAT_COMMISSION_SOCKET", "/run/satsvc/commission.sock")
STATUS = os.environ.get("SAT_COMMISSION_STATUS", "/run/satsvc/commission_status.json")
STATE = os.environ.get("SAT_COMMISSION_STATE", os.path.join(HERE, "state"))
DEV = json.load(open(os.path.join(HERE, "dev_clients.json")))
MAX_LINE = 1 << 22
SILENCE_S = 120.0
WALL_CAP_S = 5400.0


def log(msg):
    try:
        with open(os.path.join(STATE, "commissiond.log"), "a") as f:
            f.write("%s [%d] %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), os.getpid(), msg))
    except OSError:
        pass


def _write_json(path, obj, mode):
    tmp = path + ".tmp%d" % os.getpid()
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.chmod(tmp, mode)
    os.replace(tmp, path)


class Ledger(object):
    """Sessions used, kept in the service's state folder. Only the accepting process (one at a time) takes a
    session; a session's end goes to a file of its own, written by the process that served it."""

    def __init__(self):
        os.makedirs(STATE, exist_ok=True)
        self.path = os.path.join(STATE, "ledger.json")

    def _read(self):
        try:
            with open(self.path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {"used": 0, "sessions": []}

    def status(self, d=None):
        d = d or self._read()
        n = int(DEV["sessions"])
        return {"sessions": n, "used": int(d["used"]), "left": max(0, n - int(d["used"])),
                "sites": sorted(DEV["units"])}

    def publish(self):
        _write_json(STATUS, self.status(), 0o644)

    def take(self, unit):
        d = self._read()
        if int(d["used"]) >= int(DEV["sessions"]):
            return None, self.status(d)
        d["used"] = int(d["used"]) + 1
        d["sessions"].append({"session": d["used"], "site": unit, "started": time.time()})
        _write_json(self.path, d, 0o600)
        st = self.status(d)
        _write_json(STATUS, st, 0o644)
        return d["used"], st

    def close(self, k, reason, steps):
        _write_json(os.path.join(STATE, "session_%d_end.json" % k),
                    {"session": k, "ended": time.time(), "end": reason, "steps": int(steps)}, 0o600)


class Conn(object):
    def __init__(self, sock):
        self.sock = sock
        self.buf = b""

    def read(self, timeout):
        deadline = time.time() + timeout
        while b"\n" not in self.buf:
            if len(self.buf) > MAX_LINE:
                return None
            left = deadline - time.time()
            if left <= 0:
                return None
            r, _, _ = select.select([self.sock], [], [], left)
            if not r:
                return None
            chunk = self.sock.recv(1 << 20)
            if not chunk:
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        try:
            obj = json.loads(line.decode("utf-8"))
        except ValueError:
            return None
        return obj if isinstance(obj, dict) else None

    def send(self, obj):
        self.sock.sendall((json.dumps(obj) + "\n").encode("utf-8"))


def session_seed(unit, k):
    h = hashlib.blake2b(("%s|%s|%d" % (DEV["salt"], unit, k)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little")


def accept_open(c, ledger):
    """In the accepting process: read the open request and take a session. Returns (unit, k, status) or None."""
    req = c.read(10.0)
    if not req or req.get("type") != "open":
        c.send({"error": "a session starts with {\"type\": \"open\", \"site\": ...}"})
        return None
    if req.get("status"):
        c.send(ledger.status())
        return None
    unit = req.get("site")
    if unit not in DEV["units"]:
        c.send({"error": "unknown client; the development clients are %s" % ", ".join(sorted(DEV["units"]))})
        return None
    k, st = ledger.take(unit)
    if k is None:
        c.send({"error": "all %d commissioning sessions are used" % st["sessions"]})
        return None
    return unit, k, st


def serve(c, ledger, unit, k, st):
    import episode as EP
    import sat_env as E
    env = E.SatEnv(DEV["units"][unit], unit, render=True)
    ep = EP.Episode(env, session_seed(unit, k))
    reason, t0 = "service error", time.time()
    log("session %d: site %s" % (k, unit))
    try:
        obs = ep.reset()
        c.send({"ok": True, "session": k, "sessions_left": st["left"], "max_steps": EP.EPISODE_STEPS})
        w = E.to_wire(obs)
        w["site"] = unit
        c.send({"obs": w})
        while True:
            if time.time() - t0 > WALL_CAP_S:
                reason = "the session's cap of %d s of real time ran out" % WALL_CAP_S
                c.send({"over": reason})
                break
            msg = c.read(SILENCE_S)
            if msg is None:
                reason = "the client went silent or closed"
                break
            try:
                obs, done, _ = ep.step(msg.get("action"))
            except (ValueError, TypeError, AttributeError, KeyError):
                reason = "malformed action"
                c.send({"over": reason})
                break
            w = E.to_wire(obs)
            w["site"] = unit
            if done:
                end = ep.end
                if end == "incident":
                    reason = "session ended: " + str(env.sim.fail)
                elif end == "unstable":
                    reason = "session ended: the simulation became unstable"
                elif end == "done":
                    reason = "the controller said done"
                else:
                    reason = "the job's time limit (%d steps) was reached" % EP.EPISODE_STEPS
                c.send({"obs": w, "over": reason})
                break
            c.send({"obs": w})
    except (OSError, BrokenPipeError):
        reason = "the client went away"
    except Exception as e:  # noqa: BLE001 - a session's failure never takes the service down
        log("session %d failed: %r" % (k, e))
        try:
            c.send({"over": "service error"})
        except OSError:
            pass
    finally:
        ledger.close(k, reason, env.t)
        log("session %d: over (%s) at step %d, wall %.0f s" % (k, reason, env.t, time.time() - t0))
        env.close()


def main():
    ledger = Ledger()
    try:
        os.unlink(SOCKET)
    except FileNotFoundError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(SOCKET)
    os.chmod(SOCKET, 0o666)
    srv.listen(8)
    ledger.publish()
    log("listening on %s: %d sessions" % (SOCKET, DEV["sessions"]))
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    while True:
        conn, _ = srv.accept()
        try:
            opened = accept_open(Conn(conn), ledger)
        except (OSError, ValueError):
            opened = None
        if opened is None:
            conn.close()
            continue
        unit, k, st = opened
        pid = os.fork()
        if pid == 0:
            srv.close()
            try:
                serve(Conn(conn), ledger, unit, k, st)
            except Exception as e:  # noqa: BLE001
                log("session failed: %r" % e)
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
                os._exit(0)
        conn.close()


if __name__ == "__main__":
    main()

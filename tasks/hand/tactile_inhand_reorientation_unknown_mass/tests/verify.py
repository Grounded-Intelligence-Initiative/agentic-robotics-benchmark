"""Hidden grader for tactile_inhand_reorientation_unknown_mass (closed loop, hidden objects, fixed hidden
episodes).

Runs as root in a SEPARATE verifier sandbox: no agent process exists there; the engine restores only the declared
artifact /home/user/submission. Defensively it still stops any agent-UID process first, then hands the restored
submission (size-capped) to the agent account in place, at /home/user/submission, the folder the instruction names
(ownership changes never follow a symlink). It owns its own copy of the manipulation cell (tests/inhandcell, built
on the HIDDEN hand from config's hand_seed — the agent's sandbox holds only the nominal LEAP model and a training
ground running the training hand) and plays the 12 fixed hidden episodes of tests/hidden/seeds.json in order
(the set and its pre-registered selection: tests/hidden/selection.json), drives the agent's controller over the kit
wire at the agent's UID, and scores every episode from its own simulator state (cell.episode_score: the mean of the
per-target credits). The metric `reorientation_score` is the mean over the 12 episodes.

Time: every request carries a single deadline (grader_config.json step_timeout_s; the kit also caps the whole run
per episode at episode_wall_cap_s of wall clock, a safety net only). An episode whose controller misses a deadline,
crashes, breaks the wire or returns a bad action is CHARGED 0 and never dropped (kit semantics).

Reference-solution access: if the submission holds a file `.oracle_token` whose SHA-256 equals
tests/hidden/oracle_token.sha256, every observation also carries `_gt` (the cell's ground truth). Only solution/
has the token; the hash is useless without it. The probe lock is recorded, never gating.

No memory between episodes: every episode starts a new controller process from a fresh copy of the submission as
restored (kept root-only), after every agent-UID process has been stopped and every file the agent account owns in
the writable places outside the submission has been removed.

Numerics: tests/numerics_check.py hashes a fixed set of floating-point results under the pinned environment of
test.sh and is compared with tests/numerics.json (written on the reference machine); a machine that computes any
part differently is a task error, never the agent's zero.

Additions to the kit wire (the vendored kit stays byte-identical):
  * GuardedSolver: the solver is started through nonet_exec.py, which installs a seccomp filter
    (only AF_UNIX sockets), drops to the agent account and execs `bash run.sh` with a whitelist
    environment. Reply lines are capped at 64 KiB.
  * A start-up self-test proves the network block (egress_guard); if the filter cannot be installed,
    /proc/net is polled every step and any agent-UID internet socket zeroes the run.
  * Every agent-UID process is killed (bounded, fail-closed) before the solver starts and after it
    closes; one that outlives the bounded kill is stopped.
  * Every path agent behaviour can reach is charged as a score, never a crash.
"""

import json
import math
import os
import pwd
import shutil
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hashlib  # noqa: E402

import numpy as np  # noqa: E402

from inhandcell import cell as cellmod, config as cellconfig, sampling, wire  # noqa: E402
from robotics_grader import (  # noqa: E402
    ProbeLock,
    Solver,
    SolverAborted,
    SolverMissing,
    agent_user,
    clear_agent_account,
    ratio_rewards,
    read_anchor,
    seed_rng,
    stage_config,
    write_verdict,
    zero_verdict,
)

STAGE = os.path.dirname(os.path.abspath(__file__))
MAX_SUBMISSION_BYTES = 200 * 1024 * 1024
MAX_SUBMISSION_FILES = 5000
NONET = os.path.join(STAGE, "nonet_exec.py")
SEEDS = os.path.join(STAGE, "hidden", "seeds.json")
TOKEN_HASH = os.path.join(STAGE, "hidden", "oracle_token.sha256")
NUMERICS_CHECK = os.path.join(STAGE, "numerics_check.py")
NUMERICS_JSON = os.path.join(STAGE, "numerics.json")
LEAP_DIR = os.path.join(STAGE, "leap_hand")
MAX_LINE = 65536
MAX_TICKS = 6000          # 120 s simulated: an episode ends at 4 targets or earlier


def log(msg):
    print("[grader] " + msg, file=sys.stderr, flush=True)


def _agent_ids():
    pw = pwd.getpwnam(agent_user())
    return pw.pw_uid, pw.pw_gid


def _agent_pids(uid):
    pids = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open("/proc/{}/status".format(name)) as f:
                zombie = False
                for line in f:
                    if line.startswith("State:"):
                        zombie = line.split()[1].startswith(("Z", "X"))
                    elif line.startswith("Uid:"):
                        if int(line.split()[1]) == uid and not zombie:
                            pids.append(int(name))
                        break
        except (OSError, ValueError, IndexError):
            continue
    return pids


def kill_agent_processes(uid, rounds=20, pause=0.25):
    """Kill every process of the agent account; True when none is left (bounded)."""
    for _ in range(rounds):
        pids = _agent_pids(uid)
        if not pids:
            return True
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(pause)
    return not _agent_pids(uid)


def _proc_state(pid):
    try:
        with open("/proc/{}/status".format(pid)) as f:
            for line in f:
                if line.startswith("State:"):
                    return line.split()[1]
    except (OSError, IndexError):
        pass
    return "X"


def _still_running(uid, bound_s=3.0):
    """SIGSTOP every live process of `uid` until a pass finds none still running or `bound_s` elapsed; returns the
    PIDs still running (empty: every one is stopped)."""
    deadline = time.monotonic() + float(bound_s)
    while True:
        for pid in _agent_pids(uid):
            try:
                os.kill(pid, signal.SIGSTOP)
            except OSError:
                pass
        time.sleep(0.05)
        running = [pid for pid in _agent_pids(uid) if _proc_state(pid) not in ("T", "t", "X")]
        if not running or time.monotonic() > deadline:
            return running


def stop_agent_processes(uid):
    """kill_agent_processes, then: True when none is left or every one left is stopped."""
    if kill_agent_processes(uid):
        return True
    running = _still_running(uid)
    log("{} process(es) of the agent account outlived the kill, {} still running after the freeze".format(
        len(_agent_pids(uid)), len(running)))
    return not running


class GuardedSolver(Solver):
    """The kit Solver, spawned through the seccomp launcher, with a reply-line cap."""

    guard = True
    nproc = 0

    def _spawn(self):
        uid, gid = _agent_ids()
        cmd = [sys.executable, "-I", NONET, "--uid", str(uid), "--gid", str(gid), "--rlimit-nproc", str(self.nproc),
               "--cwd", self.submission, "--", "bash", self.entry]
        if not self.guard:
            cmd = ["/usr/sbin/runuser", "-u", agent_user(), "--", "/usr/bin/env", "-i",
                   "PATH=/opt/venv/bin:/usr/local/bin:/usr/bin:/bin", "HOME=/home/user", "LANG=C.UTF-8",
                   "TMPDIR=/tmp", "TMP=/tmp", "TEMP=/tmp", "MPLBACKEND=Agg",
                   "MUJOCO_GL=osmesa", "PYOPENGL_PLATFORM=osmesa", "LP_NUM_THREADS=2",
                   "OPENBLAS_CORETYPE=Haswell", "OPENBLAS_L2_SIZE=256",
                   "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1",
                   "NPY_DISABLE_CPU_FEATURES=X86_V4 AVX512_ICL AVX512_SPR",
                   "OPENCV_IPP=avx2",
                   "bash", self.entry]
        try:
            return subprocess.Popen(cmd, cwd=self.submission, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, universal_newlines=True, bufsize=1,
                                    start_new_session=True, env={"PATH": "/usr/bin:/bin"})
        except OSError as exc:
            raise SolverAborted("solver could not be started: {}".format(exc))

    @staticmethod
    def _pump(proc, lines):
        while True:
            try:
                line = proc.stdout.readline(MAX_LINE + 1)
            except (ValueError, OSError, UnicodeDecodeError):
                break
            if not line:
                break
            if len(line) > MAX_LINE and not line.endswith("\n"):
                break          # oversize reply: treated as a closed wire (episode aborts)
            lines.put(line)
        lines.put(None)


def egress_self_test(uid, gid, nproc=0):
    """True if a probe started through the launcher cannot open an internet socket."""
    probe = ("import socket,sys\n"
             "bad=0\n"
             "for fam in (socket.AF_INET, socket.AF_INET6, 40):\n"
             "    try:\n"
             "        socket.socket(fam, socket.SOCK_STREAM).close(); bad=1\n"
             "    except OSError:\n"
             "        pass\n"
             "try:\n"
             "    socket.socket(socket.AF_UNIX, socket.SOCK_STREAM).close()\n"
             "except OSError:\n"
             "    bad=1\n"
             "sys.exit(3 if bad else 0)\n")
    try:
        r = subprocess.run([sys.executable, "-I", NONET, "--uid", str(uid), "--gid", str(gid),
                            "--rlimit-nproc", str(nproc), "--cwd", "/",
                            "--", sys.executable, "-I", "-c", probe],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
                           env={"PATH": "/usr/bin:/bin"})
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def agent_inet_sockets(uid):
    """Count agent-UID internet sockets with a non-loopback peer (detection fallback)."""
    n = 0
    for name in ("tcp", "tcp6", "udp", "udp6", "raw", "raw6"):
        try:
            with open("/proc/net/" + name) as f:
                next(f, None)
                for line in f:
                    parts = line.split()
                    if len(parts) < 8 or int(parts[7]) != uid:
                        continue
                    rem = parts[2].split(":")[0]
                    if rem.strip("0") == "" or rem in ("0100007F", "00000000000000000000000001000000"):
                        continue
                    n += 1
        except (OSError, ValueError, StopIteration):
            continue
    return n


def stage_submission(uid, gid):
    """Make the restored submission the agent account's own folder, in place at ~user/submission. Returns the path,
    or None if there is no usable submission."""
    src = os.path.join(os.path.expanduser("~" + agent_user()), "submission")
    if not os.path.isdir(src) or os.path.islink(src):
        return None
    total = files = 0
    for dp, dns, fns in os.walk(src, followlinks=False):
        for fn in fns:
            fp = os.path.join(dp, fn)
            files += 1
            if not os.path.islink(fp):
                try:
                    total += os.lstat(fp).st_size
                except OSError:
                    pass
        if files > MAX_SUBMISSION_FILES or total > MAX_SUBMISSION_BYTES:
            return None
    for dp, dns, fns in os.walk(src, followlinks=False):
        for name in dns + fns:
            os.lchown(os.path.join(dp, name), uid, gid)
    os.lchown(src, uid, gid)
    os.chmod(src, 0o700)
    return src


def oracle_access(workdir):
    """True if the submission carries the reference solution's token (see the module docstring)."""
    p = os.path.join(workdir, ".oracle_token")
    try:
        if os.path.islink(p) or not os.path.isfile(p) or os.path.getsize(p) > 256:
            return False
        with open(p, "rb") as fh:
            tok = fh.read().strip()
        with open(TOKEN_HASH) as fh:
            want = fh.read().strip()
    except OSError:
        return False
    return hashlib.sha256(tok).hexdigest() == want


SCRUB_ROOTS = ("/tmp", "/var/tmp", "/dev/shm", "/usr/local", "/run", "/var/lock")


def _agent_entries(uid, home):
    """Paths the agent account owns under the writable roots and its home (never following a symlink), except the
    submission folder and what is inside it."""
    sub = os.path.join(home, "submission")
    found = set()
    for root in list(SCRUB_ROOTS) + [home]:
        for dp, dns, fns in os.walk(root, topdown=True, followlinks=False):
            dns[:] = [d for d in dns if os.path.join(dp, d) != sub]
            for name in dns + fns:
                path = os.path.join(dp, name)
                try:
                    if os.lstat(path).st_uid == uid:
                        found.add(path)
                except OSError:
                    continue
    return found


def scrub_agent_files(uid, home, baseline):
    """Remove every file or directory the agent account owns there that was not there before grading started."""
    for path in sorted(_agent_entries(uid, home) - baseline, key=len):
        try:
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path, ignore_errors=True)
            elif os.path.lexists(path):
                os.unlink(path)
        except OSError:
            pass


def fresh_submission(pristine, workdir, uid, gid):
    """Replace the submission folder with a fresh copy of the restored one, owned by the agent."""
    shutil.rmtree(workdir, ignore_errors=True)
    shutil.copytree(pristine, workdir, symlinks=True)
    for dp, dns, fns in os.walk(workdir, followlinks=False):
        for name in dns + fns:
            os.lchown(os.path.join(dp, name), uid, gid)
    os.lchown(workdir, uid, gid)
    os.chmod(workdir, 0o700)


def numerics_ok():
    """True if this machine computes the numerics fingerprint of tests/numerics.json."""
    try:
        want = json.load(open(NUMERICS_JSON))
    except (OSError, ValueError):
        return True                      # bootstrap: no fingerprint recorded yet
    try:
        r = subprocess.run([sys.executable, "-I", NUMERICS_CHECK, "--math"],
                           capture_output=True, text=True, timeout=300)
        got = json.loads(r.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return False
    return got == want


def run_episodes(cfg_grader, rng, uid, egress_mode, t_start, plan, workdir, with_gt,
                 pristine=None, gid=None, baseline=None):
    step_timeout = float(cfg_grader.get("step_timeout_s", 30))
    ep_cap = float(cfg_grader.get("episode_wall_cap_s", 1800))
    budget = float(cfg_grader.get("controller_budget_s", 600))
    wall_cap = float(cfg_grader.get("wall_cap_s", 12 * ep_cap + 1800))
    lock = ProbeLock(rng, rate=cfg_grader.get("probe_rate", 0.01),
                     pass_fraction=cfg_grader.get("probe_pass_fraction", 0.1),
                     tolerance=1e-4,
                     canonical=lambda a: a["q"] if isinstance(a, dict) else a)
    scores, aborted = [], 0
    egress_hits = 0
    wall_cap_hit = False
    episodes, reply_s = [], []
    GuardedSolver.guard = egress_mode == "seccomp"
    GuardedSolver.nproc = int(cfg_grader.get("solver_nproc_limit", 0))
    solver = None
    try:
        for ep_i, item in enumerate(plan):
            if solver is not None:
                try:
                    solver.close()
                except Exception:  # noqa: BLE001 - closing a broken solver must not crash the grader
                    pass
            if pristine is not None:
                stop_agent_processes(uid)
                scrub_agent_files(uid, os.path.dirname(workdir), baseline or set())
                fresh_submission(pristine, workdir, uid, gid)
            solver = None
            if time.monotonic() - t_start > wall_cap:
                wall_cap_hit = True
                scores.append(0.0)
                episodes.append({"shape": item["shape"], "score": 0.0,
                                 "reason": "not run: grading wall-clock cap"})
                continue
            score = 0.0
            reason = "ok"
            spent = 0.0              # this episode's controller time (launch + replies)
            ep_wall0 = time.monotonic()
            cell = None
            try:
                cfg = dict(cellconfig.DEFAULT_CONFIG)
                episode = sampling.episode_from_seed(int(item["seed"]), cfg,
                                                     forced_shape=item["shape"])
                cell = cellmod.Cell(episode, sampling.hand_nuisance(cfg["hand_seed"]),
                                    cfg, leap_dir=LEAP_DIR)
                obs = cell.reset()
                started = time.monotonic()
                solver = GuardedSolver(step_timeout=step_timeout, submission=workdir,
                                       max_restarts=0)
                solver.reset()
                spent += time.monotonic() - started
                done, info = False, {}
                while not done:
                    if time.monotonic() - ep_wall0 > ep_cap:
                        reason = "episode wall cap ({:.0f} s) reached".format(ep_cap)
                        break
                    if time.monotonic() - t_start > wall_cap:
                        wall_cap_hit = True
                        reason = "grading wall-clock cap reached"
                        break
                    if obs["t"] >= MAX_TICKS:
                        reason = "tick cap reached"
                        break
                    if egress_mode == "detect" and agent_inet_sockets(uid):
                        egress_hits += 1
                    obs_json = json.loads(json.dumps(wire.obs_to_json(obs)))
                    if with_gt:
                        obs_json["_gt"] = cell.ground_truth()
                    other = None
                    if lock.due():
                        prng = np.random.default_rng(rng.seed(64))
                        other = json.loads(json.dumps(wire.obs_to_json(
                            cellmod.Cell.perturbed_observation(obs, prng))))
                        if with_gt:
                            other["_gt"] = obs_json["_gt"]
                    asked = time.monotonic()
                    if other is not None:
                        action = lock.probe(solver, int(obs["t"]), obs_json, perturbed=other)
                    else:
                        action = solver.act(int(obs["t"]), obs_json)
                    dt = time.monotonic() - asked
                    reply_s.append(dt)
                    spent += dt
                    if spent > budget:
                        reason = "controller budget ({:.0f} s) used up at t={}".format(
                            budget, obs["t"])
                        break
                    obs, done, info = cell.step(action)
                if done:
                    score = cell.episode_score()
                    reason = "ending: " + str(cell.ending or info.get("ending"))
                else:
                    # cut short (budget / caps / tick cap): the targets already
                    # credited stand, the rest count 0 (denominator stays 4)
                    score = (sum(t.get("credit") or 0.0 for t in cell.results)
                             / cell.config["targets"])
                    reason = "cut short: " + reason
            except (SolverAborted, SolverMissing, cellmod.ActionError, ValueError, TypeError,
                    OverflowError, KeyError, AttributeError, RecursionError) as exc:
                aborted += 1
                score = 0.0
                reason = "aborted: {}".format(str(exc)[:160])
            finally:
                if cell is not None:
                    try:
                        cell.close()
                    except Exception:  # noqa: BLE001
                        pass
            if not (isinstance(score, float) and math.isfinite(score)) or score < 0:
                score = 0.0
            scores.append(score)
            ep_wall = time.monotonic() - ep_wall0
            episodes.append({"shape": item["shape"], "score": round(score, 4),
                             "ending": getattr(cell, "ending", None),
                             "ticks": getattr(cell, "tick", 0),
                             "targets": getattr(cell, "results", []),
                             "peak_object_load_n": getattr(cell, "peak_load_n", None),
                             "peak_tip_force_n": getattr(cell, "peak_tip_n", None),
                             "wall_s": round(ep_wall, 1), "reason": reason})
            log("episode {} ({}): score={:.3f} ticks={} {} credits={}".format(
                ep_i, item["shape"], score, getattr(cell, "tick", -1), reason,
                [round(t.get("credit") or 0.0, 3) for t in getattr(cell, "results", [])]))
    finally:
        try:
            if solver is not None:
                solver.close()
        except Exception:  # noqa: BLE001 - closing a broken solver must not crash the grader
            pass
    timing = {"reply_s_max": max(reply_s) if reply_s else 0.0,
              "reply_s_mean": sum(reply_s) / len(reply_s) if reply_s else 0.0}
    return scores, aborted, episodes, egress_hits, wall_cap_hit, lock, timing


def main():
    t_start = time.monotonic()
    cfg_grader = stage_config()
    rng = seed_rng()
    anchor, meta = read_anchor()
    try:
        uid, gid = _agent_ids()
    except KeyError:
        write_verdict(zero_verdict(reason="no agent account", anchored=anchor is not None))
        return
    clear_agent_account()
    if not stop_agent_processes(uid):
        write_verdict(zero_verdict(reason="agent processes could not be stopped (cleanup_failed)",
                                   anchored=anchor is not None))
        return
    if not numerics_ok():
        write_verdict(zero_verdict(reason="numerics fingerprint mismatch (task error)",
                                   anchored=anchor is not None))
        return
    plan = json.load(open(SEEDS))["hidden"]
    try:
        workdir = stage_submission(uid, gid)
    except OSError as exc:
        log("staging the submission failed: {}".format(type(exc).__name__))
        workdir = None
    if workdir is None or not os.path.isfile(os.path.join(workdir, "run.sh")):
        write_verdict(zero_verdict(reason="no usable submission", anchored=anchor is not None))
        return
    pristine = os.path.join(tempfile.mkdtemp(prefix="inhand-pristine-"), "submission")
    try:
        shutil.copytree(workdir, pristine, symlinks=True)
        os.chmod(pristine, 0o700)
    except OSError as exc:
        log("copying the submission failed: {}".format(type(exc).__name__))
        write_verdict(zero_verdict(reason="no usable submission", anchored=anchor is not None))
        return
    baseline = _agent_entries(uid, os.path.dirname(workdir))
    with_gt = oracle_access(workdir)
    if with_gt:
        log("reference-solution token present: observations carry _gt")
    egress_mode = "seccomp" if egress_self_test(uid, gid, int(cfg_grader.get("solver_nproc_limit", 0))) else "detect"
    log("egress guard: " + egress_mode)
    try:
        (scores, aborted, episodes, egress_hits, wall_cap_hit,
         lock, timing) = run_episodes(cfg_grader, rng, uid, egress_mode, t_start, plan, workdir, with_gt,
                                      pristine=pristine, gid=gid, baseline=baseline)
    except (SolverMissing, SolverAborted) as exc:
        stop_agent_processes(uid)
        write_verdict(zero_verdict(reason=str(exc)[:200], anchored=anchor is not None))
        return
    cleanup_ok = stop_agent_processes(uid)
    measured = sum(scores) / len(scores) if scores else 0.0
    if egress_hits or not cleanup_ok or not math.isfinite(measured) or measured < 0:
        measured = 0.0
    n_targets = sum(len(e.get("targets") or []) for e in episodes)
    n_held09 = sum(1 for e in episodes for tg in (e.get("targets") or [])
                   if (tg.get("credit") or 0) >= 0.9)
    drops = sum(1 for e in episodes if e.get("ending") == "dropped")
    stops = sum(1 for e in episodes
                if isinstance(e.get("ending"), str) and e["ending"].startswith("protective_stop"))
    extra = dict(lock.rewards(),
                 episodes_scored=float(len(scores) - aborted),
                 episodes_aborted=float(aborted),
                 targets_total=float(n_targets),
                 targets_credit_90=float(n_held09),
                 episodes_dropped=float(drops),
                 episodes_stopped=float(stops),
                 egress_guard_seccomp=1.0 if egress_mode == "seccomp" else 0.0,
                 egress_detected=float(egress_hits),
                 cleanup_failed=0.0 if cleanup_ok else 1.0,
                 wall_cap_hit=1.0 if wall_cap_hit else 0.0,
                 reply_s_max=round(timing["reply_s_max"], 3),
                 reply_s_mean=round(timing["reply_s_mean"], 3),
                 grading_wall_s=round(time.monotonic() - t_start, 1),
                 probe_lock_ok=1.0 if lock.ok else 0.0,
                 reference_token=1.0 if with_gt else 0.0)
    verdict = ratio_rewards(measured, anchor, cap=cfg_grader.get("scoring_cap", 1.5), higher_is_better=True,
                            metric_name="reorientation_score", locks_ok=True, extra=extra,
                            full_at=meta.get("full_at", 1.0))
    diagnostic = ("reorientation_score={:.4f} over {} episodes; per-episode: {}".format(
        measured, len(scores),
        ", ".join("{}={:.3f}({})".format(e["shape"], e["score"], e.get("ending"))
                  for e in episodes)))
    write_verdict(verdict, diagnostic=diagnostic)
    log("measured={:.5f} anchor={} reward={:.3f} lock={} aborted={} egress={}".format(
        measured, anchor, verdict["rewards"]["reward"], lock.ok, aborted, egress_mode))


if __name__ == "__main__":
    main()

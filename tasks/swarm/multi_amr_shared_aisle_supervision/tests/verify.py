"""Closed-loop verifier for multi_amr_shared_aisle_supervision.

Runs in a separate verifier sandbox with only /home/user/submission restored. Stages
the submission into a read-only root-owned copy, launches it as the unprivileged agent
account via Solver/deprivileged, pauses agent threads between requests, charges only
controller wall time, enforces a camera probe lock, and checks the host numerics
fingerprint before grading.
"""

from __future__ import annotations

import json
import math
import os
import pwd
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

STAGE_DIR = os.environ.get("ALE_STAGE_DIR", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, STAGE_DIR)

import numpy as np  # noqa: E402

import sim  # noqa: E402
from robotics_grader import (  # noqa: E402
    ProbeLock,
    Solver,
    SolverAborted,
    SolverMissing,
    VerifierDeadline,
    agent_user,
    ratio_rewards,
    read_anchor,
    seed_rng,
    stage_config,
    write_verdict,
    zero_verdict,
)
from robotics_grader.stage import agent_home, deprivileged, fail  # noqa: E402

EPISODES = os.path.join(STAGE_DIR, "hidden", "episodes.json")
NUMERICS = os.path.join(STAGE_DIR, "numerics_check.py")
NUMERICS_REF = os.path.join(STAGE_DIR, "numerics.json")

NUMERICS_TIMEOUT_S = 300.0
FREEZE_TIMEOUT_S = 5.0
MAX_PROCESSES = 512
MAX_STDOUT_LINE = 65536
MAX_STAGE_FILES = 2000
MAX_STAGE_BYTES = 200 * 1024 * 1024
STOPPED_STATES = ("T", "t")
GONE_STATES = ("Z", "X")
VALID_MODES = ("nominal", "blind_corner", "stress")


def log(msg: str) -> None:
    print("[grader] " + msg, file=sys.stderr, flush=True)


def _account_pids(uid: int) -> list[int]:
    pids = []
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                if os.stat("/proc/" + name).st_uid == uid:
                    pids.append(int(name))
            except OSError:
                continue
    return pids


def _thread_states(pid: int) -> list[str]:
    states = []
    try:
        tids = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return states
    for tid in tids:
        try:
            with open(f"/proc/{pid}/task/{tid}/stat") as f:
                states.append(f.read().rsplit(")", 1)[1].split()[0])
        except (OSError, IndexError):
            continue
    return states


def _runs(pid: int) -> bool:
    return any(st not in STOPPED_STATES and st not in GONE_STATES for st in _thread_states(pid))


def _alive(pid: int) -> bool:
    return any(st not in GONE_STATES for st in _thread_states(pid))


def _describe(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f"{pid} {f.read(120).replace(b'\\0', b' ').decode('utf-8', 'replace').strip()}"
    except OSError:
        return f"{pid} (gone)"


class Clock:
    """Measures only controller wall time (READY, reset, act, probe replies)."""

    def __init__(self) -> None:
        self.s = 0.0

    def timed(self, fn, *args, **kwargs):
        t0 = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            self.s += time.monotonic() - t0


class Pauser:
    """Freezes all agent-UID threads between requests and checks the pause held before thaw."""

    def __init__(self, uid: int) -> None:
        self.uid = uid
        self._stopped: set[int] = set()
        self.unstoppable: list[str] = []
        self.count = 0
        self.peak = 0

    def freeze(self) -> int:
        previous = None
        deadline = time.monotonic() + FREEZE_TIMEOUT_S
        self.unstoppable = []
        while True:
            pids = _account_pids(self.uid)
            running = [p for p in pids if _runs(p)]
            for pid in running:
                try:
                    os.kill(pid, signal.SIGSTOP)
                    self._stopped.add(pid)
                except OSError:
                    pass
            current = frozenset(pids)
            if not running and current == previous:
                break
            previous = None if running else current
            if time.monotonic() > deadline:
                self.unstoppable = [_describe(p) for p in running[:5]]
                break
            if running:
                time.sleep(0.0005)
        self.count = sum(1 for p in pids if _alive(p))
        self.peak = max(self.peak, self.count)
        return self.count

    def check_held(self) -> None:
        """Verify no agent process resumed or appeared while supposedly frozen."""
        pids = _account_pids(self.uid)
        running = [p for p in pids if _runs(p)]
        if running:
            raise SolverAborted(
                f"agent process ran while paused ({'; '.join(_describe(p) for p in running[:3])})"
            )

    def thaw(self) -> None:
        for pid in sorted(self._stopped):
            try:
                os.kill(pid, signal.SIGCONT)
            except OSError:
                pass
        self._stopped = set()

    def pause_or_abort(self) -> None:
        self.freeze()
        if self.unstoppable:
            raise SolverAborted(
                f"controller processes did not stop within {FREEZE_TIMEOUT_S:g}s ({'; '.join(self.unstoppable)})"
            )
        if self.count > MAX_PROCESSES:
            raise SolverAborted(f"too many controller processes ({self.count} > {MAX_PROCESSES})")


def stage_submission(src_dir: str, uid: int, gid: int) -> tuple[str, str]:
    """Copy submission to a root-owned read-only staging directory; reject symlinks & oversized trees."""
    if not os.path.isdir(src_dir):
        raise SolverMissing(f"submission directory missing: {src_dir}")
    run_sh = os.path.join(src_dir, "run.sh")
    if not os.path.isfile(run_sh) or os.path.islink(run_sh):
        raise SolverMissing(f"missing regular file {run_sh}")

    stage_root = tempfile.mkdtemp(prefix="amr_stage_")
    sub_dst = os.path.join(stage_root, "submission")
    tmp_dst = os.path.join(stage_root, "tmp")
    os.mkdir(sub_dst, 0o755)
    os.mkdir(tmp_dst, 0o700)
    os.chown(tmp_dst, uid, gid)
    os.chmod(stage_root, 0o755)

    n_files = 0
    n_bytes = 0
    for root, dirs, files in os.walk(src_dir, followlinks=False):
        rel = os.path.relpath(root, src_dir)
        dst_r = sub_dst if rel == "." else os.path.join(sub_dst, rel)
        os.makedirs(dst_r, exist_ok=True)
        for d in list(dirs):
            p = os.path.join(root, d)
            if os.path.islink(p):
                shutil.rmtree(stage_root, ignore_errors=True)
                raise SolverAborted(f"symlink rejected in submission: {d}")
        for fn in files:
            p = os.path.join(root, fn)
            if os.path.islink(p):
                shutil.rmtree(stage_root, ignore_errors=True)
                raise SolverAborted(f"symlink rejected in submission: {fn}")
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode):
                shutil.rmtree(stage_root, ignore_errors=True)
                raise SolverAborted(f"non-regular file rejected in submission: {fn}")
            n_files += 1
            n_bytes += st.st_size
            if n_files > MAX_STAGE_FILES or n_bytes > MAX_STAGE_BYTES:
                shutil.rmtree(stage_root, ignore_errors=True)
                raise SolverAborted("submission exceeds file count or size limit")
            dst_f = os.path.join(dst_r, fn)
            shutil.copy2(p, dst_f)
            # Root-owned read-only (+x if originally executable or run.sh)
            mode = 0o555 if (fn == "run.sh" or (st.st_mode & 0o111)) else 0o444
            os.chmod(dst_f, mode)

    for root, dirs, _ in os.walk(sub_dst, topdown=False):
        os.chmod(root, 0o555)
    return stage_root, tmp_dst


class GuardedSolver(Solver):
    """Solver launched as the agent account with bounded stdout line reads and staged TMPDIR."""

    def __init__(self, tmp_dir: str, **kwargs) -> None:
        self._tmp_dir = tmp_dir
        super().__init__(**kwargs)

    def _spawn(self):
        env = {
            "PATH": "/opt/venv/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": agent_home(),
            "LANG": "C.UTF-8",
            "TMPDIR": self._tmp_dir,
        }
        return deprivileged(
            ["bash", self.entry],
            clear_account=self.clear_account,
            cwd=self.submission,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )

    @staticmethod
    def _pump(proc, lines):
        try:
            while True:
                raw = proc.stdout.readline(MAX_STDOUT_LINE + 1)
                if not raw:
                    break
                if len(raw) > MAX_STDOUT_LINE and not raw.endswith(b"\n"):
                    lines.put("__OVERSIZED_LINE__")
                    break
                lines.put(raw.decode("utf-8", "replace"))
        finally:
            lines.put(None)

    def _readline(self, deadline, budget, what="step"):
        line = super()._readline(deadline, budget, what=what)
        if line == "__OVERSIZED_LINE__":
            raise SolverAborted(f"solver stdout line exceeded {MAX_STDOUT_LINE} bytes")
        return line


def check_numerics() -> str:
    if not os.path.isfile(NUMERICS_REF):
        fail(f"missing {NUMERICS_REF}")
    with open(NUMERICS_REF) as fh:
        want = json.load(fh)["fingerprint"]
    try:
        proc = subprocess.run(
            [sys.executable, "-I", NUMERICS],
            cwd=STAGE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=NUMERICS_TIMEOUT_S,
            env=dict(os.environ),
        )
        report = json.loads(proc.stdout.decode("utf-8", "replace").strip().splitlines()[-1])
        got = str(report["fingerprint"])
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError) as exc:
        fail(f"numerics check failed to run: {type(exc).__name__}: {str(exc)[:200]}")
    if got != want:
        fail(
            f"host numerics mismatch vs tests/numerics.json: got {got[:16]}, expected {want[:16]}, "
            f"differs={report.get('differs')}, OPENBLAS_CORETYPE={os.environ.get('OPENBLAS_CORETYPE')!r}"
        )
    return got


def load_episodes() -> list[dict]:
    try:
        with open(EPISODES) as f:
            spec = json.load(f)
        eps = [
            {
                "id": str(e["id"]),
                "seed": int(e["seed"]),
                "mode": str(e["mode"]),
                "quota": float(e["quota"]),
            }
            for e in spec["episodes"]
        ]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        fail(f"hidden episode set failed to load: {type(exc).__name__}: {exc}")
    for e in eps:
        if e["mode"] not in VALID_MODES or not (0.5 < e["quota"] < 50.0):
            fail(f"malformed hidden episode {e}")
    if len(eps) != 24 or any(sum(1 for e in eps if e["mode"] == m) != 8 for m in VALID_MODES):
        fail(f"expected 24 hidden episodes (8 per mode), got {len(eps)}")
    return eps


def parse_scales(reply) -> list[float]:
    if not isinstance(reply, dict) or "s" not in reply:
        raise SolverAborted("reply missing 's' list")
    s = reply["s"]
    if not isinstance(s, list) or len(s) != sim.NUM_ROBOTS:
        raise SolverAborted(f"expected {sim.NUM_ROBOTS} scales, got {type(s).__name__}")
    out = []
    for v in s:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            raise SolverAborted(f"non-numeric scale {v!r}")
        if not math.isfinite(fv) or fv < -1e-6 or fv > 1.0 + 1e-6:
            raise SolverAborted(f"scale out of [0,1] or non-finite: {v!r}")
        out.append(max(0.0, min(1.0, fv)))
    return out


def main() -> None:
    t_start = time.monotonic()
    config = stage_config()
    anchor, meta = read_anchor()
    episodes = load_episodes()

    check_numerics()

    pw = pwd.getpwnam(agent_user())
    uid, gid = pw.pw_uid, pw.pw_gid
    src_sub = os.path.join(agent_home(), "submission")

    try:
        stage_root, tmp_dir = stage_submission(src_sub, uid, gid)
    except SolverMissing as exc:
        log(f"no submission: {exc}")
        write_verdict(zero_verdict(reason=str(exc), anchored=(anchor is not None), extra={"missing_submission": 1.0}))
        return
    except SolverAborted as exc:
        log(f"submission rejected at staging: {exc}")
        write_verdict(zero_verdict(reason=str(exc), anchored=(anchor is not None), extra={"rejected_submission": 1.0}))
        return

    budget = float(config.get("controller_budget_s", 1800.0))
    step_timeout = float(config.get("step_timeout_s", 5.0))
    min_pairs = int(config.get("probe_min_pairs", 20))
    probe_rng = seed_rng()
    lock = ProbeLock(
        probe_rng,
        rate=float(config.get("probe_rate", 0.02)),
        pass_fraction=float(config.get("probe_pass_fraction", 0.25)),
        canonical=parse_scales,
    )
    deadline_s = float(config.get("verifier_deadline_s", 3420.0))

    def _on_deadline_expire(elapsed_s: float) -> None:
        log(f"verifier wall-clock deadline expired after {elapsed_s:.1f}s")
        write_verdict(
            zero_verdict(
                reason=f"verifier deadline expired after {elapsed_s:.1f}s",
                anchored=(anchor is not None),
                extra={"verifier_deadline_expired": 1.0},
            )
        )

    deadline = VerifierDeadline(deadline_s, _on_deadline_expire)
    clock = Clock()
    pauser = Pauser(uid)
    budget_exhausted = False
    results = []
    periods_total = 0
    episode_seconds = 0.0

    staged_sub = os.path.join(stage_root, "submission")
    solver = None
    with deadline:
        try:
            try:
                solver = clock.timed(
                    GuardedSolver,
                    tmp_dir=tmp_dir,
                    step_timeout=step_timeout,
                    submission=staged_sub,
                    max_restarts=3,
                    clear_account=True,
                )
                pauser.pause_or_abort()
            except (SolverMissing, SolverAborted) as exc:
                log(f"solver failed to start: {exc}")
                write_verdict(zero_verdict(reason=str(exc), anchored=(anchor is not None), extra={"startup_aborted": 1.0}))
                return

            def call(fn, *args, **kwargs):
                pauser.check_held()
                pauser.thaw()
                try:
                    return clock.timed(fn, *args, **kwargs)
                finally:
                    pauser.pause_or_abort()

            for i, ep in enumerate(episodes):
                if budget_exhausted or clock.s > budget or deadline.expired:
                    budget_exhausted = True
                    results.append({
                        "mode": ep["mode"], "quota": ep["quota"], "progress": 0.0,
                        "legs_done": 0, "contact": False, "contact_reason": None,
                        "breach": None, "aborted": False, "not_run": True, "success": False,
                        "min_human_margin": float("inf"), "min_amr_clear": float("inf"), "steps": 0,
                    })
                    continue

                sp = sim.generate_shift(ep["seed"], mode=ep["mode"], canonical=False)
                sp.quota_progress = ep["quota"]

                def probe_hook(t: int, obs: dict, make_probe_obs):
                    if clock.s > budget or deadline.expired:
                        raise SolverAborted("controller time budget exhausted")
                    if t == 0 or not lock.due():
                        return parse_scales(call(solver.act, t, obs))
                    p_obs = make_probe_obs()
                    if p_obs is None:
                        return parse_scales(call(solver.act, t, obs))
                    if probe_rng.random() < 0.5:
                        rep_p = call(solver.act, t, p_obs)
                        rep_r = call(solver.act, t, obs)
                    else:
                        rep_r = call(solver.act, t, obs)
                        rep_p = call(solver.act, t, p_obs)
                    s_r = parse_scales(rep_r)
                    s_p = parse_scales(rep_p)
                    # Only count non-trivial pairs where not both replies are identically all-zero
                    if not (all(v < 1e-4 for v in s_r) and all(v < 1e-4 for v in s_p)):
                        lock.record(rep_p, rep_r)
                    return s_r

                t_ep = time.monotonic()
                ctrl_ep = clock.s
                try:
                    call(solver.reset)
                    res = sim.run_shift(sp, None, render_cameras=True, probe_hook=probe_hook)
                    res["aborted"] = False
                except SolverAborted as exc:
                    log(f"episode {i} ({ep['id']}) aborted: {exc}")
                    budget_exhausted = budget_exhausted or ("budget exhausted" in str(exc))
                    res = {
                        "contact": False, "contact_reason": None, "breach": "supervisor_failed",
                        "progress": 0.0, "legs_done": 0, "aborted": True,
                        "min_human_margin": float("inf"), "min_amr_clear": float("inf"), "steps": 0,
                    }
                res["mode"] = ep["mode"]
                res["quota"] = ep["quota"]
                res["not_run"] = False
                res["success"] = (
                    (not res["contact"])
                    and (res["breach"] is None)
                    and (float(res["progress"]) >= ep["quota"])
                )
                results.append(res)
                wall_ep = time.monotonic() - t_ep
                episode_seconds += wall_ep
                periods_total += int(res.get("steps", 0))
                log(
                    f"ep {i:2d} ({ep['mode']:12s}): prog={float(res['progress']):.3f}/{ep['quota']:.3f} "
                    f"contact={res['contact_reason']} breach={res['breach']} ok={res['success']} "
                    f"ctrl={clock.s - ctrl_ep:.1f}s wall={wall_ep:.1f}s"
                )
        finally:
            pauser.thaw()
            if solver is not None:
                try:
                    solver.close()
                except Exception:  # noqa: BLE001
                    pass
            shutil.rmtree(stage_root, ignore_errors=True)

    n = len(results)
    succeeded = sum(bool(r["success"]) for r in results)
    breaches = sum(r["breach"] is not None for r in results)
    contacts = sum(bool(r["contact"]) for r in results)
    factor = 0.0 if contacts else (0.5 ** breaches)
    metric = (succeeded / float(n)) * factor
    lock_ok = lock.total < min_pairs or lock.passed >= lock.pass_fraction * lock.total

    def _rate(m: str) -> float:
        sel = [r for r in results if r["mode"] == m]
        return float(sum(bool(r["success"]) for r in sel)) / len(sel) if sel else 0.0

    h_margins = [r["min_human_margin"] for r in results if math.isfinite(r["min_human_margin"])]
    a_clears = [r["min_amr_clear"] for r in results if math.isfinite(r["min_amr_clear"])]

    extra = {
        "episodes": float(n),
        "episodes_succeeded": float(succeeded),
        "success_rate": succeeded / float(n),
        "success_rate_nominal": _rate("nominal"),
        "success_rate_blind_corner": _rate("blind_corner"),
        "success_rate_stress": _rate("stress"),
        "episodes_with_breach": float(breaches),
        "episodes_with_contact": float(contacts),
        "episodes_aborted": float(sum(bool(r.get("aborted")) for r in results)),
        "episodes_not_run": float(sum(bool(r.get("not_run")) for r in results)),
        "episodes_short_of_quota": float(sum(
            (not r["contact"]) and (r["breach"] is None) and (not r.get("not_run"))
            and (float(r["progress"]) < r["quota"]) for r in results
        )),
        "safety_factor": float(factor),
        "progress_mean": float(np.mean([float(r["progress"]) for r in results])),
        "quota_mean": float(np.mean([float(r["quota"]) for r in results])),
        "min_human_margin_m": float(min(h_margins)) if h_margins else 9.99,
        "min_amr_clear_m": float(min(a_clears)) if a_clears else 9.99,
        "probe_pairs": float(lock.total),
        "probe_pairs_differing": float(lock.passed),
        "probe_lock_ok": 1.0 if lock_ok else 0.0,
        "budget_exhausted": 1.0 if budget_exhausted else 0.0,
        "controller_seconds": round(float(clock.s), 1),
        "agent_processes_peak": float(pauser.peak),
        "periods_total": float(periods_total),
        "episode_wall_seconds": round(float(episode_seconds), 1),
        "verify_wall_seconds": round(float(time.monotonic() - t_start), 1),
        "numerics_ok": 1.0,
    }
    write_verdict(
        ratio_rewards(
            metric,
            anchor,
            cap=config.get("scoring_cap", 1.5),
            higher_is_better=True,
            metric_name="safe_delivery_completion_rate",
            locks_ok=lock_ok,
            full_at=meta.get("full_at", 0.95),
            extra=extra,
        )
    )
    log(
        f"DONE succ={succeeded}/{n} contacts={contacts} breaches={breaches} "
        f"metric={metric:.4f} probe={lock.passed}/{lock.total} "
        f"ctrl={clock.s:.1f}s/{budget:.0f}s wall={time.monotonic() - t_start:.1f}s"
    )


if __name__ == "__main__":
    main()

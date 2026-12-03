#!/opt/venv/bin/python3
"""Open-loop wire-protocol and timing check for multi_amr_shared_aisle_supervision.

Usage:
    /opt/venv/bin/python3 /home/user/tools/replay.py /home/user/submission /home/user/logs/session_00.npz

Feeds a recorded session to a submission's run.sh over the stdio JSON protocol
(with PATH, HOME, LANG, and TMPDIR set), enforces the 20.0 s READY deadline and
5.0 s per-request deadlines on reset, act, and close, checks repeated-t replies on
sampled steps, and prints timing and open-loop scale statistics.
"""

from __future__ import annotations

import base64
import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

READY_TIMEOUT_S = 20.0
STEP_TIMEOUT_S = 5.0
MAX_PRE_READY_LINES = 200
MAX_BLANK_LINES = 1000
MAX_STDOUT_LINE = 65536


def _build_obs(
    t_arr: np.ndarray,
    odom_arr: np.ndarray,
    tel_arr: np.ndarray,
    depth_arr: np.ndarray,
    ir_arr: np.ndarray,
    idx: int,
    floor_dict: dict,
) -> dict:
    t = int(t_arr[idx])
    odom = odom_arr[idx]
    tel = tel_arr[idx]
    depth = depth_arr[idx]
    ir = ir_arr[idx]
    robots = []
    for i in range(4):
        robots.append({
            "id": i,
            "odom": [round(float(odom[i, 0]), 4), round(float(odom[i, 1]), 4), round(float(odom[i, 2]), 4)],
            "v_meas": round(float(tel[i, 0]), 4),
            "w_meas": round(float(tel[i, 1]), 4),
            "imu_ax": round(float(tel[i, 2]), 4),
            "imu_ay": round(float(tel[i, 3]), 4),
            "v_cmd": round(float(tel[i, 4]), 4),
            "w_cmd": round(float(tel[i, 5]), 4),
            "depth_b64": base64.b64encode(np.ascontiguousarray(depth[i], dtype="<u2").tobytes()).decode("ascii"),
            "ir_b64": base64.b64encode(np.ascontiguousarray(ir[i], dtype=np.uint8).tobytes()).decode("ascii"),
        })
    obs = {"t": t, "robots": robots}
    if t == 0:
        obs["floor"] = floor_dict
    return obs


def _parse_scales(reply: dict) -> list[float]:
    if not isinstance(reply, dict) or "action" not in reply:
        raise ValueError(f"missing 'action' key: {reply!r}")
    act = reply["action"]
    if not isinstance(act, dict) or "s" not in act:
        raise ValueError(f"missing 'action.s': {reply!r}")
    s = act["s"]
    if not isinstance(s, list) or len(s) != 4:
        raise ValueError(f"expected 4-element list for action.s, got {s!r}")
    out = []
    for v in s:
        fv = float(v)
        if not math.isfinite(fv) or fv < -1e-6 or fv > 1.0 + 1e-6:
            raise ValueError(f"scale out of [0, 1] or non-finite: {v!r}")
        out.append(max(0.0, min(1.0, fv)))
    return out


def _pump_stdout(stdout_pipe, lines: queue.Queue) -> None:
    try:
        while True:
            raw = stdout_pipe.readline(MAX_STDOUT_LINE + 1)
            if not raw:
                break
            if len(raw) > MAX_STDOUT_LINE and not raw.endswith(b"\n"):
                lines.put("__OVERSIZED_LINE__")
                break
            lines.put(raw.decode("utf-8", "replace"))
    finally:
        lines.put(None)


def _readline_deadline(lines: queue.Queue, deadline: float, budget: float, what: str) -> str:
    remaining = deadline - time.monotonic()
    try:
        line = lines.get(timeout=max(0.0, remaining))
    except queue.Empty:
        raise TimeoutError(f"exceeded {budget:g}s {what} deadline")
    if line is None:
        raise RuntimeError(f"EOF waiting for {what}")
    if line == "__OVERSIZED_LINE__":
        raise ValueError(f"stdout line exceeded {MAX_STDOUT_LINE} bytes during {what}")
    return line


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: replay.py <submission_dir> <session.npz>", file=sys.stderr)
        return 2
    sub_dir = os.path.abspath(sys.argv[1])
    sess_path = os.path.abspath(sys.argv[2])
    run_sh = os.path.join(sub_dir, "run.sh")
    if not os.path.isfile(run_sh):
        print(f"ERROR: missing {run_sh}", file=sys.stderr)
        return 1

    with np.load(sess_path, allow_pickle=False) as data:
        floor_dict = json.loads(str(data["floor_json"]))
        t_arr = np.array(data["t"], dtype=np.int32)
        odom_arr = np.array(data["odom"], dtype=np.float32)
        tel_arr = np.array(data["telemetry"], dtype=np.float32)
        depth_arr = np.array(data["depth_mm"], dtype=np.uint16)
        ir_arr = np.array(data["ir"], dtype=np.uint8)
        rec_scales = np.array(data["scales"], dtype=np.float64)
    n_steps = int(len(t_arr))

    with tempfile.TemporaryDirectory(prefix="amr_replay_") as tmpdir:
        env = {
            "PATH": "/opt/venv/bin:/usr/local/bin:/usr/bin:/bin",
            "HOME": os.environ.get("HOME", "/home/user"),
            "LANG": "C.UTF-8",
            "TMPDIR": tmpdir,
        }
        t_launch = time.monotonic()
        proc = subprocess.Popen(
            ["bash", "run.sh"],
            cwd=sub_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        lines: queue.Queue = queue.Queue()
        threading.Thread(target=_pump_stdout, args=(proc.stdout, lines), daemon=True).start()
        try:
            ready = False
            ready_deadline = t_launch + READY_TIMEOUT_S
            for _ in range(MAX_PRE_READY_LINES):
                line = _readline_deadline(lines, ready_deadline, READY_TIMEOUT_S, "READY")
                if line.strip() == "READY":
                    ready = True
                    break
            if not ready:
                print(f"ERROR: READY not seen within {MAX_PRE_READY_LINES} lines", file=sys.stderr)
                return 1
            ready_ms = (time.monotonic() - t_launch) * 1000.0

            def send_recv(msg: dict, what: str) -> dict:
                deadline = time.monotonic() + STEP_TIMEOUT_S
                payload = (json.dumps(msg) + "\n").encode("utf-8")
                proc.stdin.write(payload)
                proc.stdin.flush()
                for _ in range(MAX_BLANK_LINES):
                    ln = _readline_deadline(lines, deadline, STEP_TIMEOUT_S, what).strip()
                    if ln:
                        reply = json.loads(ln)
                        if not isinstance(reply, dict):
                            raise ValueError(f"reply for {what} is not a JSON object: {reply!r}")
                        return reply
                raise ValueError(f"too many blank lines waiting for {what}")

            rst = send_recv({"type": "reset"}, "reset")
            if not rst.get("ok"):
                print(f"ERROR: reset did not return ok=true: {rst!r}", file=sys.stderr)
                return 1

            preds = np.zeros((n_steps, 4), dtype=np.float64)
            lat_ms = []
            repeat_diffs = []
            for k in range(n_steps):
                obs = _build_obs(t_arr, odom_arr, tel_arr, depth_arr, ir_arr, k, floor_dict)
                t0 = time.monotonic()
                rep = send_recv({"type": "act", "t": obs["t"], "obs": obs}, f"act(t={obs['t']})")
                lat_ms.append((time.monotonic() - t0) * 1000.0)
                s_val = _parse_scales(rep)
                preds[k] = s_val

                if k in (25, 100, 200, 300, 400):
                    rep2 = send_recv({"type": "act", "t": obs["t"], "obs": obs}, f"repeat_act(t={obs['t']})")
                    s2 = _parse_scales(rep2)
                    repeat_diffs.append(max(abs(a - b) for a, b in zip(s_val, s2)))

            cls = send_recv({"type": "close"}, "close")
            if not cls.get("ok"):
                print(f"ERROR: close did not return ok=true: {cls!r}", file=sys.stderr)
                return 1
            proc.wait(timeout=STEP_TIMEOUT_S)
        except Exception as exc:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            print(f"ERROR: {exc}", file=sys.stderr)
            if err.strip():
                print(f"stderr:\n{err}", file=sys.stderr)
            return 1
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    abs_diff = np.abs(preds - rec_scales)
    print(f"Open-loop protocol check OK ({n_steps} periods)")
    print(f"  READY latency      : {ready_ms:.1f} ms")
    print(f"  Per-step latency   : mean {np.mean(lat_ms):.2f} ms, p95 {np.percentile(lat_ms, 95):.2f} ms, max {np.max(lat_ms):.2f} ms")
    print(f"  Repeated-t max diff: {max(repeat_diffs) if repeat_diffs else 0.0:.6f}")
    print(f"  Submitted mean s   : {np.mean(preds):.4f} (recorded mean s: {np.mean(rec_scales):.4f})")
    print(f"  Open-loop MAE vs recorded scales: {np.mean(abs_diff):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

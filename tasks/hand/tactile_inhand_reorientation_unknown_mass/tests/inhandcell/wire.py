"""JSON-safe observation/action codec for the cell wire."""

import base64
import math

import numpy as np


def _round(value):
    if isinstance(value, float):
        if not math.isfinite(value):
            return value
        return float(f"{value:.6g}")
    return value


def obs_to_json(obs):
    out = {}
    for k, v in obs.items():
        if k == "camera":
            out[k] = camera_to_json(v)
        elif k == "tactile":
            out[k] = {"pressure": np.asarray(v["pressure"]).round(6).tolist(),
                      "shear": np.asarray(v["shear"]).round(6).tolist()}
        elif isinstance(v, (list, tuple)):
            out[k] = [_round(float(x)) for x in v]
        elif isinstance(v, float):
            out[k] = _round(v)
        else:
            out[k] = v.item() if isinstance(v, np.generic) else v
    return out


def camera_to_json(frame):
    if frame is None:
        return None
    a = np.asarray(frame, dtype=np.uint8)
    return {"dtype": "uint8", "shape": list(a.shape),
            "b64": base64.b64encode(a.tobytes()).decode()}


def parse_action(raw):
    from .cell import ActionError
    if not isinstance(raw, dict) or "q" not in raw:
        raise ActionError("action must be a dict with a 'q' list")
    q = np.asarray(raw["q"], dtype=float)
    if q.shape != (16,) or not np.all(np.isfinite(q)):
        raise ActionError("q must be 16 finite numbers")
    return {"q": q, "hold": bool(raw.get("hold", False))}

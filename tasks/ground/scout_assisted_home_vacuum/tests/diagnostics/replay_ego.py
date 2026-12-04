"""Replay only low-level actions in a freshly initialized public apartment."""

import argparse
import base64
import io
import json
import math
from pathlib import Path
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ego_sim import Simulation


def replay(path, gif=None, stills=None):
    sim = Simulation(617)
    frames = []
    examples = {}

    def keep(key, label, t, payload):
        if stills and key not in examples:
            raw = base64.b64decode(payload)
            (stills / (key + ".jpg")).write_bytes(raw)
            with Image.open(io.BytesIO(raw)) as f:
                examples[key] = (label, t, f.convert("RGB"))

    if stills:
        stills.mkdir(parents=True, exist_ok=True)
    try:
        for line in path.read_text().splitlines():
            action = json.loads(line)
            t = sim.t
            before = sim.result() if stills else None
            obs = sim.observation() if stills or (gif and t % 3 == 0) else None
            if stills and action.get("photo"):
                slot = action["photo"]
                keep(slot + "-slip", slot.capitalize() + " slip | scout", t, obs["air"])
            if stills and not before["staged"] and "carton" not in examples:
                p, yaw = sim.pose()
                d = sim.data.xpos[sim.bi, :2] - p[:2]
                bearing = math.atan2(d[0], d[1]) - yaw
                if 0.88 < math.hypot(*d) < 1.72 and math.cos(bearing) > 0.97:
                    keep("carton", "Supply carton | vacuum", t, obs["ground"])
            if gif and sim.t % 3 == 0:
                panel = Image.new("RGB", (660, 261), "#21282a")
                draw = ImageDraw.Draw(panel)
                for x, key, label in ((7, "ground", "Vacuum"), (333, "air", "Scout")):
                    draw.text((x + 4, 8), f"{label}  |  tick {sim.t}", fill="#eeeae1")
                    if obs[key]:
                        with Image.open(io.BytesIO(base64.b64decode(obs[key]))) as im:
                            panel.paste(
                                im.resize((320, 224), Image.Resampling.LANCZOS), (x, 30)
                            )
                    else:
                        draw.text((x + 90, 124), "Scout camera off", fill="#c7c4bb")
                frames.append(panel)
            sim.advance(action)
            if stills:
                after = sim.result()
                if max(before["clean_fraction"], 0.21) < after["clean_fraction"]:
                    keep("wall-spills", "Wall service | vacuum", t, obs["ground"])
                if after["parked"] and not before["parked"]:
                    keep("parking", "Carton delivery | vacuum", t, obs["ground"])
        verdict = sim.result()
        if gif and verdict["success"]:
            frames[0].save(
                gif,
                save_all=True,
                append_images=frames[1:],
                duration=150,
                loop=0,
                optimize=True,
                disposal=2,
            )
        if stills and verdict["success"]:
            panel = Image.new("RGB", (664, 530), "#202628")
            draw = ImageDraw.Draw(panel)
            for i, key in enumerate(
                ("study-slip", "reading-slip", "wall-spills", "carton")
            ):
                label, t, im = examples[key]
                x, y = 8 + (i % 2) * 328, 8 + (i // 2) * 260
                panel.paste(im.resize((320, 224), Image.Resampling.LANCZOS), (x, y))
                draw.text((x + 3, y + 231), f"{label} | tick {t}", fill="#efefea")
            panel.save(stills / "dispatch.jpg", quality=92)
        return verdict
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--gif", type=Path, help="Optional accelerated replay of actual wire JPEGs"
    )
    p.add_argument(
        "--stills",
        type=Path,
        help="save actual camera JPEGs at four measured milestones",
    )
    p.add_argument(
        "--tape",
        type=Path,
        default=Path(__file__).with_name("onboard") / "success-617.jsonl",
    )
    args = p.parse_args()
    result = replay(args.tape, args.gif, args.stills)
    print(json.dumps(result))
    if not result["success"]:
        raise SystemExit(1)

"""Build the hidden-cell MjModel: LEAP hand + episode object + sites."""

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from . import catalog

# Palm site: where objects rest, z = palm outward normal (world up),
# x toward the fingertips. Coordinates are palm-body local (measured on the
# Menagerie model at eea4c74).
# Palm site origin = the centre of the cup the parts rest in at q_home
# (world (-0.014, 0.045, 0.150); the palm body frame maps (x,y,z) ->
# (x, -y, 0.1 - z) in world coordinates).
PALM_SITE_POS = (-0.014, -0.045, -0.05)
PALM_SITE_XYAXES = "1 0 0  0 -1 0"

# Pad sites on the fingertip bodies, on the pad's palmar surface:
# z = pad outward normal, x along the finger toward the tip.
PAD_SITES = {
    "if_tip": ("if_ds", (0.0, -0.044, 0.024), "0 -1 0  1 0 0"),
    "mf_tip": ("mf_ds", (0.0, -0.044, 0.024), "0 -1 0  1 0 0"),
    "rf_tip": ("rf_ds", (0.0, -0.044, 0.024), "0 -1 0  1 0 0"),
    "th_tip": ("th_ds", (0.0, -0.055, -0.024), "0 -1 0  -1 0 0"),
}

# Wrist camera: mounted on the palm body at the heel, looking along the palm;
# the fingers block part of the view by design.
CAMERA = {"pos": "-0.116 -0.040 -0.036", "xyaxes": "0 1 0  0.23 0 -1", "fovy": "57"}


def _fmt(values):
    return " ".join(str(v) for v in values)


def _add_object(root, episode, config):
    body = ET.SubElement(root.find("worldbody"), "body", name="object",
                         pos=_fmt((*episode.start_xy, 0.16)))
    ET.SubElement(body, "freejoint", name="object_pose")
    scale = episode.scale
    com = [scale * c for c in episode.com]
    inertia = [scale * scale * v for v in episode.fullinertia]
    ET.SubElement(body, "inertial", pos=_fmt(com), mass=str(episode.mass_kg),
                  fullinertia=_fmt(inertia))
    friction = _fmt(episode.friction)
    obj = config["object"]
    for i, geom in enumerate(catalog.geoms(episode.shape)):
        attrs = {"name": f"object_{i}", "priority": str(obj["priority"]),
                 "friction": friction, "solref": _fmt(obj["solref"]),
                 "solimp": _fmt(obj["solimp"]),
                 "condim": str(obj["condim"]), "rgba": catalog.RGBA}
        pos = [scale * p for p in geom.get("pos", [0, 0, 0])]
        if any(pos):
            attrs["pos"] = _fmt(pos)
        if "quat" in geom:
            attrs["quat"] = _fmt(geom["quat"])
        t = geom["type"]
        if t == "box":
            attrs.update(type="box", size=_fmt(scale * s for s in geom["size"]))
        elif t == "cylinder":
            attrs.update(type="cylinder", size=_fmt(scale * s for s in geom["size"]))
        elif t == "capsule":
            attrs.update(type="capsule", size=str(scale * geom["radius"]),
                         fromto=_fmt(scale * v for v in geom["fromto"]))
        elif t == "prism":
            verts = [scale * c for z in (-geom["half_z"], geom["half_z"])
                     for x, y in geom["corners"] for c in (x, y, z)]
            ET.SubElement(root.find("asset"), "mesh", name="episode_prism",
                          vertex=_fmt(verts))
            attrs.update(type="mesh", mesh="episode_prism")
        ET.SubElement(body, "geom", **attrs)


def build_model(leap_dir, episode, nuisance, config, extra_xml=None):
    source = Path(leap_dir) / "right_hand.xml"
    root = ET.parse(source).getroot()
    root.find("compiler").set("meshdir", str(source.parent / "assets"))
    root.find("option").set("timestep", str(config["physics_step"]))

    palm = root.find("./worldbody/body[@name='palm']")
    ET.SubElement(palm, "site", name="palm", pos=_fmt(PALM_SITE_POS),
                  xyaxes=PALM_SITE_XYAXES, size="0.002")
    ET.SubElement(palm, "camera", name="wrist", pos=CAMERA["pos"],
                  xyaxes=CAMERA["xyaxes"], fovy=CAMERA["fovy"])
    for tip, (body_name, pos, xyaxes) in PAD_SITES.items():
        body = root.find(f".//body[@name='{body_name}']")
        ET.SubElement(body, "site", name=f"pad_{tip}", pos=_fmt(pos),
                      xyaxes=xyaxes, size="0.002")
    ET.SubElement(root.find("worldbody"), "geom", name="catch_floor", type="plane",
                  size="0.25 0.25 0.01", rgba="0.24 0.25 0.29 1")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global",
                  offwidth=str(config["camera"]["width"]),
                  offheight=str(config["camera"]["height"]))
    ET.SubElement(visual, "quality", shadowsize="256", offsamples="0")
    _add_object(root, episode, config)

    if extra_xml is not None:
        extra_xml(root)
    fr = config["servo_forcerange"]
    for i, act in enumerate(root.find("actuator").findall("position")):
        g = nuisance.gain_scale[i]
        act.set("kp", str(3.0 * g))
        act.set("kv", str(0.01 * g))
        act.set("forcerange", _fmt(fr))

    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def leap_dir():
    return os.environ.get("INHAND_LEAP_DIR", "menagerie/leap_hand")

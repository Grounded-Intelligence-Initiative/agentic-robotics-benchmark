"""Procedural textures of the mine cell (cell internals): tileable physically based sets (albedo in sRGB, a tangent-space
normal map and an ORM map: ambient occlusion, roughness, metallic) for the roadways' surfaces and the equipment's paint,
and single-use panel textures with real text (the mine's boards in Chinese, the switchgear's nameplates and display
states, the mileage boards, the gas check record boards). Everything is drawn with numpy and Pillow from fixed seeds:
the same pixels on every machine. Images are uint8 (rows top-down); `normal_from_height` and `pack` build the normal
and ORM maps.
"""

from __future__ import annotations

import functools
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = "/usr/share/fonts/truetype/dejavu"
CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
CJK_FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
CJK_INDEX_SC = 2                  # the Simplified Chinese face of the Noto Sans CJK collection


@functools.lru_cache(maxsize=None)
def font(size, bold=False, mono=False):
    name = "DejaVuSansMono" if mono else "DejaVuSans"
    if bold:
        name += "-Bold"
    try:
        return ImageFont.truetype(f"{FONT_DIR}/{name}.ttf", int(size))
    except OSError:
        return ImageFont.load_default()


@functools.lru_cache(maxsize=None)
def cjk(size, bold=False):
    """Noto Sans CJK SC (the boards' and displays' Chinese text); DejaVu when the collection is missing."""
    try:
        return ImageFont.truetype(CJK_FONT_BOLD if bold else CJK_FONT, int(size), index=CJK_INDEX_SC)
    except OSError:
        return font(size, bold)


# ------------------------------------------------------------------------------------------------ helpers
def _u8(img):
    return np.clip(np.round(np.asarray(img, np.float64) * 255.0), 0, 255).astype(np.uint8)


def value_noise(h, w, cells, seed, octaves=4, persistence=0.5):
    """Tileable value noise in [0, 1] (bilinear, wrapped)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w))
    amp, tot = 1.0, 0.0
    cy, cx = cells
    for _ in range(octaves):
        g = rng.random((cy, cx))
        y = np.linspace(0, cy, h, endpoint=False)
        x = np.linspace(0, cx, w, endpoint=False)
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = (y - y0)[:, None], (x - x0)[None, :]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
        y1, x1 = (y0 + 1) % cy, (x0 + 1) % cx
        a = g[y0][:, x0] * (1 - fx) + g[y0][:, x1] * fx
        b = g[y1][:, x0] * (1 - fx) + g[y1][:, x1] * fx
        out += amp * (a * (1 - fy) + b * fy)
        tot += amp
        amp *= persistence
        cy, cx = cy * 2, cx * 2
    return out / tot


def normal_from_height(h, strength):
    """Tangent-space normal map (uint8) of a height field (rows top-down; tangent x = right, y = up), wrapped."""
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5
    dy = (np.roll(h, 1, axis=0) - np.roll(h, -1, axis=0)) * 0.5
    n = np.stack([-dx * strength, -dy * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return _u8(n * 0.5 + 0.5)


def pack(ao, rough, metal):
    """ORM map: R ambient occlusion, G roughness, B metallic (floats or arrays in [0, 1])."""
    shape = None
    for a in (ao, rough, metal):
        if np.ndim(a) == 2:
            shape = np.shape(a)
    shape = shape or (4, 4)
    out = np.zeros(shape + (3,))
    out[..., 0] = ao
    out[..., 1] = rough
    out[..., 2] = metal
    return _u8(out)


def flat_normal(h=4, w=4):
    n = np.zeros((h, w, 3))
    n[..., 2] = 1.0
    return _u8(n * 0.5 + 0.5)


def _col(rgb, shape):
    return np.broadcast_to(np.asarray(rgb, float), tuple(shape) + (3,)).copy()


def _lin_from_srgb(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb_from_lin(x):
    x = np.clip(np.asarray(x, np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def _diamond_mesh(n, per_tile, wire_px):
    """A tileable diamond (chain-link style) wire mesh mask in [0, 1] and its height: `per_tile` diamonds across."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    p = n / per_tile
    u = (xx + yy) / p
    v = (xx - yy) / p
    du = np.abs(u - np.round(u)) * p / math.sqrt(2)
    dv = np.abs(v - np.round(v)) * p / math.sqrt(2)
    d = np.minimum(du, dv)
    wire = np.clip(1.0 - d / wire_px, 0.0, 1.0)
    return wire


# ------------------------------------------------------------------------------------------------ tileable sets
# set name: (pixels, metres covered by one repeat)
SETS = {
    "coal_rib": (1024, 1.0), "coal_roof": (1024, 1.0), "coal_face": (1024, 1.5), "floor_coal": (1024, 2.0),
    "shotcrete": (1024, 1.6), "whitewash": (512, 1.6), "paint_grey": (512, 0.6), "paint_yellow": (512, 0.6),
    "paint_blue": (512, 0.6), "paint_orange": (512, 0.6), "galv": (512, 0.5), "rubber": (256, 0.3),
    "duct_yellow": (512, 0.8), "timber": (512, 0.6), "block_wall": (1024, 1.2), "rust_steel": (512, 0.6),
}


def _paint(n, rgb, seed, rough=0.5, grime=0.25, scratch=0.15):
    mott = value_noise(n, n, (8, 8), seed, octaves=4)
    fine = value_noise(n, n, (128, 128), seed + 1, octaves=2)
    dirt = np.clip((value_noise(n, n, (6, 6), seed + 2, octaves=3) - 0.45) * 2.2, 0.0, 1.0) * grime
    alb = _col(rgb, (n, n)) * (0.95 + 0.08 * (fine[..., None] - 0.5)) * (0.94 + 0.1 * (mott[..., None] - 0.5))
    dirt_rgb = np.asarray(_lin_from_srgb((0.06, 0.055, 0.05)))
    alb = alb * (1 - dirt[..., None]) + dirt_rgb * dirt[..., None]
    rng = np.random.default_rng(seed + 3)
    h = 0.3 * fine
    if scratch > 0:
        img = Image.new("L", (n, n), 0)
        dr = ImageDraw.Draw(img)
        for _ in range(int(60 * scratch)):
            x, y = rng.uniform(0, n, 2)
            a = rng.uniform(0, math.pi)
            L = rng.uniform(8, 60)
            dr.line([x, y, x + L * math.cos(a), y + L * math.sin(a)], fill=int(rng.uniform(80, 200)), width=1)
        s = np.asarray(img, float) / 255.0
        alb = alb * (1 - s[..., None] * 0.5) + np.asarray(_lin_from_srgb((0.45, 0.45, 0.45))) * s[..., None] * 0.5
        h = h - 0.4 * s
    return {"albedo": _u8(_srgb_from_lin(alb)), "normal": normal_from_height(h, 0.8),
            "orm": pack(1.0 - 0.3 * dirt, np.clip(rough + 0.25 * dirt, 0, 1), 0.0)}


def _coal(n, seed, mesh_per_tile, cleats=True, picks=True):
    """Coal: bedding bands (vitrain bright bands, dull durain), vertical cleats, roadheader pick marks, a film of dust,
    and a galvanised diamond mesh pressed on it."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    band_noise = value_noise(n, 1, (64, 1), seed, octaves=3)[:, 0]
    bands = np.sin((yy / n) * 2 * math.pi * 7 + 3.0 * band_noise[:, None]) * 0.5 + 0.5
    bright = (bands > 0.78).astype(float)
    mott = value_noise(n, n, (16, 16), seed + 1, octaves=4)
    fine = value_noise(n, n, (256, 256), seed + 2, octaves=2)
    h = 0.35 * mott + 0.25 * fine
    alb = _col((0.032, 0.031, 0.030), (n, n)) * (0.85 + 0.35 * mott[..., None]) * (0.92 + 0.16 * fine[..., None])
    rough = 0.62 - 0.28 * bright + 0.1 * (fine - 0.5)
    if cleats:
        rng = np.random.default_rng(seed + 3)
        img = Image.new("L", (n, n), 0)
        dr = ImageDraw.Draw(img)
        for _ in range(34):
            x = rng.uniform(0, n)
            y0 = rng.uniform(0, n)
            L = rng.uniform(n * 0.05, n * 0.35)
            dr.line([x, y0, x + rng.uniform(-6, 6), y0 + L], fill=255, width=int(rng.integers(1, 3)))
        c = np.asarray(img, float) / 255.0
        h = h - 0.8 * c
        alb = alb * (1 - 0.5 * c[..., None])
    if picks:
        # the cutter head's pick grooves: shallow arcs (the head sweeps across the face)
        k = 9
        r = (np.hypot(xx - n * 0.5, yy + n * 1.6) / (n / k)) % 1.0
        groove = np.clip(1.0 - np.abs(r - 0.5) * 7.0, 0.0, 1.0) * (value_noise(n, n, (6, 6), seed + 4, octaves=2) > 0.45)
        h = h - 0.5 * groove
        rough = rough - 0.1 * groove
    dust = np.clip((value_noise(n, n, (10, 10), seed + 5, octaves=3) - 0.55) * 2.0, 0.0, 1.0) * 0.35
    alb = alb * (1 - dust[..., None]) + np.asarray(_lin_from_srgb((0.11, 0.105, 0.10))) * dust[..., None]
    rough = rough + 0.25 * dust
    metal = np.zeros((n, n))
    ao = 0.8 + 0.2 * mott
    if mesh_per_tile:
        w = _diamond_mesh(n, mesh_per_tile, 1.7)
        rust = value_noise(n, n, (12, 12), seed + 6, octaves=3)
        wire_rgb = _col((0.30, 0.30, 0.29), (n, n)) * (0.8 + 0.4 * rust[..., None])
        alb = alb * (1 - w[..., None]) + wire_rgb * w[..., None]
        h = h + 1.2 * w
        rough = rough * (1 - w) + 0.5 * w
        metal = 0.55 * w
        ao = ao * (1 - 0.25 * (1 - w) * (1 - np.clip(w * 3, 0, 1)))
    return {"albedo": _u8(_srgb_from_lin(alb)), "normal": normal_from_height(h, 1.1),
            "orm": pack(ao, np.clip(rough, 0.05, 1.0), metal)}


def make_set(name):
    n = SETS[name][0]
    if name == "coal_rib":
        return _coal(n, 101, 10)
    if name == "coal_roof":
        return _coal(n, 111, 10, cleats=False)
    if name == "coal_face":
        return _coal(n, 121, 0)
    if name == "floor_coal":
        mott = value_noise(n, n, (8, 8), 131, octaves=4)
        fine = value_noise(n, n, (256, 256), 132, octaves=2)
        lumps = np.clip((value_noise(n, n, (64, 64), 133, octaves=2) - 0.62) * 5.0, 0.0, 1.0)
        wet = np.clip((value_noise(n, n, (4, 4), 134, octaves=4) - 0.56) * 6.0, 0.0, 1.0)
        mud = np.clip((value_noise(n, n, (6, 6), 135, octaves=3) - 0.5) * 3.0, 0.0, 1.0)
        alb = _col((0.030, 0.028, 0.026), (n, n)) * (0.9 + 0.3 * mott[..., None]) * (0.9 + 0.2 * fine[..., None])
        alb = alb * (1 - 0.5 * mud[..., None]) + np.asarray(_lin_from_srgb((0.10, 0.09, 0.075))) * 0.5 * mud[..., None]
        alb = alb * (1 - 0.35 * wet[..., None])
        h = 0.5 * mott + 0.3 * fine + 1.5 * lumps - 0.6 * wet
        rough = 0.85 - 0.75 * wet + 0.05 * (fine - 0.5)
        return {"albedo": _u8(_srgb_from_lin(alb)), "normal": normal_from_height(h, 1.3),
                "orm": pack(0.85 + 0.15 * mott, np.clip(rough, 0.06, 1.0), 0.0)}
    if name in ("shotcrete", "whitewash"):
        lump = value_noise(n, n, (24, 24), 141, octaves=4)
        fine = value_noise(n, n, (256, 256), 142, octaves=2)
        stain = np.clip((value_noise(n, n, (5, 5), 143, octaves=3) - 0.5) * 2.0, 0.0, 1.0)
        base = (0.30, 0.30, 0.29) if name == "shotcrete" else (0.62, 0.62, 0.60)
        alb = _col(base, (n, n)) * (0.85 + 0.25 * lump[..., None]) * (0.94 + 0.12 * fine[..., None])
        alb = alb * (1 - 0.45 * stain[..., None]) + np.asarray(_lin_from_srgb((0.06, 0.055, 0.05))) * 0.45 * stain[..., None]
        return {"albedo": _u8(_srgb_from_lin(alb)), "normal": normal_from_height(1.6 * lump + 0.4 * fine, 1.4),
                "orm": pack(0.8 + 0.2 * lump, 0.92, 0.0)}
    if name == "paint_grey":
        return _paint(n, (0.30, 0.32, 0.33), 151, 0.5)
    if name == "paint_yellow":
        return _paint(n, (0.62, 0.40, 0.02), 152, 0.45, grime=0.35)
    if name == "paint_blue":
        return _paint(n, (0.06, 0.16, 0.36), 153, 0.45)
    if name == "paint_orange":
        return _paint(n, (0.70, 0.20, 0.02), 154, 0.45, grime=0.35)
    if name == "galv":
        mott = value_noise(n, n, (12, 12), 161, octaves=4)
        spangle = value_noise(n, n, (96, 96), 162, octaves=1)
        alb = _col((0.42, 0.42, 0.41), (n, n)) * (0.85 + 0.25 * mott[..., None]) * (0.9 + 0.2 * spangle[..., None])
        return {"albedo": _u8(_srgb_from_lin(alb)), "normal": normal_from_height(0.3 * spangle, 0.5),
                "orm": pack(1.0, 0.42 + 0.15 * mott, 0.85)}
    if name == "rust_steel":
        mott = value_noise(n, n, (10, 10), 165, octaves=4)
        rust = np.clip((value_noise(n, n, (16, 16), 166, octaves=4) - 0.35) * 1.8, 0.0, 1.0)
        alb = _col((0.20, 0.20, 0.20), (n, n)) * (1 - rust[..., None]) + _col((0.20, 0.08, 0.03), (n, n)) * rust[..., None]
        alb = alb * (0.8 + 0.3 * mott[..., None])
        return {"albedo": _u8(_srgb_from_lin(alb)), "normal": normal_from_height(0.6 * rust + 0.3 * mott, 0.9),
                "orm": pack(1.0, 0.55 + 0.35 * rust, 0.7 * (1 - rust))}
    if name == "rubber":
        fine = value_noise(n, n, (64, 64), 171, octaves=2)
        alb = _col((0.016, 0.016, 0.017), (n, n)) * (0.9 + 0.2 * fine[..., None])
        return {"albedo": _u8(_srgb_from_lin(alb)), "normal": normal_from_height(0.3 * fine, 0.6),
                "orm": pack(1.0, 0.82, 0.0)}
    if name == "duct_yellow":
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
        weave = (np.sin(xx / n * 2 * math.pi * 64) * np.sin(yy / n * 2 * math.pi * 64)) * 0.5 + 0.5
        fold = value_noise(n, n, (4, 8), 181, octaves=3)
        dirt = np.clip((value_noise(n, n, (6, 6), 182, octaves=3) - 0.5) * 2.0, 0.0, 1.0) * 0.5
        alb = _col((0.72, 0.42, 0.015), (n, n)) * (0.85 + 0.25 * fold[..., None]) * (0.96 + 0.06 * weave[..., None])
        alb = alb * (1 - dirt[..., None]) + np.asarray(_lin_from_srgb((0.08, 0.07, 0.05))) * dirt[..., None]
        return {"albedo": _u8(_srgb_from_lin(alb)), "normal": normal_from_height(0.4 * weave + 1.2 * fold, 0.7),
                "orm": pack(0.9 + 0.1 * fold, 0.55 + 0.2 * dirt, 0.0)}
    if name == "timber":
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
        warp = value_noise(n, n, (4, 32), 191, octaves=3)
        grain = np.sin(yy / n * 2 * math.pi * 40 + 6.0 * warp) * 0.5 + 0.5
        dirt = np.clip((value_noise(n, n, (6, 6), 192, octaves=3) - 0.4) * 1.5, 0.0, 1.0)
        alb = _col((0.30, 0.20, 0.10), (n, n)) * (0.75 + 0.35 * grain[..., None])
        alb = alb * (1 - 0.6 * dirt[..., None]) + np.asarray(_lin_from_srgb((0.05, 0.045, 0.04))) * 0.6 * dirt[..., None]
        return {"albedo": _u8(_srgb_from_lin(alb)), "normal": normal_from_height(0.8 * grain, 0.8),
                "orm": pack(1.0, 0.8, 0.0)}
    if name == "block_wall":
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
        bh, bw = n / 6.0, n / 3.0
        row = np.floor(yy / bh)
        off = (row % 2) * bw / 2
        mx = ((xx + off) % bw)
        my = yy % bh
        mortar = ((mx < 5) | (my < 5)).astype(float)
        lump = value_noise(n, n, (32, 32), 201, octaves=3)
        stain = np.clip((value_noise(n, n, (5, 5), 202, octaves=3) - 0.5) * 2.0, 0.0, 1.0)
        alb = _col((0.40, 0.40, 0.38), (n, n)) * (0.85 + 0.25 * lump[..., None])
        alb = alb * (1 - 0.45 * mortar[..., None])
        alb = alb * (1 - 0.5 * stain[..., None]) + np.asarray(_lin_from_srgb((0.07, 0.065, 0.06))) * 0.5 * stain[..., None]
        return {"albedo": _u8(_srgb_from_lin(alb)), "normal": normal_from_height(lump - 1.5 * mortar, 1.2),
                "orm": pack(1.0 - 0.3 * mortar, 0.9, 0.0)}
    raise KeyError(name)


_SET_CACHE = {}


def texture_set(name):
    if name not in _SET_CACHE:
        _SET_CACHE[name] = make_set(name)
    return _SET_CACHE[name]


# ------------------------------------------------------------------------------------------------ panel textures
def _canvas(w, h, rgb):
    return Image.new("RGB", (int(w), int(h)), tuple(int(round(255 * c)) for c in rgb))


def _rgb255(c):
    return tuple(int(round(255 * v)) for v in c)


def board(lines, w_px=768, h_px=384, bg=(0.93, 0.93, 0.90), fg=(0.05, 0.05, 0.05), title_fg=None, border=(0.65, 0.10, 0.08),
          grime=0.25, seed=0, align="center"):
    """A mine board: text lines on a painted steel plate with a coloured border and coal-dust grime.
    lines: [(text, relative size, colour or None, bold)]."""
    img = _canvas(w_px, h_px, bg)
    dr = ImageDraw.Draw(img)
    bw = max(4, int(min(w_px, h_px) * 0.035))
    if border is not None:
        dr.rectangle([0, 0, w_px - 1, h_px - 1], outline=_rgb255(border), width=bw)
    tot = sum(s for _, s, _, _ in lines)
    y = bw * 1.6
    avail = h_px - 3.2 * bw
    for i, (text, s, col, bold) in enumerate(lines):
        fs = max(8, int(avail * s / tot * 0.78))
        f = cjk(fs, bold)
        tw = dr.textlength(text, font=f)
        while tw > w_px - 3 * bw and fs > 8:
            fs -= 1
            f = cjk(fs, bold)
            tw = dr.textlength(text, font=f)
        c = col if col is not None else (title_fg if (i == 0 and title_fg) else fg)
        x = (w_px - tw) / 2 if align == "center" else bw * 2
        dr.text((x, y), text, fill=_rgb255(c), font=f)
        y += avail * s / tot
    a = np.asarray(img, np.float64) / 255.0
    if grime > 0:
        g = np.clip((value_noise(h_px, w_px, (4, 8), 900 + seed, octaves=4) - 0.35) * 1.4, 0.0, 1.0) * grime
        a = a * (1 - g[..., None]) + np.array([0.10, 0.095, 0.09]) * g[..., None]
    return _u8(a)


def table_board(title, header, rows, w_px=1024, h_px=640, seed=0):
    """A record board with a ruled table (the gas inspection record board: the inspector's chalk entries per check)."""
    img = _canvas(w_px, h_px, (0.92, 0.92, 0.89))
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, w_px - 1, h_px - 1], outline=_rgb255((0.08, 0.25, 0.55)), width=10)
    ft = cjk(int(h_px * 0.085), True)
    tw = dr.textlength(title, font=ft)
    dr.text(((w_px - tw) / 2, h_px * 0.04), title, fill=_rgb255((0.05, 0.12, 0.40)), font=ft)
    n_rows = len(rows) + 1
    top, bot = h_px * 0.18, h_px * 0.95
    rh = (bot - top) / n_rows
    cols = len(header)
    cw = (w_px * 0.92) / cols
    x0 = w_px * 0.04
    fh = cjk(int(rh * 0.5), True)
    fr = cjk(int(rh * 0.5), False)
    for r in range(n_rows + 1):
        y = top + r * rh
        dr.line([x0, y, x0 + cols * cw, y], fill=(30, 30, 30), width=2)
    for c in range(cols + 1):
        x = x0 + c * cw
        dr.line([x, top, x, top + n_rows * rh], fill=(30, 30, 30), width=2)
    for c, hd in enumerate(header):
        tw = dr.textlength(hd, font=fh)
        dr.text((x0 + c * cw + (cw - tw) / 2, top + rh * 0.2), hd, fill=(15, 15, 15), font=fh)
    for r, row in enumerate(rows, 1):
        for c, v in enumerate(row):
            tw = dr.textlength(str(v), font=fr)
            dr.text((x0 + c * cw + (cw - tw) / 2, top + r * rh + rh * 0.2), str(v), fill=(55, 55, 120), font=fr)
    a = np.asarray(img, np.float64) / 255.0
    g = np.clip((value_noise(h_px, w_px, (4, 8), 950 + seed, octaves=4) - 0.4) * 1.4, 0.0, 1.0) * 0.25
    a = a * (1 - g[..., None]) + np.array([0.10, 0.095, 0.09]) * g[..., None]
    return _u8(a)


def nameplate(lines, w_px=512, h_px=256, bg=(0.70, 0.71, 0.70), fg=(0.08, 0.08, 0.08)):
    """An engraved steel nameplate (the model, the explosion-protection marking, the mine-safety certificate number)."""
    img = _canvas(w_px, h_px, bg)
    dr = ImageDraw.Draw(img)
    dr.rectangle([3, 3, w_px - 4, h_px - 4], outline=_rgb255((0.25, 0.25, 0.25)), width=3)
    n = len(lines)
    fs = int(h_px / (n + 0.6) * 0.62)
    y = h_px * 0.08
    for i, t in enumerate(lines):
        f = cjk(fs if i else int(fs * 1.1), i == 0)
        tw = dr.textlength(t, font=f)
        dr.text(((w_px - tw) / 2, y), t, fill=_rgb255(fg), font=f)
        y += h_px / (n + 0.6)
    for (cx, cy) in ((14, 14), (w_px - 14, 14), (14, h_px - 14), (w_px - 14, h_px - 14)):
        dr.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(90, 90, 90))
    return np.asarray(img)


def lcd(lines, w_px=384, h_px=160, on=True, bg_on=(0.12, 0.30, 0.55), fg_on=(0.92, 0.96, 1.0)):
    """A switchgear's backlit LCD (one display state): white text on a blue backlight, or a dark glass when off."""
    if not on:
        img = _canvas(w_px, h_px, (0.02, 0.025, 0.03))
        return np.asarray(img)
    img = _canvas(w_px, h_px, bg_on)
    dr = ImageDraw.Draw(img)
    n = len(lines)
    fs = int(h_px / (n + 0.4) * 0.70)
    y = h_px * 0.08
    for t in lines:
        f = cjk(fs, False)
        tw = dr.textlength(t, font=f)
        while tw > w_px * 0.94 and fs > 8:
            fs -= 1
            f = cjk(fs, False)
            tw = dr.textlength(t, font=f)
        dr.text(((w_px - tw) / 2, y), t, fill=_rgb255(fg_on), font=f)
        y += h_px / (n + 0.4)
    return np.asarray(img)


def button_label(text, w_px=192, h_px=64, bg=(0.85, 0.85, 0.82)):
    img = _canvas(w_px, h_px, bg)
    dr = ImageDraw.Draw(img)
    f = cjk(int(h_px * 0.55), True)
    tw = dr.textlength(text, font=f)
    while tw > w_px * 0.92:
        f = cjk(int(f.size * 0.9), True)
        tw = dr.textlength(text, font=f)
    dr.text(((w_px - tw) / 2, h_px * 0.12), text, fill=(10, 10, 10), font=f)
    return np.asarray(img)


def arrow_sign(text, w_px=512, h_px=160, direction=1):
    """An escape route sign: white text and arrow on green."""
    img = _canvas(w_px, h_px, (0.02, 0.40, 0.16))
    dr = ImageDraw.Draw(img)
    f = cjk(int(h_px * 0.42), True)
    dr.text((w_px * 0.05, h_px * 0.22), text, fill=(250, 250, 250), font=f)
    ax = w_px * 0.78
    pts = [(ax - 60 * direction, h_px * 0.38), (ax + 10 * direction, h_px * 0.38), (ax + 10 * direction, h_px * 0.22),
           (ax + 70 * direction, h_px * 0.5), (ax + 10 * direction, h_px * 0.78), (ax + 10 * direction, h_px * 0.62),
           (ax - 60 * direction, h_px * 0.62)]
    dr.polygon(pts, fill=(250, 250, 250))
    return np.asarray(img)


def hazard_stripes(w_px=256, h_px=64):
    yy, xx = np.mgrid[0:h_px, 0:w_px]
    s = ((xx + yy) // 24) % 2 == 0
    a = np.where(s[..., None], np.array([0.85, 0.65, 0.02]), np.array([0.02, 0.02, 0.02]))
    return _u8(a)

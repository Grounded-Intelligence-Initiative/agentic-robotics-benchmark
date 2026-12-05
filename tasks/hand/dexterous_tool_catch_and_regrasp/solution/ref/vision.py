import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class Cam(object):
    def __init__(self, pos, look_at, fovy_deg, W=192, H=144):
        self.pos = np.array(pos, float)
        f = np.array(look_at, float) - self.pos
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
        u = np.cross(r, f)
        # camera frame: x right, y up, z back
        self.R = np.stack([r, u, -f])  # rows: world->cam
        self.f = (H / 2.0) / np.tan(np.radians(fovy_deg) / 2)
        self.cx, self.cy = W / 2.0, H / 2.0
        self.W, self.H = W, H

    def project(self, p):
        p = np.atleast_2d(p)
        c = (p - self.pos) @ self.R.T
        z = -c[:, 2]
        u = self.cx + self.f * c[:, 0] / z
        v = self.cy - self.f * c[:, 1] / z
        return np.stack([u, v], 1)

    def ray(self, u, v):
        d = np.array([(u - self.cx) / self.f, -(v - self.cy) / self.f, -1.0])
        d = self.R.T @ d
        return self.pos, d / np.linalg.norm(d)


def load_cams(path=None):
    path = path or os.path.join(HERE, "cameras.json")
    c = json.load(open(path))["cameras"]
    return {k: Cam(v["pos"], v["look_at"], v["fovy_deg"]) for k, v in c.items()}


def triangulate(rays):
    A = np.zeros((3, 3)); b = np.zeros(3)
    for o, d in rays:
        P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ o
    return np.linalg.solve(A, b)


# handle colours (RGB 0..1 before shading); classify by hue-ish features
HANDLE_RGB = {
    "hammer": (0.62, 0.45, 0.28),
    "screwdriver": (0.55, 0.16, 0.14),
    "wrench": (0.20, 0.30, 0.58),
    "spatula": (0.22, 0.42, 0.24),
}


def handle_mask(img, tool):
    im = img.astype(np.int16)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    if tool == "hammer":
        return (r - b > 25) & (r > g) & (g > b) & (r - g < (r - b) * 0.75)
    if tool == "screwdriver":
        return (r - g > 30) & (r - b > 30) & (np.abs(g - b) < 0.5 * (r - g))
    if tool == "wrench":
        return (b - r > 30) & (b - g > 15)
    if tool == "spatula":
        return (g - r > 18) & (g - b > 15)
    return np.zeros(img.shape[:2], bool)


def blob(mask, min_px=3):
    ys, xs = np.nonzero(mask)
    n = len(xs)
    if n < min_px:
        return None
    mx, my = xs.mean(), ys.mean()
    dx, dy = xs - mx, ys - my
    cov = np.array([[np.mean(dx * dx), np.mean(dx * dy)], [np.mean(dx * dy), np.mean(dy * dy)]])
    w, V = np.linalg.eigh(cov)
    return {"n": n, "c": (mx + 0.5, my + 0.5), "dir": V[:, 1], "len": np.sqrt(max(w[1], 0) * 12), "wid": np.sqrt(max(w[0], 0) * 12)}


def triangulate_blob(cams, bs, bh):
    o1, d1 = cams["side"].ray(*bs["c"])
    o2, d2 = cams["head"].ray(*bh["c"])
    p = triangulate([(o1, d1), (o2, d2)])
    # residual (ray distance)
    n = np.cross(d1, d2)
    res = abs(np.dot(o2 - o1, n)) / max(np.linalg.norm(n), 1e-9)
    return p, res


def axis_from_blobs(cams, bs, bh, p):
    """3D axis direction from the two image line directions: intersection of two planes."""
    normals = []
    for cam, b in ((cams["side"], bs), (cams["head"], bh)):
        u, v = b["c"]
        du, dv = b["dir"]
        o, d1 = cam.ray(u - 3 * du, v - 3 * dv)
        _, d2 = cam.ray(u + 3 * du, v + 3 * dv)
        n = np.cross(d1, d2)
        normals.append(n / np.linalg.norm(n))
    a = np.cross(normals[0], normals[1])
    na = np.linalg.norm(a)
    if na < 1e-6:
        return None
    return a / na


def blobs(mask, min_px=3, top=3):
    """the largest connected components of a mask (8-connected), as blob() dicts, biggest first"""
    import cv2
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:top]
    out = []
    for i in order:
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            break
        b = blob(lab == i, min_px)
        if b is not None:
            out.append(b)
    return out


def locate(cams, ims, imh, tool, max_res=0.04):
    """triangulated handle position from the best-agreeing pair of handle-coloured components of the two images
    (the robot carries small coloured parts that the colour masks can also pick up)"""
    S = blobs(handle_mask(ims, tool)); H = blobs(handle_mask(imh, tool))
    best = None
    for bs in S:
        for bh in H:
            p, res = triangulate_blob(cams, bs, bh)
            if res <= max_res and (best is None or res < best[1] - 0.005 or (res < best[1] + 0.005 and bs["n"] + bh["n"] > best[2]["n"] + best[3]["n"])):
                best = (p, res, bs, bh)
    return best


_BG = {}


def background(name):
    if name not in _BG:
        from PIL import Image
        _BG[name] = np.asarray(Image.open(os.path.join(HERE, "background_%s.png" % name)).convert("RGB")).astype(np.int16)
    return _BG[name]


def head_side(img, cam_name, b, reach, thr=30, band=1.5):
    """which way along the blob's image direction the rest of the tool lies: +1 (along b['dir']), -1, or 0 (unsure).
    Foreground = differs from the empty-cell view; counts foreground pixels beyond each end of the handle blob."""
    fg = np.abs(img.astype(np.int16) - background(cam_name)).max(axis=2) > thr
    H, W = fg.shape
    cx, cy = b["c"][0] - 0.5, b["c"][1] - 0.5
    d = np.asarray(b["dir"], float)
    nrm = np.array([-d[1], d[0]])
    half = 0.5 * b["len"]
    cnt = {1: 0, -1: 0}
    for sg in (1, -1):
        for u in np.arange(half + 1.0, half + 1.0 + reach, 1.0):
            for w in np.arange(-band, band + 1e-9, 1.0):
                x = int(round(cx + sg * u * d[0] + w * nrm[0])); y = int(round(cy + sg * u * d[1] + w * nrm[1]))
                if 0 <= x < W and 0 <= y < H and fg[y, x]:
                    cnt[sg] += 1
    if cnt[1] == cnt[-1] or max(cnt.values()) < 2:
        return 0, cnt
    return (1 if cnt[1] > cnt[-1] else -1), cnt

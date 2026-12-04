"""Commission a service bay from RGB. Dimensions come from the public practice bay only."""

import math

import numpy as np


def axes(yaw):
    return np.array((math.sin(yaw), math.cos(yaw))), np.array(
        (math.cos(yaw), -math.sin(yaw))
    )


def signed(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


class Depot:
    def __init__(self, practice):
        dock = np.array(practice["dock"])
        u = np.array(practice["park"]["blue"]) - practice["park"]["amber"]
        u /= np.linalg.norm(u)
        side = np.array((-u[1], u[0]))
        offset = lambda pt: np.array(((pt - dock) @ u, (pt - dock) @ side))
        # The one public home includes a powder patch underneath the carton at the dock.
        carton = min(
            (np.array(p) for p in practice["spots"].values()),
            key=lambda p: np.linalg.norm(p - dock),
        )
        self.template = {k: offset(np.array(v)) for k, v in practice["park"].items()}
        self.template.update(
            carton=offset(carton), stage=offset(np.array(practice["stage"]))
        )
        self.axes = [axes(k * math.pi / 2)[0] for k in range(4)]
        self.votes = np.zeros(4)
        self.u = None
        self.phase = "scan"

    def xy(self, key, u):
        a, b = self.template[key]
        return u * a + np.array((-u[1], u[0])) * b

    @staticmethod
    def pixel(rgb, p, yaw, target):
        f, r = axes(yaw)
        delta = target - p
        forward, right = delta @ f - 0.165, delta @ r
        pitch = math.radians(14)
        z = 0.018 - 0.251
        depth = math.cos(pitch) * forward - math.sin(pitch) * z
        if depth < 0.3:
            return None
        focal = rgb.shape[0] * 0.5 / math.tan(math.radians(36))
        x = int(round(rgb.shape[1] / 2 + focal * right / depth))
        y = int(
            round(
                rgb.shape[0] / 2
                - focal * (math.sin(pitch) * forward + math.cos(pitch) * z) / depth
            )
        )
        if not 3 <= x < rgb.shape[1] - 3 or not 3 <= y < rgb.shape[0] - 3:
            return None
        return np.median(rgb[y - 1 : y + 2, x - 1 : x + 2].reshape(-1, 3), axis=0)

    @staticmethod
    def aim(p, yaw, target):
        v = target - p
        d = np.linalg.norm(v)
        err = signed(math.atan2(v[0], v[1]) - yaw)
        f = min(0.69, 1.02 * d) * max(0.0, math.cos(err)) ** 5
        turn = float(np.clip(0.84 * err, -0.73, 0.73))
        return [float(np.clip(f + turn, -1, 1)), float(np.clip(f - turn, -1, 1)), False]

    def command(self, t, rgb, p, yaw):
        if self.phase == "done":
            return None
        if self.phase == "scan":
            for i, u in enumerate(self.axes):
                for name in ("blue", "amber"):
                    px = self.pixel(rgb, p, yaw, self.xy(name, u))
                    if px is None:
                        continue
                    red, green, blue = px
                    if name == "blue":
                        self.votes[i] += (
                            3 * (blue > 1.18 * red and blue > 1.05 * green) - 0.25
                        )
                    else:
                        self.votes[i] += (
                            1.4
                            * (
                                red > 1.35 * blue
                                and green > 1.16 * blue
                                and red > 1.1 * green
                            )
                            - 0.15
                        )
            if t < 16:
                return [0.52, -0.52, False]
            self.u = self.axes[int(np.argmax(self.votes))]
            self.phase = "approach"
        u = self.u
        box = self.xy("carton", u)
        behind = box - 0.98 * u
        if self.phase == "approach":
            if np.linalg.norm(p - behind) > 0.045:
                return self.aim(p, yaw, behind)
            self.phase = "align"
        if self.phase == "align":
            err = signed(math.atan2(u[0], u[1]) - yaw)
            if abs(err) > 0.027:
                turn = float(np.clip(0.69 * err, -0.61, 0.61))
                return [turn, -turn, False]
            self.phase = "stage"
        if self.phase == "stage":
            target = self.xy("stage", u) - 0.40 * u
            if (target - p) @ u < 0.035:
                self.phase = "backoff"
                self.end = t + 4
            else:
                side = np.array((-u[1], u[0]))
                steer = u + np.clip((target - p) @ side, -0.22, 0.22) * side
                turn = float(
                    np.clip(
                        0.74 * signed(math.atan2(steer[0], steer[1]) - yaw), -0.26, 0.26
                    )
                )
                v = 0.42 if (target - p) @ u > 0.65 else 0.21
                return [v + turn, v - turn, True]
        if self.phase == "backoff" and t < self.end:
            return [-0.40, -0.40, False]
        self.phase = "done"
        return None

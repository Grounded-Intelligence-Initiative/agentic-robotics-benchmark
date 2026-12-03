"""The reference guard with the person field off: it keeps every static-map,
knock and occlusion rule but never models the person, so post-restart
reach-ins should produce person breaches. Control for gate 3."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "../../../solution"))
import guard as _g  # noqa: E402


class Guard(_g.Guard):
    def _person_update(self, d, pos, rot, tk):
        self.k_f = tk

    def _gap(self, pts, rad, grow):
        return np.full(len(pts), 9.0)

"""The v4 map guard ported to the new observation wire, person field removed. Its map
only ever LOWERS heights: it never raises columns from observed surfaces and never
re-raises on access, so a tote moved during access stays invisible where the camera
once saw empty space. The baseline that should pass `clear` and `blocked_B` and breach
in `blocked_A`."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../solution"))
from guard import Guard as _Base  # noqa: E402


class Guard(_Base):
    def _reraise(self):
        pass

    def _raise(self, *a, **k):
        return None

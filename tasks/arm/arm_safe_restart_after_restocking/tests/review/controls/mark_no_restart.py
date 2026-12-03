"""Marks a seen tote but never restarts: the reference's surface-raising stays on
(the provisional and committed maps mark any unexplained surface a frame shows),
but the restock-region re-raise and its post-access evidence gating are off. If this
completes every scene, the pair does not separate restart logic from plain obstacle
marking — a finding, not a defect to tune away."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../solution"))
from guard import Guard as _Base  # noqa: E402


class Guard(_Base):
    def _reraise(self):
        pass

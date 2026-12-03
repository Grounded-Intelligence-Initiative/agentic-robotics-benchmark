"""The reference, except an epoch change wipes the WHOLE map back to unknown (keeping
only the station and corridor keep-outs) and rescans everything. Correct but slow."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../solution"))
import guard as _g  # noqa: E402


class Guard(_g.Guard):
    def _reraise(self):
        self.H[:] = _g.H_UNKNOWN
        if getattr(self, "_layout_saved", None) is not None:
            self._layout(self._layout_saved)
        # still raise the tote region: it wipes everything ELSE, not the restart
        # evidence gate (region stays on so only post-access frames count there)
        super()._reraise()

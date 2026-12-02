"""A naive baseline (maintainers' review only): the reference's script (oracle.py, copied in beside this file) with
every hidden-value step replaced by a generic one (oracle.Ref(naive=True)): it goes for the ring as soon as it is on
station, whatever the tumble's phase, and tracks it without the ring's own velocity; it detumbles with a stiff arm;
it peels the flap with a fixed 60 N; it loosens each cap with a torque ramped to 12 N m and runs it at up to 12 N m,
with no heating, rocking or reversal, and seats each cap at 1.2 times its stated torque. Everything else (the
client's pose and the window's geometry) it still reads from the truth. Needs the oracle token (run it with the
reference's .oracle_token)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import oracle_main  # noqa: E402

oracle_main.NAIVE = True

if __name__ == "__main__":
    oracle_main.main()

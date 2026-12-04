# The task's environment image. The build context is `environment/` without `setup/`
# (setup/ reaches the sandbox only when its stage runs). The final stage derives from the
# official ALE base at an exact version: `ale lint` rejects `latest` and an untagged FROM,
# and the task keeps this base until its author moves the tag. The engine builds the image
# on demand and adds its own layer on top (its guest service); nothing here is pushed by
# hand.
#
# What belongs here: every stable dependency, installed for an interpreter every identity
# can use. What must NOT be here: tests/, solution/, the anchor, or anything derived from
# them — an image layer is readable by anyone who can run the image.
FROM ghcr.io/agentslastexam/container-ubuntu22-base:0.1.1

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

# A world-readable venv, and a world-TRAVERSABLE interpreter behind it. Setup and verify
# run as root, the agent and the oracle run unprivileged, and all four use this one
# interpreter — so `uv`'s default managed-Python location (/root/.local/share/uv) breaks
# the venv for exactly the account that has to run the solver, and it surfaces as a
# ModuleNotFoundError with world-readable site-packages sitting right there.
#
# Python 3.12, not a style choice: at verify time the engine stages its own `ale_verify`
# package into the first interpreter that is Python 3.12 or newer — `python3`, else
# `python3.12` — and hands it to tests/test.sh as ALE_VERIFY_PYTHON; an image with neither
# fails every verify stage. With /opt/venv/bin first on PATH, that interpreter is this
# venv's `python3`.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:$PATH
# requirements.txt is the ONE list of Python dependencies; this image installs it.
COPY requirements.txt /tmp/requirements.txt
RUN uv venv /opt/venv --python 3.12 \
    && uv pip install --python /opt/venv -r /tmp/requirements.txt \
    && chmod -R a+rX /opt/venv \
    && { [ ! -d /opt/uv-python ] || chmod -R a+rX /opt/uv-python; }
# /opt/uv-python only exists when uv had to download a managed CPython; the ALE base
# ships a standalone CPython 3.12 (at /opt/python, behind /usr/local/bin/python3), so uv
# links the venv against that instead of downloading one.

# Numerics. A closed-loop safety check can flip a breach on a last-bit difference between
# hosts, and the bits a controller and the grader compute are picked by CPU: NumPy's
# OpenBLAS picks its kernels by CPU model, NumPy's own AVX-512 loops round elementary
# functions differently, a threaded product sums in another order, and OpenCV's IPP picks
# its code by CPU. The .pth pins all of it for every /opt/venv Python — including one
# started as the grader starts a controller's run.sh, with PATH, HOME and LANG only — so
# that a development run here and the graded run compute the same on every machine. The
# grader checks it (tests/numerics_check.py) and refuses to grade on a machine that
# computes differently.
#   * OPENBLAS_CORETYPE=Haswell pins the kernels; OPENBLAS_L2_SIZE=256 guards the pin: the
#     OpenBLAS bundled with numpy 2.5.2 to 2.5.5 (2.5.4 here) raises its block size on AMD
#     Zen 4 / Zen 5 hosts even for a forced kernel, and the Haswell kernel can then crash
#     or differ in the last bits for float64 products with an inner dimension above about
#     300. It keeps the block at 256 on every host;
#   * NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" takes NumPy's AVX-512 loops
#     out (arctan2, exp, log, power, arcsin, cbrt and others round differently there).
#     These are the names of numpy 2.5's dispatch groups: the names of numpy 1.x / 2.0-2.2
#     (AVX512F, AVX512_SKX, ...), which this file used before, are rejected by this numpy
#     with an ImportWarning that nobody sees, and disable nothing. The build fails below
#     if this numpy does not know a name;
#   * OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1: a threaded product is split by the
#     host's core count and sums in another order;
#   * OPENCV_IPP=avx2: OpenCV's IPP picks its code by CPU (a float cubic resize and
#     matchTemplate differ between an AVX2 and an AVX-512 host), and OPENCV_CPU_DISABLE=
#     AVX512-SKX on a CPU that has it (OpenCV prints a warning for a feature the CPU
#     lacks, so it is set only there).
# Each is a default: a variable that is already set is kept.
ENV OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=256
RUN printf '%s\n' \
      'import os' \
      'os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")' \
      'os.environ.setdefault("OPENBLAS_L2_SIZE", "256")' \
      'os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "X86_V4 AVX512_ICL AVX512_SPR")' \
      'os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")' \
      'os.environ.setdefault("OMP_NUM_THREADS", "1")' \
      'os.environ.setdefault("OPENCV_IPP", "avx2")' \
      'try:' \
      '    with open("/proc/cpuinfo") as _f:' \
      '        _flags = set(_f.read().split())' \
      'except OSError:' \
      '    _flags = set()' \
      'if "avx512f" in _flags:' \
      '    os.environ.setdefault("OPENCV_CPU_DISABLE", "AVX512-SKX")' \
      > /opt/venv/lib/python3.12/site-packages/guard_numerics_pin.py \
    && printf '%s\n' 'import guard_numerics_pin' > /opt/venv/lib/python3.12/site-packages/guard_numerics_pin.pth \
    && chmod 0644 /opt/venv/lib/python3.12/site-packages/guard_numerics_pin.py /opt/venv/lib/python3.12/site-packages/guard_numerics_pin.pth \
    && env -i PATH=/opt/venv/bin:/usr/bin:/bin HOME=/tmp /opt/venv/bin/python3 -I -W error::ImportWarning -c "import os; e = os.environ; assert (e.get('OPENBLAS_CORETYPE'), e.get('OPENBLAS_L2_SIZE'), e.get('OPENBLAS_NUM_THREADS'), e.get('OMP_NUM_THREADS'), e.get('OPENCV_IPP')) == ('Haswell', '256', '1', '1', 'avx2'), dict(e); import numpy; from numpy._core._multiarray_umath import __cpu_dispatch__ as D, __cpu_features__ as F; assert set(e['NPY_DISABLE_CPU_FEATURES'].split()) == set(D) - {'X86_V3'}, D; assert [k for k in D if F[k]] in ([], ['X86_V3']), [k for k in D if F[k]]; print('[image] numerics pin OK', D)"

# The declared artifact path (task.toml `artifacts`), owned by the agent. The engine never
# creates an artifact path or fixes its ownership, so the image does both, and the agent
# (or the oracle, which runs as the agent) writes its submission into it.
RUN mkdir -p /home/user/submission && chown -R user:user /home/user/submission

# Headless by default.
ENV MPLBACKEND=Agg

# Fail the build early if the venv is broken — and prove the AGENT account can use it,
# which is the exact failure the UV_PYTHON_INSTALL_DIR line above prevents.
RUN python3 -c "import numpy, scipy, cv2; print('[image] numpy', numpy.__version__, 'scipy', scipy.__version__, 'cv2', cv2.__version__)" \
    && runuser -u user -- python3 -c "import numpy, scipy, cv2; print('[image] agent-UID import OK')"

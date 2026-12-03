# tactile_inhand_reorientation_unknown_mass's environment image. `environment/` (less its `setup/`) is the sole
# build context and the final stage derives DIRECTLY from the official ALE base, at an exact version. Nothing hidden
# is here: the givens are staged by environment/setup/setup.sh; the grader, the anchor, the hidden objects and the
# reference program live in tests/ and solution/ (absent from the image). The image does hold the training ground
# (the manipulation cell on the TRAINING hand), readable by its own account only.
FROM ghcr.io/agentslastexam/container-ubuntu22-base:0.1.1

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

# OSMesa for software rendering (no GPU in the task's resources; EGL enumerates no device in the sandbox), the GL
# client libraries MuJoCo links even when headless, libgomp for numpy/scipy threads.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libosmesa6 libgl1 libglu1-mesa libglew2.2 libxrender1 libxext6 libsm6 libxi6 \
        libxcursor1 libxinerama1 libxrandr2 libfontconfig1 libfreetype6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# World-readable venv at /opt/venv: setup (root), the agent (`user`), the oracle (`user`), the training ground
# (`inhandcell`) and verify (root) all use the same interpreter. UV_PYTHON_INSTALL_DIR must be world-readable too
# (the default /root/.local/share/uv is untraversable for the other accounts). Python 3.12: the engine stages
# `ale_verify` into the `python3` it finds and refuses anything below 3.12. The base image sets HOME=/home/user for
# root too, so the build points uv's cache away from the agent home, which must not hold root-owned entries.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
RUN export HOME=/root UV_CACHE_DIR=/tmp/uv-cache \
    && uv venv /opt/venv --python 3.12 \
    && uv pip install --no-cache --python /opt/venv -r /tmp/requirements.txt \
    && find /opt/venv -name '__pycache__' -type d -prune -exec rm -rf {} + \
    && chmod -R a+rX /opt/venv \
    && { [ ! -d /opt/uv-python ] || chmod -R a+rX /opt/uv-python; } \
    && rm -rf /tmp/uv-cache /tmp/requirements.txt

# The declared artifact path must exist even when nobody works (the engine captures declared artifacts after every
# episode, untouched validation passes included).
RUN mkdir -p /home/user/submission && chown -R user:user /home/user/submission

# The training ground: the manipulation cell on the TRAINING hand (training_ground/: the service program, the
# object pool, the cell library inhandcell/ carrying ONLY the training hand seed, and the LEAP model), installed for
# its own account `inhandcell` only: mode 700, so the agent account can neither read nor list it.
# environment/setup/setup.sh starts it before the agent's session (and restarts it should it ever exit); the agent
# reaches it through a unix socket and gets trials: the robot's own log, the ending and the inspection-station end
# orientation. No score, no ground truth, no parameters.
RUN useradd --system --no-create-home --home-dir /opt/arb/inhand/ground --shell /usr/sbin/nologin inhandcell
COPY training_ground /opt/arb/inhand/ground
RUN find /opt/arb/inhand/ground -name '__pycache__' -type d -prune -exec rm -rf {} + \
    && mkdir -p /opt/arb/inhand/ground/state \
    && chown -R inhandcell:inhandcell /opt/arb/inhand \
    && chmod -R u+rwX,go-rwx /opt/arb/inhand/ground \
    && chmod 755 /opt/arb /opt/arb/inhand

# No job scheduler may run agent-scheduled work outside the graded solver tree.

# The numerics pin (payload practice_grader/submission_checks.py `numerics_pin`), here for the agent's own shell and
# scripts too, so that what it computes while developing is what the graded program computes: fixed OpenBLAS kernels
# on one thread, NumPy without its AVX-512 loops. The training ground's cell and the grader set their own
# environment.
ENV OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=256 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" OPENCV_IPP=avx2
ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=2

# Build-time checks: the venv works for root and for the agent account, and MuJoCo builds the cell's model headless.
RUN /opt/venv/bin/python3 -c "import mujoco, numpy, scipy; print('[image] deps', mujoco.__version__, numpy.__version__, scipy.__version__)" \
    && runuser -u user -- /opt/venv/bin/python3 -c "import mujoco, numpy, scipy; print('[image] agent-UID import OK')" \
    && MUJOCO_GL=osmesa /opt/venv/bin/python3 -c "import mujoco; mujoco.MjModel.from_xml_path('/opt/arb/inhand/ground/leap_hand/right_hand.xml'); print('[image] cell model OK')"

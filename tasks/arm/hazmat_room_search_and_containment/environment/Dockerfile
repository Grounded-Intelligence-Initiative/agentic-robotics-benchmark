# The task's environment image. The build context is `environment/` without `setup/`
# (setup/ reaches the sandbox only when its stage runs). The final stage derives from the
# official ALE base at an exact version: `ale lint` rejects `latest` and an untagged FROM,
# and the task keeps this base until its author moves the tag. The engine builds the image
# on demand and adds its own layer on top (its guest service); nothing here is pushed by
# hand.
#
# What belongs here: the simulator and every stable dependency, installed for an
# interpreter every identity can use. What must NOT be here: tests/, solution/, the
# anchor, or anything derived from them — an image layer is readable by anyone who can
# run the image.
FROM ghcr.io/agentslastexam/container-ubuntu22-base:0.1.1

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

# A world-readable venv, and a world-TRAVERSABLE interpreter behind it. Setup and verify
# run as root, the agent and the oracle run unprivileged, and all four use this one
# interpreter — so `uv`'s default managed-Python location (/root/.local/share/uv) breaks
# the venv for exactly the account that has to run the solver, and it surfaces as a
# ModuleNotFoundError with world-readable site-packages sitting right there.
#
# Python 3.12, not a style choice: at verify time the engine stages its own `ale_verify`
# package into the first of `python3` and `python3.12` that is 3.12 or newer and hands it to
# tests/test.sh as ALE_VERIFY_PYTHON; an image with neither fails every verify stage. With
# /opt/venv/bin first on PATH, that interpreter is this venv's `python3`.
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:$PATH
# requirements.txt is the ONE list of Python dependencies; this image installs it.
COPY requirements.txt /tmp/requirements.txt
RUN uv venv /opt/venv --python 3.12 \
    && uv pip install --python /opt/venv -r /tmp/requirements.txt \
    && uv pip install --python /opt/venv --no-deps robosuite==1.5.2 \
    && chmod -R a+rX /opt/venv \
    && { [ ! -d /opt/uv-python ] || chmod -R a+rX /opt/uv-python; }
# /opt/uv-python only exists when uv had to download a managed CPython; the ALE base
# ships a standalone CPython 3.12 (at /opt/python, behind /usr/local/bin/python3), so uv
# links the venv against that instead of downloading one.

# Numerics. A controller is a program the grader runs, and its arithmetic and the range's have to repeat on every
# grading host, or one submission scores differently on two machines (measured by this task's validator: with
# OpenBLAS on its Haswell kernels and NumPy's AVX-512 loops off, a reference episode applied other actions than
# on the same AVX-512 host unpinned, and again other ones with the variables given to the grader's process
# alone). OpenBLAS picks its kernels by CPU and splits a threaded product by the host's core count; NumPy 2.2
# rounds arctan2, exp, log, power, arcsin and others differently in its AVX-512 loops. So, for every /opt/venv
# Python, the grader's and a controller's alike (the grader starts run.sh with PATH, HOME and LANG only, so the
# .pth is what carries them there):
#   * OPENBLAS_CORETYPE=Haswell, OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1;
#   * NPY_DISABLE_CPU_FEATURES with numpy 2.2's names of its AVX-512 dispatch groups. A name this numpy does not
#     know is rejected with an ImportWarning that nobody sees and then nothing is disabled: the build fails below
#     on that warning, and if any AVX-512 group is still on after the import.
# Each is a default: a variable that is already set is kept. tests/numerics_check.py fingerprints the result, and
# the grader refuses to grade on a machine that does not reproduce tests/numerics.json.
ENV OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RUN printf '%s\n' \
      'import os' \
      'os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")' \
      'os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")' \
      'os.environ.setdefault("OMP_NUM_THREADS", "1")' \
      'os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL")' \
      > /opt/venv/lib/python3.12/site-packages/lab_numerics_pin.py \
    && printf '%s\n' 'import lab_numerics_pin' > /opt/venv/lib/python3.12/site-packages/lab_numerics_pin.pth \
    && chmod 0644 /opt/venv/lib/python3.12/site-packages/lab_numerics_pin.py /opt/venv/lib/python3.12/site-packages/lab_numerics_pin.pth \
    && env -i PATH=/opt/venv/bin:/usr/bin:/bin HOME=/tmp /opt/venv/bin/python3 -I -W error::ImportWarning -c "import os; e = os.environ; assert (e.get('OPENBLAS_CORETYPE'), e.get('OPENBLAS_NUM_THREADS'), e.get('OMP_NUM_THREADS')) == ('Haswell', '1', '1'), dict(e); import numpy; from numpy._core._multiarray_umath import __cpu_dispatch__ as D, __cpu_features__ as F; assert set(e['NPY_DISABLE_CPU_FEATURES'].split()) == {k for k in D if k.startswith('AVX512')}, D; assert not [k for k in D if k.startswith('AVX512') and F[k]], [k for k in D if F[k]]; print('[image] numerics pin OK', numpy.__version__, D)"

# The lab's furniture: a kit of CC0 models (lab_assets/README.md) with its manifest.
# The live range draws its furniture from it, and it is there for the agent to look at.
COPY lab_assets /opt/lab_assets
RUN chmod -R a+rX /opt/lab_assets

# The declared artifact path (task.toml `artifacts`), owned by the agent. The engine never
# creates an artifact path or fixes its ownership, so the image does both, and the agent
# (or the oracle, which runs as the agent) writes its submission into it.
RUN mkdir -p /home/user/submission && chown -R user:user /home/user/submission

# Headless by default: a task that renders opts in, rather than every task inheriting a
# display it does not have.
ENV MPLBACKEND=Agg

# Fail the build early if the venv is broken — and prove the AGENT account can use it,
# which is the exact failure the UV_PYTHON_INSTALL_DIR line above prevents.
RUN python3 -c "import numpy, scipy, mujoco; print('[image] mujoco', mujoco.__version__)" \
    && python3 -c "import importlib.util, os; s = importlib.util.find_spec('robosuite'); p = os.path.join(list(s.submodule_search_locations)[0], 'models', 'assets', 'robots', 'panda', 'robot.xml'); assert os.path.isfile(p), p; print('[image] panda model', p)" \
    && runuser -u user -- python3 -c "import numpy, scipy, mujoco; print('[image] agent-UID import OK')"

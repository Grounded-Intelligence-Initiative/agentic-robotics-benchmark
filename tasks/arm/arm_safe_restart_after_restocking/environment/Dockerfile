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
#
# The simulator ships as a COMPILED extension only: the builder stage Cythonizes
# sim/restartsim.py and the final stage copies just the .so, so the sim source never
# reaches the agent (docs/spec.md publishes the contract; docs/kinematics.py carries
# the public helpers as source).

FROM ghcr.io/agentslastexam/container-ubuntu22-base:0.1.1 AS sim-builder

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
RUN uv venv /opt/venv --python 3.12 \
    && uv pip install --python /opt/venv -r /tmp/requirements.txt \
    && uv pip install --python /opt/venv cython \
    && chmod -R a+rX /opt/venv \
    && { [ ! -d /opt/uv-python ] || chmod -R a+rX /opt/uv-python; }

# A C toolchain for the extension; headers come from the venv's interpreter.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY sim/restartsim.py /build/restartsim.py
WORKDIR /build
RUN PYINC="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["include"])')" \
    && cython -3 -o restartsim.c restartsim.py \
    && gcc -shared -fPIC -O2 -I"$PYINC" restartsim.c -o restartsim.so \
    && python3 -c "import restartsim; print('[build] compiled sim OK')"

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
    && chmod -R a+rX /opt/venv \
    && { [ ! -d /opt/uv-python ] || chmod -R a+rX /opt/uv-python; }
# /opt/uv-python only exists when uv had to download a managed CPython; the ALE base
# ships a standalone CPython 3.12 (at /opt/python, behind /usr/local/bin/python3), so uv
# links the venv against that instead of downloading one.

# The compiled simulator: only the extension module, never the source, for every
# interpreter that runs here (agent, oracle, verify). practice/run_practice.py imports
# it as `restarts`im off this path.
RUN mkdir -p /opt/practice && chmod a+rx /opt/practice
COPY --from=sim-builder /build/restarts*.so /opt/practice/
RUN chmod a+r /opt/practice/*.so
ENV PYTHONPATH=/opt/practice

# The declared artifact path (task.toml `artifacts`), owned by the agent. The engine never
# creates an artifact path or fixes its ownership, so the image does both, and the agent
# (or the oracle, which runs as the agent) writes its submission into it.
RUN mkdir -p /home/user/submission && chown -R user:user /home/user/submission

# Headless by default: a task that renders opts in, rather than every task inheriting a
# display it does not have.
ENV MPLBACKEND=Agg

# Fail the build early if the venv is broken — and prove the AGENT account can use it,
# which is the exact failure the UV_PYTHON_INSTALL_DIR line above prevents.
RUN python3 -c "import numpy; print('[image] numpy', numpy.__version__)" \
    && python3 -c "import restartsim; print('[image] compiled sim OK')" \
    && runuser -u user -- python3 -c "import numpy; print('[image] agent-UID import OK')" \
    && runuser -u user -- python3 -c "import restartsim; print('[image] agent-UID sim OK')"

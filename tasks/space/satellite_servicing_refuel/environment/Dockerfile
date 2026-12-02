# satellite_servicing_refuel's environment image. `environment/` (less its `setup/`) is the sole build context and
# the final stage derives DIRECTLY from the official ALE base, at an exact version. Nothing hidden is here: the
# grader, the reference measurement, the hidden clients and the reference controller live in tests/ and solution/
# (absent from the image). The image does hold the commissioning service (the graded servicing model on its
# development clients), readable by its own account only.
FROM ghcr.io/agentslastexam/container-ubuntu22-base:0.1.1

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

# OSMesa (MuJoCo's classic renderer on llvmpipe: the servicer's cameras render on the CPU) and the GL client
# libraries MuJoCo links.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libosmesa6 libgl1 libglu1-mesa libglew2.2 libxrender1 libxext6 libsm6 libxi6 libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# World-readable venv at /opt/venv (setup as root, the agent `user`, the commissioning service `satsvc`, verify as
# root). UV_PYTHON_INSTALL_DIR must be traversable by every one.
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
    && find /opt/venv -maxdepth 1 -type f -name '.*' -exec chmod 0644 {} + \
    && rm -rf /tmp/uv-cache /tmp/requirements.txt

# Numerics (contributing-a-task.md section 5; the pantry_jar_refilling pin): OpenBLAS's Haswell kernels with the L2
# guard of numpy 2.5.2-2.5.5, one BLAS / OpenMP thread, NumPy's AVX-512 loops off, OpenCV's IPP on AVX2. A .pth sets
# each as a default for every /opt/venv Python, the program under test (started with a minimal environment) included;
# the build fails if NumPy does not know a disabled feature's name. tests/numerics_check.py proves it at verify.
ENV OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=256
RUN printf '%s\n' \
      'import os' \
      'os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")' \
      'os.environ.setdefault("OPENBLAS_L2_SIZE", "256")' \
      'os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "X86_V4 AVX512_ICL AVX512_SPR")' \
      'os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")' \
      'os.environ.setdefault("OMP_NUM_THREADS", "1")' \
      'os.environ.setdefault("OPENCV_IPP", "avx2")' \
      > /opt/venv/lib/python3.12/site-packages/sat_numerics_pin.py \
    && printf '%s\n' 'import sat_numerics_pin' > /opt/venv/lib/python3.12/site-packages/sat_numerics_pin.pth \
    && chmod 0644 /opt/venv/lib/python3.12/site-packages/sat_numerics_pin.py /opt/venv/lib/python3.12/site-packages/sat_numerics_pin.pth \
    && env -i PATH=/opt/venv/bin:/usr/bin:/bin HOME=/tmp /opt/venv/bin/python3 -I -W error::ImportWarning -c "import os; e = os.environ; assert (e.get('OPENBLAS_CORETYPE'), e.get('OPENBLAS_L2_SIZE'), e.get('OPENBLAS_NUM_THREADS'), e.get('OMP_NUM_THREADS'), e.get('OPENCV_IPP')) == ('Haswell', '256', '1', '1', 'avx2'), dict(e); import numpy; from numpy._core._multiarray_umath import __cpu_dispatch__ as D, __cpu_features__ as F; assert set(e['NPY_DISABLE_CPU_FEATURES'].split()) == set(D) - {'X86_V3'}, D; print('[image] numerics pin OK', D)"

# The declared artifact path must exist even when nobody works.
RUN mkdir -p /home/user/submission && chown -R user:user /home/user/submission

# The commissioning service (the graded servicing model on its development clients: commission_service/, byte copies
# of the grader's sat_sim.py, sat_env.py, episode.py and mli.png), for its own account only: mode 700, so the agent
# account can neither read nor list it.
RUN useradd --system --no-create-home --home-dir /opt/satsvc-commission --shell /usr/sbin/nologin satsvc
COPY commission_service /opt/satsvc-commission
RUN find /opt/satsvc-commission -name '__pycache__' -type d -prune -exec rm -rf {} + \
    && rm -rf /opt/satsvc-commission/state && mkdir -p /opt/satsvc-commission/state \
    && chown -R satsvc:satsvc /opt/satsvc-commission \
    && chmod -R u+rwX,go-rwx /opt/satsvc-commission

ENV MPLBACKEND=Agg MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /

# Proofs: the toolchain; an OSMesa render; the AGENT account can use the venv; the service's account builds a
# development client and renders both navigation cameras; the agent account can neither list nor read the service; nothing in the
# agent home is root-owned; no world-writable regular file; the agent cannot write into the venv's top folder.
RUN export HOME=/root \
    && cd /tmp \
    && python3 -c "import sys; assert sys.version_info >= (3, 12), sys.version; import mujoco, numpy, scipy, PIL, cv2; print('[sat] import OK mujoco', mujoco.__version__, 'numpy', numpy.__version__)" \
    && python3 -c "import mujoco; m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><light pos=\"0 0 2\"/><geom type=\"sphere\" size=\"0.1\"/></worldbody></mujoco>'); r = mujoco.Renderer(m, 64, 64); d = mujoco.MjData(m); mujoco.mj_forward(m, d); r.update_scene(d); px = r.render(); print('[sat] OSMesa render OK', px.shape, int(px.max()))" \
    && runuser -u user -- python3 -c "import mujoco, numpy, scipy, PIL, cv2; print('[sat] agent-UID import OK')" \
    && runuser -u satsvc -- env HOME=/opt/satsvc-commission /opt/venv/bin/python3 -B -s -c "import sys, json; sys.path.insert(0, '/opt/satsvc-commission'); import sat_env as E; d = json.load(open('/opt/satsvc-commission/dev_clients.json')); u = sorted(d['units'])[0]; e = E.SatEnv(d['units'][u], u); e.reset(1); a = e.render('navL'); b = e.render('navR'); assert a.shape == (240, 320) and b.shape == (240, 320), a.shape; e.close(); print('[sat] commissioning client OK for its account', float(a.mean()), float(a.std()))" \
    && ! runuser -u user -- ls /opt/satsvc-commission > /dev/null 2>&1 \
    && ! runuser -u user -- cat /opt/satsvc-commission/dev_clients.json > /dev/null 2>&1 \
    && echo "[sat] the agent account can neither list nor read the commissioning service" \
    && test -z "$(find /home/user -user root -print -quit)" \
    && test -z "$(runuser -u user -- find /opt/venv -maxdepth 1 -writable -print -quit)" \
    && test -z "$(find / -xdev -type f -perm -0002 -print -quit)" \
    && echo "[sat] no root-owned entry in the agent home, no world-writable regular file in the image"

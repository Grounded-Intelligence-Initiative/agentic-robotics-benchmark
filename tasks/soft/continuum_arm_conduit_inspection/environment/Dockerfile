FROM ghcr.io/agentslastexam/container-ubuntu22-base:0.1.1

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY requirements.txt /tmp/requirements.txt
RUN uv venv /opt/venv --python 3.12 \
    && uv pip install --python /opt/venv -r /tmp/requirements.txt \
    && chmod -R a+rX /opt/venv \
    && { [ ! -d /opt/uv-python ] || chmod -R a+rX /opt/uv-python; }

# Pin deterministic single-threaded CPU numerics for /opt/venv Python.
ENV OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=256 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
RUN printf '%s\n' \
      'import os' \
      'os.environ.setdefault("OPENBLAS_CORETYPE", "Haswell")' \
      'os.environ.setdefault("OPENBLAS_L2_SIZE", "256")' \
      'os.environ.setdefault("NPY_DISABLE_CPU_FEATURES", "X86_V4 AVX512_ICL AVX512_SPR")' \
      'os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")' \
      'os.environ.setdefault("OMP_NUM_THREADS", "1")' \
      > /opt/venv/lib/python3.12/site-packages/conduit_numerics_pin.py \
    && printf '%s\n' 'import conduit_numerics_pin' > /opt/venv/lib/python3.12/site-packages/conduit_numerics_pin.pth \
    && chmod 0644 /opt/venv/lib/python3.12/site-packages/conduit_numerics_pin.py /opt/venv/lib/python3.12/site-packages/conduit_numerics_pin.pth \
    && env -i PATH=/opt/venv/bin:/usr/bin:/bin HOME=/tmp /opt/venv/bin/python3 -I -W error::ImportWarning -c "import os; e = os.environ; assert (e.get('OPENBLAS_CORETYPE'), e.get('OPENBLAS_L2_SIZE'), e.get('OPENBLAS_NUM_THREADS'), e.get('OMP_NUM_THREADS')) == ('Haswell', '256', '1', '1'), dict(e); import numpy; from numpy._core._multiarray_umath import __cpu_dispatch__ as D, __cpu_features__ as F; assert set(e['NPY_DISABLE_CPU_FEATURES'].split()) == set(D) - {'X86_V3'}, D; assert [k for k in D if F[k]] in ([], ['X86_V3']), [k for k in D if F[k]]; print('[image] numerics pin OK', D)"

RUN mkdir -p /home/user/submission && chown -R user:user /home/user/submission

RUN python3 -c "import numpy, scipy; print('[image] numpy', numpy.__version__, 'scipy', scipy.__version__)" \
    && runuser -u user -- python3 -c "import numpy, scipy; print('[image] agent-UID import OK')"

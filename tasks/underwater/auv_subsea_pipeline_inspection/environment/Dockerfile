FROM ghcr.io/agentslastexam/container-ubuntu22-base:0.1.1
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_PROJECT_ENVIRONMENT=/opt/venv VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt /tmp/requirements.txt
RUN uv venv /opt/venv --python 3.12 \
    && uv pip install --python /opt/venv -r /tmp/requirements.txt \
    && chmod -R a+rX /opt/venv \
    && { [ ! -d /opt/uv-python ] || chmod -R a+rX /opt/uv-python; }

ENV OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=256 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"
RUN printf '%s\n' 'import os' \
      'os.environ.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_L2_SIZE="256", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR")' \
      > /opt/venv/lib/python3.12/site-packages/auv_numerics_pin.py \
    && echo 'import auv_numerics_pin' > /opt/venv/lib/python3.12/site-packages/auv_numerics_pin.pth \
    && env -i PATH=/opt/venv/bin:/usr/bin:/bin HOME=/tmp python3 -I -W error::ImportWarning -c "import os,numpy; from numpy._core._multiarray_umath import __cpu_dispatch__ as D, __cpu_features__ as F; e=os.environ; assert (e['OPENBLAS_CORETYPE'],e['OPENBLAS_L2_SIZE'],e['OPENBLAS_NUM_THREADS'],e['OMP_NUM_THREADS']) == ('Haswell','256','1','1'); assert set(D)-{'X86_V3'}==set(e['NPY_DISABLE_CPU_FEATURES'].split()) and [k for k in D if F[k]] in ([], ['X86_V3'])" \
    && mkdir -p /home/user/submission && chown user:user /home/user/submission \
    && runuser -u user -- python3 -c 'import numpy, scipy'

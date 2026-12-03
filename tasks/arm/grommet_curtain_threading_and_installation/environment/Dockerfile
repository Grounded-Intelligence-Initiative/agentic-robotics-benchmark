FROM ghcr.io/agentslastexam/container-ubuntu22-base:0.1.1

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates libegl1 libgl1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /usr/share/glvnd/egl_vendor.d \
    && printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' \
       > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

ENV MUJOCO_GL=egl
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python
ENV VIRTUAL_ENV=/opt/venv
ENV PATH=/opt/venv/bin:$PATH
ENV PYTHONPATH=/opt/curtain

COPY requirements-mujoco.txt /tmp/requirements.txt
RUN uv venv /opt/venv --python 3.12 \
    && UV_CACHE_DIR=/tmp/uv-cache UV_HTTP_TIMEOUT=600 uv pip install --python /opt/venv \
       -r /tmp/requirements.txt \
    && rm -rf /tmp/uv-cache \
    && mkdir -p /opt/uv-python \
    && chmod -R a+rX /opt/venv /opt/uv-python

COPY mujoco_scene.py mujoco_scene.xml mujoco_robot.py mujoco_robot_gui.py fr3_ik.py curtain_scoring.py practice.py /opt/curtain/
COPY robot_description/ /opt/curtain/robot_description/
COPY simulation_assets/LICENSE /opt/curtain/simulation_assets/

# The release archive includes both simulator variants. Extract the MuJoCo model and its shared geometry.
RUN asset=mobile_fr3_duo_with_vision_and_manipulation_kit \
    && curl --fail --silent --show-error --location \
      'https://github.com/frankarobotics/franka_simulation/releases/download/v0.1.0/mobile_fr3_duo_with_vision_and_manipulation_kit-isaacsim6.tar.gz' \
      --output /tmp/mobile_fr3_duo.tar.gz \
    && printf '26b3543fe23085304f20188196dcde67d13e90f779adf2b2428f89637e54ffb8  /tmp/mobile_fr3_duo.tar.gz\n' | sha256sum -c - \
    && tar -xzf /tmp/mobile_fr3_duo.tar.gz -C /opt/curtain/simulation_assets \
       "$asset/$asset.usda" \
       "$asset/payloads/base.usda" "$asset/payloads/geometries.usd" \
       "$asset/payloads/instances.usda" "$asset/payloads/materials.usda" "$asset/payloads/robot.usda" \
       "$asset/payloads/Physics/mujoco.usda" "$asset/payloads/Physics/physics.usda" \
    && rm /tmp/mobile_fr3_duo.tar.gz \
    && chmod -R a+rX /opt/curtain

RUN install -d -o user -g user /home/user/submission /home/user/given \
    && install -m 0644 /opt/curtain/robot_description/mobile_fr3_duo.urdf /opt/curtain/robot_description/calibration.json /home/user/given/ \
    && python3 -B -c 'import json; from mujoco_scene import CurtainScene; print(json.dumps(CurtainScene().fixture_calibration(), indent=2))' > /home/user/given/scene_calibration.json \
    && runuser -u user -- python3 -B -c 'from fr3_ik import FR3IK; FR3IK("/home/user/given/mobile_fr3_duo.urdf", "/home/user/given/calibration.json")' \
    && runuser -u user -- python3 -B -c 'from mujoco_scene import CurtainScene; CurtainScene(robot=True)'

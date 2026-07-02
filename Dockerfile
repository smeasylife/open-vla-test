ARG BASE_IMAGE=mlx/notebook/kubeflow-jupyter-pytorch-cuda-full:2.7.0-pytorch2.3.0-cu124
FROM ${BASE_IMAGE}

USER root

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/huggingface \
    HF_HUB_CACHE=/workspace/.cache/huggingface/hub \
    TRANSFORMERS_CACHE=/workspace/.cache/huggingface/transformers \
    MUJOCO_GL=egl

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    ffmpeg \
    git \
    git-lfs \
    libegl1 \
    libegl-dev \
    libglew-dev \
    libglib2.0-0 \
    libgl1 \
    libgles2 \
    libglfw3 \
    libglvnd0 \
    libglvnd-dev \
    libglx0 \
    libosmesa6-dev \
    libsm6 \
    libx11-6 \
    libxext6 \
    libxrender1 \
    mesa-utils \
    ninja-build \
    patchelf \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/openvla-oft-libero
COPY . /workspace/openvla-oft-libero

RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -e /workspace/openvla-oft-libero/LIBERO \
    && cd /workspace/openvla-oft-libero/openvla-oft \
    && python -m pip install -e . \
    && python -m pip install -r experiments/robot/libero/libero_requirements.txt \
    && mkdir -p /workspace/.cache/huggingface

ARG NB_UID=1000
ARG NB_GID=100
RUN chown -R ${NB_UID}:${NB_GID} /workspace/openvla-oft-libero /workspace/.cache

WORKDIR /workspace/openvla-oft-libero/openvla-oft

USER ${NB_UID}

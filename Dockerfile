ARG BASE_IMAGE=mlx/notebook/kubeflow-jupyter-pytorch-cuda-full:2.7.0-pytorch2.3.0-cu124
FROM ${BASE_IMAGE}

USER root

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/huggingface \
    HF_HUB_CACHE=/workspace/.cache/huggingface/hub \
    TRANSFORMERS_CACHE=/workspace/.cache/huggingface/transformers \
    MUJOCO_GL=egl \
    OPENVLA_OFT_CKPT=moojink/openvla-7b-oft-finetuned-libero-spatial \
    LIBERO_TASK_SUITE=libero_spatial \
    OUTPUT_DIR=/workspace/outputs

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

WORKDIR /workspace

ARG OPENVLA_OFT_REPO=https://github.com/moojink/openvla-oft.git
ARG LIBERO_REPO=https://github.com/Lifelong-Robot-Learning/LIBERO.git

RUN git lfs install \
    && git clone --depth=1 ${OPENVLA_OFT_REPO} /workspace/openvla-oft \
    && git clone --depth=1 ${LIBERO_REPO} /workspace/LIBERO

COPY requirements-demo.txt /workspace/requirements-demo.txt
COPY requirements-openvla-no-torch.txt /workspace/requirements-openvla-no-torch.txt

WORKDIR /workspace/openvla-oft

RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip install -r /workspace/requirements-openvla-no-torch.txt \
    && python -m pip install -e /workspace/LIBERO \
    && python -m pip install -e . --no-deps \
    && python -m pip install -r experiments/robot/libero/libero_requirements.txt \
    && python -m pip install -r /workspace/requirements-demo.txt \
    && mkdir -p /workspace/outputs /workspace/.cache/huggingface

COPY scripts /workspace/openvla-oft/scripts
COPY README.md /workspace/README.md

ARG NB_UID=1000
ARG NB_GID=100
RUN chmod +x /workspace/openvla-oft/scripts/*.py /workspace/openvla-oft/scripts/run_libero_oft_demo.sh \
    && chown -R ${NB_UID}:${NB_GID} /workspace

WORKDIR /workspace/openvla-oft

USER ${NB_UID}

ARG PYTORCH="1.9.0"
ARG CUDA="11.1"
ARG CUDNN="8"

############################
# Builder
############################
FROM nvidia/cuda:11.1.1-cudnn8-devel-ubuntu20.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="8.6" \
    TORCH_NVCC_FLAGS="-Xfatbin -compress-all" \
    FORCE_CUDA="1" \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/venv \
    PATH="/venv/bin:${PATH}"

WORKDIR /build

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.9-dev \
        python3.9-venv \
        python3-pip \
        wget \
        ca-certificates \
        git \
        ninja-build \
        build-essential \
        binutils \
        ffmpeg \
        libsm6 \
        libxext6 \
        libglib2.0-0 \
        libxrender-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN python3.9 -m venv /venv \
    && pip install --no-cache-dir --upgrade pip setuptools==59.5.0 wheel

# PyTorch pip-ből, Conda helyett — nincs duplikált numpy/MKL réteg
RUN pip install --no-cache-dir \
        torch==1.9.0+cu111 torchvision==0.10.0+cu111 \
        -f https://download.pytorch.org/whl/torch_stable.html

RUN pip install --no-cache-dir "numpy==1.23.5"

RUN echo "setuptools<70" > /tmp/constraints.txt
ENV PIP_CONSTRAINT=/tmp/constraints.txt

RUN pip install --no-cache-dir --timeout 600 openmim \
    && mim install --no-cache-dir --timeout 600 "mmengine==0.7.0" \
    && mim install --no-cache-dir --timeout 600 "mmcv==2.0.0rc4" \
    && mim install --no-cache-dir --timeout 600 "mmdet==3.0.0rc6" "numpy==1.23.5" \
    && pip install --no-cache-dir --no-build-isolation "mmdet3d==1.1.0rc3" --no-deps

RUN pip install --no-cache-dir \
        "numpy==1.23.5" \
        networkx \
        numba \
        nuscenes-devkit \
        open3d \
        plyfile \
        scikit-image \
        tensorboard \
        trimesh \
        lyft-dataset-sdk \
        pika

RUN git clone --depth 1 https://github.com/open-mmlab/mmyolo.git /tmp/mmyolo \
    && pip install --no-cache-dir --no-build-isolation /tmp/mmyolo \
    && rm -rf /tmp/mmyolo
WORKDIR /src
COPY . /src
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-build-isolation ./cv_ops \
    && pip install --no-cache-dir --no-build-isolation .

# --- Takarítás: tesztek, docs, cache, statikus fájlok, __pycache__, példák, egg-info ---
RUN find /venv -type d -name "tests" -exec rm -rf {} + 2>/dev/null || true \
    && find /venv -type d -name "test" -exec rm -rf {} + 2>/dev/null || true \
    && find /venv -type d -iname "examples" -exec rm -rf {} + 2>/dev/null || true \
    && find /venv -type d -iname "*.egg-info" -exec rm -rf {} + 2>/dev/null || true \
    && find /venv -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true \
    && find /venv -name "*.pyc" -delete \
    && find /venv -name "*.a" -delete \
    && find /venv -type d -name "docs" -exec rm -rf {} + 2>/dev/null || true \
    && find /venv -name "*.so" -exec strip --strip-unneeded {} + 2>/dev/null || true \
    && find /venv -name "*.so.*" -exec strip --strip-unneeded {} + 2>/dev/null || true \
    && rm -rf /root/.cache /venv/share/doc /venv/share/man /venv/lib/python3.9/site-packages/pip

############################
# Runtime
############################
FROM nvidia/cuda:11.1.1-base-ubuntu20.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/venv \
    PATH="/venv/bin:${PATH}"

WORKDIR /da3d

# Megjegyzés: ha a torch==1.9.0+cu111 wheel statikusan linkeli a cuDNN 8-at,
# a libcudnn8 apt csomag elhagyható, ezt most el is hagytam
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.9 \
        python3-lib2to3 \
        ffmpeg \
        libsm6 \
        libxext6 \
        libglib2.0-0 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /venv /venv
COPY --from=builder /src /da3d
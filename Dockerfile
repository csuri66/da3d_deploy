ARG PYTORCH="1.9.0"
ARG CUDA="11.1"
ARG CUDNN="8"



FROM pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn${CUDNN}-devel

ENV TORCH_CUDA_ARCH_LIST="6.0 6.1 7.0 7.5 8.0 8.6+PTX" \
    TORCH_NVCC_FLAGS="-Xfatbin -compress-all" \
    CMAKE_PREFIX_PATH="$(dirname $(which conda))/../" \
    FORCE_CUDA="1"

RUN rm -f /etc/apt/sources.list.d/cuda.list \
    && rm -f /etc/apt/sources.list.d/nvidia-ml.list \
    && apt-key del 7fa2af80 || true \
    && apt-get update \
    && apt-get install -y --no-install-recommends wget ca-certificates \
    && wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/cuda-keyring_1.1-1_all.deb \
    && dpkg -i cuda-keyring_1.1-1_all.deb \
    && apt-get update

# (Optional)
# RUN sed -i 's/http:\/\/archive.ubuntu.com\/ubuntu\//http:\/\/mirrors.aliyun.com\/ubuntu\//g' /etc/apt/sources.list && \
#    pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

RUN apt-get update \
    && apt-get install -y ffmpeg libsm6 libxext6 git ninja-build libglib2.0-0 libxrender-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*


# Install MMEngine , MMCV and MMDet
RUN python -m pip install "setuptools==59.5.0"
RUN pip install openmim
RUN mim install  "mmengine==0.7.0"
RUN mim install  "mmcv==2.0.0rc4"
RUN mim install  "mmdet==3.0.0rc6"
RUN mim install "mmdet3d==1.1.0rc3" --no-deps
RUN pip install networkx numba nuscenes-devkit open3d plyfile scikit-image tensorboard trimesh lyft-dataset-sdk pika
RUN pip install "numpy==1.21.6"

# Install MMYOLO
RUN git clone https://github.com/open-mmlab/mmyolo.git /mmyolo && \
    cd /mmyolo && \
    mim install --no-cache-dir -e .


WORKDIR /da3d

COPY . .

RUN mim install -r requirements.txt
RUN mim install -v -e .

WORKDIR /da3d/cv_ops
RUN python setup.py install

WORKDIR /da3d
RUN python setup.py install
CMD ["python", "worker.py"]
